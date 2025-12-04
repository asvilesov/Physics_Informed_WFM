"""
Custom training script for Ctrl-Adapter with pre-computed mask conditioning.

This script is modified from train.py to support:
- Loading video frames from image files (pisabench format)
- Using pre-computed SAM2 masks as control conditioning
- Using depth ControlNet for mask-based conditioning (since masks are similar to depth maps)
"""

import os 
import random
import socket
import argparse
import math
import traceback
import gc
import time
import numpy as np

from pathlib import Path
from tqdm.auto import tqdm
from einops import rearrange
from datetime import timedelta
from omegaconf import OmegaConf

import torch
import torch.utils.checkpoint
import torch.nn.functional as F
import torch.multiprocessing as mp
from torch.utils.data import DataLoader

from accelerate import Accelerator
from accelerate.utils import set_seed
from accelerate.utils.dataclasses import InitProcessGroupKwargs
from accelerate.logging import get_logger
logger = get_logger(os.path.realpath(__file__) if '__file__' in locals() else os.getcwd())

from diffusers.optimization import get_scheduler
from diffusers.utils import is_wandb_available
if is_wandb_available():
    import wandb

# import adapter, router, and helper
from model.ctrl_adapter import ControlNetAdapter
from model.ctrl_router import ControlNetRouter
from model.ctrl_helper import ControlNetHelper

# import util functions
from utils.utils import bool_flag, count_params
from utils.utils_svd import add_time_ids_svd, rand_log_normal, _convert_to_karras, sample_svd_sigmas_timesteps

# Import custom data loader
from utils.data_loader_custom import MaskVideoLoader

# validation every n training steps
from inference import inference_main

# import our modified controlnet
from controlnet.controlnet import ControlNetModel

import torchvision.transforms as T
from PIL import Image
from glob import glob

from utils.utils import save_as_gif


def run_quick_test(
    adapter, 
    controlnets, 
    helper,
    test_data_path,
    test_masks_path,
    output_dir,
    global_step,
    device,
    weight_dtype,
    n_sample_frames=16,
    frame_skip=5,
    num_test_samples=3,
    num_inference_steps=25,
):
    """
    Run quick inference test on a few samples during training.
    Generates videos using first frame + mask conditioning.
    Following the same pattern as inference.py for proper dtype handling.
    """
    from i2vgen_xl.pipelines.i2vgen_xl_controlnet_adapter_pipeline import I2VGenXLControlNetAdapterPipeline
    from i2vgen_xl.models.unets.unet_i2vgen_xl import I2VGenXLUNet
    from utils.utils import center_crop_and_resize
    
    print(f"\n=== Running quick test at step {global_step} ===")
    
    # Create output directory for this test
    test_output_dir = os.path.join(output_dir, f"test_step_{global_step}")
    os.makedirs(test_output_dir, exist_ok=True)
    
    # Find test samples (use last 15 videos as test set, sample randomly)
    all_valid_folders = []
    for folder_name in sorted(os.listdir(test_data_path)):
        frames_folder = os.path.join(test_data_path, folder_name)
        masks_folder = os.path.join(test_masks_path, folder_name)
        
        if os.path.isdir(frames_folder) and os.path.exists(masks_folder):
            frame_files = sorted(glob(os.path.join(frames_folder, "*.jpg")))
            mask_files = sorted(glob(os.path.join(masks_folder, "mask_*.png")))
            
            # Check for prompt
            clip_info_path = os.path.join(frames_folder, "clip_info.json")
            if os.path.exists(clip_info_path) and len(frame_files) >= n_sample_frames * frame_skip:
                import json
                with open(clip_info_path, 'r') as f:
                    data = json.load(f)
                    prompt = data.get('prompt', 'A video clip.')
                
                all_valid_folders.append({
                    'name': folder_name,
                    'frames_folder': frames_folder,
                    'masks_folder': masks_folder,
                    'frame_files': frame_files,
                    'mask_files': mask_files,
                    'prompt': prompt
                })
    
    # Use last 15 videos as test set and sample randomly
    test_set_size = 15
    test_set_folders = all_valid_folders[-test_set_size:] if len(all_valid_folders) >= test_set_size else all_valid_folders
    
    # Randomly sample from test set
    import random
    random.seed(global_step)  # Different samples at each step
    test_folders = random.sample(test_set_folders, min(num_test_samples, len(test_set_folders)))
    
    if len(test_folders) == 0:
        print("No test samples found!")
        return
    
    # Use float32 for inference to avoid dtype issues (following inference.py pattern)
    inference_dtype = torch.float32
    pretrained_model_name_or_path = "ali-vilab/i2vgen-xl"
    
    # Create a fresh copy of adapter state for inference with correct dtype
    import copy
    inference_adapter = ControlNetAdapter.from_config(adapter.config)
    inference_adapter.load_state_dict(copy.deepcopy(adapter.state_dict()))
    inference_adapter = inference_adapter.to(inference_dtype)  # Convert to dtype first
    inference_adapter.eval()
    
    # Create fresh helper for inference
    inference_helper = ControlNetHelper(use_size_512=True)
    
    # Load controlnet fresh with correct dtype
    inference_controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11f1p_sd15_depth", 
        torch_dtype=inference_dtype, 
        use_safetensors=True
    )
    
    # Build pipeline args following inference.py pattern
    pipe_args = {
        "torch_dtype": inference_dtype,
        "use_safetensors": True,
        "helper": inference_helper,
        "adapter": inference_adapter,
        "controlnet": inference_controlnet,
    }
    
    # Load pipeline (this will load text_encoder, vae, etc. in inference_dtype)
    pipe = I2VGenXLControlNetAdapterPipeline.from_pretrained(
        pretrained_model_name_or_path, **pipe_args
    ).to(device)
    
    # Reload unet from modified code
    pipe.unet = I2VGenXLUNet.from_pretrained(
        pretrained_model_name_or_path, subfolder="unet"
    ).to(device, dtype=inference_dtype)
    
    generator = torch.Generator(device=device).manual_seed(42)
    
    for test_info in test_folders:
        try:
            print(f"  Testing: {test_info['name']} - {test_info['prompt']}")
            
            # Sample frame indices
            indices = [i * frame_skip for i in range(n_sample_frames)]
            
            # Load first frame
            first_frame_path = test_info['frame_files'][0]
            first_frame = Image.open(first_frame_path).convert('RGB')
            first_frame = center_crop_and_resize(first_frame, (512, 512))
            
            # Load mask frames as conditioning
            mask_frames = []
            for idx in indices:
                if idx < len(test_info['mask_files']):
                    mask_path = test_info['mask_files'][idx]
                else:
                    mask_path = test_info['mask_files'][-1]
                
                mask = Image.open(mask_path).convert('L')
                mask = center_crop_and_resize(mask, (512, 512))
                # Convert to RGB
                mask_array = np.array(mask)
                mask_rgb = np.stack([mask_array, mask_array, mask_array], axis=2)
                mask_frames.append(Image.fromarray(mask_rgb))
            
            # Run inference
            with torch.no_grad():
                output = pipe(
                    prompt=test_info['prompt'],
                    image=first_frame,
                    control_images=mask_frames,
                    num_frames=n_sample_frames,
                    height=512,
                    width=512,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=9.0,
                    controlnet_conditioning_scale=1.0,
                    generator=generator,
                    use_size_512=True,
                ).frames[0]
            
            # Save as gif
            output_path = os.path.join(test_output_dir, f"{test_info['name']}.gif")
            save_as_gif(output, output_path, duration=1000//8)
            
            # Also save input frame and mask conditioning as gifs for comparison
            input_path = os.path.join(test_output_dir, f"{test_info['name']}_input.png")
            first_frame.save(input_path)
            
            mask_gif_path = os.path.join(test_output_dir, f"{test_info['name']}_masks.gif")
            save_as_gif(mask_frames, mask_gif_path, duration=1000//8)
            
            print(f"    Saved: {output_path}")
            
        except Exception as e:
            print(f"    Error testing {test_info['name']}: {e}")
            traceback.print_exc()
    
    # Set adapter back to train mode
    adapter.train()
    
    # Clean up pipeline, inference adapter, controlnet and helper to free memory
    del pipe
    del inference_adapter
    del inference_controlnet
    del inference_helper
    torch.cuda.empty_cache()
    gc.collect()
    
    print(f"=== Quick test complete ===\n")


def parse_args():
    
    parser = argparse.ArgumentParser(description="Custom training script for Ctrl-Adapter with mask conditioning.")

    # general 
    parser.add_argument("--yaml_file", 
        type=str, default="configs/i2vgenxl_train_mask.yaml", 
        help="paths to training configs."
        )
    parser.add_argument(
        "--nccl_timeout", 
        type=int, default=36000, 
        help="nccl_timeout"
        )
    parser.add_argument(
        "--project_name", 
        type=str, default="Ctrl-Adapter Mask Training", 
        help="the name of the run",
        )
    parser.add_argument(
        "--report_to", 
        type=str, default="wandb", 
        help=('The integration to report the results and logs to.')
        )
    
    # optimizer
    parser.add_argument(
        "--learning_rate", 
        type=float, default=5e-5, 
        help="Initial learning rate (after the potential warmup period) to use.",
        )
    parser.add_argument(
        "--scale_lr", 
        action="store_true", default=False, 
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
        )
    parser.add_argument(
        "--lr_scheduler", 
        type=str, default="constant",
        help=('The scheduler type to use. Use "cosine" for decay.'),
        )
    parser.add_argument(
        "--lr_warmup_steps", 
        type=int, default=500, 
        help="Number of steps for the warmup in the lr scheduler."
        )
    parser.add_argument(
        "--lr_end",
        type=float, default=None,
        help="End learning rate for cosine scheduler (default: 1/10th of learning_rate)."
        )
    parser.add_argument(
        "--use_8bit_adam", 
        action="store_true", 
        help="Whether or not to use 8-bit Adam from bitsandbytes."
        )
    parser.add_argument(
        "--adam_beta1", 
        type=float, default=0.9, 
        help="The beta1 parameter for the Adam optimizer."
        )
    parser.add_argument(
        "--adam_beta2", 
        type=float, default=0.999, 
        help="The beta2 parameter for the Adam optimizer."
        )
    parser.add_argument(
        "--adam_weight_decay", 
        type=float, default=1e-2, 
        help="Weight decay to use."
        )
    parser.add_argument(
        "--adam_epsilon", 
        type=float, default=1e-08, 
        help="Epsilon value for the Adam optimizer"
        )
    parser.add_argument(
        "--max_grad_norm", 
        default=1.0, type=float, 
        help="Max gradient norm."
        )
    parser.add_argument(
        "--disable_optimizer_restore", 
        action="store_true"
        )
    
    # training 
    parser.add_argument(
        "--seed", 
        type=int, default=111, 
        help="A seed for reproducible training."
        )
    parser.add_argument(
        "--num_train_epochs", 
        type=int, default=1
        )
    parser.add_argument(
        "--max_train_steps", 
        type=int, default=9999999, 
        help="Total number of training steps to perform.",
        )
    parser.add_argument(
        "--gradient_accumulation_steps", 
        type=int, default=1, 
        help="Number of updates steps to accumulate before performing a backward/update pass.",
        )
    parser.add_argument(
        "--gradient_checkpointing", 
        action="store_true", 
        help="Whether or not to use gradient checkpointing to save memory.",
        )
    parser.add_argument(
        "--noise_offset", 
        type=float, default=0.05, 
        help="The scale of noise offset."
        )
    parser.add_argument(
        "--mixed_precision", 
        type=str, default='bf16', choices=["no", "fp16", "bf16"], 
        help=("Whether to use mixed precision."),
        )
    parser.add_argument(
        "--snr_gamma", 
        type=float, default=None, 
        help="Compute loss-weights as per Section 3.4 of https://arxiv.org/abs/2303.09556."
        )
    parser.add_argument(
        "--max_vae_encode", 
        type=int, default=None
        )
    parser.add_argument(
        "--vae_b16", 
        action="store_true"
        )
    parser.add_argument(
        "--latent_nan_checking", 
        action="store_true", 
        help="Check if latents contain nans",
        )
    parser.add_argument(
        "--xformers", 
        action="store_true"
        )

    # checkpoint saving 
    parser.add_argument(
        "--save_n_steps", 
        type=int, default=5000, 
        help="Save the model every n steps",
        )
    parser.add_argument(
        "--save_starting_step", 
        type=int, default=5000, 
        help="The step from which it starts saving intermediary checkpoints",
        )
    parser.add_argument(
        "--adapter_resume_path", 
        type=str, default=None, 
        help="Path to resume training from a saved adapter checkpoint",
        )
    parser.add_argument(
        "--adapter_resume_step", 
        type=str, default=None, 
        help="The training step number to resume from",
        )
    
    # validation 
    parser.add_argument(
        "--run_validation_at_start", 
        action="store_true"
        )
    parser.add_argument(
        "--validate_every_steps", 
        type=int, default=10000, 
        help="Run full validation every n steps",
        )
    parser.add_argument(
        "--test_every_steps",
        type=int, default=25,
        help="Run quick inference test every n steps",
        )
    parser.add_argument(
        "--num_test_samples",
        type=int, default=3,
        help="Number of samples to test during quick inference",
        )
    parser.add_argument(
        "--video_length", 
        type=int, default=8,
        help="fps of generated gifs"
        )
    parser.add_argument(
        "--video_duration", 
        type=int, default=1000,
        help="duration of generated gifs"
        )
    parser.add_argument(
        "--controlnet_conditioning_scale", 
        type=float, default=1.0,
        )
    parser.add_argument(
        "--control_guidance_start", 
        type=float, default=0.0,
        )
    parser.add_argument(
        "--control_guidance_end", 
        type=float, default=1.0,
        )
        
    # sparse control       
    parser.add_argument(
        '--sparse_frames', 
        nargs='+', default=None,
        )
    
    # inference parameters  
    parser.add_argument(
        "--huggingface_checkpoint_folder", 
        type=str, default=None, 
        )
    parser.add_argument(
        '--extract_control_conditions', 
        default=False, type=bool_flag,
        )
    parser.add_argument(
        '--eval_input_type', 
        default='frames', type=str, choices=["images", "frames"],
        )
    parser.add_argument(
        "--evaluation_input_folder", 
        type=str, default='assets/evaluation/images',
        )
    parser.add_argument(
        "--evaluation_output_folder", 
        type=str, default='outputs',
        )
    parser.add_argument(
        "--evaluation_prompt_file", 
        type=str, default='captions.json',
        )
    parser.add_argument(
        "--max_eval", 
        type=int, default=None, 
        )
    parser.add_argument(
        "--num_inference_steps", 
        type=int, default=50, 
        )

    # Custom mask training args
    parser.add_argument(
        "--frames_path",
        type=str, default="/root/data/pisabench/real",
        help="Path to video frames"
    )
    parser.add_argument(
        "--masks_path",
        type=str, default="/root/sam2_outputs",
        help="Path to SAM2 mask outputs"
    )

    # others
    parser.add_argument("--lora", type=str)
    parser.add_argument("--out_channels", type=int, default=None)
    parser.add_argument("--num_repeats", type=int, default=1)
    parser.add_argument("--max_num_multi_source_train", type=int, default=4)
    parser.add_argument('--use_sparsemax', default=False, type=bool_flag)
    parser.add_argument('--use_midas_depth_estimator', type=bool_flag, default=True)

    args = parser.parse_args()
    
    return args


class MaskControlNetHelper(ControlNetHelper):
    """
    Extended ControlNetHelper that supports pre-computed mask conditioning.
    Uses the depth ControlNet for mask-based conditioning since masks are similar to depth maps.
    """
    
    @torch.no_grad()
    def prepare_batch_with_masks(self, batch, img_size=(512, 512), num_Frames=16):
        """
        Prepare batch using pre-computed masks from the data loader.
        """
        bsz = len(batch['images_pil'])
        num_Frames = len(batch['images_pil'][0])
        img_size = batch['images_pil'][0][0].size
        
        # Process masks from batch (already loaded by data loader)
        masks_pil = batch['masks_pil']
        
        # Flatten masks list
        all_masks = []
        for sample_masks in masks_pil:
            all_masks.extend(sample_masks)
        
        # Process masks like depth maps
        processed_masks, processed_pixel_values = self.post_process_conditioning_pil_and_pixel_values(
            all_masks, num_Frames=num_Frames, img_size=img_size
        )
        
        # Add mask conditioning to batch under 'depth' key (using depth controlnet)
        batch['depth'] = {
            'conditioning_images_pil': processed_masks,
            'conditioning_pixel_values': processed_pixel_values
        }
        
        # Move to device
        from utils.utils import batch_to_device
        batch_to_device(batch, self.device)
        batch_to_device(batch['depth'], self.device)
        
        batch['frames'] = batch['frames'].detach()
        if len(batch['frames'].shape) == 4:
            batch['frames'] = rearrange(batch['frames'], "(b f) c h w -> b f c h w", b=bsz, f=num_Frames)
        
        if len(batch['depth']['conditioning_pixel_values'].shape) == 4:
            batch['depth']['conditioning_pixel_values'] = rearrange(
                batch['depth']['conditioning_pixel_values'], "(b f) c h w -> b f c h w", b=bsz, f=num_Frames)
        
        return batch


def main(args):
    
    DATA_PATH = args.DATA_PATH
    model_name = args.model_name
    control_types = args.control_types  # Will be ['depth'] to use depth controlnet for masks
    num_experts = len(args.control_types)
    num_cnet_output_blocks = 12
    
    # set output dir
    args.timestr = time.strftime("%Y-%m-%d_%H-%M-%S")
    args.output_dir = os.path.join(DATA_PATH, "outputs/")
    yaml_trunc = args.yaml_file.replace("configs/", "").replace(".yaml", "")
    args.output_dir += f'{socket.gethostname()}_{yaml_trunc}_{args.timestr}'

    args.global_step = 0
    args.apply_sparse_frame_mask = True if 'apply_sparse_frame_mask' in args else None   
    args.multi_source_random_select_control_types = args.multi_source_random_select_control_types if 'multi_source_random_select_control_types' in args else False 
    args.equal_distance_mapping_inference_steps = config['equal_distance_mapping_inference_steps'] if "equal_distance_mapping_inference_steps" in config else None 
    args.router_type if 'router_type' in args else None

    args.next_save_iter = args.save_starting_step
    if args.save_starting_step < 1:
        args.next_save_iter = None

    if args.report_to == "wandb":
        if not is_wandb_available():
            raise ImportError("Make sure to install wandb if you want to use it for logging during training.")

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(args.nccl_timeout))]
    )

    accelerator.init_trackers(
        'Ctrl-Adapter-Mask',
        config=vars(args),
        init_kwargs={
            "wandb": {
                "tags": [model_name, "mask"],
                "name": yaml_trunc,
                "save_code": True
            }
        },
    )

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # save hook
    def save_model_hook(models, weights, output_dir):
        for model in models:
            if isinstance(model, type(accelerator.unwrap_model(adapter))):
                model.save_pretrained(os.path.join(output_dir, f'adapter_{args.global_step+1}'))
                weights.pop()

    accelerator.register_save_state_pre_hook(save_model_hook)

    device = torch.device('cuda')
    set_seed(args.seed)
    generator = torch.Generator(device=accelerator.device).manual_seed(args.seed)

    if accelerator.is_local_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
            
    ### Load backbone model (i2vgenxl) ###
    if model_name == 'i2vgenxl':
        args.pretrained_model_name_or_path = "ali-vilab/i2vgen-xl"

        from i2vgen_xl.models.unets.unet_i2vgen_xl import I2VGenXLUNet
        from diffusers import DDIMScheduler, AutoencoderKL
        from diffusers.image_processor import VaeImageProcessor
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection, CLIPTextModel, CLIPTokenizer
        
        tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
        vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
        unet = I2VGenXLUNet.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet")
        feature_extractor = CLIPImageProcessor.from_pretrained(args.pretrained_model_name_or_path, subfolder='feature_extractor')
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(args.pretrained_model_name_or_path, subfolder='image_encoder')
        vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
        image_processor = VaeImageProcessor(vae_scale_factor=vae_scale_factor, do_resize=False)
        noise_scheduler = DDIMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    else:
        raise ValueError(f"Model {model_name} not supported in this custom training script. Use i2vgenxl.")

    ### Setup helper class for mask conditioning ###
    helper = MaskControlNetHelper(use_size_512=args.use_size_512)

    ### Load depth ControlNet (we use it for mask conditioning) ###
    controlnets = {}
    # Use depth controlnet for masks since masks are similar to single-channel depth maps
    controlnets['depth'] = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11f1p_sd15_depth",
        torch_dtype=torch.float16,
        use_safetensors=True
    )
    controlnets['depth'].requires_grad_(False)

    # Initialize adapter
    optimizer_resume_path = None
    if args.adapter_resume_path:
        optimizer_fp = os.path.join(args.adapter_resume_path, "optimizer.bin")
        if os.path.exists(optimizer_fp):
            optimizer_resume_path = optimizer_fp
        adapter = ControlNetAdapter.from_pretrained(
            args.adapter_resume_path, 
            subfolder=f"adapter_{args.adapter_resume_step}", 
            low_cpu_mem_usage=False, 
            device_map=None
        )
        adapter = adapter.to(torch.float32).cuda()
    else:
        adapter = ControlNetAdapter(
            num_blocks=args.num_blocks, 
            num_frames=args.n_sample_frames,
            num_adapters_per_location=args.num_adapters_per_location,
            backbone_model_name=args.model_name,
            cross_attention_dim=args.cross_attention_dim,
            add_spatial_resnet=args.add_spatial_resnet, 
            add_temporal_resnet=args.add_temporal_resnet,
            add_spatial_transformer=args.add_spatial_transformer, 
            add_temporal_transformer=args.add_temporal_transformer,
            add_adapter_location_A=True if 'A' in args.adapter_locations else False, 
            add_adapter_location_B=True if 'B' in args.adapter_locations else False, 
            add_adapter_location_C=True if 'C' in args.adapter_locations else False, 
            add_adapter_location_D=True if 'D' in args.adapter_locations else False, 
            add_adapter_location_M=True if 'M' in args.adapter_locations else False, 
            num_repeats=args.num_repeats, 
            out_channels=args.out_channels
        )
        adapter.requires_grad_(True)

    if args.xformers:
        unet.enable_xformers_memory_efficient_attention()
        vae.enable_xformers_memory_efficient_attention()

    # Freeze backbone
    unet.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    image_encoder.requires_grad_(False)
    
    # Setup optimizer parameters
    parameters_list = []
    for name, para in adapter.named_parameters():
        parameters_list.append(para)

    torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes)

    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError("To use 8-bit Adam, please install bitsandbytes: `pip install bitsandbytes`.")
        optimizer_class = bnb.optim.AdamW8bit
    else:
        optimizer_class = torch.optim.AdamW

    learning_rate = args.learning_rate
    params_to_optimize = [{'params': parameters_list, "lr": learning_rate}]
    count_params(parameters_list)

    optimizer = optimizer_class(
        params_to_optimize,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    if optimizer_resume_path and not args.disable_optimizer_restore:
        logger.info("Restoring the optimizer.")
        try:
            old_optimizer_state_dict = torch.load(optimizer_resume_path)
            old_state = old_optimizer_state_dict['state']
            optimizer.load_state_dict({'state': old_state, 'param_groups': optimizer.param_groups})
            del old_optimizer_state_dict, old_state
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            gc.collect()
            logger.info("Restored the optimizer ok")
        except:
            logger.error("Failed to restore the optimizer...", exc_info=True)
            traceback.print_exc()
            raise

    def compute_snr(timesteps): 
        alphas_cumprod = noise_scheduler.alphas_cumprod
        sqrt_alphas_cumprod = alphas_cumprod ** 0.5
        sqrt_one_minus_alphas_cumprod = (1.0 - alphas_cumprod) ** 0.5
        sqrt_alphas_cumprod = sqrt_alphas_cumprod.to(device=timesteps.device)[timesteps].float()
        while len(sqrt_alphas_cumprod.shape) < len(timesteps.shape):
            sqrt_alphas_cumprod = sqrt_alphas_cumprod[..., None]
        alpha = sqrt_alphas_cumprod.expand(timesteps.shape)
        sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod.to(device=timesteps.device)[timesteps].float()
        while len(sqrt_one_minus_alphas_cumprod.shape) < len(timesteps.shape):
            sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod[..., None]
        sigma = sqrt_one_minus_alphas_cumprod.expand(timesteps.shape)
        snr = (alpha / sigma) ** 2
        return snr

    ### Custom collate_fn for mask data loader ###
    def collate_fn(examples: list) -> dict:
        input_ids = [example['input_ids'] for example in examples]
        input_ids = tokenizer.pad({"input_ids": input_ids}, padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt").input_ids            
        prompt_embeds = text_encoder(input_ids.to(device))[0]

        # Image embeddings
        image_for_embeddings = torch.cat([example['image_for_embeddings'] for example in examples])
        image_for_embeddings = image_for_embeddings.to(device=device, dtype=image_encoder.dtype)
        image_embeddings = image_encoder(image_for_embeddings).image_embeds
        image_embeddings = image_embeddings.unsqueeze(1)

        # Image latents - ensure dtype matches VAE
        image_for_latents = torch.cat([example['image_for_latents'] for example in examples])
        image_for_latents = image_for_latents.to(device=device, dtype=vae.dtype)
        image_latents = vae.encode(image_for_latents).latent_dist.sample()
        image_latents = image_latents * vae.config.scaling_factor
        image_latents = image_latents.unsqueeze(2)
        
        # Frame position mask
        frame_position_mask = []
        for frame_idx in range(args.n_sample_frames - 1):
            scale = (frame_idx + 1) / (args.n_sample_frames - 1)
            frame_position_mask.append(torch.ones_like(image_latents[:, :, :1]) * scale)
        if frame_position_mask:
            frame_position_mask = torch.cat(frame_position_mask, dim=2)
            image_latents = torch.cat([image_latents, frame_position_mask], dim=2)

        return {
            "frames": torch.stack([x['frames'] for x in examples]).to(memory_format=torch.contiguous_format).float(),
            "prompt_embeds": prompt_embeds.to(memory_format=torch.contiguous_format).float(),
            "images_pil": [example['images_pil'] for example in examples], 
            "masks_pil": [example['masks_pil'] for example in examples],  # Include masks
            "input_ids": input_ids,
            "image_embeddings": image_embeddings,
            "image_latents": image_latents
        }

    # Create custom data loader for mask conditioning
    # Get frame_skip parameter (sample every Nth frame, 120fps/5 = 24fps effective)
    frame_skip = getattr(args, 'frame_skip', 5)
    
    dataloader_configs = {
        'width': args.width, 
        'height': args.height, 
        'frames_path': args.frames_path,
        'masks_path': args.masks_path,
        'n_sample_frames': args.n_sample_frames,
        'output_fps': args.output_fps,
        'model_name': model_name,
        'tokenizer': tokenizer,
        'feature_extractor': feature_extractor,
        'image_processor': image_processor,
        'frame_skip': frame_skip,
        'split': 'train',  # Use training split (excludes last 15 videos)
        'test_size': 15,   # Last 15 videos reserved for test
    }
    
    dataset = MaskVideoLoader(**dataloader_configs)
    dataloader = DataLoader(dataset, args.train_batch_size, shuffle=True, collate_fn=collate_fn)

    # Scheduler setup
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(dataloader) / args.gradient_accumulation_steps)

    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    # Setup learning rate scheduler
    if args.lr_scheduler == "cosine" and args.lr_end is not None:
        # Use cosine annealing with custom end LR
        from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR, LinearLR
        
        # Warmup scheduler
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=args.lr_warmup_steps
        )
        
        # Cosine decay scheduler (after warmup)
        # Calculate eta_min based on lr_end
        eta_min = args.lr_end
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=args.max_train_steps - args.lr_warmup_steps,
            eta_min=eta_min
        )
        
        # Combine warmup and cosine decay
        lr_scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[args.lr_warmup_steps]
        )
        print(f"Using cosine scheduler: {args.learning_rate} -> {args.lr_end} over {args.max_train_steps} steps")
    else:
        lr_scheduler = get_scheduler(
            args.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=args.lr_warmup_steps * args.gradient_accumulation_steps,
            num_training_steps=args.max_train_steps * args.gradient_accumulation_steps,
        )
    
    optimizer, lr_scheduler, dataloader, unet, adapter = accelerator.prepare(optimizer, lr_scheduler, dataloader, unet, adapter)

    def run_validation(step=0, node_index=0):
        torch.cuda.empty_cache()
        gc.collect()
        args.local_checkpoint_path = args.output_dir
        with torch.no_grad():
            inference_main(inference_args=args)
        return

    # Move models to GPU
    for k in controlnets:
        controlnets[k] = controlnets[k].to(accelerator.device, dtype=weight_dtype)
    helper.to(accelerator.device, dtype=weight_dtype)
    
    vae.to(accelerator.device, dtype=torch.bfloat16 if args.vae_b16 else torch.float32)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    image_encoder.to(accelerator.device, dtype=weight_dtype)

    num_update_steps_per_epoch = math.ceil(len(dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    if accelerator.is_main_process:
        accelerator.init_trackers(args.project_name, init_kwargs={"wandb": {"config": vars(args), "save_code": True}})

    def bar(prg):
        br = '|' + '█' * prg + ' ' * (25 - prg) + '|'
        return br

    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    if accelerator.is_main_process:
        logger.info("***** Running Mask Conditioning Training *****")
        logger.info(f"  Num examples = {len(dataset)}")
        logger.info(f"  Num Epochs = {args.num_train_epochs}")
        logger.info(f"  Batch size per device = {args.train_batch_size}")
        logger.info(f"  Total train batch size = {total_batch_size}")
        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps = {args.max_train_steps}")

    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    latents_scaler = vae.config.scaling_factor

    def save_checkpoint():
        save_dir = Path(args.output_dir)
        save_dir = str(save_dir).replace(" ", "_")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
        accelerator.save_state(save_dir)

    def compute_loss_from_batch(batch: dict):
        frames = batch["frames"]
        bsz, number_of_frames, c, w, h = frames.shape

        with torch.no_grad():
            # Encode frames to latents
            if args.max_vae_encode:
                latents = []
                x = rearrange(frames, "bs nf c h w -> (bs nf) c h w")
                for latent_index in range(0, x.shape[0], args.max_vae_encode):
                    sample = x[latent_index: latent_index + args.max_vae_encode]
                    latent = vae.encode(sample.to(dtype=vae.dtype)).latent_dist.sample().float()
                    if len(latent.shape) == 3:
                        latent = latent.unsqueeze(0)
                    latents.append(latent)
                latents = torch.cat(latents, dim=0)
            else:
                x = rearrange(frames, "bs nf c h w -> (bs nf) c h w")
                del frames
                latents = vae.encode(x.to(dtype=vae.dtype)).latent_dist.sample().float()
                
            if args.latent_nan_checking and torch.any(torch.isnan(latents)):
                accelerator.print("NaN found in latents, replacing with zeros")
                latents = torch.where(torch.isnan(latents), torch.zeros_like(latents), latents)

            latents = rearrange(latents, "(b f) c h w -> b c f h w", b=bsz).to(dtype=weight_dtype)
            latents = latents * latents_scaler

            # Initialize noise
            noise = torch.randn_like(latents, device=latents.device).to(dtype=weight_dtype)
            if args.noise_offset:
                noise += args.noise_offset * torch.randn((latents.shape[0], latents.shape[1], 1, 1, 1), device=latents.device)

            # Sample timesteps
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device)
            timesteps = timesteps.long()

        # Prepare inputs
        with torch.no_grad():
            prompt_embeds = batch['prompt_embeds'].to(dtype=weight_dtype)
            image_embeddings = batch['image_embeddings'].to(dtype=weight_dtype)
            image_latents = batch['image_latents'].to(dtype=weight_dtype)
            fps_tensor = torch.tensor([args.output_fps]).to(device)
            fps_tensor = fps_tensor.repeat(args.train_batch_size, 1).ravel().to(dtype=weight_dtype)

        # Prepare batch with mask conditioning
        with torch.no_grad():
            batch = helper.prepare_batch_with_masks(batch, img_size=(args.width, args.height), num_Frames=args.n_sample_frames)
            encoder_hidden_states = helper.text_encoder(batch["input_ids"])[0]
            
            # Get mask conditioning images (stored under 'depth' key)
            controlnet_images = {}
            controlnet_images['depth'] = rearrange(batch['depth']['conditioning_pixel_values'], "b f c h w -> (b f) c h w").to(dtype=weight_dtype)

        # Create noisy latents
        with torch.no_grad():
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            if noise_scheduler.config.prediction_type == "epsilon":
                target = noise
            elif noise_scheduler.config.prediction_type == "v_prediction":
                target = noise_scheduler.get_velocity(latents, noise, timesteps)
            else:
                raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")

        noisy_latents = rearrange(noisy_latents, "bs c nf h w -> (bs nf) c h w")
        _, _, noisy_latents_h, noisy_latents_w = noisy_latents.shape

        assert args.use_size_512 == True, "Only 512x512 resolution is supported"
        
        if (noisy_latents_h, noisy_latents_w) != (64, 64) and args.use_size_512:
            reshaped_noisy_latents = F.adaptive_avg_pool2d(noisy_latents, (64, 64))
        else:
            reshaped_noisy_latents = noisy_latents

        controlnet_timesteps = timesteps
        adapter_timesteps = controlnet_timesteps           

        down_block_res_samples_dict = {}
        mid_block_res_sample_dict = {}

        reshaped_noisy_latents_trans = reshaped_noisy_latents

        # Get controlnet outputs (using depth controlnet for masks)
        with torch.no_grad():
            down_block_res_samples_dict['depth'], mid_block_res_sample_dict['depth'] = controlnets['depth'](
                reshaped_noisy_latents_trans.to(weight_dtype), 
                controlnet_timesteps.to(weight_dtype), 
                torch.repeat_interleave(encoder_hidden_states, args.n_sample_frames, dim=0),
                controlnet_cond=controlnet_images['depth'],
                return_dict=False,
                skip_conv_in=args.skip_conv_in,
                skip_time_emb=args.skip_time_emb,
            )
            down_block_res_samples_dict['depth'] = [down.to(weight_dtype) for down in down_block_res_samples_dict['depth']]
            mid_block_res_sample_dict['depth'] = mid_block_res_sample_dict['depth'].to(weight_dtype)

        noisy_latents = rearrange(noisy_latents, "(bs nf) c h w -> bs c nf h w", bs=args.train_batch_size)

        down_block_weights = torch.ones((num_cnet_output_blocks, 1)).to(weight_dtype).to(device)
        mid_block_weights = torch.ones((1)).to(weight_dtype).to(device)

        # Aggregate down/mid blocks
        down_block_res_samples, mid_block_res_sample = [0 for k in range(num_cnet_output_blocks)], 0
        for k in range(num_cnet_output_blocks):
            down_block_res_samples[k] = down_block_res_samples_dict['depth'][k].detach()

        if 'M' in args.adapter_locations:
            mid_block_res_sample = mid_block_res_sample_dict['depth'].detach()
        else:
            mid_block_res_sample = None
            
        sparsity_masking = None

        encoder_hidden_states = image_embeddings

        assert args.cross_attention_dim == encoder_hidden_states.shape[-1]
            
        # Call adapter
        with torch.autocast(device_type="cuda", dtype=weight_dtype):   
            adapted_down_block_res_samples, adapted_mid_block_res_sample = adapter(
                down_block_res_samples, mid_block_res_sample, sparsity_masking=sparsity_masking, 
                num_frames=args.n_sample_frames, timestep=adapter_timesteps, encoder_hidden_states=encoder_hidden_states)
        adapted_down_block_res_samples = [down.to(weight_dtype) for down in adapted_down_block_res_samples]
        adapted_mid_block_res_sample = adapted_mid_block_res_sample.to(weight_dtype) if adapted_mid_block_res_sample is not None else None 

        full_adapted_down_block_res_samples = adapted_down_block_res_samples
        full_adapted_mid_block_res_sample = adapted_mid_block_res_sample

        full_adapted_down_block_res_samples = [rearrange(down_block, "(bs nf) c h w -> bs c nf h w", bs=args.train_batch_size).to(weight_dtype) for down_block in full_adapted_down_block_res_samples]
        if full_adapted_mid_block_res_sample is not None:
            full_adapted_mid_block_res_sample = rearrange(full_adapted_mid_block_res_sample, "(bs nf) c h w -> bs c nf h w", bs=args.train_batch_size).to(weight_dtype)

        # Forward through UNet
        assert (noisy_latents_h, noisy_latents_w) == (64, 64)
        
        model_pred = unet(
            noisy_latents,
            timesteps.to(weight_dtype),
            encoder_hidden_states=prompt_embeds,
            fps=fps_tensor,
            image_latents=image_latents,
            image_embeddings=image_embeddings,
            cross_attention_kwargs=None,
            down_block_additional_residuals=full_adapted_down_block_res_samples,
            mid_block_additional_residual=full_adapted_mid_block_res_sample,
            return_dict=False,
        )[0]

        # Compute loss
        if args.snr_gamma:
            snr = compute_snr(timesteps)
            mse_loss_weights = (
                torch.stack([snr, args.snr_gamma * torch.ones_like(timesteps)], dim=1).min(dim=1)[0] / snr
            )
            loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
            loss = loss.mean(dim=list(range(1, len(loss.shape)))) * mse_loss_weights
            return loss.mean(), None, None
        else:
            return F.mse_loss(model_pred.float(), target.float(), reduction='mean'), None, None

    def process_batch_func(batch: dict):
        if args.global_step == 0:
            if accelerator.is_main_process and args.run_validation_at_start:
                run_validation(step=args.global_step, node_index=accelerator.process_index // 8)
            accelerator.wait_for_everyone()

        loss, down_block_weights, mid_block_weights = compute_loss_from_batch(batch)
        accelerator.backward(loss)

        if accelerator.sync_gradients:
            accelerator.clip_grad_norm_(parameters_list, args.max_grad_norm)

        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()

        return loss, down_block_weights, mid_block_weights, lr_scheduler

    def process_batch(batch: dict):
        now = time.time()

        with accelerator.accumulate(adapter):
            loss, down_block_weights, mid_block_weights, lr_scheduler = process_batch_func(batch) 
        
        if accelerator.sync_gradients:
            progress_bar.update(1)
            args.global_step += 1

        fll = round((args.global_step * 100) / args.max_train_steps)
        fll = round(fll / 4)
        pr = bar(fll)

        logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0], "loss_time": (time.time() - now)}
                    
        if accelerator.is_main_process and args.next_save_iter is not None and args.global_step < args.max_train_steps and args.global_step + 1 == args.next_save_iter:
            save_checkpoint()
            torch.cuda.empty_cache()
            gc.collect()
            args.next_save_iter += args.save_n_steps

        # Quick test every test_every_steps (only when gradients sync to avoid running twice with gradient accumulation)
        if accelerator.sync_gradients and args.test_every_steps is not None and args.global_step > 0 and args.global_step % args.test_every_steps == 0:
            if accelerator.is_main_process:
                try:
                    # Clear CUDA cache before running test to free memory
                    torch.cuda.empty_cache()
                    gc.collect()
                    
                    run_quick_test(
                        adapter=accelerator.unwrap_model(adapter),
                        controlnets=controlnets,
                        helper=helper,
                        test_data_path=args.frames_path,
                        test_masks_path=args.masks_path,
                        output_dir=args.output_dir,
                        global_step=args.global_step,
                        device=device,
                        weight_dtype=weight_dtype,
                        n_sample_frames=args.n_sample_frames,
                        frame_skip=getattr(args, 'frame_skip', 5),
                        num_test_samples=1,  # Only 1 sample to save memory
                        num_inference_steps=20,  # Reduced from 25 for memory efficiency
                    )
                except Exception as e:
                    print(f"Quick test failed: {e}")
                    traceback.print_exc()
                finally:
                    # Ensure memory is cleared after test
                    torch.cuda.empty_cache()
                    gc.collect()
            accelerator.wait_for_everyone()

        # Full validation every validate_every_steps (only when gradients sync)
        if accelerator.sync_gradients and args.validate_every_steps is not None and args.global_step > 0 and args.global_step % args.validate_every_steps == 0:
            if accelerator.is_main_process:
                run_validation(step=args.global_step, node_index=accelerator.process_index // 8)
            accelerator.wait_for_everyone()

        progress_bar.set_postfix(**logs)
        progress_bar.set_description_str("Progress:" + pr)
        accelerator.log(logs, step=args.global_step)

    for epoch in range(args.num_train_epochs):
        adapter.train()

        for step, batch in enumerate(dataloader):
            process_batch(batch)

            if args.global_step >= args.max_train_steps:
                break

        if args.global_step >= args.max_train_steps:
            logger.info("Max train steps reached. Breaking while loop")
            break

        accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    
    mp.set_start_method('spawn')

    args = parse_args()

    config = OmegaConf.load(args.yaml_file) 
    config_dict = OmegaConf.to_container(config, resolve=True)
    for key, value in config_dict.items():
        setattr(args, key, value)
            
    main(args)

