"""
Ablation inference script for Ctrl-Adapter with mask conditioning.
Runs inference on a specific video using multiple checkpoints.
"""

import os
import json
import copy
import torch
import numpy as np
from PIL import Image
from glob import glob

from model.ctrl_adapter import ControlNetAdapter
from model.ctrl_helper import ControlNetHelper
from controlnet.controlnet import ControlNetModel
from i2vgen_xl.pipelines.i2vgen_xl_controlnet_adapter_pipeline import I2VGenXLControlNetAdapterPipeline
from i2vgen_xl.models.unets.unet_i2vgen_xl import I2VGenXLUNet
from utils.utils import center_crop_and_resize, save_as_gif


def run_inference(
    checkpoint_path,
    checkpoint_step,
    video_id,
    frames_path,
    masks_path,
    output_dir,
    n_sample_frames=16,
    frame_skip=5,
    num_inference_steps=50,
):
    """Run inference for a single checkpoint."""
    
    device = torch.device("cuda")
    dtype = torch.float32  # Use float32 for inference stability
    
    print(f"\n=== Running inference with checkpoint {checkpoint_step} ===")
    
    # Load adapter from checkpoint
    adapter_path = os.path.join(checkpoint_path, f"adapter_{checkpoint_step}")
    print(f"Loading adapter from: {adapter_path}")
    
    adapter = ControlNetAdapter.from_pretrained(
        adapter_path,
        low_cpu_mem_usage=False,
        device_map=None
    )
    adapter = adapter.to(dtype)
    adapter.eval()
    
    # Create helper
    helper = ControlNetHelper(use_size_512=True)
    
    # Load controlnet
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11f1p_sd15_depth",
        torch_dtype=dtype,
        use_safetensors=True
    )
    
    # Build pipeline
    pretrained_model_name_or_path = "ali-vilab/i2vgen-xl"
    pipe_args = {
        "torch_dtype": dtype,
        "use_safetensors": True,
        "helper": helper,
        "adapter": adapter,
        "controlnet": controlnet,
    }
    
    pipe = I2VGenXLControlNetAdapterPipeline.from_pretrained(
        pretrained_model_name_or_path, **pipe_args
    ).to(device)
    
    pipe.unet = I2VGenXLUNet.from_pretrained(
        pretrained_model_name_or_path, subfolder="unet"
    ).to(device, dtype=dtype)
    
    # Load video data
    video_folder = os.path.join(frames_path, video_id)
    masks_folder = os.path.join(masks_path, video_id)
    
    # Load prompt
    clip_info_path = os.path.join(video_folder, "clip_info.json")
    with open(clip_info_path, 'r') as f:
        clip_info = json.load(f)
    prompt = clip_info.get('prompt', 'A video clip.')
    print(f"Prompt: {prompt}")
    
    # Load first frame
    frame_files = sorted(glob(os.path.join(video_folder, "*.jpg")))
    first_frame = Image.open(frame_files[0]).convert('RGB')
    first_frame = center_crop_and_resize(first_frame, (512, 512))
    
    # Load mask frames
    mask_files = sorted(glob(os.path.join(masks_folder, "mask_*.png")))
    indices = [i * frame_skip for i in range(n_sample_frames)]
    
    mask_frames = []
    for idx in indices:
        if idx < len(mask_files):
            mask_path = mask_files[idx]
        else:
            mask_path = mask_files[-1]
        
        mask = Image.open(mask_path).convert('L')
        mask = center_crop_and_resize(mask, (512, 512))
        mask_array = np.array(mask)
        mask_rgb = np.stack([mask_array, mask_array, mask_array], axis=2)
        mask_frames.append(Image.fromarray(mask_rgb))
    
    # Run inference
    generator = torch.Generator(device=device).manual_seed(42)
    
    print("Generating video...")
    with torch.no_grad():
        output = pipe(
            prompt=prompt,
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
    
    # Save output
    step_output_dir = os.path.join(output_dir, f"step_{checkpoint_step}")
    os.makedirs(step_output_dir, exist_ok=True)
    
    output_path = os.path.join(step_output_dir, f"{video_id}.gif")
    save_as_gif(output, output_path, duration=125)
    print(f"Saved: {output_path}")
    
    # Save input and masks for reference
    first_frame.save(os.path.join(step_output_dir, f"{video_id}_input.png"))
    save_as_gif(mask_frames, os.path.join(step_output_dir, f"{video_id}_masks.gif"), duration=125)
    
    # Cleanup
    del pipe
    del adapter
    del controlnet
    torch.cuda.empty_cache()
    
    return output_path


def main():
    # Configuration
    video_id = "0281"
    checkpoint_steps = [1000, 4000, 6000, 8000, 10000]
    checkpoint_path = "/root/Ctrl-Adapter/outputs/3e2897a0d916_i2vgenxl_train_mask_2025-11-29_14-11-27"
    frames_path = "/root/data/pisabench/real"
    masks_path = "/root/sam2_outputs"
    output_dir = "/root/Ctrl-Adapter/outputs/ablation"
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Running ablation study for video {video_id}")
    print(f"Checkpoints: {checkpoint_steps}")
    
    results = []
    for step in checkpoint_steps:
        try:
            output_path = run_inference(
                checkpoint_path=checkpoint_path,
                checkpoint_step=step,
                video_id=video_id,
                frames_path=frames_path,
                masks_path=masks_path,
                output_dir=output_dir,
            )
            results.append({"step": step, "output": output_path, "status": "success"})
        except Exception as e:
            print(f"Error at step {step}: {e}")
            results.append({"step": step, "error": str(e), "status": "failed"})
    
    # Save results summary
    with open(os.path.join(output_dir, "ablation_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nAblation study complete!")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()

