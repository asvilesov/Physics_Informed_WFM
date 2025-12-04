"""
Simulation-guided inference script for Ctrl-Adapter.

This script loads a single fine-tuned adapter checkpoint, conditions on the
original first frame + prompt, and feeds simulation-derived masks (e.g.
physics-projected silhouettes) into the I2VGen-XL ControlNet Adapter pipeline.
"""

import argparse
import json
import os
from glob import glob

import numpy as np
import torch
from PIL import Image

from model.ctrl_adapter import ControlNetAdapter
from model.ctrl_helper import ControlNetHelper
from controlnet.controlnet import ControlNetModel
from i2vgen_xl.pipelines.i2vgen_xl_controlnet_adapter_pipeline import (
    I2VGenXLControlNetAdapterPipeline,
)
from i2vgen_xl.models.unets.unet_i2vgen_xl import I2VGenXLUNet
from utils.utils import center_crop_and_resize, save_as_gif


def load_prompt(prompt_path: str) -> str:
    with open(prompt_path, "r") as f:
        data = json.load(f)
    return data.get("prompt", "A video clip.")


def load_masks(mask_dir: str, num_frames: int) -> list[Image.Image]:
    mask_files = sorted(glob(os.path.join(mask_dir, "mask_*.png")))
    if not mask_files:
        raise FileNotFoundError(f"No masks found at {mask_dir}")

    selected = mask_files[:num_frames]
    while len(selected) < num_frames:
        selected.append(mask_files[-1])

    mask_frames = []
    for path in selected:
        mask = Image.open(path).convert("L")
        mask = center_crop_and_resize(mask, (512, 512))
        mask_array = np.array(mask)
        mask_rgb = np.stack([mask_array, mask_array, mask_array], axis=2)
        mask_frames.append(Image.fromarray(mask_rgb))
    return mask_frames


def build_pipeline(adapter_path: str, dtype: torch.dtype) -> I2VGenXLControlNetAdapterPipeline:
    device = torch.device("cuda")

    adapter = ControlNetAdapter.from_pretrained(
        adapter_path,
        low_cpu_mem_usage=False,
        device_map=None,
    ).to(device=device, dtype=dtype)
    adapter.eval()

    helper = ControlNetHelper(use_size_512=True)

    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11f1p_sd15_depth",
        torch_dtype=dtype,
        use_safetensors=True,
    )

    pipe = I2VGenXLControlNetAdapterPipeline.from_pretrained(
        "ali-vilab/i2vgen-xl",
        torch_dtype=dtype,
        use_safetensors=True,
        helper=helper,
        adapter=adapter,
        controlnet=controlnet,
    ).to(device)
    pipe.unet = I2VGenXLUNet.from_pretrained("ali-vilab/i2vgen-xl", subfolder="unet").to(
        device, dtype=dtype
    )
    return pipe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference using simulation-generated masks.")
    parser.add_argument(
        "--adapter-path",
        type=str,
        required=True,
        help="Path to adapter checkpoint directory (e.g. .../adapter_4000)",
    )
    parser.add_argument(
        "--first-frame",
        type=str,
        required=True,
        help="Path to the first RGB frame (e.g. outputs/0281/first_frame.jpg)",
    )
    parser.add_argument(
        "--prompt-json",
        type=str,
        required=True,
        help="JSON file containing a 'prompt' field (e.g. segmentation_info.json)",
    )
    parser.add_argument(
        "--mask-dir",
        type=str,
        required=True,
        help="Directory containing simulation masks named mask_*.png",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/root/Ctrl-Adapter/outputs/simulation_inference",
    )
    parser.add_argument("--scene-id", type=str, default="0281")
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance-scale", type=float, default=9.0)
    parser.add_argument("--conditioning-scale", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    dtype = torch.float32
    prompt = load_prompt(args.prompt_json)
    print(f"Prompt: {prompt}")

    first_frame = Image.open(args.first_frame).convert("RGB")
    first_frame = center_crop_and_resize(first_frame, (512, 512))

    mask_frames = load_masks(args.mask_dir, args.num_frames)
    print(f"Loaded {len(mask_frames)} simulation masks from {args.mask_dir}")

    pipe = build_pipeline(args.adapter_path, dtype)
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(args.seed)

    print("Running inference...")
    with torch.no_grad():
        output = pipe(
            prompt=prompt,
            image=first_frame,
            control_images=mask_frames,
            num_frames=args.num_frames,
            height=512,
            width=512,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            controlnet_conditioning_scale=args.conditioning_scale,
            generator=generator,
            use_size_512=True,
        ).frames[0]

    scene_dir = os.path.join(args.output_dir, args.scene_id)
    os.makedirs(scene_dir, exist_ok=True)

    gif_path = os.path.join(scene_dir, "simulation_guided.gif")
    save_as_gif(output, gif_path, duration=125)
    print(f"Saved output video to {gif_path}")

    first_frame.save(os.path.join(scene_dir, "input_frame.png"))
    save_as_gif(mask_frames, os.path.join(scene_dir, "masks.gif"), duration=125)

    print("Inference complete.")


if __name__ == "__main__":
    main()

