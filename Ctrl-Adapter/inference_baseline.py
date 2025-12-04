"""
Baseline inference script using original I2VGen-XL without Ctrl-Adapter.
Generates video using only the first frame and prompt (no control conditioning).
"""

import os
import json
import argparse
import torch
from PIL import Image
from diffusers import I2VGenXLPipeline
from diffusers.utils import export_to_gif

def center_crop_and_resize(image, output_size=(512, 512)):
    """Center crop and resize image to output_size."""
    width, height = image.size
    min_dim = min(width, height)
    left = (width - min_dim) // 2
    top = (height - min_dim) // 2
    image = image.crop((left, top, left + min_dim, top + min_dim))
    image = image.resize(output_size, Image.LANCZOS)
    return image

def main():
    parser = argparse.ArgumentParser(description="Baseline inference without Ctrl-Adapter.")
    parser.add_argument("--scene-id", type=str, default="0281")
    parser.add_argument("--prompt-json", type=str, default="/root/outputs/0281/segmentation_info.json")
    parser.add_argument("--first-frame", type=str, default="/root/outputs/0281/first_frame.jpg")
    parser.add_argument("--output-dir", type=str, default="/root/Ctrl-Adapter/outputs/baseline")
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sample_id = args.scene_id
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # Load prompt from clip_info.json
    with open(args.prompt_json, 'r') as f:
        clip_info = json.load(f)
    prompt = clip_info.get('prompt', 'A video clip.')
    print(f"Prompt: {prompt}")
    
    # Load first frame
    first_frame = Image.open(args.first_frame).convert('RGB')
    first_frame = center_crop_and_resize(first_frame, (512, 512))
    print(f"Loaded first frame from: {args.first_frame}")
    
    # Save input frame for reference
    first_frame.save(os.path.join(output_dir, f"{sample_id}_input.png"))
    
    # Load the original I2VGen-XL pipeline (no Ctrl-Adapter)
    print("Loading I2VGen-XL pipeline...")
    device = torch.device("cuda")
    dtype = torch.float32  # Use float32 for stability
    
    pipe = I2VGenXLPipeline.from_pretrained(
        "ali-vilab/i2vgen-xl",
        torch_dtype=dtype,
        use_safetensors=True
    ).to(device)
    
    # Generate video
    print("Generating video...")
    generator = torch.Generator(device=device).manual_seed(args.seed)
    
    output = pipe(
        prompt=prompt,
        image=first_frame,
        num_frames=args.num_frames,
        height=512,
        width=512,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
    )
    
    frames = output.frames[0]
    
    # Save as GIF
    output_path = os.path.join(output_dir, f"{sample_id}_baseline.gif")
    export_to_gif(frames, output_path, fps=8)
    print(f"Saved baseline video to: {output_path}")
    
    # Also save individual frames
    frames_dir = os.path.join(output_dir, f"{sample_id}_frames")
    os.makedirs(frames_dir, exist_ok=True)
    for i, frame in enumerate(frames):
        frame.save(os.path.join(frames_dir, f"frame_{i:04d}.png"))
    print(f"Saved {len(frames)} frames to: {frames_dir}")

if __name__ == "__main__":
    main()

