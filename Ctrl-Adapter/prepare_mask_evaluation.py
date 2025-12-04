"""
Script to prepare evaluation data for mask-conditioned Ctrl-Adapter training.

This script:
1. Creates evaluation folders with selected videos from pisabench
2. Generates captions.json from clip_info.json files
3. Prepares mask conditioning images in the expected format
"""

import os
import json
import shutil
from glob import glob
from PIL import Image


def prepare_evaluation_data(
    frames_path="/root/data/pisabench/real",
    masks_path="/root/sam2_outputs",
    output_path="/root/Ctrl-Adapter/assets/evaluation/frames",
    num_samples=5,  # Number of samples to use for evaluation
    num_frames=16   # Number of frames per video
):
    """
    Prepare evaluation data from pisabench for mask-conditioned training.
    """
    
    # Find valid video folders
    valid_folders = []
    for folder_name in sorted(os.listdir(frames_path)):
        frames_folder = os.path.join(frames_path, folder_name)
        masks_folder = os.path.join(masks_path, folder_name)
        
        if not os.path.isdir(frames_folder) or not os.path.exists(masks_folder):
            continue
        
        frame_files = sorted(glob(os.path.join(frames_folder, "*.jpg")))
        mask_files = sorted(glob(os.path.join(masks_folder, "mask_*.png")))
        
        if len(frame_files) >= num_frames and len(mask_files) >= num_frames:
            # Load prompt
            clip_info_path = os.path.join(frames_folder, "clip_info.json")
            metadata_path = os.path.join(masks_folder, "metadata.json")
            
            prompt = None
            if os.path.exists(clip_info_path):
                with open(clip_info_path, 'r') as f:
                    data = json.load(f)
                    prompt = data.get('prompt', None)
            if prompt is None and os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    data = json.load(f)
                    prompt = data.get('prompt', None)
            
            if prompt:
                valid_folders.append({
                    'name': folder_name,
                    'frames_folder': frames_folder,
                    'masks_folder': masks_folder,
                    'frame_files': frame_files,
                    'mask_files': mask_files,
                    'prompt': prompt
                })
    
    print(f"Found {len(valid_folders)} valid video folders")
    
    # Select samples for evaluation
    selected = valid_folders[:num_samples]
    
    # Create output directories
    raw_input_path = os.path.join(output_path, "raw_input")
    mask_path = os.path.join(output_path, "mask")  # We'll put masks under 'mask' folder
    depth_path = os.path.join(output_path, "depth")  # Also copy to depth for compatibility
    
    os.makedirs(raw_input_path, exist_ok=True)
    os.makedirs(mask_path, exist_ok=True)
    os.makedirs(depth_path, exist_ok=True)
    
    captions = {}
    
    for video_info in selected:
        video_name = video_info['name']
        prompt = video_info['prompt']
        
        # Create video subdirectories
        video_raw_path = os.path.join(raw_input_path, video_name)
        video_mask_path = os.path.join(mask_path, video_name)
        video_depth_path = os.path.join(depth_path, video_name)
        
        os.makedirs(video_raw_path, exist_ok=True)
        os.makedirs(video_mask_path, exist_ok=True)
        os.makedirs(video_depth_path, exist_ok=True)
        
        # Sample frames uniformly
        frame_files = video_info['frame_files']
        mask_files = video_info['mask_files']
        
        total_frames = min(len(frame_files), len(mask_files))
        step = total_frames / num_frames
        indices = [int(i * step) for i in range(num_frames)]
        
        # Copy frames and masks
        for new_idx, orig_idx in enumerate(indices):
            # Copy frame
            frame_src = frame_files[orig_idx]
            frame_dst = os.path.join(video_raw_path, f"{new_idx:05d}.png")
            img = Image.open(frame_src).convert('RGB')
            img.save(frame_dst)
            
            # Copy mask (as depth-like image)
            mask_src = mask_files[orig_idx]
            mask_dst_mask = os.path.join(video_mask_path, f"{new_idx:05d}.png")
            mask_dst_depth = os.path.join(video_depth_path, f"{new_idx:05d}.png")
            
            # Load mask and convert to 3-channel grayscale
            mask = Image.open(mask_src).convert('L')
            mask_rgb = Image.merge('RGB', (mask, mask, mask))
            mask_rgb.save(mask_dst_mask)
            mask_rgb.save(mask_dst_depth)
        
        # Add to captions
        captions[video_name] = prompt
        print(f"Processed {video_name}: {prompt}")
    
    # Save captions.json
    captions_path = os.path.join(output_path, "captions.json")
    with open(captions_path, 'w') as f:
        json.dump(captions, f, indent=4)
    
    print(f"\nSaved captions to {captions_path}")
    print(f"Prepared {len(selected)} videos for evaluation")
    
    return captions


def generate_all_captions(
    frames_path="/root/data/pisabench/real",
    masks_path="/root/sam2_outputs",
    output_path="/root/Ctrl-Adapter/pisabench_captions.json"
):
    """
    Generate a JSON file with all captions from pisabench for reference.
    """
    captions = {}
    
    for folder_name in sorted(os.listdir(frames_path)):
        frames_folder = os.path.join(frames_path, folder_name)
        masks_folder = os.path.join(masks_path, folder_name)
        
        if not os.path.isdir(frames_folder):
            continue
        
        # Load prompt
        prompt = None
        clip_info_path = os.path.join(frames_folder, "clip_info.json")
        metadata_path = os.path.join(masks_folder, "metadata.json")
        
        if os.path.exists(clip_info_path):
            try:
                with open(clip_info_path, 'r') as f:
                    data = json.load(f)
                    prompt = data.get('prompt', None)
            except:
                pass
        
        if prompt is None and os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r') as f:
                    data = json.load(f)
                    prompt = data.get('prompt', None)
            except:
                pass
        
        if prompt:
            captions[folder_name] = prompt
    
    with open(output_path, 'w') as f:
        json.dump(captions, f, indent=4)
    
    print(f"Generated captions for {len(captions)} videos")
    print(f"Saved to {output_path}")
    
    return captions


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames_path", default="/root/data/pisabench/real")
    parser.add_argument("--masks_path", default="/root/sam2_outputs")
    parser.add_argument("--output_path", default="/root/Ctrl-Adapter/assets/evaluation/frames")
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--generate_all_captions", action="store_true")
    
    args = parser.parse_args()
    
    if args.generate_all_captions:
        generate_all_captions(args.frames_path, args.masks_path)
    else:
        prepare_evaluation_data(
            args.frames_path,
            args.masks_path,
            args.output_path,
            args.num_samples,
            args.num_frames
        )

