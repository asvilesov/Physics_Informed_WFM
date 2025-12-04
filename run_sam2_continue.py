#!/usr/bin/env python3
"""Run SAM2 Video on videos starting from index 0275."""

import json
import os
from pathlib import Path
import torch
from PIL import Image
from transformers import Sam2VideoModel, Sam2VideoProcessor
import numpy as np
from tqdm import tqdm

# Setup
DATA_DIR = Path("/root/data/pisabench/real")
OUTPUT_DIR = Path("/root/sam2_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Start index
START_INDEX = "0000"

# Detect device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load SAM2 Video model and processor
print("Loading SAM2 Video model...")
model = Sam2VideoModel.from_pretrained("facebook/sam2.1-hiera-large").to(device, dtype=torch.bfloat16)
processor = Sam2VideoProcessor.from_pretrained("facebook/sam2.1-hiera-large")
print("Model loaded!")

# Get all video directories (exclude hidden directories)
video_dirs = sorted([d for d in DATA_DIR.iterdir() if d.is_dir() and not d.name.startswith('.')])
print(f"Found {len(video_dirs)} total videos")

# Filter to start from START_INDEX
video_dirs = [d for d in video_dirs if d.name >= START_INDEX]
print(f"Processing {len(video_dirs)} videos starting from {START_INDEX}")

# Process each video
results = []
for video_dir in tqdm(video_dirs, desc="Processing videos"):
    video_id = video_dir.name
    clip_info_path = video_dir / "clip_info.json"
    
    # Skip if already processed
    video_output_dir = OUTPUT_DIR / video_id
    if (video_output_dir / "metadata.json").exists():
        print(f"Skipping {video_id}: already processed")
        continue
    
    # Skip if clip_info doesn't exist
    if not clip_info_path.exists():
        print(f"Skipping {video_id}: missing clip_info.json")
        continue
    
    # Load clip info and get first point
    with open(clip_info_path, "r") as f:
        clip_info = json.load(f)
    
    points = clip_info.get("points", [])
    if not points or not points[0].get("positive"):
        print(f"Skipping {video_id}: no points found")
        continue
    
    # Get first positive point
    first_point = points[0]["positive"][0]  # [x, y]
    
    # Get all frame files sorted
    frame_files = sorted(video_dir.glob("*.jpg"))
    if not frame_files:
        print(f"Skipping {video_id}: no frames found")
        continue
    
    # Load all frames
    video_frames = [Image.open(f).convert("RGB") for f in frame_files]
    
    # Create output directory for this video
    video_output_dir.mkdir(exist_ok=True)
    
    try:
        # Initialize video inference session
        inference_session = processor.init_video_session(
            video=video_frames,
            inference_device=device,
            dtype=torch.bfloat16,
        )
        
        # Add click on first frame to select object
        ann_frame_idx = 0
        ann_obj_id = 1
        input_points = [[[[first_point[0], first_point[1]]]]]
        input_labels = [[[1]]]  # 1 for positive click
        
        processor.add_inputs_to_inference_session(
            inference_session=inference_session,
            frame_idx=ann_frame_idx,
            obj_ids=ann_obj_id,
            input_points=input_points,
            input_labels=input_labels,
        )
        
        # Run initial segmentation
        outputs = model(
            inference_session=inference_session,
            frame_idx=ann_frame_idx,
        )
        
        # Propagate through the entire video and save masks
        video_segments = {}
        for sam2_video_output in model.propagate_in_video_iterator(inference_session):
            video_res_masks = processor.post_process_masks(
                [sam2_video_output.pred_masks], 
                original_sizes=[[inference_session.video_height, inference_session.video_width]], 
                binarize=True
            )[0]
            video_segments[sam2_video_output.frame_idx] = video_res_masks
        
        # Save masks as PNGs
        for frame_idx in range(len(video_frames)):
            if frame_idx in video_segments:
                mask = video_segments[frame_idx][0, 0].cpu().numpy()
                mask_uint8 = (mask * 255).astype(np.uint8)
            else:
                h, w = video_frames[0].size[1], video_frames[0].size[0]
                mask_uint8 = np.zeros((h, w), dtype=np.uint8)
            
            mask_path = video_output_dir / f"mask_{frame_idx:05d}.png"
            Image.fromarray(mask_uint8, mode='L').save(mask_path)
        
        # Save metadata.json
        metadata = {
            "video_id": video_id,
            "point": first_point,
            "num_frames": len(video_frames),
            "video_height": int(inference_session.video_height),
            "video_width": int(inference_session.video_width),
            "prompt": clip_info.get("prompt", "")
        }
        with open(video_output_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        results.append({
            "video_id": video_id,
            "point": first_point,
            "num_frames": len(video_frames),
            "output_dir": str(video_output_dir)
        })
        
    except Exception as e:
        print(f"Error processing {video_id}: {e}")
        continue

print(f"\nDone! Processed {len(results)} videos.")
print(f"Results saved to: {OUTPUT_DIR}")

