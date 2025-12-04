#!/usr/bin/env python3
"""
Step 1: Segment all objects in the first frame using SAM2.
Uses system Python with transformers.

Usage: python step1_segment.py <video_dir> <output_dir>
"""

import json
import os
import sys
from pathlib import Path
import torch
from PIL import Image
import numpy as np

def main():
    if len(sys.argv) != 3:
        print("Usage: python step1_segment.py <video_dir> <output_dir>")
        print("Example: python step1_segment.py /root/data/pisabench/real/0000 /root/outputs/0000")
        sys.exit(1)
    
    video_dir = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    
    # Validate inputs
    if not video_dir.exists():
        print(f"Error: Video directory not found: {video_dir}")
        sys.exit(1)
    
    clip_info_path = video_dir / "clip_info.json"
    if not clip_info_path.exists():
        print(f"Error: clip_info.json not found in {video_dir}")
        sys.exit(1)
    
    first_frame_path = video_dir / "00000.jpg"
    if not first_frame_path.exists():
        print(f"Error: First frame not found: {first_frame_path}")
        sys.exit(1)
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = output_dir / "masks"
    masks_dir.mkdir(exist_ok=True)
    
    # Load clip info
    with open(clip_info_path, "r") as f:
        clip_info = json.load(f)
    
    points_data = clip_info.get("points", [])
    prompt = clip_info.get("prompt", "")
    
    if not points_data:
        print("Error: No points found in clip_info.json")
        sys.exit(1)
    
    print(f"Found {len(points_data)} objects to segment")
    print(f"Prompt: {prompt}")
    
    # Setup device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load SAM2 model
    print("Loading SAM2 model...")
    from transformers import Sam2Model, Sam2Processor
    
    model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large").to(device)
    processor = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-large")
    print("Model loaded!")
    
    # Load first frame
    first_frame = Image.open(first_frame_path).convert("RGB")
    img_width, img_height = first_frame.size
    print(f"Image size: {img_width}x{img_height}")
    
    # Segment each object
    segmentation_info = {
        "video_dir": str(video_dir),
        "image_size": [img_width, img_height],
        "prompt": prompt,
        "objects": []
    }
    
    for obj_idx, point_info in enumerate(points_data):
        positive_points = point_info.get("positive", [])
        negative_points = point_info.get("negative", [])
        
        if not positive_points:
            print(f"  Object {obj_idx}: No positive points, skipping")
            continue
        
        print(f"  Segmenting object {obj_idx} at point {positive_points[0]}...")
        
        # Prepare inputs for SAM2
        # Format: [image level, object level, point level, point coordinates]
        # For single image, single object: [[[[x, y], [x, y], ...]]]
        all_points = positive_points + negative_points
        input_points = [[[[pt[0], pt[1]] for pt in all_points]]]
        input_labels = [[[1] * len(positive_points) + [0] * len(negative_points)]]
        
        inputs = processor(
            images=first_frame,
            input_points=input_points,
            input_labels=input_labels,
            return_tensors="pt"
        ).to(device)
        
        # Run inference
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Get raw masks and scores
        pred_masks = outputs.pred_masks  # [batch, num_objects, num_masks, H, W]
        scores = outputs.iou_scores[0, 0].cpu().numpy()  # [num_masks]
        
        # Get best mask (highest score)
        best_mask_idx = scores.argmax()
        
        # Get the mask and resize to original size
        raw_mask = pred_masks[0, 0, best_mask_idx]  # [H, W] in model resolution
        
        # Resize to original image size
        raw_mask = raw_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        raw_mask = torch.nn.functional.interpolate(
            raw_mask.float(),
            size=(img_height, img_width),
            mode='bilinear',
            align_corners=False
        )
        
        # Binarize
        mask = (raw_mask[0, 0] > 0).cpu().numpy().astype(np.uint8) * 255
        
        # Save mask
        mask_filename = f"object_{obj_idx:03d}.png"
        mask_path = masks_dir / mask_filename
        Image.fromarray(mask, mode='L').save(mask_path)
        
        # Calculate bounding box and centroid
        ys, xs = np.where(mask > 0)
        if len(xs) > 0:
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            centroid = [int(xs.mean()), int(ys.mean())]
            area = int(len(xs))
        else:
            bbox = [0, 0, 0, 0]
            centroid = positive_points[0]
            area = 0
        
        obj_info = {
            "index": obj_idx,
            "mask_file": mask_filename,
            "positive_points": positive_points,
            "negative_points": negative_points,
            "bbox": bbox,
            "centroid": centroid,
            "area": area,
            "score": float(scores[best_mask_idx])
        }
        segmentation_info["objects"].append(obj_info)
        
        print(f"    Saved mask: {mask_path} (area: {area} pixels, score: {scores[best_mask_idx]:.3f})")
    
    # Copy first frame to output
    import shutil
    shutil.copy(first_frame_path, output_dir / "first_frame.jpg")
    
    # Save segmentation info
    info_path = output_dir / "segmentation_info.json"
    with open(info_path, "w") as f:
        json.dump(segmentation_info, f, indent=2)
    
    print(f"\nDone! Segmented {len(segmentation_info['objects'])} objects")
    print(f"Output saved to: {output_dir}")
    print(f"  - Masks: {masks_dir}")
    print(f"  - Info: {info_path}")

if __name__ == "__main__":
    main()

