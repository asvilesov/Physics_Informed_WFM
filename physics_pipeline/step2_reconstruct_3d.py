#!/usr/bin/env python3
"""
Step 2: Generate 3D meshes using SAM3D-Objects.
Must be run in the sam3d-objects conda environment.

Usage: python step2_reconstruct_3d.py <output_dir>
"""

import os
import sys

# Set environment variables before imports
os.environ["CUDA_HOME"] = os.environ.get("CONDA_PREFIX", "/usr")
os.environ["LIDRA_SKIP_INIT"] = "true"

import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch

# Add sam3d-objects to path
SAM3D_PATH = Path("/root/sam-3d-objects")
sys.path.insert(0, str(SAM3D_PATH))
sys.path.insert(0, str(SAM3D_PATH / "notebook"))

def main():
    if len(sys.argv) != 2:
        print("Usage: python step2_reconstruct_3d.py <output_dir>")
        print("Example: python step2_reconstruct_3d.py /root/outputs/0000")
        sys.exit(1)
    
    output_dir = Path(sys.argv[1])
    
    # Validate inputs
    if not output_dir.exists():
        print(f"Error: Output directory not found: {output_dir}")
        sys.exit(1)
    
    seg_info_path = output_dir / "segmentation_info.json"
    if not seg_info_path.exists():
        print(f"Error: segmentation_info.json not found. Run step1 first.")
        sys.exit(1)
    
    first_frame_path = output_dir / "first_frame.jpg"
    if not first_frame_path.exists():
        print(f"Error: first_frame.jpg not found in {output_dir}")
        sys.exit(1)
    
    masks_dir = output_dir / "masks"
    if not masks_dir.exists():
        print(f"Error: masks directory not found in {output_dir}")
        sys.exit(1)
    
    # Load segmentation info
    with open(seg_info_path, "r") as f:
        seg_info = json.load(f)
    
    objects = seg_info.get("objects", [])
    if not objects:
        print("Error: No objects found in segmentation_info.json")
        sys.exit(1)
    
    print(f"Found {len(objects)} objects to reconstruct")
    
    # Create output directories
    meshes_dir = output_dir / "meshes"
    meshes_dir.mkdir(exist_ok=True)
    gaussians_dir = output_dir / "gaussians"
    gaussians_dir.mkdir(exist_ok=True)
    
    # Check for SAM3D checkpoints
    checkpoint_path = SAM3D_PATH / "checkpoints" / "hf" / "pipeline.yaml"
    if not checkpoint_path.exists():
        print(f"Error: SAM3D checkpoints not found at {checkpoint_path}")
        print("Please download checkpoints first:")
        print("  cd /root/sam-3d-objects")
        print("  pip install 'huggingface-hub[cli]<1.0'")
        print("  huggingface-cli login")
        print("  hf download --repo-type model --local-dir checkpoints/hf-download --max-workers 1 facebook/sam-3d-objects")
        print("  mv checkpoints/hf-download/checkpoints checkpoints/hf")
        print("  rm -rf checkpoints/hf-download")
        sys.exit(1)
    
    # Import SAM3D inference
    print("Loading SAM3D model...")
    from inference import Inference, load_image, make_scene
    
    inference = Inference(str(checkpoint_path), compile=False)
    print("SAM3D model loaded!")
    
    # Load first frame
    image = load_image(str(first_frame_path))
    img_height, img_width = image.shape[:2]
    print(f"Image size: {img_width}x{img_height}")
    
    # Reconstruct each object
    reconstruction_info = {
        "image_size": [img_width, img_height],
        "objects": [],
        "floor": None
    }
    
    all_outputs = []
    
    for obj in objects:
        obj_idx = obj["index"]
        mask_file = obj["mask_file"]
        mask_path = masks_dir / mask_file
        
        if not mask_path.exists():
            print(f"  Object {obj_idx}: Mask not found, skipping")
            continue
        
        print(f"  Reconstructing object {obj_idx}...")
        
        # Load mask
        mask = np.array(Image.open(mask_path).convert('L')) > 0
        
        # Check if mask has content
        if mask.sum() < 100:
            print(f"    Mask too small ({mask.sum()} pixels), skipping")
            continue
        
        try:
            # Run SAM3D inference
            output = inference(image, mask, seed=42)
            
            # Extract pose information
            rotation = output.get("rotation")
            translation = output.get("translation")
            scale = output.get("scale")
            
            # Convert tensors to lists for JSON serialization
            pose_info = {
                "rotation": rotation.cpu().numpy().tolist() if rotation is not None else None,
                "translation": translation.cpu().numpy().tolist() if translation is not None else None,
                "scale": scale.cpu().numpy().tolist() if scale is not None else None,
            }
            
            # Save Gaussian splat
            gs_path = gaussians_dir / f"object_{obj_idx:03d}.ply"
            if "gs" in output and output["gs"] is not None:
                output["gs"].save_ply(str(gs_path))
                print(f"    Saved gaussian: {gs_path}")
            
            # Save mesh if available
            mesh_path = meshes_dir / f"object_{obj_idx:03d}.glb"
            if "glb" in output and output["glb"] is not None:
                output["glb"].export(str(mesh_path))
                print(f"    Saved mesh: {mesh_path}")
                pose_info["mesh_file"] = f"object_{obj_idx:03d}.glb"
            
            pose_info["gaussian_file"] = f"object_{obj_idx:03d}.ply"
            pose_info["index"] = obj_idx
            pose_info["centroid_2d"] = obj["centroid"]
            pose_info["bbox_2d"] = obj["bbox"]
            
            reconstruction_info["objects"].append(pose_info)
            all_outputs.append(output)
            
            print(f"    Pose: t={pose_info['translation']}, s={pose_info['scale']}")
            
        except Exception as e:
            print(f"    Error reconstructing object {obj_idx}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Try to estimate floor plane
    print("\nEstimating floor plane...")
    try:
        # Find the largest mask that could be a floor (bottom of image, large area)
        floor_candidates = []
        for obj in objects:
            mask_path = masks_dir / obj["mask_file"]
            if not mask_path.exists():
                continue
            
            mask = np.array(Image.open(mask_path).convert('L')) > 0
            area = mask.sum()
            
            # Check if mask touches bottom of image
            bottom_rows = mask[-100:, :]
            bottom_coverage = bottom_rows.sum() / (100 * img_width)
            
            if bottom_coverage > 0.3 and area > img_width * img_height * 0.1:
                floor_candidates.append((obj["index"], area, bottom_coverage))
        
        if floor_candidates:
            # Use largest floor candidate
            floor_candidates.sort(key=lambda x: x[1], reverse=True)
            floor_idx = floor_candidates[0][0]
            floor_mask_path = masks_dir / f"object_{floor_idx:03d}.png"
            floor_mask = np.array(Image.open(floor_mask_path).convert('L')) > 0
            
            print(f"  Using object {floor_idx} as floor (area coverage: {floor_candidates[0][2]:.1%})")
            
            # Run SAM3D with estimate_plane=True for floor
            # Note: This requires special handling in SAM3D
            # For now, store floor info
            reconstruction_info["floor"] = {
                "object_index": floor_idx,
                "area": int(floor_candidates[0][1]),
                "bottom_coverage": float(floor_candidates[0][2])
            }
        else:
            print("  No floor candidate found, will use default floor plane")
            reconstruction_info["floor"] = {
                "object_index": None,
                "estimated_y": 0.0  # Will be estimated from object positions
            }
            
    except Exception as e:
        print(f"  Error estimating floor: {e}")
        reconstruction_info["floor"] = None
    
    # Extract camera intrinsics from pointmap if available
    if all_outputs and "pointmap" in all_outputs[0]:
        print("\nExtracting camera intrinsics...")
        # Intrinsics are typically inferred during SAM3D inference
        # We'll use reasonable defaults for a 1080x1080 image
        # Assuming ~60 degree FOV
        fov_deg = 60
        fov_rad = np.deg2rad(fov_deg)
        focal_length = (img_width / 2) / np.tan(fov_rad / 2)
        
        reconstruction_info["camera_intrinsics"] = {
            "fx": float(focal_length),
            "fy": float(focal_length),
            "cx": float(img_width / 2),
            "cy": float(img_height / 2),
            "fov_deg": fov_deg
        }
        print(f"  Estimated intrinsics: fx=fy={focal_length:.1f}, cx={img_width/2}, cy={img_height/2}")
    
    # Save reconstruction info
    recon_info_path = output_dir / "reconstruction_info.json"
    with open(recon_info_path, "w") as f:
        json.dump(reconstruction_info, f, indent=2)
    
    print(f"\nDone! Reconstructed {len(reconstruction_info['objects'])} objects")
    print(f"Output saved to: {output_dir}")
    print(f"  - Meshes: {meshes_dir}")
    print(f"  - Gaussians: {gaussians_dir}")
    print(f"  - Info: {recon_info_path}")

if __name__ == "__main__":
    main()

