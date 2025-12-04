#!/usr/bin/env python3
"""
Physics simulation using SAM3D gaussian point clouds instead of meshes.

This mirrors `3_simulate.py` but:
  * Loads each object's gaussian .ply file.
  * Converts the gaussian centers into world-space point clouds using the
    reconstruction transforms plus the SAM3D alignment matrix.
  * Renders frames by projecting point clouds to the screen (simple splatting).
  * Generates the same outputs: per-frame renders, masks, GIF, and metadata.
"""

from __future__ import annotations

import argparse
import colorsys
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R
import trimesh
import imageio

# Ensure Warp stays headless even though we do not use it directly here
os.environ.setdefault("PYGLET_HEADLESS", "True")


def generate_colors(n: int) -> List[Tuple[float, float, float]]:
    """Generate n distinct HSV-based colors."""
    colors = []
    for i in range(n):
        hue = i / max(n, 1)
        rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
        colors.append(rgb)
    return colors


def transform_vertices(vertices: np.ndarray, rotation_quat_wxyz: np.ndarray, translation: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Transform vertices from local to world coordinates using SAM3D/PyTorch3D convention."""
    scaled = vertices * scale
    w, x, y, z = rotation_quat_wxyz
    rot = R.from_quat([x, y, z, w])
    rotated = rot.inv().apply(scaled)
    return rotated + translation


SAM3D_ALIGNMENT_MATRIX = np.array(
    [
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)


def apply_sam3d_alignment(points: np.ndarray) -> np.ndarray:
    """Apply SAM3D alignment matrix."""
    return points @ SAM3D_ALIGNMENT_MATRIX.T


def project_to_2d(points_3d: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Project 3D points to 2D using SAM3D's pinhole convention."""
    X, Y, Z = points_3d[:, 0], points_3d[:, 1], points_3d[:, 2]
    Z = np.clip(Z, 1e-3, None)
    u = cx - fx * (X / Z)
    v = cy - fy * (Y / Z)
    return np.stack([u, v], axis=-1)


def downsample_points(points: np.ndarray, limit: int, seed: int) -> np.ndarray:
    if points.shape[0] <= limit:
        return points
    rng = np.random.default_rng(seed)
    idx = rng.choice(points.shape[0], size=limit, replace=False)
    return points[idx]


def load_gaussian_points(ply_path: Path) -> np.ndarray:
    """Extract XYZ positions from a gaussian .ply file using trimesh."""
    cloud = trimesh.load(str(ply_path))
    if hasattr(cloud, "vertices"):
        return np.asarray(cloud.vertices, dtype=np.float32)
    if isinstance(cloud, trimesh.Scene):
        # Concatenate any geometry into a single point cloud
        verts = []
        for geom in cloud.geometry.values():
            if hasattr(geom, "vertices"):
                verts.append(np.asarray(geom.vertices, dtype=np.float32))
        if verts:
            return np.concatenate(verts, axis=0)
    raise ValueError(f"Unable to read gaussian points from {ply_path}")


def draw_points(image: np.ndarray, points_uv: np.ndarray, color: Tuple[int, int, int], radius: int) -> None:
    """Draw point splats onto the provided RGB image."""
    h, w, _ = image.shape
    pts = np.round(points_uv).astype(np.int32)
    valid = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    pts = pts[valid]
    for x, y in pts:
        x0 = max(0, x - radius)
        x1 = min(w, x + radius + 1)
        y0 = max(0, y - radius)
        y1 = min(h, y + radius + 1)
        image[y0:y1, x0:x1] = color


def mask_from_render(image: np.ndarray, falling_color_rgb: Tuple[int, int, int]) -> np.ndarray:
    """Create a mask by selecting pixels that match the falling object's render color."""
    color_arr = np.array(falling_color_rgb, dtype=np.uint8).reshape(1, 1, 3)
    matches = np.all(image == color_arr, axis=-1)
    return (matches.astype(np.uint8) * 255)


def create_ground_points(center_x: float, center_z: float, y_level: float, size: float = 2.0, spacing: float = 0.05) -> np.ndarray:
    half = size / 2.0
    xs = np.arange(center_x - half, center_x + half, spacing)
    zs = np.arange(center_z - half, center_z + half, spacing)
    xx, zz = np.meshgrid(xs, zs)
    yy = np.full_like(xx, y_level)
    return np.stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)], axis=1).astype(np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Physics simulation using gaussian point clouds.")
    parser.add_argument("output_dir", type=str, help="Directory with reconstruction_info.json & gaussians/")
    parser.add_argument("--duration", type=float, default=2.0, help="Simulation duration in seconds")
    parser.add_argument("--fps", type=int, default=20, help="Output frame rate")
    parser.add_argument("--falling-object", type=int, default=0, help="Object index that will fall")
    parser.add_argument("--max-points-per-object", type=int, default=20000, help="Downsample limit per object")
    parser.add_argument("--point-radius", type=int, default=2, help="Pixel radius for rendered splats")
    parser.add_argument("--no-align", action="store_true", help="Disable SAM3D alignment matrix (debug)")
    parser.add_argument("--falling-radius", type=float, default=0.05, help="Collision radius for falling object")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    with open(output_dir / "reconstruction_info.json") as f:
        recon_info = json.load(f)

    objects = recon_info.get("objects", [])
    intrinsics = recon_info.get("camera_intrinsics", {})
    img_size = recon_info.get("image_size", [1080, 1080])
    img_width = int(img_size[0])
    img_height = int(img_size[1])
    fx = intrinsics.get("fx", 935.0)
    fy = intrinsics.get("fy", 935.0)
    cx = intrinsics.get("cx", img_size[0] / 2)
    cy = intrinsics.get("cy", img_size[1] / 2)

    gauss_dir = output_dir / "gaussians"
    if not gauss_dir.is_dir():
        print(f"Error: gaussian directory not found at {gauss_dir}")
        sys.exit(1)

    print(f"Loading {len(objects)} gaussian objects...")
    loaded: List[Dict] = []
    colors = generate_colors(len(objects))

    for i, obj in enumerate(objects):
        gaussian_file = obj.get("gaussian_file")
        if not gaussian_file:
            continue
        ply_path = gauss_dir / gaussian_file
        if not ply_path.exists():
            print(f"  Missing gaussian {ply_path}, skipping")
            continue

        points_local = load_gaussian_points(ply_path)
        rotation = np.array(obj.get("rotation", [[1, 0, 0, 0]])[0], dtype=np.float32)
        translation = np.array(obj.get("translation", [[0, 0, 0]])[0], dtype=np.float32)
        scale = np.array(obj.get("scale", [[1, 1, 1]])[0], dtype=np.float32)

        points_world = transform_vertices(points_local, rotation, translation, scale)
        if not args.no_align:
            points_world = apply_sam3d_alignment(points_world)
            translation_aligned = apply_sam3d_alignment(translation[np.newaxis, :])[0]
        else:
            translation_aligned = translation

        points_down = downsample_points(points_world, args.max_points_per_object, seed=i)

        loaded.append(
            {
                "name": f"obj_{obj['index']}",
                "index": obj["index"],
                "points_world": points_down,
                "translation_aligned": translation_aligned,
                "color": np.array(colors[i]) if i < len(colors) else np.array([0.7, 0.7, 0.7]),
                "centroid_2d": obj.get("centroid_2d", [cx, cy]),
            }
        )

        print(f"  Object {obj['index']}: {points_down.shape[0]} points")

    if not loaded:
        print("Error: no gaussian point clouds loaded.")
        sys.exit(1)

    falling_idx = args.falling_object
    falling = next((m for m in loaded if m["index"] == falling_idx), loaded[0])

    static_objects = [m for m in loaded if m["index"] != falling["index"]]
    floor_y = (
        min(m["translation_aligned"][1] for m in static_objects)
        if static_objects
        else falling["translation_aligned"][1] - 0.5
    )

    avg_x = np.mean([m["translation_aligned"][0] for m in loaded])
    avg_z = np.mean([m["translation_aligned"][2] for m in loaded])
    ground_points = create_ground_points(avg_x, avg_z, floor_y - 0.01, size=2.0, spacing=0.05)
    if not args.no_align:
        ground_points = apply_sam3d_alignment(ground_points)

    print(f"Ground center: X={avg_x:.3f}, Z={avg_z:.3f}, Y={floor_y:.3f}")
    print(f"Falling object: {falling['index']}")

    sim_dir = output_dir / "simulation_pc"
    renders_dir = sim_dir / "renders"
    masks_dir = sim_dir / "masks"
    renders_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    total_frames = int(args.duration * args.fps)
    dt = 1.0 / 60.0
    output_dt = 1.0 / args.fps

    gravity = np.array([0.0, -9.8, 0.0], dtype=np.float32)
    pos = falling["translation_aligned"].copy()
    vel = np.zeros(3, dtype=np.float32)

    sim_data = {"fps": args.fps, "duration": args.duration, "frames": []}

    pixel_offset = np.zeros(2, dtype=np.float32)
    initial_pts = project_to_2d(falling["points_world"], fx, fy, cx, cy)
    if initial_pts.size > 0:
        projected_centroid = initial_pts.mean(axis=0)
        expected_centroid = np.array(falling["centroid_2d"], dtype=np.float32)
        pixel_offset = expected_centroid - projected_centroid

    falling_color_rgb = (255, 32, 32)
    falling["color"] = np.array([c / 255.0 for c in falling_color_rgb], dtype=np.float32)

    def render_scene(cur_pos: np.ndarray) -> np.ndarray:
        canvas = np.zeros((img_height, img_width, 3), dtype=np.uint8)

        render_entries = [{"points": ground_points, "color": np.array([0.5, 0.5, 0.5])}]
        for obj in loaded:
            points = obj["points_world"]
            if obj["index"] == falling["index"]:
                offset = cur_pos - obj["translation_aligned"]
                points = points + offset
            render_entries.append({"points": points, "color": obj["color"]})

        for entry in render_entries:
            pts2d = project_to_2d(entry["points"], fx, fy, cx, cy) + pixel_offset
            color_rgb = tuple(int(c * 255) for c in entry["color"])
            draw_points(canvas, pts2d, color_rgb, radius=args.point_radius)
        return canvas

    frame = 0
    sim_time = 0.0
    print(f"\nRendering {total_frames} frames with point clouds...")

    while frame < total_frames:
        img = render_scene(pos)
        Image.fromarray(img).save(renders_dir / f"render_{frame:05d}.png")

        mask = mask_from_render(img, falling_color_rgb)
        Image.fromarray(mask, mode="L").save(masks_dir / f"mask_{frame:05d}.png")

        sim_data["frames"].append({"frame": frame, "time": float(sim_time), "y": float(pos[1])})
        if frame % 10 == 0:
            print(f"  Frame {frame}/{total_frames}: Y={pos[1]:.3f}")

        frame += 1

        time_acc = 0.0
        while time_acc < output_dt:
            vel += gravity * dt
            pos += vel * dt

            if pos[1] < floor_y:
                pos[1] = floor_y
                vel[1] = -vel[1] * 0.3
                vel[0] *= 0.8
                vel[2] *= 0.8
            time_acc += dt
            sim_time += dt

    with open(sim_dir / "simulation_info.json", "w") as f:
        json.dump(sim_data, f, indent=2)

    print("\nCreating GIF...")
    frames = [np.array(Image.open(renders_dir / f"render_{i:05d}.png")) for i in range(total_frames)]
    imageio.mimsave(str(sim_dir / "simulation.gif"), frames, fps=args.fps)
    print(f"  Saved: {sim_dir / 'simulation.gif'}")

    print(f"\nDone! Output directory: {sim_dir}")


if __name__ == "__main__":
    main()

