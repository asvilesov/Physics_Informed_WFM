#!/usr/bin/env python3
"""
Step 3: Physics simulation with Warp 3D rendering.

Usage: python 3_simulate.py <output_dir> [--duration=2.0] [--fps=20]
"""

import os
os.environ['PYGLET_HEADLESS'] = 'True'

import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import argparse
from scipy.spatial.transform import Rotation as R
import colorsys
import cv2


def load_mesh(mesh_path):
    """Load a GLB mesh."""
    import trimesh
    mesh = trimesh.load(mesh_path)
    if isinstance(mesh, trimesh.Scene):
        meshes = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if meshes:
            mesh = trimesh.util.concatenate(meshes)
        else:
            return None, None
    
    return mesh.vertices.astype(np.float32), mesh.faces.astype(np.int32)


def generate_colors(n):
    """Generate n distinct colors."""
    colors = []
    for i in range(n):
        hue = i / n
        rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
        colors.append(rgb)
    return colors


def transform_vertices(vertices, rotation_quat_wxyz, translation, scale):
    """Transform vertices from local to world coordinates using SAM3D/PyTorch3D convention.
    
    PyTorch3D uses row-major: (point * scale) @ R + translation
    scipy rot.apply() does R @ point, so we need R.T @ point = point @ R
    """
    # Scale
    scaled = vertices * scale
    
    # Rotation - quaternion is [w,x,y,z], convert to scipy [x,y,z,w]
    w, x, y, z = rotation_quat_wxyz
    rot = R.from_quat([x, y, z, w])
    
    # PyTorch3D convention: point @ R (row vector), equivalent to R.T @ point
    # So we apply the inverse rotation
    rotated = rot.inv().apply(scaled)
    
    # Translation
    return rotated + translation


# SAM3D alignment matrix from _fix_gaussian_alignment
# Swaps Y<->Z and negates X
SAM3D_ALIGNMENT_MATRIX = np.array([
    [-1, 0, 0],
    [0, 0, 1],
    [0, 1, 0]
], dtype=np.float32)


def apply_sam3d_alignment(points):
    """Apply SAM3D's coordinate alignment transformation."""
    return points @ SAM3D_ALIGNMENT_MATRIX.T


def project_to_2d(points_3d, fx, fy, cx, cy):
    """
    Project 3D points to 2D using pinhole camera model.
    SAM3D uses normalized camera coordinates with specific conventions.
    """
    X, Y, Z = points_3d[:, 0], points_3d[:, 1], points_3d[:, 2]
    Z = np.clip(Z, 0.001, None)
    
    # SAM3D camera convention: flip X (left-handed), flip Y (up is -Y)
    u = cx - fx * (X / Z)  # Flip X
    v = cy - fy * (Y / Z)  # Flip Y
    
    return np.stack([u, v], axis=-1)


def rasterize_mesh_mask(vertices_2d, faces, img_size):
    """Rasterize mesh triangles to create a binary mask."""
    h, w = img_size
    mask = np.zeros((h, w), dtype=np.uint8)
    
    for face in faces:
        pts = vertices_2d[face].astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
    
    return mask


class WarpRenderer:
    """Warp OpenGL renderer for 3D scenes."""
    
    def __init__(self, width, height, fov_deg=60):
        import warp as wp
        import warp.render
        
        self.wp = wp
        self.width = width
        self.height = height
        
        # Create renderer
        self.renderer = warp.render.OpenGLRenderer(headless=True)
        
        # Camera setup will be configured after objects are loaded
        # Placeholder values - will be updated in set_camera_for_scene
        self.renderer.camera_pos = (0.0, 0.5, -0.5)
        self.renderer.camera_front = (0.0, 0.0, 1.0)
        self.renderer.camera_up = (0.0, 1.0, 0.0)
        
        # Disable axis and grid rendering
        self.renderer.draw_axis = False
        self.renderer.draw_grid = False
        self.renderer.camera_fov = fov_deg
        self.renderer.camera_near_plane = 0.01
        self.renderer.camera_far_plane = 100.0
        
        self.mesh_data = {}
        print(f"    Warp renderer ready: {width}x{height}, FOV={fov_deg}°")
    
    def register_mesh(self, name, vertices, faces):
        """Store mesh data for rendering."""
        self.mesh_data[name] = {
            "vertices": vertices.astype(np.float32),
            "faces": faces.astype(np.int32)
        }
    
    def create_ground_plane(self, center_x, center_z, y_level, size=1.0, tiles=8):
        """Create a ground plane mesh."""
        half = size / 2
        
        # Create a simple quad for the ground
        vertices = np.array([
            [center_x - half, y_level, center_z - half],
            [center_x + half, y_level, center_z - half],
            [center_x + half, y_level, center_z + half],
            [center_x - half, y_level, center_z + half],
        ], dtype=np.float32)
        faces = np.array([
            [0, 1, 2],
            [0, 2, 3]
        ], dtype=np.int32)
        
        self.mesh_data["ground"] = {
            "vertices": vertices,
            "faces": faces
        }
    
    def render_frame(self, objects, time=0.0):
        """
        Render frame with objects.
        objects: list of dicts with 'name', 'pos' (x,y,z), 'rot' (x,y,z,w quat), 'scale' (x,y,z), 'color'
        """
        self.renderer.begin_frame(time)
        
        for obj in objects:
            name = obj['name']
            if name not in self.mesh_data:
                continue
            
            mesh = self.mesh_data[name]
            vertices = mesh["vertices"]
            faces = mesh["faces"]
            
            pos = tuple(obj['pos'])
            rot = tuple(obj['rot'])  # (x, y, z, w)
            scale = tuple(obj['scale'])
            color = obj.get('color', (0.7, 0.7, 0.7))
            
            self.renderer.render_mesh(
                name=name,
                points=vertices,
                indices=faces.flatten(),
                pos=pos,
                rot=rot,
                scale=scale,
                colors=color,
                smooth_shading=True
            )
        
        self.renderer.end_frame()
        
        # Get pixels
        pixels = self.wp.zeros(
            (self.renderer.screen_height, self.renderer.screen_width, 3),
            dtype=self.wp.float32
        )
        self.renderer.get_pixels(pixels, split_up_tiles=False, mode="rgb")
        
        img = (np.clip(pixels.numpy(), 0, 1) * 255).astype(np.uint8)
        
        if img.shape[0] != self.height or img.shape[1] != self.width:
            img = np.array(Image.fromarray(img).resize((self.width, self.height), Image.LANCZOS))
        
        return img
    
    def set_render_offset(self, dx, dy):
        """Set pixel offset to apply to rendered images for alignment with masks."""
        self.render_offset = (int(dx), int(dy))
    
    def set_camera_for_scene(self, scene_center, mode="match_mask"):
        """
        Configure camera based on scene center.
        mode: "match_mask" - match mask projection perspective (pinhole camera at origin)
              "3d_view" - nice 3D viewing angle
        """
        if mode == "match_mask":
            # Position camera to view scene from front (like the original photo)
            # Objects are at Z~0.67, camera was at Z=0 for the photo
            # Use scene_center to look at the right place
            avg_y = 0.0  # Ground level
            
            # Camera at origin, but we need to move it back enough to see objects
            # and have the same FOV projection
            self.renderer.camera_pos = (scene_center[0], scene_center[1], -0.1)
            
            # Look toward the scene (+Z direction)
            self.renderer.camera_front = (0.0, 0.0, 1.0)
            self.renderer.camera_up = (0.0, 1.0, 0.0)
        elif mode == "front_view":
            # After SAM3D alignment: X→-X, Y→Z, Z→Y
            # Original camera: at origin, looking +Z, up +Y
            # After alignment: looking +Y, up +Z
            # Position camera back from objects (negative Y direction)
            cam_dist = 0.5
            self.renderer.camera_pos = (0.0, -cam_dist, 0.0)
            self.renderer.camera_front = (0.0, 1.0, 0.0)  # Looking +Y
            self.renderer.camera_up = (0.0, 0.0, 1.0)     # +Z up
        else:  # 3d_view
            cam_distance = 0.8
            cam_height = 0.4
            self.renderer.camera_pos = (scene_center[0] - 0.5, scene_center[1] + cam_height, scene_center[2] + cam_distance)
            look_dir = scene_center - np.array(self.renderer.camera_pos)
            look_dir = look_dir / np.linalg.norm(look_dir)
            self.renderer.camera_front = tuple(look_dir)
            self.renderer.camera_up = (0.0, 1.0, 0.0)
    
    def clear(self):
        self.renderer.clear()


def main():
    parser = argparse.ArgumentParser(description="Physics simulation with Warp")
    parser.add_argument("output_dir", type=str)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--falling-object", type=int, default=0)
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    
    # Load reconstruction info
    with open(output_dir / "reconstruction_info.json") as f:
        recon_info = json.load(f)
    
    objects = recon_info.get("objects", [])
    intrinsics = recon_info.get("camera_intrinsics", {})
    img_size = recon_info.get("image_size", [1080, 1080])
    fov_deg = intrinsics.get("fov_deg", 60)
    
    print(f"Loading {len(objects)} objects...")
    
    # Load meshes and transforms
    meshes_dir = output_dir / "meshes"
    loaded = []
    colors = generate_colors(len(objects))
    
    for i, obj in enumerate(objects):
        mesh_file = obj.get("mesh_file")
        if not mesh_file:
            continue
        
        mesh_path = meshes_dir / mesh_file
        if not mesh_path.exists():
            continue
        
        verts, faces = load_mesh(mesh_path)
        if verts is None:
            continue
        
        # Get transform from reconstruction info (SAM3D format)
        # Quaternion is [w, x, y, z] format
        rotation = np.array(obj["rotation"][0]) if obj["rotation"] else np.array([1, 0, 0, 0])
        translation = np.array(obj["translation"][0]) if obj["translation"] else np.zeros(3)
        scale = np.array(obj["scale"][0]) if obj["scale"] else np.ones(3)
        
        # SAM3D uses a coordinate system where objects may need reorientation
        # Apply the SAM3D quaternion and then correct for coordinate system differences
        # The quaternion from SAM3D is [w, x, y, z]
        sam3d_rot = R.from_quat([rotation[1], rotation[2], rotation[3], rotation[0]])  # scipy uses xyzw
        
        # Apply a +90 degree rotation around X to convert from SAM3D to standard Y-up
        # This corrects for objects lying on their sides
        correction = R.from_euler('x', 90, degrees=True)
        final_rot = sam3d_rot * correction
        
        # Convert to xyzw for Warp
        rot_xyzw = tuple(final_rot.as_quat())
        
        # Compute projection correction to align mesh with original 2D mask
        # SAM3D mesh doesn't project exactly to original mask, so we need an offset
        centroid_2d = obj.get("centroid_2d", [img_size[0]//2, img_size[1]//2])
        
        loaded.append({
            "name": f"obj_{obj['index']}",
            "index": obj["index"],
            "vertices": verts,
            "faces": faces,
            "translation": translation,
            "rotation_wxyz": rotation,  # Original SAM3D quaternion for projection
            "rotation_xyzw": rot_xyzw,  # Corrected quaternion for Warp rendering
            "scale": scale,
            "color": colors[i],
            "centroid_2d": centroid_2d
        })
        
        print(f"  Object {obj['index']}: {len(faces)} faces, pos={translation}")
    
    if not loaded:
        print("Error: No meshes loaded")
        sys.exit(1)
    
    # Init Warp
    import warp as wp
    wp.init()
    
    # Create output dirs
    sim_dir = output_dir / "simulation"
    sim_dir.mkdir(exist_ok=True)
    renders_dir = sim_dir / "renders"
    renders_dir.mkdir(exist_ok=True)
    masks_dir = sim_dir / "masks"
    masks_dir.mkdir(exist_ok=True)
    
    # Get camera intrinsics for mask projection
    fx = intrinsics.get("fx", 935)
    fy = intrinsics.get("fy", 935)
    cx = intrinsics.get("cx", img_size[0] / 2)
    cy = intrinsics.get("cy", img_size[1] / 2)
    
    # Create renderer and register meshes
    print(f"\nInitializing Warp renderer...")
    renderer = WarpRenderer(img_size[0], img_size[1], fov_deg)
    
    for m in loaded:
        renderer.register_mesh(m["name"], m["vertices"], m["faces"])
    
    # Find falling object
    falling_idx = args.falling_object
    falling = None
    for m in loaded:
        if m["index"] == falling_idx:
            falling = m
            break
    if falling is None:
        falling = loaded[0]
    
    # Find floor Y (lowest translation Y of static objects)
    floor_y = min(m["translation"][1] for m in loaded if m["index"] != falling["index"]) if len(loaded) > 1 else falling["translation"][1] - 0.5
    
    # Create ground plane at floor level
    # Center it around the average X and Z of all objects
    avg_x = np.mean([m["translation"][0] for m in loaded])
    avg_z = np.mean([m["translation"][2] for m in loaded])
    print(f"Ground center: X={avg_x:.3f}, Z={avg_z:.3f}, Y={floor_y:.3f}")
    renderer.create_ground_plane(avg_x, avg_z, floor_y - 0.01, size=2.0, tiles=10)
    
    # Set camera for 3D view of the scene
    scene_center = np.array([avg_x, 0.0, avg_z])
    renderer.set_camera_for_scene(scene_center, mode="3d_view")
    
    # No render offset
    renderer.set_render_offset(0, 0)
    
    print(f"Falling object: {falling['index']}")
    print(f"Floor Y: {floor_y:.3f}")
    print(f"Starting Y: {falling['translation'][1]:.3f}")
    
    # Physics
    total_frames = int(args.duration * args.fps)
    dt = 1.0 / 60.0
    output_dt = 1.0 / args.fps
    
    gravity = np.array([0.0, -9.8, 0.0])
    
    # Physics state - track position offset from initial
    pos = falling["translation"].copy()
    vel = np.zeros(3)
    
    sim_data = {"fps": args.fps, "duration": args.duration, "frames": []}
    
    print(f"\nRendering {total_frames} frames...")
    
    frame = 0
    sim_time = 0.0
    
    while frame < total_frames:
        # Build render list with current positions
        render_objects = []
        
        # Add ground plane
        render_objects.append({
            "name": "ground",
            "pos": (avg_x, floor_y - 0.01, avg_z),
            "rot": (0.0, 0.0, 0.0, 1.0),
            "scale": (1.0, 1.0, 1.0),
            "color": (0.5, 0.5, 0.5)  # Gray ground
        })
        
        for m in loaded:
            if m["index"] == falling["index"]:
                # Falling object - use current simulated position
                current_pos = pos
            else:
                # Static object - use original position
                current_pos = m["translation"]
            
            render_objects.append({
                "name": m["name"],
                "pos": tuple(current_pos),
                "rot": m["rotation_xyzw"],
                "scale": m["scale"],
                "color": m["color"]
            })
        
        # Render
        img = renderer.render_frame(render_objects, sim_time)
        Image.fromarray(img).save(renders_dir / f"render_{frame:05d}.png")
        
        # Generate mask for falling object by projecting its mesh
        # Apply scale and translation (with Y offset for falling)
        y_offset = pos[1] - falling["translation"][1]  # How much the object has fallen
        mask_translation = falling["translation"].copy()
        mask_translation[1] += y_offset  # Apply only the Y movement
        
        falling_verts_scaled = falling["vertices"] * falling["scale"]
        falling_verts_world = falling_verts_scaled + mask_translation
        
        # Project to 2D
        verts_2d = project_to_2d(falling_verts_world, fx, fy, cx, cy)
        
        # Compute correction offset: align projected centroid with expected 2D centroid
        # Only compute on first frame for the initial offset
        if frame == 0:
            projected_centroid = verts_2d.mean(axis=0)
            expected_centroid = np.array(falling["centroid_2d"], dtype=np.float32)
            mask_offset = expected_centroid - projected_centroid
            falling["mask_offset"] = mask_offset
        
        # Apply the stored offset
        verts_2d_corrected = verts_2d + falling.get("mask_offset", np.zeros(2))
        
        # Rasterize to mask
        mask = rasterize_mesh_mask(verts_2d_corrected, falling["faces"], (img_size[1], img_size[0]))
        Image.fromarray(mask, mode='L').save(masks_dir / f"mask_{frame:05d}.png")
        
        sim_data["frames"].append({"frame": frame, "time": float(sim_time), "y": float(pos[1])})
        
        if frame % 10 == 0:
            print(f"  Frame {frame}/{total_frames}: Y={pos[1]:.3f}")
        
        frame += 1
        
        # Physics step
        time_acc = 0.0
        while time_acc < output_dt:
            vel += gravity * dt
            pos += vel * dt
            
            # Floor collision
            if pos[1] < floor_y:
                pos[1] = floor_y
                vel[1] = -vel[1] * 0.3  # Bounce
                vel[0] *= 0.8
                vel[2] *= 0.8
            
            time_acc += dt
            sim_time += dt
    
    renderer.clear()
    
    # Save info
    with open(sim_dir / "simulation_info.json", "w") as f:
        json.dump(sim_data, f, indent=2)
    
    # Create GIF
    print("\nCreating GIF...")
    try:
        import imageio
        frames = [np.array(Image.open(renders_dir / f"render_{i:05d}.png")) for i in range(total_frames)]
        imageio.mimsave(str(sim_dir / "simulation.gif"), frames, fps=args.fps)
        print(f"  Saved: {sim_dir / 'simulation.gif'}")
    except Exception as e:
        print(f"  GIF failed: {e}")
    
    print(f"\nDone! Output: {sim_dir}")


if __name__ == "__main__":
    main()
