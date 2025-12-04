#!/usr/bin/env python3
"""
Compose per-object meshes into a single scene GLB using reconstruction_info.json.

The logic mirrors the gaussian make_scene helper by applying each object's
scale, rotation, and translation (all expressed in the SAM3D coordinate frame)
to its local mesh before combining everything into one trimesh.Scene.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import trimesh


def quaternion_wxyz_to_matrix(quat: Iterable[float]) -> np.ndarray:
    """Convert a quaternion in [w, x, y, z] format to a 3x3 rotation matrix."""
    q = np.array(quat, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError(f"Quaternion must have 4 elements, got shape {q.shape}")
    norm = np.linalg.norm(q)
    if norm == 0:
        raise ValueError("Zero-norm quaternion provided")
    q /= norm
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y**2 + z**2), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x**2 + z**2), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x**2 + y**2)],
        ],
        dtype=np.float64,
    )


def load_mesh(mesh_path: Path) -> trimesh.Trimesh:
    """Load a GLB mesh, collapsing scenes into a single Trimesh if needed."""
    loaded = trimesh.load(mesh_path, force="scene")
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValueError(f"No geometry found in scene {mesh_path}")
        mesh = loaded.dump(concatenate=True)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise TypeError(f"Unsupported mesh type {type(loaded)} for {mesh_path}")
    return mesh.copy()


SAM3D_ALIGNMENT_MATRIX = np.array(
    [
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def transform_mesh(
    mesh: trimesh.Trimesh, scale: np.ndarray, rotation: np.ndarray, translation: np.ndarray
) -> trimesh.Trimesh:
    """
    Apply scale, then rotation, then translation to a mesh.

    This matches Transform3d.scale().rotate().translate() used in make_scene.
    """
    transformed = mesh.copy()
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation @ np.diag(scale)
    transform[:3, 3] = translation
    transformed.apply_transform(transform)
    return transformed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compose meshes into a global GLB scene.")
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory that contains meshes/ and reconstruction_info.json",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Filename for the final GLB (defaults to <output_dir>/scene_mesh_global.glb)",
    )
    parser.add_argument(
        "--no-align",
        action="store_true",
        help="Disable SAM3D alignment fix (swap Y/Z and flip X)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    recon_path = output_dir / "reconstruction_info.json"
    meshes_dir = output_dir / "meshes"

    if not recon_path.exists():
        raise FileNotFoundError(f"Missing reconstruction info at {recon_path}")
    if not meshes_dir.is_dir():
        raise FileNotFoundError(f"Missing meshes directory at {meshes_dir}")

    with open(recon_path, "r") as f:
        recon_info = json.load(f)

    objects = recon_info.get("objects", [])
    if not objects:
        raise ValueError("reconstruction_info.json does not contain any objects")

    scene = trimesh.Scene()
    apply_alignment = not args.no_align

    alignment_transform = np.eye(4, dtype=np.float64)
    alignment_transform[:3, :3] = SAM3D_ALIGNMENT_MATRIX

    for obj in objects:
        mesh_file = obj.get("mesh_file")
        if not mesh_file:
            continue

        mesh_path = meshes_dir / mesh_file
        if not mesh_path.exists():
            raise FileNotFoundError(f"Mesh file {mesh_path} not found")

        mesh = load_mesh(mesh_path)

        rotation = np.array(obj.get("rotation", [[1.0, 0.0, 0.0, 0.0]])[0], dtype=np.float64)
        translation = np.array(obj.get("translation", [[0.0, 0.0, 0.0]])[0], dtype=np.float64)
        scale = np.array(obj.get("scale", [[1.0, 1.0, 1.0]])[0], dtype=np.float64)

        rotation_matrix = quaternion_wxyz_to_matrix(rotation)
        transformed_mesh = transform_mesh(mesh, scale, rotation_matrix, translation)

        if apply_alignment:
            transformed_mesh.apply_transform(alignment_transform)

        node_name = f"object_{obj.get('index', 'unknown')}"
        scene.add_geometry(transformed_mesh, node_name=node_name)
        print(
            f"Added {node_name}: "
            f"verts={len(transformed_mesh.vertices)} "
            f"translation={translation.tolist()} "
            f"scale={scale.tolist()}"
        )

    output_file = args.output_file
    if output_file is None:
        output_file = output_dir / "scene_mesh_global.glb"
    elif not output_file.is_absolute():
        output_file = output_dir / output_file

    scene.export(output_file)
    print(f"\nScene written to {output_file}")


if __name__ == "__main__":
    main()

