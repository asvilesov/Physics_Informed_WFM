#!/usr/bin/env python3
"""
Generate candidate scene GLBs under multiple coordinate-system assumptions.

The script loads the per-object meshes plus transform metadata stored in
reconstruction_info.json, applies the local scale/rotation/translation for
each object, and then exports many variants where an additional global
3x3 alignment matrix permutes / flips axes. This helps diagnose which
coordinate convention matches a downstream viewer.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import trimesh


def quaternion_wxyz_to_matrix(quat: Iterable[float]) -> np.ndarray:
    """Convert [w, x, y, z] quaternion to a 3x3 rotation matrix."""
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


def transform_mesh(
    mesh: trimesh.Trimesh,
    scale: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> trimesh.Trimesh:
    """Apply local scale, rotation, translation (PyTorch3D convention)."""
    transformed = mesh.copy()
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation @ np.diag(scale)
    transform[:3, 3] = translation
    transformed.apply_transform(transform)
    return transformed


def permutation_parity(perm: Tuple[int, int, int]) -> int:
    """Return +1 for even permutations, -1 for odd permutations."""
    inversions = 0
    for i in range(len(perm)):
        for j in range(i + 1, len(perm)):
            if perm[i] > perm[j]:
                inversions += 1
    return 1 if inversions % 2 == 0 else -1


def build_alignment_matrices() -> Dict[str, np.ndarray]:
    """
    Enumerate a diverse set of orthonormal 3x3 matrices that permute/flip axes.

    Includes:
    - Identity (raw SAM3D orientation)
    - gaussian_alignment: the matrix from _fix_gaussian_alignment
    - simple_xzneg_y: (x, z, -y) mapping used in older compose_scene
    - All orientation-preserving combinations of axis permutations + sign flips
    """
    assumptions: Dict[str, np.ndarray] = {}

    def add_if_new(name: str, matrix: np.ndarray) -> None:
        key = tuple(np.round(matrix.flatten(), decimals=6))
        if key not in assumptions:
            assumptions[name] = matrix

    add_if_new("identity_raw", np.eye(3, dtype=np.float64))

    gaussian_alignment = np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    add_if_new("gaussian_alignment", gaussian_alignment)

    simple_coord = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    add_if_new("x_z_-y", simple_coord)

    axes = ("x", "y", "z")
    permutations = list(itertools.permutations(range(3)))
    sign_options = list(itertools.product([-1.0, 1.0], repeat=3))

    for perm in permutations:
        parity = permutation_parity(perm)
        perm_name = "".join(axes[i] for i in perm)
        for signs in sign_options:
            if signs[0] * signs[1] * signs[2] * parity != 1:
                continue  # keep determinant +1 (proper rotation)
            matrix = np.zeros((3, 3), dtype=np.float64)
            for row, col in enumerate(perm):
                matrix[row, col] = signs[row]
            sign_name = "".join("p" if s > 0 else "m" for s in signs)
            add_if_new(f"perm_{perm_name}_sign_{sign_name}", matrix)

    return assumptions


def load_base_meshes(output_dir: Path) -> List[Tuple[str, trimesh.Trimesh]]:
    """Load each object mesh and apply its local transform."""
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

    base_meshes: List[Tuple[str, trimesh.Trimesh]] = []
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
        node_name = f"object_{obj.get('index', 'unknown')}"
        base_meshes.append((node_name, transformed_mesh))
        print(f"Loaded {node_name} ({mesh_file}) -> {len(transformed_mesh.vertices)} verts")

    return base_meshes


def export_assumption_scenes(
    base_meshes: List[Tuple[str, trimesh.Trimesh]],
    assumptions: Dict[str, np.ndarray],
    output_dir: Path,
) -> None:
    """Create a GLB scene for each alignment matrix."""
    scene_dir = output_dir / "scene_assumps"
    scene_dir.mkdir(exist_ok=True)

    for name, matrix in assumptions.items():
        scene = trimesh.Scene()
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = matrix

        for node_name, base_mesh in base_meshes:
            mesh_copy = base_mesh.copy()
            mesh_copy.apply_transform(transform)
            scene.add_geometry(mesh_copy, node_name=node_name)

        out_path = scene_dir / f"{name}.glb"
        scene.export(out_path)
        print(f"Exported {out_path}")

    print(f"\nWrote {len(assumptions)} assumption scenes to {scene_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate GLB scenes under multiple coordinate assumptions."
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory that contains meshes/ and reconstruction_info.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()

    base_meshes = load_base_meshes(output_dir)
    assumptions = build_alignment_matrices()
    export_assumption_scenes(base_meshes, assumptions, output_dir)


if __name__ == "__main__":
    main()



