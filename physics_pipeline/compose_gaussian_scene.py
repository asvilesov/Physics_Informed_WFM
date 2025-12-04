#!/usr/bin/env python3
"""
Compose SAM3D Gaussian outputs into a single PLY using the existing make_scene
logic from sam3d_objects.notebook.inference.

This script loads each per-object gaussian .ply plus its pose metadata from
reconstruction_info.json and uses SceneVisualizer + make_scene to merge them into
scene coordinates. The result is saved as gs_scene.ply inside the given output_dir.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("LIDRA_SKIP_INIT", "true")

import torch

SAM3D_PATH = Path("/root/sam-3d-objects")
if SAM3D_PATH.exists():
    sys.path.insert(0, str(SAM3D_PATH))
    sys.path.insert(0, str(SAM3D_PATH / "notebook"))

from inference import make_scene  # type: ignore
from sam3d_objects.model.backbone.tdfy_dit.representations.gaussian.gaussian_model import (  # type: ignore
    Gaussian,
)


def load_gaussian(path: Path) -> Gaussian:
    """Load a single gaussian .ply into GPU memory."""
    gs = Gaussian(
        aabb=[-0.5, -0.5, -0.5, 1.0, 1.0, 1.0],
        sh_degree=0,
        mininum_kernel_size=1e-5,
        scaling_bias=0.01,
        opacity_bias=0.1,
        scaling_activation="exp",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    gs.load_ply(str(path))
    return gs


def compose_gaussian_scene(output_dir: Path) -> Path:
    recon_info_path = output_dir / "reconstruction_info.json"
    gaussians_dir = output_dir / "gaussians"
    if not recon_info_path.exists():
        raise FileNotFoundError(f"Missing reconstruction info at {recon_info_path}")
    if not gaussians_dir.is_dir():
        raise FileNotFoundError(f"Missing gaussians directory at {gaussians_dir}")

    with open(recon_info_path, "r") as f:
        recon_info = json.load(f)

    outputs = []
    for obj in recon_info.get("objects", []):
        gaussian_file = obj.get("gaussian_file")
        if not gaussian_file:
            continue
        gaussian_path = gaussians_dir / gaussian_file
        if not gaussian_path.exists():
            print(f"Warning: missing gaussian {gaussian_path}, skipping")
            continue

        gaussian = load_gaussian(gaussian_path)
        device = gaussian.get_xyz.device
        rotation = torch.tensor(
            obj.get("rotation", [[1.0, 0.0, 0.0, 0.0]]), dtype=torch.float32, device=device
        )
        translation = torch.tensor(
            obj.get("translation", [[0.0, 0.0, 0.0]]), dtype=torch.float32, device=device
        )
        scale = torch.tensor(
            obj.get("scale", [[1.0, 1.0, 1.0]]), dtype=torch.float32, device=device
        )

        outputs.append(
            {
                "gaussian": [gaussian],
                "rotation": rotation,
                "translation": translation,
                "scale": scale,
            }
        )

    if not outputs:
        raise ValueError("No gaussian outputs found in reconstruction info")

    scene_gs = make_scene(*outputs)
    composed_path = output_dir / "gs_scene.ply"
    scene_gs.save_ply(str(composed_path))
    return composed_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compose gaussian outputs into a scene PLY.")
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory containing reconstruction_info.json and gaussians/",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    result_path = compose_gaussian_scene(output_dir)
    print(f"Gaussian scene saved to {result_path}")


if __name__ == "__main__":
    main()

