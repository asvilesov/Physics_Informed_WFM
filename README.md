# Physics-Informed World Foundation Model (WFM)

This repository provides a pipeline for training and inference of physics-informed video generation using PISABench data.

## Overview

The system combines:
- **SAM2** for video object segmentation
- **SAM-3D-Objects** for single-image 3D reconstruction
- **Warp** for physics simulation
- **Ctrl-Adapter** for controllable video generation conditioned on object masks

## Repository Structure

```
Physics_Informed_WFM/
├── README.md
├── run_sam2_continue.py          # Generate video masks with SAM2
├── sam-3d-objects/               # SAM3D for 3D reconstruction
├── physics_pipeline/             # Physics simulation pipeline
│   ├── run_pipeline.sh           # Full pipeline script
│   ├── step1_segment.py          # Object segmentation
│   ├── step2_reconstruct_3d.py   # 3D mesh generation
│   └── 3_simulate_pc.py             # Physics simulation & mask generation (this uses gaussians as PC intialization, I tried to compose the scene with Mesh, but wasn't able to compose properly with scale/rotatione etc...)
└── Ctrl-Adapter/                 # Video generation model
    ├── train_custom.py           # Training script
    ├── inference_sim.py          # Simulation-guided inference
    └── configs/
        └── i2vgenxl_train_mask.yaml
```

---

## Training Pipeline

Download data from: https://huggingface.co/datasets/PisaBench/pisa-bench

### Step 1: Generate Video Masks with SAM2

Use SAM2 to track objects through all video frames and generate per-frame masks.

```bash
cd /root/Physics_Informed_WFM

# Process all PISABench videos starting from index 0000
python run_sam2_continue.py
```

**Input:** 
- `/root/data/pisabench/real/` - Video directories with frames (`00000.jpg`, `00001.jpg`, ...) and `clip_info.json`

**Output:**
- `/root/sam2_outputs/<video_id>/` - Per-frame masks (`mask_00000.png`, `mask_00001.png`, ...)
- `/root/sam2_outputs/<video_id>/metadata.json` - Video metadata

### Step 2: Train Ctrl-Adapter on Video Masks

Train the Ctrl-Adapter model to condition video generation on object masks.

```bash
cd /root/Physics_Informed_WFM/Ctrl-Adapter

# Install training dependencies
pip install -r requirements_train.txt

# Launch training with mask conditioning
accelerate launch --config_file configs/accelerate_config.yaml \
    train_custom.py \
    --config configs/i2vgenxl_train_mask.yaml \
    --output_dir outputs/mask_adapter \
    --learning_rate 1e-5 \
    --num_train_epochs 50 \
    --gradient_accumulation_steps 4 \
    --checkpointing_steps 1000 \
    --validation_steps 500
```

**Key training parameters in `configs/i2vgenxl_train_mask.yaml`:**
```yaml
frames_path: /root/data/pisabench/real    # Video frames
masks_path: /root/sam2_outputs             # SAM2 masks
train_batch_size: 1
n_sample_frames: 16
frame_skip: 5                              # Sample every 5th frame
control_types: [depth]                     # Use depth ControlNet for masks
```

---

## Inference Pipeline

### Prerequisites

```bash
# SAM-3D-Objects environment
cd /root/Physics_Informed_WFM/sam-3d-objects

# Option 1: Using uv (recommended for Blackwell GPUs)
pip install uv
uv sync
source .venv/bin/activate

# Option 2: Using conda
conda env create -f environments/default.yml
conda activate sam3d-objects

# Download SAM3D checkpoints
pip install 'huggingface-hub[cli]<1.0'
huggingface-cli login
huggingface-cli download --repo-type model \
    --local-dir checkpoints/hf-download \
    --max-workers 1 facebook/sam-3d-objects
mv checkpoints/hf-download/checkpoints checkpoints/hf
rm -rf checkpoints/hf-download

# Warp physics engine (system Python)
pip install warp-lang trimesh pyglet
```

### Step 1: Segment Objects from First Frame

Use SAM2 to segment all objects in the first frame based on point prompts. Or in pisabench these are already provided...

```bash
cd /root/Physics_Informed_WFM/physics_pipeline

python step1_segment.py \
    /root/data/pisabench/real/0281 \
    /root/outputs/0281
```

**Input:**
- `<video_dir>/clip_info.json` - Contains point prompts for each object
- `<video_dir>/00000.jpg` - First video frame

**Output:**
- `<output_dir>/masks/object_000.png`, `object_001.png`, ... - Binary masks
- `<output_dir>/segmentation_info.json` - Segmentation metadata
- `<output_dir>/first_frame.jpg` - Copy of first frame

### Step 2: Reconstruct 3D Meshes with SAM-3D

Generate 3D meshes and estimate poses for each segmented object.

```bash
# Activate SAM3D environment first
cd /root/Physics_Informed_WFM/sam-3d-objects
source .venv/bin/activate  # or: conda activate sam3d-objects

cd /root/Physics_Informed_WFM/physics_pipeline
python step2_reconstruct_3d.py /root/outputs/0281
```

**Output:**
- `<output_dir>/meshes/object_000.glb`, ... - 3D mesh files
- `<output_dir>/gaussians/object_000.ply`, ... - Gaussian splat files
- `<output_dir>/reconstruction_info.json` - 3D poses, scales, camera intrinsics

### Step 3: Physics Simulation & Mask Generation

Run physics simulation and generate masks for dynamic objects.

```bash
cd /root/Physics_Informed_WFM/physics_pipeline

python 3_simulate.py /root/outputs/0281 \
    --falling-object=0 \
    --duration=2.0 \
    --fps=20
```

**Parameters:**
- `--falling-object=N` - Index of object to simulate falling (default: 0)
- `--duration=SECS` - Simulation duration in seconds (default: 2.0)
- `--fps=N` - Output frames per second (default: 20)

**Output:**
- `<output_dir>/simulation/masks/mask_00000.png`, ... - Simulated object masks
- `<output_dir>/simulation/renders/render_00000.png`, ... - 3D renders
- `<output_dir>/simulation/simulation.gif` - Animation preview
- `<output_dir>/simulation/simulation_info.json` - Simulation metadata

### Full Pipeline Script

Run all three steps automatically:

```bash
cd /root/Physics_Informed_WFM/physics_pipeline

./run_pipeline.sh \
    /root/data/pisabench/real/0281 \
    /root/outputs/0281 \
    --falling-object=0 \
    --duration=2.0 \
    --fps=20
```

**Options:**
- `--skip-step1` - Skip segmentation
- `--skip-step2` - Skip 3D reconstruction
- `--skip-step3` - Skip simulation

### Step 4: Generate Video with Simulation Masks

Use the trained Ctrl-Adapter to generate video conditioned on simulation masks.

```bash
cd /root/Physics_Informed_WFM/Ctrl-Adapter

python inference_sim.py \
    --adapter-path outputs/mask_adapter/adapter_4000 \
    --first-frame /root/outputs/0281/first_frame.jpg \
    --prompt-json /root/outputs/0281/segmentation_info.json \
    --mask-dir /root/outputs/0281/simulation/masks \
    --output-dir outputs/simulation_inference \
    --scene-id 0281 \
    --num-frames 16 \
    --num-inference-steps 50 \
    --guidance-scale 9.0 \
    --conditioning-scale 1.0
```

**Output:**
- `outputs/simulation_inference/0281/simulation_guided.gif` - Generated video
- `outputs/simulation_inference/0281/masks.gif` - Input masks visualization

---

## Complete Example

Process a single PISABench scene end-to-end:

```bash
# 1. Setup
SCENE_ID=0281
VIDEO_DIR=/root/data/pisabench/real/$SCENE_ID
OUTPUT_DIR=/root/outputs/$SCENE_ID

# 2. Run physics pipeline (segments, reconstructs, simulates)
cd /root/Physics_Informed_WFM/physics_pipeline
./run_pipeline.sh $VIDEO_DIR $OUTPUT_DIR --falling-object=0

# 3. Generate video with trained adapter
cd /root/Physics_Informed_WFM/Ctrl-Adapter
python inference_sim.py \
    --adapter-path outputs/mask_adapter/adapter_4000 \
    --first-frame $OUTPUT_DIR/first_frame.jpg \
    --prompt-json $OUTPUT_DIR/segmentation_info.json \
    --mask-dir $OUTPUT_DIR/simulation/masks \
    --scene-id $SCENE_ID
```

---

## Data Format

### PISABench Video Directory Structure
```
/root/data/pisabench/real/0281/
├── clip_info.json          # Scene metadata with point prompts
├── 00000.jpg               # Frame 0
├── 00001.jpg               # Frame 1
├── ...
└── 00119.jpg               # Frame 119 (120 frames at 120fps)
```

### clip_info.json Format
```json
{
  "prompt": "A bottle falls off a table",
  "points": [
    {
      "positive": [[647, 191]],
      "negative": []
    },
    {
      "positive": [[400, 500]],
      "negative": []
    }
  ]
}
```

### Output Directory Structure
```
/root/outputs/0281/
├── first_frame.jpg
├── segmentation_info.json
├── reconstruction_info.json
├── masks/
│   ├── object_000.png
│   ├── object_001.png
│   └── ...
├── meshes/
│   ├── object_000.glb
│   └── ...
├── gaussians/
│   ├── object_000.ply
│   └── ...
└── simulation/
    ├── simulation_info.json
    ├── simulation.gif
    ├── masks/
    │   ├── mask_00000.png
    │   └── ...
    └── renders/
        ├── render_00000.png
        └── ...
```

---

## Troubleshooting

### SAM3D Checkpoint Issues
```bash
# Re-download checkpoints
cd /root/Physics_Informed_WFM/sam-3d-objects
rm -rf checkpoints/hf
huggingface-cli download --repo-type model \
    --local-dir checkpoints/hf-download \
    facebook/sam-3d-objects
mv checkpoints/hf-download/checkpoints checkpoints/hf
```

### CUDA/GPU Issues
```bash
# Check GPU availability
nvidia-smi

# For Blackwell GPUs, use uv environment
cd /root/Physics_Informed_WFM/sam-3d-objects
uv sync
source .venv/bin/activate
```

### Memory Issues During Training
```bash
# Reduce batch size and use gradient accumulation
accelerate launch train_custom.py \
    --config configs/i2vgenxl_train_mask.yaml \
    --train_batch_size 1 \
    --gradient_accumulation_steps 8
```
