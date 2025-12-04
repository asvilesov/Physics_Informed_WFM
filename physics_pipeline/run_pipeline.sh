#!/bin/bash
#
# Physics Simulation Pipeline
# 
# This script runs the full pipeline:
#   1. Segment objects from first frame (system Python + SAM2)
#   2. Reconstruct 3D meshes (sam3d-objects conda env)
#   3. Simulate physics and generate masks (system Python + Warp)
#
# Usage: ./run_pipeline.sh <video_dir> <output_dir> [--falling-object=N] [--duration=2.0] [--fps=20]
#
# Example:
#   ./run_pipeline.sh /root/data/pisabench/real/0000 /root/outputs/0000
#

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values
FALLING_OBJECT=0
DURATION=2.0
FPS=20
SKIP_STEP1=false
SKIP_STEP2=false
SKIP_STEP3=false

# Parse arguments
VIDEO_DIR=""
OUTPUT_DIR=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --falling-object=*)
            FALLING_OBJECT="${1#*=}"
            shift
            ;;
        --duration=*)
            DURATION="${1#*=}"
            shift
            ;;
        --fps=*)
            FPS="${1#*=}"
            shift
            ;;
        --skip-step1)
            SKIP_STEP1=true
            shift
            ;;
        --skip-step2)
            SKIP_STEP2=true
            shift
            ;;
        --skip-step3)
            SKIP_STEP3=true
            shift
            ;;
        --help|-h)
            echo "Usage: $0 <video_dir> <output_dir> [options]"
            echo ""
            echo "Arguments:"
            echo "  video_dir     Path to video directory (contains clip_info.json and frames)"
            echo "  output_dir    Path to output directory"
            echo ""
            echo "Options:"
            echo "  --falling-object=N  Index of object that falls (default: 0)"
            echo "  --duration=SECS     Simulation duration in seconds (default: 2.0)"
            echo "  --fps=N             Output frames per second (default: 20)"
            echo "  --skip-step1        Skip segmentation step"
            echo "  --skip-step2        Skip 3D reconstruction step"
            echo "  --skip-step3        Skip simulation step"
            echo "  --help, -h          Show this help message"
            exit 0
            ;;
        *)
            if [ -z "$VIDEO_DIR" ]; then
                VIDEO_DIR="$1"
            elif [ -z "$OUTPUT_DIR" ]; then
                OUTPUT_DIR="$1"
            else
                echo -e "${RED}Error: Unknown argument: $1${NC}"
                exit 1
            fi
            shift
            ;;
    esac
done

# Validate arguments
if [ -z "$VIDEO_DIR" ] || [ -z "$OUTPUT_DIR" ]; then
    echo -e "${RED}Error: Missing required arguments${NC}"
    echo "Usage: $0 <video_dir> <output_dir> [options]"
    echo "Run '$0 --help' for more information"
    exit 1
fi

if [ ! -d "$VIDEO_DIR" ]; then
    echo -e "${RED}Error: Video directory not found: $VIDEO_DIR${NC}"
    exit 1
fi

if [ ! -f "$VIDEO_DIR/clip_info.json" ]; then
    echo -e "${RED}Error: clip_info.json not found in $VIDEO_DIR${NC}"
    exit 1
fi

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# System Python
SYSTEM_PYTHON="/usr/local/bin/python"

# Conda setup
CONDA_BASE="/root/anaconda3"
CONDA_ACTIVATE="source $CONDA_BASE/etc/profile.d/conda.sh"

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}  Physics Simulation Pipeline${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""
echo -e "Video directory: ${GREEN}$VIDEO_DIR${NC}"
echo -e "Output directory: ${GREEN}$OUTPUT_DIR${NC}"
echo -e "Falling object: ${GREEN}$FALLING_OBJECT${NC}"
echo -e "Duration: ${GREEN}${DURATION}s${NC}"
echo -e "FPS: ${GREEN}$FPS${NC}"
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# ============================================
# STEP 1: Segmentation
# ============================================
if [ "$SKIP_STEP1" = false ]; then
    echo -e "${YELLOW}============================================${NC}"
    echo -e "${YELLOW}  Step 1: Object Segmentation (SAM2)${NC}"
    echo -e "${YELLOW}============================================${NC}"
    echo ""
    
    echo -e "${BLUE}Running with system Python...${NC}"
    $SYSTEM_PYTHON "$SCRIPT_DIR/step1_segment.py" "$VIDEO_DIR" "$OUTPUT_DIR"
    
    if [ $? -ne 0 ]; then
        echo -e "${RED}Error: Step 1 failed${NC}"
        exit 1
    fi
    
    echo -e "${GREEN}Step 1 completed!${NC}"
    echo ""
else
    echo -e "${YELLOW}Skipping Step 1 (--skip-step1)${NC}"
fi

# ============================================
# STEP 2: 3D Reconstruction
# ============================================
if [ "$SKIP_STEP2" = false ]; then
    echo -e "${YELLOW}============================================${NC}"
    echo -e "${YELLOW}  Step 2: 3D Reconstruction (SAM3D)${NC}"
    echo -e "${YELLOW}============================================${NC}"
    echo ""
    
    # Check for checkpoints
    if [ ! -f "/root/sam-3d-objects/checkpoints/hf/pipeline.yaml" ]; then
        echo -e "${RED}Error: SAM3D checkpoints not found${NC}"
        echo "Please download checkpoints first:"
        echo "  cd /root/sam-3d-objects"
        echo "  pip install 'huggingface-hub[cli]<1.0'"
        echo "  huggingface-cli login"
        echo "  hf download --repo-type model --local-dir checkpoints/hf-download --max-workers 1 facebook/sam-3d-objects"
        echo "  mv checkpoints/hf-download/checkpoints checkpoints/hf"
        echo "  rm -rf checkpoints/hf-download"
        exit 1
    fi
    
    # Check for uv-based venv (Blackwell GPU support)
    if [ -f "/root/sam-3d-objects/.venv/bin/activate" ]; then
        echo -e "${BLUE}Using uv-based SAM3D environment (Blackwell support)...${NC}"
        (
            cd /root/sam-3d-objects
            source .venv/bin/activate
            python "$SCRIPT_DIR/step2_reconstruct_3d.py" "$OUTPUT_DIR"
        )
    else
        # Fallback to conda environment
        echo -e "${BLUE}Activating sam3d-objects conda environment...${NC}"
        (
            $CONDA_ACTIVATE
            conda activate sam3d-objects
            python "$SCRIPT_DIR/step2_reconstruct_3d.py" "$OUTPUT_DIR"
        )
    fi
    
    if [ $? -ne 0 ]; then
        echo -e "${RED}Error: Step 2 failed${NC}"
        exit 1
    fi
    
    echo -e "${GREEN}Step 2 completed!${NC}"
    echo ""
else
    echo -e "${YELLOW}Skipping Step 2 (--skip-step2)${NC}"
fi

# ============================================
# STEP 3: Physics Simulation
# ============================================
if [ "$SKIP_STEP3" = false ]; then
    echo -e "${YELLOW}============================================${NC}"
    echo -e "${YELLOW}  Step 3: Physics Simulation (Warp)${NC}"
    echo -e "${YELLOW}============================================${NC}"
    echo ""
    
    echo -e "${BLUE}Running with system Python...${NC}"
    $SYSTEM_PYTHON "$SCRIPT_DIR/step3_simulate.py" "$OUTPUT_DIR" \
        --falling-object="$FALLING_OBJECT" \
        --duration="$DURATION" \
        --fps="$FPS"
    
    if [ $? -ne 0 ]; then
        echo -e "${RED}Error: Step 3 failed${NC}"
        exit 1
    fi
    
    echo -e "${GREEN}Step 3 completed!${NC}"
    echo ""
else
    echo -e "${YELLOW}Skipping Step 3 (--skip-step3)${NC}"
fi

# ============================================
# Summary
# ============================================
echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}  Pipeline Complete!${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""
echo -e "Output directory: ${GREEN}$OUTPUT_DIR${NC}"
echo ""
echo "Contents:"
if [ -d "$OUTPUT_DIR/masks" ]; then
    echo -e "  - ${GREEN}masks/${NC} - Object segmentation masks"
fi
if [ -d "$OUTPUT_DIR/meshes" ]; then
    echo -e "  - ${GREEN}meshes/${NC} - 3D mesh files (.glb)"
fi
if [ -d "$OUTPUT_DIR/gaussians" ]; then
    echo -e "  - ${GREEN}gaussians/${NC} - Gaussian splat files (.ply)"
fi
if [ -d "$OUTPUT_DIR/simulation" ]; then
    echo -e "  - ${GREEN}simulation/${NC} - Physics simulation output"
    echo -e "    - ${GREEN}simulation/masks/${NC} - Simulated object masks per frame"
fi
if [ -f "$OUTPUT_DIR/segmentation_info.json" ]; then
    echo -e "  - ${GREEN}segmentation_info.json${NC}"
fi
if [ -f "$OUTPUT_DIR/reconstruction_info.json" ]; then
    echo -e "  - ${GREEN}reconstruction_info.json${NC}"
fi
if [ -f "$OUTPUT_DIR/simulation/simulation_info.json" ]; then
    echo -e "  - ${GREEN}simulation/simulation_info.json${NC}"
fi
echo ""

