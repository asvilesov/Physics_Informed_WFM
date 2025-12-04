#!/bin/bash

# Training script for Ctrl-Adapter with mask conditioning
# Uses pre-computed SAM2 masks as control conditioning for I2VGen-XL
# Learning rate decays from 5e-5 to 5e-6 using cosine scheduler

# Set wandb to online mode for logging
export WANDB_MODE=online

# Navigate to project directory
cd /root/Ctrl-Adapter

# Activate conda environment
source ~/anaconda3/etc/profile.d/conda.sh
conda activate ctrl-adapter

# Launch training with accelerate
accelerate launch train_custom.py \
    --yaml_file configs/i2vgenxl_train_mask.yaml \
    --frames_path /root/data/pisabench/real \
    --masks_path /root/sam2_outputs \
    --evaluation_input_folder "assets/evaluation/frames" \
    --evaluation_prompt_file "captions.json" \
    --num_inference_steps 50 \
    --control_guidance_end 0.8 \
    --save_n_steps 1000 \
    --validate_every_steps 10000 \
    --test_every_steps 100 \
    --num_test_samples 3 \
    --save_starting_step 1000 \
    --max_train_steps 10000 \
    --learning_rate 8e-5 \
    # --lr_end 5e-6 \
    # --lr_scheduler cosine \
    # --lr_warmup_steps 100 \
    --gradient_accumulation_steps 2 \
    --report_to wandb
