#!/bin/bash
# Script for headless inference on PHUMA motion data with G1 robot
# Converts PHUMA npy to .motion format and runs inference, saving embodiment data for visualization

# Set LD_LIBRARY_PATH for Isaac Gym
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:$LD_LIBRARY_PATH

# Configuration
CHECKPOINT="results/g1_mimic_mlp/last.ckpt"
SIMULATOR="isaacgym"
OUTPUT_DIR="./inference_output"

# Input PHUMA npy file (modify this or pass as argument)
PHUMA_NPY="${1:-/home/kyungminlee/PHUMA/data/LAFAN1_g1_zero_padding/run1/subject2.npy}"

# Get the base name of the input file
BASENAME=$(basename "${PHUMA_NPY}" .npy)
MOTION_FILE="${OUTPUT_DIR}/${BASENAME}.motion"

echo "========================================"
echo "PHUMA Inference Pipeline for G1 Robot"
echo "========================================"
echo "Input PHUMA file: ${PHUMA_NPY}"
echo "Checkpoint: ${CHECKPOINT}"
echo "Output directory: ${OUTPUT_DIR}"
echo ""

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Export variables for Python script
export PHUMA_NPY
export MOTION_FILE

# Step 1: Convert PHUMA npy to .motion format
echo "[Step 1] Converting PHUMA npy to .motion format..."
python - << EOF
import sys
import os
import numpy as np
import torch
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.getcwd())

from protomotions.components.pose_lib import (
    extract_kinematic_info,
    fk_batch_mjcf_with_velocities,
)

def convert_phuma_quaternion_to_wxyz(quat_xyzw):
    """Convert quaternion from PHUMA (x, y, z, w) to MuJoCo (w, x, y, z)."""
    return np.concatenate([quat_xyzw[:, 3:4], quat_xyzw[:, :3]], axis=-1)

def compute_dof_velocity(dof_pos, fps):
    """Compute joint velocities using finite differences."""
    dt = 1.0 / fps
    dof_vel = torch.zeros_like(dof_pos)
    if dof_pos.shape[0] > 2:
        dof_vel[1:-1] = (dof_pos[2:] - dof_pos[:-2]) / (2 * dt)
        dof_vel[0] = (dof_pos[1] - dof_pos[0]) / dt
        dof_vel[-1] = (dof_pos[-1] - dof_pos[-2]) / dt
    elif dof_pos.shape[0] == 2:
        dof_vel[0] = (dof_pos[1] - dof_pos[0]) / dt
        dof_vel[1] = dof_vel[0]
    return dof_vel

# Load input file
phuma_npy = os.environ.get('PHUMA_NPY')
motion_file = os.environ.get('MOTION_FILE')

print(f"Loading PHUMA data from: {phuma_npy}")
phuma_data = np.load(phuma_npy, allow_pickle=True).item()

# Extract data
root_trans = phuma_data['root_trans']
root_ori = phuma_data['root_ori']
dof_pos = phuma_data['dof_pos']
fps = int(phuma_data['fps'])

print(f"Motion info: {len(root_trans)} frames at {fps} fps")

# Convert quaternion format
root_quat_wxyz = convert_phuma_quaternion_to_wxyz(root_ori)

# Build qpos
qpos = np.concatenate([root_trans, root_quat_wxyz, dof_pos], axis=-1)
qpos = torch.from_numpy(qpos).float()
dof_pos_tensor = torch.from_numpy(dof_pos).float()

# Load kinematic info
mjcf_path = "protomotions/data/assets/mjcf/g1_bm.xml"
kinematic_info = extract_kinematic_info(mjcf_path)
print(f"Kinematic info: {kinematic_info.num_bodies} bodies, {kinematic_info.nq} DOFs")

# Perform FK
motion = fk_batch_mjcf_with_velocities(
    kinematic_info=kinematic_info,
    qpos=qpos,
    fps=fps,
    compute_velocities=True,
)

motion.dof_pos = dof_pos_tensor
motion.dof_vel = compute_dof_velocity(dof_pos_tensor, fps)

# Simple contact detection
motion.rigid_body_contacts = torch.zeros(
    motion.rigid_body_pos.shape[0], 
    motion.rigid_body_pos.shape[1], 
    dtype=torch.bool
)

# Save motion
os.makedirs(os.path.dirname(motion_file), exist_ok=True)
torch.save(motion.to_dict(), motion_file)
print(f"Saved motion file to: {motion_file}")
EOF

# Check if conversion succeeded
if [ ! -f "${MOTION_FILE}" ]; then
    echo "Error: Failed to convert PHUMA npy to .motion format"
    exit 1
fi
echo "[Step 1] Conversion complete!"
echo ""

# Step 2: Run inference
echo "[Step 2] Running headless inference..."
# Use --max-steps to limit the number of steps (default: use motion length)
# For testing, you can uncomment the line below to run only 1000 steps:
# MAX_STEPS="--max-steps 1000"
python inference_and_save.py \
    --checkpoint "${CHECKPOINT}" \
    --simulator "${SIMULATOR}" \
    --motion-file "${MOTION_FILE}" \
    --output-dir "${OUTPUT_DIR}" \
    --phuma-npy "${PHUMA_NPY}" \
    --num-envs 1 \
    ${MAX_STEPS:---max-steps 5000}

echo ""
echo "========================================"
echo "Inference complete!"
echo "Output files saved to: ${OUTPUT_DIR}"
echo ""
echo "To visualize, update visualize_phuma.py to use:"
echo "  orig_motion_data: ${OUTPUT_DIR}/${BASENAME}_orig.npy"
echo "  inference_motion_data: ${OUTPUT_DIR}/${BASENAME}_inference.motion"
echo "========================================"
