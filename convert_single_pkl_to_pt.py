#!/usr/bin/env python3
"""
Convert a single pkl motion file to ProtoMotions .pt format for motion tracking.

This script converts pkl files with the following format:
    - fps: int
    - root_pos: (T, 3) - root position
    - root_rot: (T, 4) - root rotation in (x, y, z, w) quaternion format
    - dof_pos: (T, 29) - DOF positions

Usage:
    python convert_single_pkl_to_pt.py \
        --pkl-path /path/to/motion.pkl \
        --output-path /path/to/output.pt \
        --humanoid-type g1
"""

import argparse
import pickle
import io
from pathlib import Path
import sys

import numpy as np
import torch


class NumpyBackwardsCompatUnpickler(pickle.Unpickler):
    """Custom unpickler to handle numpy 2.x -> 1.x compatibility."""
    
    def find_class(self, module, name):
        # Redirect numpy._core to numpy.core for backwards compatibility
        if module.startswith('numpy._core'):
            module = module.replace('numpy._core', 'numpy.core')
        return super().find_class(module, name)


def load_pkl_compatible(file_path):
    """Load pkl file with numpy version compatibility."""
    with open(file_path, 'rb') as f:
        try:
            # First try standard pickle
            return pickle.load(f)
        except ModuleNotFoundError:
            # Fall back to backwards-compatible unpickler
            f.seek(0)
            return NumpyBackwardsCompatUnpickler(f).load()

from protomotions.components.pose_lib import (
    extract_kinematic_info,
    fk_batch_mjcf_with_velocities,
)
from protomotions.components.motion_lib import MotionLib, MotionLibConfig


def compute_contact_labels_from_pos_and_vel(
    positions: torch.Tensor,
    velocity: torch.Tensor,
    vel_thres: float = 0.15,
    height_thresh: float = 0.05,
) -> torch.Tensor:
    """Compute contact labels for all bodies using heuristics."""
    body_vel_magnitude = torch.linalg.norm(velocity, dim=-1)
    body_heights = positions[:, :, 2]
    contacts = torch.logical_and(
        body_vel_magnitude < vel_thres,
        body_heights < height_thresh,
    ).to(positions.dtype)
    return contacts


def convert_quaternion_xyzw_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert quaternion from (x, y, z, w) to (w, x, y, z) format."""
    return np.concatenate([quat_xyzw[:, 3:4], quat_xyzw[:, :3]], axis=-1)


def compute_dof_velocity(dof_pos: torch.Tensor, fps: int) -> torch.Tensor:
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


def convert_pkl_to_motion(
    pkl_data: dict,
    kinematic_info,
    device: torch.device,
    dtype: torch.dtype,
):
    """Convert pkl motion data to ProtoMotions format."""
    # Extract data - handle both naming conventions
    root_pos = pkl_data.get('root_pos', pkl_data.get('root_trans'))
    root_rot = pkl_data.get('root_rot', pkl_data.get('root_ori'))
    dof_pos = pkl_data['dof_pos']
    fps = int(pkl_data['fps'])
    
    # Ensure numpy arrays
    if isinstance(root_pos, torch.Tensor):
        root_pos = root_pos.numpy()
    if isinstance(root_rot, torch.Tensor):
        root_rot = root_rot.numpy()
    if isinstance(dof_pos, torch.Tensor):
        dof_pos = dof_pos.numpy()
    
    # Convert quaternion from (xyzw) to (wxyz) format
    root_quat_wxyz = convert_quaternion_xyzw_to_wxyz(root_rot)
    
    # Build qpos: [root_pos(3), root_quat_wxyz(4), dof_pos(29)] = (T, 36)
    qpos = np.concatenate([root_pos, root_quat_wxyz, dof_pos], axis=-1)
    qpos = torch.from_numpy(qpos).to(device=device, dtype=dtype)
    
    dof_pos_tensor = torch.from_numpy(dof_pos).to(device=device, dtype=dtype)
    
    # Perform forward kinematics
    motion = fk_batch_mjcf_with_velocities(
        kinematic_info=kinematic_info,
        qpos=qpos,
        fps=fps,
        compute_velocities=True,
    )
    
    motion.dof_pos = dof_pos_tensor
    motion.dof_vel = compute_dof_velocity(dof_pos_tensor, fps)
    
    # Compute contact labels
    motion.rigid_body_contacts = compute_contact_labels_from_pos_and_vel(
        positions=motion.rigid_body_pos,
        velocity=motion.rigid_body_vel,
        vel_thres=0.15,
        height_thresh=0.05,
    ).to(torch.bool)
    
    return motion


def main():
    parser = argparse.ArgumentParser(
        description="Convert a single pkl motion file to ProtoMotions .pt format"
    )
    parser.add_argument(
        "--pkl-path",
        type=str,
        required=True,
        help="Path to input pkl file",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Path for output .pt file",
    )
    parser.add_argument(
        "--humanoid-type",
        type=str,
        default="g1",
        choices=["g1", "h1_2"],
        help="Humanoid type (default: g1)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to use (default: cpu)",
    )
    
    args = parser.parse_args()
    
    pkl_path = Path(args.pkl_path)
    output_path = Path(args.output_path)
    
    # Validate input
    if not pkl_path.exists():
        raise FileNotFoundError(f"Input file not found: {pkl_path}")
    
    # Make sure output ends with .pt
    if output_path.suffix != ".pt":
        output_path = output_path.with_suffix(".pt")
    
    device = torch.device(args.device)
    dtype = torch.float32
    
    # Select MJCF file based on robot type
    mjcf_path_map = {
        "g1": "protomotions/data/assets/mjcf/g1_bm.xml",
        "h1_2": "protomotions/data/assets/mjcf/h1_2.xml",
    }
    mjcf_path = mjcf_path_map[args.humanoid_type]
    
    print(f"Loading kinematic info from: {mjcf_path}")
    kinematic_info = extract_kinematic_info(mjcf_path)
    print(f"Kinematic info: {kinematic_info.num_bodies} bodies, {kinematic_info.nq} DOFs")
    
    # Load pkl file (with numpy version compatibility)
    print(f"Loading pkl file: {pkl_path}")
    pkl_data = load_pkl_compatible(pkl_path)
    
    print(f"PKL data keys: {pkl_data.keys()}")
    print(f"FPS: {pkl_data['fps']}")
    print(f"root_pos shape: {pkl_data.get('root_pos', pkl_data.get('root_trans')).shape}")
    print(f"root_rot shape: {pkl_data.get('root_rot', pkl_data.get('root_ori')).shape}")
    print(f"dof_pos shape: {pkl_data['dof_pos'].shape}")
    
    # Convert to motion
    print("\nConverting to ProtoMotions format...")
    with torch.no_grad():
        motion = convert_pkl_to_motion(
            pkl_data=pkl_data,
            kinematic_info=kinematic_info,
            device=device,
            dtype=dtype,
        )
    
    # Save as .motion file first (intermediate)
    motion_file = output_path.with_suffix(".motion")
    motion_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(motion.to_dict(), str(motion_file))
    print(f"Saved intermediate .motion file: {motion_file}")
    
    # Create MotionLib and package to .pt file
    print("\nPackaging to .pt MotionLib file...")
    motion_lib_config = MotionLibConfig(
        motion_file=str(motion_file),
        world_size=1,
        get_motion_state_use_blend=True,
    )
    motion_lib = MotionLib(config=motion_lib_config, device=str(device))
    
    # Save to packaged .pt file
    motion_lib.save_to_file(output_path)
    print(f"\nDone! Output saved to: {output_path}")
    
    # Print motion info
    print(f"\nMotion info:")
    print(f"  - Number of frames: {motion_lib.motion_num_frames.sum().item()}")
    print(f"  - Motion length: {motion_lib.motion_lengths.item():.2f}s")
    print(f"  - FPS: {1.0 / motion_lib.motion_dt.item():.1f}")


if __name__ == "__main__":
    main()

