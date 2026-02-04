#!/usr/bin/env python3
"""
Convert motion file (pkl/joblib with non-standard structure) to ProtoMotions .pt format.

Handles input formats such as walk_45cms_grounded_motion.pkl:
  - Joblib with single-key wrapper: {"walk_45cms_grounded": {"root_trans_offset", "root_rot", "dof"}}
  - Key names: root_trans_offset (not root_pos), dof (not dof_pos), root_rot
  - Tries pickle, joblib, torch, npz in order

Usage:
    python convert_grounded_motion_to_pt.py \\
        --input-path walk_45cms_grounded_motion.pkl \\
        --output-path data/motions/walk_45cms_grounded.pt \\
        --humanoid-type g1 \\
        --input-fps 30
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

try:
    import joblib
except ImportError:
    joblib = None


class NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "numpy._core":
            module = "numpy.core"
        elif module == "numpy._core.multiarray":
            module = "numpy.core.multiarray"
        return super().find_class(module, name)


def _load_pickle(filepath):
    with open(filepath, "rb") as f:
        return NumpyCompatUnpickler(f).load()


def _load_joblib(filepath):
    if joblib is None:
        raise ImportError("joblib is required. pip install joblib")
    return joblib.load(filepath)


def _load_torch(filepath):
    return torch.load(filepath, map_location="cpu", weights_only=False)


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.cpu().numpy()
    if hasattr(x, "array"):  # joblib NumpyArrayWrapper
        return np.asarray(x.array, dtype=np.float64)
    if isinstance(x, np.ndarray):
        return np.asarray(x, dtype=np.float64)
    return np.asarray(x, dtype=np.float64)


def _normalize_grounded_motion_dict(data: dict, input_fps: int) -> dict:
    """
    Normalize motion dict from grounded-style keys to standard keys.
    Handles: root_trans_offset -> root_pos, dof -> dof_pos, root_rot (wxyz or xyzw).
    """
    def get(*key_candidates, default=None):
        for k in key_candidates:
            if k in data:
                return data[k]
        return default

    root_pos = get("root_pos", "root_trans_offset", "root_trans", "root_position", "position")
    if root_pos is None:
        raise KeyError("No root position key found (tried root_pos, root_trans_offset, root_trans, ...)")

    root_pos = _to_numpy(root_pos)
    if root_pos.ndim == 1:
        root_pos = root_pos.reshape(-1, 3)
    T = root_pos.shape[0]

    root_rot = get("root_rot", "root_quat", "rotation", "quat")
    if root_rot is None:
        root_rot = np.tile([0, 0, 0, 1], (T, 1)).astype(np.float64)
    else:
        root_rot = _to_numpy(root_rot)
        if root_rot.ndim == 1:
            root_rot = root_rot.reshape(-1, 4)
        # If wxyz (first elem ~1 for identity), convert to xyzw
        if root_rot.shape[1] == 4 and np.abs(root_rot[:, 0]).mean() > 0.9:
            wxyz = root_rot
            root_rot = np.column_stack([wxyz[:, 1], wxyz[:, 2], wxyz[:, 3], wxyz[:, 0]])

    dof_pos = get("dof_pos", "dof", "joint_pos", "qpos", "joint_positions")
    if dof_pos is None:
        raise KeyError("No DOF/joint key found (tried dof_pos, dof, joint_pos, ...)")

    dof_pos = _to_numpy(dof_pos)
    if dof_pos.ndim == 1:
        dof_pos = dof_pos.reshape(-1, dof_pos.size)

    fps = get("fps", "frame_rate", "rate")
    if fps is not None:
        fps = int(np.asarray(fps).item()) if hasattr(fps, "item") else int(fps)
    else:
        fps = input_fps

    return {
        "root_pos": root_pos,
        "root_rot": root_rot,
        "dof_pos": dof_pos,
        "fps": fps,
    }


def load_motion_file(filepath: str, input_fps: int = 30) -> dict:
    """
    Load motion from file. Tries pickle, joblib, torch in order.
    Unwraps single-key dict (e.g. {"walk_45cms_grounded": <motion>}) and normalizes keys.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    with open(filepath, "rb") as f:
        header = f.read(16)
    if len(header) >= 2:
        print(f"  File header (hex): {header[:8].hex()}")

    errors = []

    # 1. Try joblib first (walk_45cms_grounded_motion.pkl and similar are joblib format)
    if joblib is not None:
        try:
            data = _load_joblib(filepath)
            if isinstance(data, dict) and len(data) == 1:
                data = next(iter(data.values()))
            if isinstance(data, dict):
                return _normalize_grounded_motion_dict(data, input_fps)
            errors.append(f"joblib: loaded but not a motion dict (type={type(data).__name__})")
        except Exception as e:
            errors.append(f"joblib: {e}")
    else:
        errors.append("joblib: not installed (pip install joblib)")

    # 2. Try standard pickle
    try:
        data = _load_pickle(filepath)
        if isinstance(data, dict) and len(data) == 1:
            data = next(iter(data.values()))
        if isinstance(data, dict):
            return _normalize_grounded_motion_dict(data, input_fps)
        errors.append("pickle: loaded but not a motion dict")
    except Exception as e:
        err_str = str(e)
        if "joblib" in err_str.lower():
            errors.append(
                f"pickle: {e} (file may be joblib format — install joblib: pip install joblib)"
            )
        else:
            errors.append(f"pickle: {e}")

    # 3. Try torch.load
    try:
        data = _load_torch(filepath)
        if isinstance(data, dict) and len(data) == 1:
            data = next(iter(data.values()))
        if isinstance(data, dict):
            return _normalize_grounded_motion_dict(data, input_fps)
        errors.append("torch: loaded but not a motion dict")
    except Exception as e:
        errors.append(f"torch: {e}")

    raise ValueError(
        f"Could not load motion from {filepath}. Tried:\n  " + "\n  ".join(errors)
        + "\n\nFor joblib-format .pkl files (e.g. walk_45cms_grounded_motion.pkl), install joblib: pip install joblib"
    )


# --- Reuse conversion and FK from convert_single_pkl_to_pt ---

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
    body_vel_magnitude = torch.linalg.norm(velocity, dim=-1)
    body_heights = positions[:, :, 2]
    contacts = torch.logical_and(
        body_vel_magnitude < vel_thres,
        body_heights < height_thresh,
    ).to(positions.dtype)
    return contacts


def convert_quaternion_xyzw_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
    return np.concatenate([quat_xyzw[:, 3:4], quat_xyzw[:, :3]], axis=-1)


def compute_dof_velocity(dof_pos: torch.Tensor, fps: int) -> torch.Tensor:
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


def convert_normalized_motion_to_motion(
    motion_data: dict,
    kinematic_info,
    device: torch.device,
    dtype: torch.dtype,
):
    """Convert normalized motion dict (root_pos, root_rot xyzw, dof_pos, fps) to ProtoMotions motion."""
    root_pos = motion_data["root_pos"]
    root_rot = motion_data["root_rot"]
    dof_pos = motion_data["dof_pos"]
    fps = int(motion_data["fps"])

    root_quat_wxyz = convert_quaternion_xyzw_to_wxyz(root_rot)
    qpos = np.concatenate([root_pos, root_quat_wxyz, dof_pos], axis=-1)
    qpos = torch.from_numpy(qpos).to(device=device, dtype=dtype)
    dof_pos_tensor = torch.from_numpy(dof_pos).to(device=device, dtype=dtype)

    motion = fk_batch_mjcf_with_velocities(
        kinematic_info=kinematic_info,
        qpos=qpos,
        fps=fps,
        compute_velocities=True,
    )
    motion.dof_pos = dof_pos_tensor
    motion.dof_vel = compute_dof_velocity(dof_pos_tensor, fps)
    motion.rigid_body_contacts = compute_contact_labels_from_pos_and_vel(
        positions=motion.rigid_body_pos,
        velocity=motion.rigid_body_vel,
        vel_thres=0.15,
        height_thresh=0.05,
    ).to(torch.bool)
    return motion


def main():
    parser = argparse.ArgumentParser(
        description="Convert grounded-style motion file (pkl/joblib) to ProtoMotions .pt format"
    )
    parser.add_argument("--input-path", type=str, required=True, help="Input motion file (.pkl, etc.)")
    parser.add_argument("--output-path", type=str, required=True, help="Output .pt file path")
    parser.add_argument(
        "--humanoid-type",
        type=str,
        default="g1",
        choices=["g1", "h1_2"],
        help="Humanoid type (default: g1)",
    )
    parser.add_argument(
        "--input-fps",
        type=int,
        default=30,
        help="FPS if not present in file (default: 30)",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Device (default: cpu)")
    args = parser.parse_args()

    input_path = Path(args.input_path)
    output_path = Path(args.output_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if output_path.suffix != ".pt":
        output_path = output_path.with_suffix(".pt")

    device = torch.device(args.device)
    dtype = torch.float32

    mjcf_path_map = {
        "g1": "protomotions/data/assets/mjcf/g1_bm.xml",
        "h1_2": "protomotions/data/assets/mjcf/h1_2.xml",
    }
    mjcf_path = mjcf_path_map[args.humanoid_type]

    print(f"Loading kinematic info from: {mjcf_path}")
    kinematic_info = extract_kinematic_info(mjcf_path)
    print(f"Kinematic info: {kinematic_info.num_bodies} bodies, {kinematic_info.nq} DOFs")

    print(f"Loading motion file: {input_path}")
    motion_data = load_motion_file(str(input_path), input_fps=args.input_fps)
    print(f"  root_pos: {motion_data['root_pos'].shape}")
    print(f"  root_rot: {motion_data['root_rot'].shape}")
    print(f"  dof_pos: {motion_data['dof_pos'].shape}")
    print(f"  fps: {motion_data['fps']}")

    print("\nConverting to ProtoMotions format...")
    with torch.no_grad():
        motion = convert_normalized_motion_to_motion(
            motion_data=motion_data,
            kinematic_info=kinematic_info,
            device=device,
            dtype=dtype,
        )

    motion_file = output_path.with_suffix(".motion")
    motion_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(motion.to_dict(), str(motion_file))
    print(f"Saved intermediate .motion file: {motion_file}")

    print("\nPackaging to .pt MotionLib file...")
    motion_lib_config = MotionLibConfig(
        motion_file=str(motion_file),
        world_size=1,
        get_motion_state_use_blend=True,
    )
    motion_lib = MotionLib(config=motion_lib_config, device=str(device))
    motion_lib.save_to_file(output_path)
    print(f"\nDone! Output saved to: {output_path}")
    print(f"\nMotion info:")
    print(f"  - Number of frames: {motion_lib.motion_num_frames.sum().item()}")
    print(f"  - Motion length: {motion_lib.motion_lengths.item():.2f}s")
    print(f"  - FPS: {1.0 / motion_lib.motion_dt.item():.1f}")


if __name__ == "__main__":
    main()
