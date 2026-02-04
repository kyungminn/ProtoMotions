"""Visualize inference results alongside original PHUMA motion data.

This script compares the original PHUMA motion with the inference output from
the trained policy, similar to visualize_phuma.py but designed for inference output.

Usage:
    python visualize_inference.py \
        --orig-npy ./inference_output/subject1_orig.npy \
        --inference-motion ./inference_output/subject1_inference.motion \
        --output-video ./videos/comparison.mp4 \
        --robot g1 \
        --ref-motion ./path/to/reference.motion  # Optional: reference motion as ghost
"""

import numpy as np
import os
import mujoco
from tqdm import tqdm
import imageio
import torch
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import argparse


ROOT_POS = np.array([0.0000, 0.0000, 1.2000])
ROOT_ORI = np.array([0.0000, 0.0000, 0.0000, 1.0000])


def set_qpos_init(root_pos=ROOT_POS, root_ori=ROOT_ORI, dof_pos=None):
    """Set initial qpos from root position, orientation and dof positions."""
    qpos = np.zeros(len(dof_pos) + 7)
    qpos[0:3] = root_pos
    qpos[3:7] = root_ori[..., [3, 0, 1, 2]]  # xyzw to wxyz
    qpos[7:] = np.array(dof_pos)
    return qpos

def set_qpos(root_pos=ROOT_POS, root_ori=ROOT_ORI, dof_pos=None):
    """Set qpos from root position, orientation and dof positions."""
    qpos = np.zeros(len(dof_pos) + 7)
    qpos[0:3] = root_pos
    qpos[3:7] = root_ori[..., [3, 0, 1, 2]]  # xyzw to wxyz
    qpos[7:] = dof_pos
    return qpos


def quat_slerp(q1, q2, t):
    """
    Spherical linear interpolation (SLERP) for quaternions.
    
    Args:
        q1: First quaternion [w, x, y, z] or [x, y, z, w]
        q2: Second quaternion [w, x, y, z] or [x, y, z, w]
        t: Interpolation parameter [0, 1]
    
    Returns:
        Interpolated quaternion
    """
    # Normalize quaternions
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)
    
    # Compute dot product
    dot = np.dot(q1, q2)
    
    # If dot product is negative, negate one quaternion for shortest path
    if dot < 0.0:
        q2 = -q2
        dot = -dot
    
    # If quaternions are very close, use linear interpolation
    if dot > 0.9995:
        result = q1 + t * (q2 - q1)
        return result / np.linalg.norm(result)
    
    # Calculate angle
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta = np.sin(theta)
    
    # SLERP formula
    w1 = np.sin((1 - t) * theta) / sin_theta
    w2 = np.sin(t * theta) / sin_theta
    result = w1 * q1 + w2 * q2
    
    return result / np.linalg.norm(result)


def resample_motion(motion_data, target_fps, original_fps):
    """
    Resample motion data to match target fps using linear interpolation for positions/angles
    and SLERP for quaternions.
    
    Args:
        motion_data: dict with 'root_trans', 'root_ori', 'dof_pos'
        target_fps: Target frames per second
        original_fps: Original frames per second
    
    Returns:
        Resampled motion data dict
    """
    if original_fps == target_fps:
        return motion_data
    
    num_original_frames = len(motion_data['dof_pos'])
    original_time = np.arange(num_original_frames) / original_fps
    duration = original_time[-1]
    num_target_frames = int(duration * target_fps)
    target_time = np.linspace(0, duration, num_target_frames)
    
    resampled = {}
    
    # Resample root_trans (linear interpolation)
    root_trans = motion_data['root_trans']
    resampled_root_trans = np.zeros((num_target_frames, root_trans.shape[1]), dtype=root_trans.dtype)
    for dim in range(root_trans.shape[1]):
        resampled_root_trans[:, dim] = np.interp(target_time, original_time, root_trans[:, dim])
    resampled['root_trans'] = resampled_root_trans
    
    # Resample root_ori (SLERP for quaternions)
    root_ori = motion_data['root_ori']  # [x, y, z, w] format
    resampled_root_ori = np.zeros((num_target_frames, 4), dtype=root_ori.dtype)
    for i, t in enumerate(target_time):
        # Find surrounding frames
        idx = np.searchsorted(original_time, t)
        if idx == 0:
            resampled_root_ori[i] = root_ori[0]
        elif idx >= num_original_frames:
            resampled_root_ori[i] = root_ori[-1]
        else:
            # Interpolate between idx-1 and idx
            t_local = (t - original_time[idx-1]) / (original_time[idx] - original_time[idx-1])
            # Convert to [w, x, y, z] for slerp (assuming input is [x, y, z, w])
            q1 = root_ori[idx-1][[3, 0, 1, 2]]  # [w, x, y, z]
            q2 = root_ori[idx][[3, 0, 1, 2]]    # [w, x, y, z]
            q_interp = quat_slerp(q1, q2, t_local)
            resampled_root_ori[i] = q_interp[[1, 2, 3, 0]]  # Back to [x, y, z, w]
    resampled['root_ori'] = resampled_root_ori
    
    # Resample dof_pos (linear interpolation)
    dof_pos = motion_data['dof_pos']
    resampled_dof_pos = np.zeros((num_target_frames, dof_pos.shape[1]), dtype=dof_pos.dtype)
    for dim in range(dof_pos.shape[1]):
        resampled_dof_pos[:, dim] = np.interp(target_time, original_time, dof_pos[:, dim])
    resampled['dof_pos'] = resampled_dof_pos
    
    resampled['fps'] = target_fps
    return resampled


def main():
    parser = argparse.ArgumentParser(description="Visualize inference results")
    parser.add_argument("--orig-npy", type=str, required=True, 
                       help="Path to original PHUMA .npy file")
    parser.add_argument("--inference-motion", type=str, required=True,
                       help="Path to inference .motion file")
    parser.add_argument("--output-video", type=str, default="./videos/inference_comparison.mp4",
                       help="Output video path")
    parser.add_argument("--robot", type=str, default="g1", 
                       help="Robot type (g1, h1_2)")
    parser.add_argument("--ref-motion", type=str, default=None,
                       help="Path to reference motion file (.motion or .npy) for ghost rendering (optional)")
    parser.add_argument("--ghost-alpha", type=float, default=0.45,
                       help="Alpha transparency for ghost/reference motion (0.0-1.0)")
    parser.add_argument("--ref-fps", type=int, default=None,
                       help="Reference motion fps (Hz). If not specified, will try to detect from data")
    parser.add_argument("--inference-fps", type=int, default=None,
                       help="Inference motion fps (Hz). If not specified, will try to detect from data or use 50")
    parser.add_argument("--orig-fps", type=int, default=None,
                       help="Original motion fps (Hz). If not specified, will try to detect from data or use 30")
    parser.add_argument("--output-fps", type=int, default=30,
                       help="Output video fps (default: 30)")
    args = parser.parse_args()

    # Load data
    print(f"Loading original PHUMA data from: {args.orig_npy}")
    orig_motion_data = np.load(args.orig_npy, allow_pickle=True).item()
    
    print(f"Loading inference data from: {args.inference_motion}")
    inference_motion_data = torch.load(args.inference_motion, weights_only=False)

    # Scene files
    orig_scene_file = f'protomotions/data/assets/mjcf/scene_{args.robot}.xml'
    inference_scene_file = f'protomotions/data/assets/mjcf/scene_{args.robot}.xml'

    # If scene file doesn't exist, use the base one
    if not os.path.exists(inference_scene_file):
        inference_scene_file = orig_scene_file

    render_image_shape = (480, 640)

    # Prepare output directory
    output_dir = os.path.dirname(args.output_video)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    def to_numpy(x):
        return x.numpy() if isinstance(x, torch.Tensor) else x

    # Get fps values
    orig_fps = args.orig_fps if args.orig_fps else orig_motion_data.get('fps', 30)
    inference_fps = args.inference_fps if args.inference_fps else inference_motion_data.get('fps', 50)
    output_fps = args.output_fps
    
    print(f"Original motion fps: {orig_fps}")
    print(f"Inference motion fps: {inference_fps}")
    print(f"Output video fps: {output_fps}")

    # Extract original motion data
    orig_dof_pos = np.array(orig_motion_data['dof_pos'], dtype=np.float64)
    orig_root_pos = np.array(orig_motion_data['root_trans'].copy(), dtype=np.float64)
    initial_orig_root_pos = orig_root_pos[0, :2].copy()
    orig_root_pos[:, :2] -= initial_orig_root_pos
    orig_root_ori = np.array(orig_motion_data['root_ori'], dtype=np.float64)

    # Extract inference motion data
    inference_dof_pos = np.array(to_numpy(inference_motion_data['dof_pos']), dtype=np.float64)
    inference_rigid_body = np.array(to_numpy(inference_motion_data['rigid_body_pos']), dtype=np.float64)
    inference_rigid_body_rot = np.array(to_numpy(inference_motion_data['rigid_body_rot']), dtype=np.float64)
    
    # Get root from rigid body
    inference_root_pos = inference_rigid_body[:, 0, :].copy()
    inference_root_ori = inference_rigid_body_rot[:, 0, :].copy()
    initial_inference_root_pos = inference_root_pos[0, :2].copy()
    inference_root_pos[:, :2] -= initial_inference_root_pos

    # Resample all motions to output_fps
    if orig_fps != output_fps:
        print(f"Resampling original motion from {orig_fps} fps to {output_fps} fps...")
        orig_motion_dict = {
            'root_trans': orig_root_pos,
            'root_ori': orig_root_ori,
            'dof_pos': orig_dof_pos,
        }
        orig_resampled = resample_motion(orig_motion_dict, output_fps, orig_fps)
        orig_dof_pos = orig_resampled['dof_pos']
        orig_root_pos = orig_resampled['root_trans']
        orig_root_ori = orig_resampled['root_ori']
    
    if inference_fps != output_fps:
        print(f"Resampling inference motion from {inference_fps} fps to {output_fps} fps...")
        inference_motion_dict = {
            'root_trans': inference_root_pos,
            'root_ori': inference_root_ori,
            'dof_pos': inference_dof_pos,
        }
        inference_resampled = resample_motion(inference_motion_dict, output_fps, inference_fps)
        inference_dof_pos = inference_resampled['dof_pos']
        inference_root_pos = inference_resampled['root_trans']
        inference_root_ori = inference_resampled['root_ori']
        
        # Also resample rigid body data
        original_indices = np.linspace(0, len(inference_rigid_body)-1, len(inference_rigid_body))
        target_indices = np.linspace(0, len(inference_rigid_body)-1, len(inference_dof_pos))
        
        # Interpolate rigid body positions
        resampled_rigid_body = np.zeros((len(inference_dof_pos), inference_rigid_body.shape[1], 3))
        for body_idx in range(inference_rigid_body.shape[1]):
            for dim in range(3):
                resampled_rigid_body[:, body_idx, dim] = np.interp(
                    target_indices, original_indices, inference_rigid_body[:, body_idx, dim]
                )
        inference_rigid_body = resampled_rigid_body
        
        # Interpolate rigid body rotations
        resampled_rigid_body_rot = np.zeros((len(inference_dof_pos), inference_rigid_body_rot.shape[1], 4))
        for body_idx in range(inference_rigid_body_rot.shape[1]):
            for dim in range(4):
                resampled_rigid_body_rot[:, body_idx, dim] = np.interp(
                    target_indices, original_indices, inference_rigid_body_rot[:, body_idx, dim]
                )
        inference_rigid_body_rot = resampled_rigid_body_rot

    # Load reference motion if provided
    has_ref_motion = args.ref_motion is not None
    ref_dof_pos = None
    ref_root_pos = None
    ref_root_ori = None
    
    if has_ref_motion:
        print(f"Loading reference motion from: {args.ref_motion}")
        if args.ref_motion.endswith('.motion'):
            ref_motion_data = torch.load(args.ref_motion, weights_only=False)
            ref_dof_pos = np.array(to_numpy(ref_motion_data['dof_pos']), dtype=np.float64)
            ref_rigid_body = to_numpy(ref_motion_data['rigid_body_pos'])
            ref_rigid_body_rot = to_numpy(ref_motion_data['rigid_body_rot'])
            ref_root_pos = ref_rigid_body[:, 0, :].copy()
            ref_root_ori = ref_rigid_body_rot[:, 0, :].copy()
            ref_root_pos[:, :2] -= initial_inference_root_pos  # Use same initial offset
            ref_fps = ref_motion_data.get('fps', args.ref_fps if args.ref_fps else 30)
        else:
            # Load as npy file
            ref_motion_data = np.load(args.ref_motion, allow_pickle=True).item()
            ref_dof_pos = np.array(ref_motion_data['dof_pos'], dtype=np.float64)
            ref_root_pos = ref_motion_data['root_trans'].copy()
            ref_root_pos[:, :2] -= initial_inference_root_pos
            ref_root_ori = np.array(ref_motion_data['root_ori'], dtype=np.float64)
            ref_fps = ref_motion_data.get('fps', args.ref_fps if args.ref_fps else 30)
        
        print(f"Reference motion: {len(ref_dof_pos)} frames @ {ref_fps} fps")
        
        # Resample reference motion to output_fps
        if ref_fps != output_fps:
            print(f"Resampling reference motion from {ref_fps} fps to {output_fps} fps...")
            ref_motion_dict = {
                'root_trans': ref_root_pos,
                'root_ori': ref_root_ori,
                'dof_pos': ref_dof_pos,
            }
            ref_resampled = resample_motion(ref_motion_dict, output_fps, ref_fps)
            ref_dof_pos = ref_resampled['dof_pos']
            ref_root_pos = ref_resampled['root_trans']
            ref_root_ori = ref_resampled['root_ori']

    # Use minimum frames
    num_frames = min(len(orig_dof_pos), len(inference_dof_pos))
    if has_ref_motion:
        num_frames = min(num_frames, len(ref_dof_pos))
    num_bodies = inference_rigid_body.shape[1]

    print(f"\n=== FPS Synchronization Complete ===")
    print(f"Output FPS: {output_fps}")
    print(f"Original motion: {len(orig_dof_pos)} frames (after resampling)")
    print(f"Inference motion: {len(inference_dof_pos)} frames (after resampling)")
    if has_ref_motion:
        print(f"Reference motion: {len(ref_dof_pos)} frames (after resampling)")
    print(f"Rendering {num_frames} frames at {output_fps} fps...")
    print(f"Video duration: {num_frames / output_fps:.2f} seconds\n")

    # Load MuJoCo models
    print(f"Loading scene file: {orig_scene_file}")
    if not os.path.exists(orig_scene_file):
        raise FileNotFoundError(f"Scene file not found: {orig_scene_file}")
    
    orig_model = mujoco.MjModel.from_xml_path(orig_scene_file)
    orig_data = mujoco.MjData(orig_model)
    print(f"Original model: {orig_model.nq} DOFs, {orig_model.nbody} bodies")
    orig_data.qpos = set_qpos_init(dof_pos=orig_dof_pos[0])
    mujoco.mj_forward(orig_model, orig_data)
    mujoco.mj_resetData(orig_model, orig_data)

    print(f"Loading scene file: {inference_scene_file}")
    if not os.path.exists(inference_scene_file):
        raise FileNotFoundError(f"Scene file not found: {inference_scene_file}")
    
    inference_model = mujoco.MjModel.from_xml_path(inference_scene_file)
    inference_data = mujoco.MjData(inference_model)
    print(f"Inference model: {inference_model.nq} DOFs, {inference_model.nbody} bodies")
    inference_data.qpos = set_qpos_init(dof_pos=inference_dof_pos[0])
    mujoco.mj_forward(inference_model, inference_data)
    mujoco.mj_resetData(inference_model, inference_data)

    # Setup ghost model if reference motion is provided
    ghost_model = None
    ghost_data = None
    if has_ref_motion:
        ghost_model = mujoco.MjModel.from_xml_path(inference_scene_file)
        ghost_data = mujoco.MjData(ghost_model)
        ghost_data.qpos = set_qpos_init(dof_pos=ref_dof_pos[0])
        mujoco.mj_resetData(ghost_model, ghost_data)
        
        # Set ghost transparency
        for i in range(ghost_model.ngeom):
            ghost_model.geom_rgba[i, 3] = args.ghost_alpha

    scene_option = mujoco.MjvOption()
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = False

    def make_camera():
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = 0
        cam.distance = 2.2
        cam.elevation = -20.0
        cam.azimuth = -140.0
        return cam

    orig_camera = make_camera()
    inference_camera = make_camera()
    ghost_camera = make_camera() if has_ref_motion else None

    orig_frames = []
    inference_frames = []
    rigid_frames = []

    # Pre-compute axis limits for rigid body scatter plot
    all_positions = inference_rigid_body[:num_frames].reshape(-1, 3)
    x_min, x_max = all_positions[:, 0].min() - 0.2, all_positions[:, 0].max() + 0.2
    y_min, y_max = all_positions[:, 1].min() - 0.2, all_positions[:, 1].max() + 0.2
    z_min, z_max = all_positions[:, 2].min() - 0.2, all_positions[:, 2].max() + 0.2

    if has_ref_motion:
        # Render with ghost/reference motion
        with mujoco.Renderer(orig_model, render_image_shape[0], render_image_shape[1]) as orig_renderer:
            with mujoco.Renderer(inference_model, render_image_shape[0], render_image_shape[1]) as inference_renderer:
                with mujoco.Renderer(ghost_model, render_image_shape[0], render_image_shape[1]) as ghost_renderer:
                    for i in tqdm(range(num_frames), desc="Rendering frames"):
                        # Update and render original model
                        orig_data.qpos = set_qpos(
                            root_pos=orig_root_pos[i], 
                            root_ori=orig_root_ori[i], 
                            dof_pos=orig_dof_pos[i]
                        )
                        mujoco.mj_forward(orig_model, orig_data)
                        orig_renderer.update_scene(orig_data, camera=orig_camera, scene_option=scene_option)
                        orig_pixels = orig_renderer.render()
                        
                        # Debug: Check if pixels are valid
                        if i < 3:
                            print(f"Frame {i}: Original qpos[:3]: {orig_data.qpos[:3]}, robot body 1 pos: {orig_data.xpos[1]}")

                        # Update and render inference model
                        inference_data.qpos = set_qpos(
                            root_pos=inference_root_pos[i], 
                            root_ori=inference_root_ori[i], 
                            dof_pos=inference_dof_pos[i]
                        )
                        mujoco.mj_forward(inference_model, inference_data)
                        inference_renderer.update_scene(inference_data, camera=inference_camera, scene_option=scene_option)
                        inference_pixels = inference_renderer.render()
                        
                        # Debug: Check if pixels are valid
                        if i < 3:
                            print(f"Frame {i}: Inference qpos[:3]: {inference_data.qpos[:3]}, robot body 1 pos: {inference_data.xpos[1]}")
                        
                        # Update and render ghost model
                        ghost_data.qpos = set_qpos(
                            root_pos=ref_root_pos[i], 
                            root_ori=ref_root_ori[i], 
                            dof_pos=ref_dof_pos[i]
                        )
                        mujoco.mj_forward(ghost_model, ghost_data)
                        ghost_renderer.update_scene(ghost_data, camera=ghost_camera, scene_option=scene_option)
                        ghost_pixels = ghost_renderer.render()
                        
                        # Combine inference and ghost pixels
                        combined_pixels = (1 - args.ghost_alpha) * inference_pixels.astype(np.float32) + args.ghost_alpha * ghost_pixels.astype(np.float32)
                        inference_pixels = combined_pixels.astype(np.uint8)

                        # Create 3D scatter plot for rigid body positions
                        fig = plt.figure(figsize=(6.4, 4.8), dpi=100)
                        ax = fig.add_subplot(111, projection='3d')

                        positions = inference_rigid_body[i]
                        colors = plt.cm.rainbow(np.linspace(0, 1, num_bodies))
                        ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
                                  c=colors, s=50, alpha=0.8)

                        ax.set_xlim(x_min, x_max)
                        ax.set_ylim(y_min, y_max)
                        ax.set_zlim(z_min, z_max)
                        ax.set_xlabel('X')
                        ax.set_ylabel('Y')
                        ax.set_zlabel('Z')
                        ax.set_title(f'Rigid Body Positions (Frame {i+1}/{num_frames})')
                        ax.view_init(elev=20, azim=40)

                        fig.canvas.draw()
                        buf = fig.canvas.buffer_rgba()
                        rigid_pixels = np.asarray(buf)[:, :, :3]
                        plt.close(fig)

                        # Resize to match render_image_shape
                        rigid_pil = Image.fromarray(rigid_pixels)
                        rigid_pil = rigid_pil.resize((render_image_shape[1], render_image_shape[0]), Image.LANCZOS)
                        rigid_pixels = np.array(rigid_pil)

                        orig_frames.append(orig_pixels)
                        inference_frames.append(inference_pixels)
                        rigid_frames.append(rigid_pixels)
    else:
        # Render without ghost
        with mujoco.Renderer(orig_model, render_image_shape[0], render_image_shape[1]) as orig_renderer:
            with mujoco.Renderer(inference_model, render_image_shape[0], render_image_shape[1]) as inference_renderer:
                for i in tqdm(range(num_frames), desc="Rendering frames"):
                    # Update and render original model
                    orig_data.qpos = set_qpos(
                        root_pos=orig_root_pos[i], 
                        root_ori=orig_root_ori[i], 
                        dof_pos=orig_dof_pos[i]
                    )
                    mujoco.mj_forward(orig_model, orig_data)
                    orig_renderer.update_scene(orig_data, camera=orig_camera, scene_option=scene_option)
                    orig_pixels = orig_renderer.render()
                    
                    # Debug: Check if pixels are valid
                    if i < 3:
                        print(f"Frame {i}: Original qpos[:3]: {orig_data.qpos[:3]}, robot body 1 pos: {orig_data.xpos[1]}")

                    # Update and render inference model
                    inference_data.qpos = set_qpos(
                        root_pos=inference_root_pos[i], 
                        root_ori=inference_root_ori[i], 
                        dof_pos=inference_dof_pos[i]
                    )
                    mujoco.mj_forward(inference_model, inference_data)
                    inference_renderer.update_scene(inference_data, camera=inference_camera, scene_option=scene_option)
                    inference_pixels = inference_renderer.render()
                    
                    # Debug: Check if pixels are valid
                    if i < 3:
                        print(f"Frame {i}: Inference qpos[:3]: {inference_data.qpos[:3]}, robot body 1 pos: {inference_data.xpos[1]}")

                    # Create 3D scatter plot for rigid body positions
                    fig = plt.figure(figsize=(6.4, 4.8), dpi=100)
                    ax = fig.add_subplot(111, projection='3d')

                    positions = inference_rigid_body[i]
                    colors = plt.cm.rainbow(np.linspace(0, 1, num_bodies))
                    ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
                              c=colors, s=50, alpha=0.8)

                    ax.set_xlim(x_min, x_max)
                    ax.set_ylim(y_min, y_max)
                    ax.set_zlim(z_min, z_max)
                    ax.set_xlabel('X')
                    ax.set_ylabel('Y')
                    ax.set_zlabel('Z')
                    ax.set_title(f'Rigid Body Positions (Frame {i+1}/{num_frames})')
                    ax.view_init(elev=20, azim=40)

                    fig.canvas.draw()
                    buf = fig.canvas.buffer_rgba()
                    rigid_pixels = np.asarray(buf)[:, :, :3]
                    plt.close(fig)

                    # Resize to match render_image_shape
                    rigid_pil = Image.fromarray(rigid_pixels)
                    rigid_pil = rigid_pil.resize((render_image_shape[1], render_image_shape[0]), Image.LANCZOS)
                    rigid_pixels = np.array(rigid_pil)

                    orig_frames.append(orig_pixels)
                    inference_frames.append(inference_pixels)
                    rigid_frames.append(rigid_pixels)

    # Combine frames
    combined_frames = []
    for orig_frame, inference_frame, rigid_frame in zip(orig_frames, inference_frames, rigid_frames):
        if orig_frame.dtype != np.uint8:
            orig_frame = orig_frame.astype(np.uint8)
        if inference_frame.dtype != np.uint8:
            inference_frame = inference_frame.astype(np.uint8)
        if rigid_frame.dtype != np.uint8:
            rigid_frame = rigid_frame.astype(np.uint8)

        # Concatenate horizontally
        combined = np.concatenate([orig_frame, inference_frame, rigid_frame], axis=1)

        # Add labels
        pil_image = Image.fromarray(combined)
        draw = ImageDraw.Draw(pil_image)

        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        except:
            font = ImageFont.load_default()

        frame_width = orig_frame.shape[1]
        label_y = combined.shape[0] - 40
        draw.text((20, label_y), "(a) original", fill=(0, 0, 0), font=font)
        inference_label = "(b) inference" + (" + ref (ghost)" if has_ref_motion else "")
        draw.text((frame_width + 20, label_y), inference_label, fill=(0, 0, 0), font=font)
        draw.text((frame_width * 2 + 20, label_y), "(c) rigid_body", fill=(0, 0, 0), font=font)

        combined_with_labels = np.array(pil_image)
        combined_frames.append(combined_with_labels)

    # Save video
    print(f"Saving video to: {args.output_video} at {output_fps} fps")
    writer = imageio.get_writer(args.output_video, format='FFMPEG', fps=output_fps, 
                                 codec='libx264', pixelformat='yuv420p')
    for frame in combined_frames:
        writer.append_data(frame)
    writer.close()

    print("Done!")


if __name__ == "__main__":
    main()
