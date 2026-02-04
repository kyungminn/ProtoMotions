# SPDX-FileCopyrightText: Copyright (c) 2025 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Headless inference script that saves embodiment data for visualization.

This script runs inference on a motion file and saves the resulting robot states
(dof_pos, rigid_body_pos, rigid_body_rot) in a format compatible with visualize_phuma.py.

Usage:
    python inference_and_save.py \
        --checkpoint results/g1_mimic_mlp/last.ckpt \
        --simulator isaacgym \
        --motion-file /path/to/motion.motion \
        --output-dir ./inference_output \
        --phuma-npy /path/to/original.npy  # Optional: for saving original data too
"""


def create_parser():
    """Create and configure the argument parser for inference."""
    parser = argparse.ArgumentParser(
        description="Run inference and save embodiment data for visualization",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to checkpoint file"
    )
    parser.add_argument(
        "--simulator",
        type=str,
        required=True,
        help="Simulator to use (e.g., 'isaacgym', 'isaaclab')",
    )
    parser.add_argument(
        "--motion-file",
        type=str,
        required=True,
        help="Path to motion file (.motion format)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./inference_output",
        help="Directory to save output data",
    )
    parser.add_argument(
        "--phuma-npy",
        type=str,
        default=None,
        help="Path to original PHUMA .npy file (optional, for saving alongside)",
    )
    parser.add_argument(
        "--num-envs", type=int, default=1, help="Number of parallel environments"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum number of steps to run (default: use motion length)",
    )
    parser.add_argument(
        "--overrides",
        nargs="*",
        default=[],
        help="Config overrides in format key=value",
    )

    return parser


# Parse arguments first (argparse is safe, doesn't import torch)
import argparse  # noqa: E402

parser = create_parser()
args, unknown_args = parser.parse_known_args()

# Import simulator before torch - isaacgym/isaaclab must be imported before torch
from protomotions.utils.simulator_imports import import_simulator_before_torch  # noqa: E402

AppLauncher = import_simulator_before_torch(args.simulator)

# Now safe to import everything else including torch
import logging  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from protomotions.utils.hydra_replacement import get_class  # noqa: E402
from protomotions.utils.fabric_config import FabricConfig  # noqa: E402
from lightning.fabric import Fabric  # noqa: E402

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s: %(message)s")
log = logging.getLogger(__name__)


def save_inference_data(
    output_dir: Path,
    motion_name: str,
    dof_pos_list: list,
    rigid_body_pos_list: list,
    rigid_body_rot_list: list,
    root_trans_list: list,
    root_ori_list: list,
    fps: float = 30.0,
    phuma_npy_path: str = None,
):
    """Save inference data in format compatible with visualize_phuma.py.
    
    Saves both .npy (PHUMA format) and .motion (ProtoMotions format) files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Stack all collected frames
    dof_pos = np.stack(dof_pos_list, axis=0)  # (T, num_dofs)
    rigid_body_pos = np.stack(rigid_body_pos_list, axis=0)  # (T, num_bodies, 3)
    rigid_body_rot = np.stack(rigid_body_rot_list, axis=0)  # (T, num_bodies, 4)
    root_trans = np.stack(root_trans_list, axis=0)  # (T, 3)
    root_ori = np.stack(root_ori_list, axis=0)  # (T, 4)
    
    # Save as .npy (PHUMA-like format for visualize_phuma.py)
    inference_data = {
        'dof_pos': dof_pos,
        'root_trans': root_trans,
        'root_ori': root_ori,  # xyzw format
        'fps': fps,
    }
    npy_path = output_dir / f"{motion_name}_inference.npy"
    np.save(npy_path, inference_data)
    log.info(f"Saved inference data (npy) to {npy_path}")
    
    # Save as .motion (ProtoMotions format for visualize_phuma.py)
    motion_data = {
        'dof_pos': torch.from_numpy(dof_pos).float(),
        'rigid_body_pos': torch.from_numpy(rigid_body_pos).float(),
        'rigid_body_rot': torch.from_numpy(rigid_body_rot).float(),
    }
    motion_path = output_dir / f"{motion_name}_inference.motion"
    torch.save(motion_data, motion_path)
    log.info(f"Saved inference data (motion) to {motion_path}")
    
    # Copy original PHUMA npy if provided
    if phuma_npy_path and os.path.exists(phuma_npy_path):
        orig_npy_dest = output_dir / f"{motion_name}_orig.npy"
        shutil.copy(phuma_npy_path, orig_npy_dest)
        log.info(f"Copied original PHUMA npy to {orig_npy_dest}")
    
    return npy_path, motion_path


def run_inference_and_save():
    """Main inference loop that saves embodiment data."""
    global parser, args
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    
    # Get motion name from file
    motion_file = Path(args.motion_file)
    motion_name = motion_file.stem

    # Load frozen configs from resolved_configs.pt
    resolved_configs_path = checkpoint.parent / "resolved_configs_inference.pt"
    assert resolved_configs_path.exists(), f"Could not find resolved configs at {resolved_configs_path}"

    log.info(f"Loading resolved configs from {resolved_configs_path}")
    resolved_configs = torch.load(
        resolved_configs_path, map_location="cpu", weights_only=False
    )

    robot_config = resolved_configs["robot"]
    simulator_config = resolved_configs["simulator"]
    terrain_config = resolved_configs.get("terrain")
    scene_lib_config = resolved_configs["scene_lib"]
    motion_lib_config = resolved_configs["motion_lib"]
    env_config = resolved_configs["env"]
    agent_config = resolved_configs["agent"]

    # Check if we need to switch simulators
    current_simulator = simulator_config._target_.split(".")[-3]

    if args.simulator != current_simulator:
        log.info(f"Switching simulator from '{current_simulator}' to '{args.simulator}'")
        from protomotions.simulator.factory import update_simulator_config_for_test
        simulator_config = update_simulator_config_for_test(
            current_simulator_config=simulator_config,
            new_simulator=args.simulator,
            robot_config=robot_config,
        )

    # Apply backward compatibility fixes
    from protomotions.utils.inference_utils import apply_backward_compatibility_fixes
    apply_backward_compatibility_fixes(robot_config, simulator_config, env_config)

    # Apply CLI runtime overrides
    simulator_config.num_envs = args.num_envs
    motion_lib_config.motion_file = args.motion_file
    simulator_config.headless = True  # Force headless mode

    # Parse and apply general CLI overrides
    from protomotions.utils.config_utils import parse_cli_overrides, apply_config_overrides

    if args.overrides:
        cli_overrides = parse_cli_overrides(args.overrides)
        apply_config_overrides(
            cli_overrides,
            env_config,
            simulator_config,
            robot_config,
            agent_config,
            terrain_config,
            motion_lib_config,
            scene_lib_config,
        )

    # Create fabric config for inference
    fabric_config = FabricConfig(
        devices=1,
        num_nodes=1,
        loggers=[],
        callbacks=[],
    )
    fabric: Fabric = Fabric(**fabric_config.to_dict())
    fabric.launch()

    # Setup IsaacLab simulation_app if using IsaacLab simulator
    simulator_extra_params = {}
    if args.simulator == "isaaclab":
        app_launcher_flags = {"headless": True, "device": str(fabric.device)}
        app_launcher = AppLauncher(app_launcher_flags)
        simulator_extra_params["simulation_app"] = app_launcher.app

    # Create components
    from protomotions.utils.component_builder import build_all_components

    save_dir_for_weights = getattr(env_config, "save_dir", None) if hasattr(env_config, "save_dir") else None
    components = build_all_components(
        terrain_config=terrain_config,
        scene_lib_config=scene_lib_config,
        motion_lib_config=motion_lib_config,
        simulator_config=simulator_config,
        robot_config=robot_config,
        device=fabric.device,
        save_dir=save_dir_for_weights,
        **simulator_extra_params,
    )

    terrain = components["terrain"]
    scene_lib = components["scene_lib"]
    motion_lib = components["motion_lib"]
    simulator = components["simulator"]

    # Create env
    from protomotions.envs.base_env.env import BaseEnv
    EnvClass = get_class(env_config._target_)
    env: BaseEnv = EnvClass(
        config=env_config,
        robot_config=robot_config,
        device=fabric.device,
        terrain=terrain,
        scene_lib=scene_lib,
        motion_lib=motion_lib,
        simulator=simulator,
    )

    # Create agent
    agent_kwargs = {"root_dir": checkpoint.parent}
    from protomotions.agents.base_agent.agent import BaseAgent
    AgentClass = get_class(agent_config._target_)
    agent: BaseAgent = AgentClass(
        config=agent_config, env=env, fabric=fabric, **agent_kwargs
    )

    agent.setup()
    agent.load(args.checkpoint, load_env=False)
    agent.eval()

    # Get motion info
    num_motions = motion_lib.num_motions()
    motion_lengths = motion_lib.get_motion_length(None)
    motion_num_frames = (motion_lengths / env.dt).floor().long()
    
    # Use max_steps if provided, otherwise use motion length
    if args.max_steps is not None:
        max_frames = args.max_steps
        log.info(f"Using user-specified max steps: {max_frames}")
    else:
        max_frames = motion_num_frames.max().item()
        log.info(f"Using motion length: {max_frames} frames")
    
    log.info(f"Running inference on {num_motions} motion(s), max frames: {max_frames}")
    
    # Storage for collected data (only for env 0)
    dof_pos_list = []
    rigid_body_pos_list = []
    rigid_body_rot_list = []
    root_trans_list = []
    root_ori_list = []
    
    # Run inference
    done_indices = None
    step = 0
    
    try:
        while step < max_frames:
            obs, _ = env.reset(done_indices)
            obs = agent.add_agent_info_to_obs(obs)
            obs_td = agent.obs_dict_to_tensordict(obs)

            # Get actor predictions
            model_outs = agent.model(obs_td)
            if "mean_action" in model_outs:
                actions = model_outs["mean_action"]
            else:
                actions = model_outs["action"]

            # Step the environment
            obs, rewards, dones, terminated, extras = env.step(actions)
            
            # Collect robot state (only from env 0)
            robot_state = simulator.get_robot_state()
            
            # Get data from first environment
            dof_pos_list.append(robot_state.dof_pos[0].cpu().numpy())
            rigid_body_pos_list.append(robot_state.rigid_body_pos[0].cpu().numpy())
            rigid_body_rot_list.append(robot_state.rigid_body_rot[0].cpu().numpy())
            root_trans_list.append(robot_state.rigid_body_pos[0, 0].cpu().numpy())
            root_ori_list.append(robot_state.rigid_body_rot[0, 0].cpu().numpy())
            
            done_indices = dones.nonzero(as_tuple=False).squeeze(-1)
            step += 1
            
            if step % 100 == 0:
                log.info(f"Step {step}/{max_frames}")
                
    except KeyboardInterrupt:
        log.info("Inference interrupted by user")
    
    log.info(f"Inference completed. Collected {len(dof_pos_list)} frames")
    
    # Save the collected data
    save_inference_data(
        output_dir=output_dir,
        motion_name=motion_name,
        dof_pos_list=dof_pos_list,
        rigid_body_pos_list=rigid_body_pos_list,
        rigid_body_rot_list=rigid_body_rot_list,
        root_trans_list=root_trans_list,
        root_ori_list=root_ori_list,
        fps=1.0 / env.dt,
        phuma_npy_path=args.phuma_npy,
    )
    
    log.info(f"All data saved to {output_dir}")


if __name__ == "__main__":
    run_inference_and_save()
