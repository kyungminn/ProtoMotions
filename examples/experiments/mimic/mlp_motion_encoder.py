# SPDX-FileCopyrightText: Copyright (c) 2025 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import (
    SimulatorConfig,
    FrictionDomainRandomizationConfig,
    CenterOfMassDomainRandomizationConfig,
    PDGainDomainRandomizationConfig,
    PushRobotsDomainRandomizationConfig,
    DomainRandomizationConfig,
)
from protomotions.envs.mimic.config import MimicEnvConfig
from protomotions.agents.ppo.config import PPOAgentConfig
import argparse


"""
Mimic Environment with Motion Encoder Configuration
====================================================

Full-body motion tracking environment with pose and velocity tracking,
enhanced with a Conv1D motion encoder that encodes future motion targets
and concatenates the motion embedding with actor/critic observations.

This follows the PBHC/teacher architecture where:
- Future motion targets are computed for upcoming timesteps
- A Conv1D encoder processes these targets into a latent embedding
- The embedding is concatenated with actor and critic inputs

Key bodies for local position observations:
- elbow, wrist_yaw, knee, ankle_roll, head (for G1 robot)
"""


def configure_robot_and_simulator(
    robot_cfg: RobotConfig, simulator_cfg: SimulatorConfig, args: argparse.Namespace
):
    """Configure robot and simulator with contact sensors and domain randomization (PBHC style)."""
    robot_cfg.update_fields(
        contact_bodies=["all_left_foot_bodies", "all_right_foot_bodies"]
    )
    
    # Domain randomization configuration (based on PBHC main.yaml)
    simulator_cfg.domain_randomization = DomainRandomizationConfig(
        # PD Gain randomization (PBHC: kp_range [0.9, 1.1], kd_range [0.9, 1.1])
        pd_gain=PDGainDomainRandomizationConfig(
            kp_range=(0.9, 1.1),
            kd_range=(0.9, 1.1),
            dof_names=[".*"],
            dof_indices=None,
        ),
        # Friction randomization (PBHC: friction_range [0.2, 1.2])
        friction=FrictionDomainRandomizationConfig(
            num_buckets=64,
            static_friction_range=(0.2, 1.2),
            dynamic_friction_range=(0.2, 1.2),
            restitution_range=(0.0, 1.0),
            body_names=[".*"],
            body_indices=None,
        ),
        # Center of mass randomization (PBHC: x/y [-0.05, 0.05], z [-0.01, 0.01])
        center_of_mass=CenterOfMassDomainRandomizationConfig(
            com_range={
                "x": (-0.05, 0.05),
                "y": (-0.05, 0.05),
                "z": (-0.01, 0.01),
            },
            body_names=robot_cfg.common_naming_to_robot_body_names["torso_body_name"],
            body_indices=None,
        ),
        # Push robots (PBHC: push_interval_s [5, 10], max_push_vel_xy 0.1)
        push_robots=PushRobotsDomainRandomizationConfig(
            push_interval_s=(5.0, 10.0),
            max_push_vel_xy=0.1,
        ),
    )


def terrain_config(args: argparse.Namespace):
    """Build terrain configuration."""
    from protomotions.components.terrains.config import TerrainConfig

    return TerrainConfig()


def scene_lib_config(args: argparse.Namespace):
    """Build scene library configuration."""
    from protomotions.components.scene_lib import SceneLibConfig

    scene_file = args.scenes_file if hasattr(args, "scenes_file") else None
    return SceneLibConfig(scene_file=scene_file)


def motion_lib_config(args: argparse.Namespace):
    """Build motion library configuration."""
    from protomotions.components.motion_lib import MotionLibConfig

    return MotionLibConfig(motion_file=args.motion_file)


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> MimicEnvConfig:
    """Build environment configuration with future motion observations."""
    from protomotions.envs.mimic.config import (
        MimicEarlyTerminationEntry,
        MimicObsConfig,
        MimicMotionManagerConfig,
    )
    from protomotions.envs.obs.config import (
        FuturePoseType,
        MimicTargetPoseConfig,
        FutureMotionObsConfig,
    )
    from protomotions.envs.base_env.config import RewardComponentConfig
    from protomotions.envs.obs.config import HumanoidObsConfig, ActionHistoryConfig
    from protomotions.envs.utils.rewards import (
        mean_squared_error_exp,
        rotation_error_exp,
        power_consumption_sum,
        norm,
        contact_mismatch_sum,
        impact_force_penalty,
    )

    mimic_early_termination = [
        MimicEarlyTerminationEntry(
            mimic_early_termination_key="max_joint_err",
            mimic_early_termination_thresh=0.5,
            less_than=False,
        )
    ]

    # Unified reward configuration - all components in one dict
    reward_config = {
        # Base rewards
        "action_smoothness": RewardComponentConfig(
            function=norm,
            variables={
                "x": "current_actions - previous_actions",
            },
            weight=-0.02,
        ),
        # Mimic tracking rewards
        "gt_rew": RewardComponentConfig(
            function=mean_squared_error_exp,
            variables={
                "x": "current_state.rigid_body_pos",
                "ref_x": "ref_state.rigid_body_pos",
                "coefficient": "-100.0",
            },
            weight=0.5,
        ),
        "gr_rew": RewardComponentConfig(
            function=rotation_error_exp,
            variables={
                "q": "current_state.rigid_body_rot",
                "ref_q": "ref_state.rigid_body_rot",
                "coefficient": "-5.0",
            },
            weight=0.3,
        ),
        "gv_rew": RewardComponentConfig(
            function=mean_squared_error_exp,
            variables={
                "x": "current_state.rigid_body_vel",
                "ref_x": "ref_state.rigid_body_vel",
                "coefficient": "-0.5",
            },
            weight=0.1,
        ),
        "gav_rew": RewardComponentConfig(
            function=mean_squared_error_exp,
            variables={
                "x": "current_state.rigid_body_ang_vel",
                "ref_x": "ref_state.rigid_body_ang_vel",
                "coefficient": "-0.1",
            },
            weight=0.1,
        ),
        "rh_rew": RewardComponentConfig(
            function=mean_squared_error_exp,
            variables={
                "x": "current_state.rigid_body_pos[:, 0, 2]",  # Root height (z-coord of body 0)
                "ref_x": "ref_state.rigid_body_pos[:, 0, 2]",
                "coefficient": "-100.0",
            },
            weight=0.2,
        ),
        "pow_rew": RewardComponentConfig(
            function=power_consumption_sum,
            variables={
                "dof_forces": "current_state.dof_forces",
                "dof_vel": "current_state.dof_vel",
                "use_torque_squared": "False",
            },
            weight=-1e-5,
            min_value=-0.5,
            zero_during_grace_period=True,
        ),
        "contact_match_rew": RewardComponentConfig(
            function=contact_mismatch_sum,
            variables={
                "sim_contacts": "current_state.rigid_body_contacts",
                "ref_contacts": "ref_state.rigid_body_contacts",
            },
            indices_subset=["all_left_foot_bodies", "all_right_foot_bodies"],
            weight=-0.2,
            zero_during_grace_period=True,
        ),
        "contact_force_change_rew": RewardComponentConfig(
            function=impact_force_penalty,
            variables={
                "current_forces": "current_contact_force_magnitudes",
                "previous_forces": "prev_contact_force_magnitudes",
            },
            indices_subset=["all_left_foot_bodies", "all_right_foot_bodies"],
            weight=-1e-5,
            min_value=-0.5,
            zero_during_grace_period=True,
        ),
    }

    # Get key body names for future motion observations based on robot
    # These are the bodies whose local positions will be included in future motion targets
    key_body_names = _get_key_body_names_for_robot(robot_cfg)

    env_config: MimicEnvConfig = MimicEnvConfig(
        ref_contact_smooth_window=7,
        max_episode_length=1000,
        humanoid_obs=HumanoidObsConfig(
            action_history=ActionHistoryConfig(
                enabled=True,
                num_historical_steps=1,
            ),
        ),
        reward_config=reward_config,
        mimic_early_termination=mimic_early_termination,
        mimic_bootstrap_on_episode_end=True,
        mimic_obs=MimicObsConfig(
            enabled=True,
            mimic_target_pose=MimicTargetPoseConfig(
                enabled=True, type=FuturePoseType.MAX_COORDS, with_velocities=True
            ),
            # Enable future motion observations for motion encoder
            future_motion_obs=FutureMotionObsConfig(
                enabled=True,
                future_num_steps=20,
                future_max_steps=95,
                key_body_names=key_body_names,
            ),
        ),
        motion_manager=MimicMotionManagerConfig(
            init_start_prob=0.2,
            resample_on_reset=True,
        ),
    )

    return env_config


def _get_key_body_names_for_robot(robot_cfg: RobotConfig):
    """Get key body names for future motion observations based on robot type.
    
    Primary key bodies: elbow, wrist_yaw, knee, ankle_roll, head
    Fallback: shoulder_pitch, elbow, wrist_yaw, hip_pitch, knee, ankle_roll
    """
    body_names = robot_cfg.kinematic_info.body_names
    
    # Primary key bodies for G1 robot
    primary_key_bodies = [
        "left_elbow_link",
        "right_elbow_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
        "left_knee_link",
        "right_knee_link",
        "left_ankle_roll_link",
        "right_ankle_roll_link",
        "head",
    ]
    
    # Check if all primary bodies exist
    all_primary_exist = all(
        any(pb.lower() in bn.lower() for bn in body_names)
        for pb in primary_key_bodies
    )
    
    if all_primary_exist:
        # Find matching body names
        key_bodies = []
        for pb in primary_key_bodies:
            for bn in body_names:
                if pb.lower() in bn.lower() or bn.lower() in pb.lower():
                    key_bodies.append(bn)
                    break
        if len(key_bodies) == len(primary_key_bodies):
            return key_bodies
    
    # Fallback key bodies
    fallback_key_bodies = [
        "left_shoulder_pitch_link",
        "right_shoulder_pitch_link",
        "left_elbow_link",
        "right_elbow_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
        "left_hip_pitch_link",
        "right_hip_pitch_link",
        "left_knee_link",
        "right_knee_link",
        "left_ankle_roll_link",
        "right_ankle_roll_link",
    ]
    
    key_bodies = []
    for fb in fallback_key_bodies:
        for bn in body_names:
            if fb.lower() in bn.lower() or bn.lower() in fb.lower():
                key_bodies.append(bn)
                break
    
    if len(key_bodies) > 0:
        return key_bodies
    
    # Last resort: use the primary list and let FutureMotionObs handle missing ones
    return primary_key_bodies


def agent_config(
    robot_config: RobotConfig, env_config: MimicEnvConfig, args: argparse.Namespace
) -> PPOAgentConfig:
    """Build agent configuration with motion encoder."""
    from protomotions.agents.common.config import (
        MLPWithConcatConfig,
        MLPLayerConfig,
        SequentialModuleConfig,
        MultiInputModuleConfig,
    )
    from protomotions.agents.common.motion_encoder import Conv1dMotionEncoderConfig
    from protomotions.agents.ppo.config import (
        PPOActorConfig,
        PPOModelConfig,
        AdvantageNormalizationConfig,
    )
    from protomotions.agents.base_agent.config import OptimizerConfig
    from protomotions.agents.evaluators.config import MimicEvaluatorConfig

    # Motion encoder configuration
    # num_timesteps should match future_num_steps from env config
    motion_encoder_config = Conv1dMotionEncoderConfig(
        in_keys=["future_motion_targets"],
        out_keys=["motion_embedding"],
        num_timesteps=20,  # Must match future_num_steps
        hidden_dim=60,
        output_dim=128,
        activation="SiLU",
    )

    # Actor MLP configuration - takes concatenated obs + motion_embedding
    actor_mlp_config = MLPWithConcatConfig(
        in_keys=[
            "max_coords_obs",
            "mimic_target_poses",
            "historical_previous_actions",
            "motion_embedding",  # Added motion embedding
        ],
        normalize_obs=True,
        norm_clamp_value=5,
        out_keys=["actor_trunk_out"],
        num_out=robot_config.number_of_actions,
        layers=[MLPLayerConfig(units=1024, activation="relu") for _ in range(6)],
        output_activation="tanh",
    )

    # Compose motion encoder + MLP using MultiInputModule
    # First motion encoder runs (adds motion_embedding to tensordict), then MLP uses it
    # in_keys must include motion_embedding so the MLP submodule can read it
    actor_mu_config = MultiInputModuleConfig(
        in_keys=[
            "max_coords_obs",
            "mimic_target_poses",
            "historical_previous_actions",
            "future_motion_targets",
            "motion_embedding",  # produced by motion encoder, consumed by MLP
        ],
        out_keys=["motion_embedding", "actor_trunk_out"],
        input_models=[
            motion_encoder_config,
            actor_mlp_config,
        ],
    )

    actor_config = PPOActorConfig(
        num_out=robot_config.kinematic_info.num_dofs,
        actor_logstd=-2.9,
        in_keys=[
            "max_coords_obs",
            "mimic_target_poses",
            "historical_previous_actions",
            "future_motion_targets",
        ],
        mu_key="actor_trunk_out",
        mu_model=actor_mu_config,
    )

    # Critic configuration with motion embedding (PBHC style)
    # Critic uses motion embedding computed from future motion targets
    # Following PBHC: critic_obs = actor_obs + priv_obs + motion_embedding
    critic_config = MLPWithConcatConfig(
        in_keys=[
            "max_coords_obs",
            "mimic_target_poses",
            "historical_previous_actions",
            "motion_embedding",  # Added motion embedding from actor's encoder
        ],
        out_keys=["value"],
        normalize_obs=True,
        norm_clamp_value=5,
        num_out=1,
        layers=[MLPLayerConfig(units=1024, activation="relu") for _ in range(4)],
    )

    agent_config: PPOAgentConfig = PPOAgentConfig(
        model=PPOModelConfig(
            in_keys=[
                "max_coords_obs",
                "mimic_target_poses",
                "historical_previous_actions",
                "future_motion_targets",  # for actor's motion encoder
                "motion_embedding",  # for critic (computed from future_motion_targets)
            ],
            out_keys=["action", "mean_action", "neglogp", "value", "motion_embedding"],
            actor=actor_config,
            critic=critic_config,
            actor_optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=2e-5),
            critic_optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=1e-4),
        ),
        batch_size=args.batch_size,
        training_max_steps=args.training_max_steps,
        gradient_clip_val=50.0,
        clip_critic_loss=True,
        evaluator=MimicEvaluatorConfig(
            eval_metric_keys=[
                "gt_err",
                "gr_err",
                "gr_err_degrees",
                "lr_err_degrees",
                "gt_rew",
                "gr_rew",
                "pow_rew",
                "contact_force_change_rew",
            ],
        ),
        advantage_normalization=AdvantageNormalizationConfig(
            enabled=True, shift_mean=True
        ),
    )
    return agent_config


def apply_inference_overrides(
    robot_cfg: RobotConfig,
    simulator_cfg: SimulatorConfig,
    env_cfg,
    agent_cfg,
    args: argparse.Namespace,
):
    """Apply evaluation-specific overrides."""
    # For mimic: disable early termination during evaluation
    if env_cfg is not None:
        if hasattr(env_cfg, "mimic_early_termination"):
            env_cfg.mimic_early_termination = None
        if hasattr(env_cfg, "max_episode_length"):
            env_cfg.max_episode_length = 1000000
        if hasattr(env_cfg, "motion_manager"):
            if hasattr(env_cfg.motion_manager, "resample_on_reset"):
                env_cfg.motion_manager.resample_on_reset = True
            if hasattr(env_cfg.motion_manager, "init_start_prob"):
                env_cfg.motion_manager.init_start_prob = 1.0

