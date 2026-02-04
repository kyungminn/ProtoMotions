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
"""Future Motion Observation component.

Computes observations of future motion states for use with a motion encoder.
The observations include:
- future_motion_root_height: Root height at future timesteps
- future_motion_roll_pitch: Roll and pitch angles at future timesteps
- future_motion_base_lin_vel: Base linear velocity at future timesteps
- future_motion_base_yaw_vel: Base yaw angular velocity at future timesteps
- future_motion_dof_pos: DOF positions at future timesteps
- future_motion_local_ref_key_body_pos: Local key body positions at future timesteps
"""

import torch
from typing import TYPE_CHECKING, Dict

from protomotions.envs.obs.config import FutureMotionObsConfig
from protomotions.utils.rotations import (
    quat_rotate_inverse,
    calc_heading_quat,
)

if TYPE_CHECKING:
    from protomotions.envs.mimic.env import Mimic
else:
    Mimic = object


class FutureMotionObs:
    """Handles computation of future motion target observations.

    This component computes observations of future motion states from the motion library,
    which are then encoded by a motion encoder network. The observations capture
    the trajectory of future reference motions in a format suitable for learning.

    Args:
        config: Configuration for future motion observations.
        env: Parent Mimic environment.
    """

    env: Mimic

    def __init__(self, config: FutureMotionObsConfig, env: Mimic):
        self.config = config
        self.env = env

        # Initialize tensors
        self.future_num_steps = config.future_num_steps
        self.future_max_steps = config.future_max_steps

        # Compute target observation timesteps (uniformly sampled)
        # These are frame offsets from current time
        self.tar_obs_steps = torch.linspace(
            1, self.future_max_steps, self.future_num_steps, device=env.device
        ).long()

        # Initialize key body indices
        self._init_key_body_indices()

        # Initialize observation tensors - will be lazily allocated
        self._initialized = False
        self.future_motion_targets = None

        # Dimension per timestep
        # root_height(1) + roll_pitch(2) + base_lin_vel(3) + base_yaw_vel(1) + 
        # dof_pos(num_dofs) + local_key_body_pos(num_key_bodies * 3)
        self.num_dofs = env.robot_config.kinematic_info.num_dofs
        self.dim_per_step = (
            1 +  # root_height
            2 +  # roll_pitch
            3 +  # base_lin_vel
            1 +  # base_yaw_vel
            self.num_dofs +  # dof_pos
            len(self.key_body_indices) * 3  # local_key_body_pos
        )
        self.total_dim = self.dim_per_step * self.future_num_steps

    def _init_key_body_indices(self):
        """Initialize key body indices from configuration."""
        body_names = self.env.robot_config.kinematic_info.body_names
        self.key_body_indices = []
        
        for body_name in self.config.key_body_names:
            if body_name in body_names:
                self.key_body_indices.append(body_names.index(body_name))
            else:
                # Try to find a partial match
                found = False
                for idx, bn in enumerate(body_names):
                    if body_name.lower() in bn.lower():
                        self.key_body_indices.append(idx)
                        found = True
                        break
                if not found:
                    print(f"Warning: Key body '{body_name}' not found in robot body names, skipping.")
        
        self.key_body_indices = torch.tensor(
            self.key_body_indices, device=self.env.device, dtype=torch.long
        )
        
        if len(self.key_body_indices) == 0:
            raise ValueError(
                f"No key bodies found! Config: {self.config.key_body_names}, "
                f"Available: {body_names}"
            )

    def compute_observations(self, env_ids: torch.Tensor):
        """Compute future motion observations for given environments.

        Args:
            env_ids: Environment indices to update
        """
        self._initialized = True
        num_envs = env_ids.shape[0]

        # Get future reference states
        future_obs_list = []

        for step_idx, step_offset in enumerate(self.tar_obs_steps):
            # Compute future motion time
            time_offset = step_offset.float() * self.env.dt
            future_times = self.env.motion_manager.motion_times[env_ids] + time_offset

            # Clamp to motion length
            motion_ids = self.env.motion_manager.motion_ids[env_ids]
            motion_lengths = self.env.motion_lib.get_motion_length(motion_ids)
            future_times = torch.minimum(future_times, motion_lengths)

            # Get reference state at future time
            ref_state = self.env.motion_lib.get_motion_state(motion_ids, future_times)

            # Extract observation components
            obs_step = self._compute_step_obs(env_ids, ref_state)
            future_obs_list.append(obs_step)

        # Stack all future steps: [num_envs, future_num_steps, dim_per_step]
        future_obs = torch.stack(future_obs_list, dim=1)

        # Flatten to [num_envs, future_num_steps * dim_per_step]
        future_obs_flat = future_obs.view(num_envs, -1)

        # Initialize or update storage tensor
        if self.future_motion_targets is None:
            self.future_motion_targets = torch.zeros(
                self.env.num_envs,
                self.total_dim,
                dtype=torch.float,
                device=self.env.device,
            )

        self.future_motion_targets[env_ids] = future_obs_flat

    def _compute_step_obs(
        self, env_ids: torch.Tensor, ref_state
    ) -> torch.Tensor:
        """Compute observation for a single future timestep.

        Args:
            env_ids: Environment indices
            ref_state: Reference motion state at future time

        Returns:
            Observation tensor [num_envs, dim_per_step]
        """
        obs_list = []

        # 1. Root height (1 dim)
        root_height = ref_state.rigid_body_pos[:, 0, 2:3]  # [num_envs, 1]
        obs_list.append(root_height)

        # 2. Roll and pitch (2 dims)
        # Extract roll/pitch from root rotation quaternion
        root_rot = ref_state.rigid_body_rot[:, 0, :]  # [num_envs, 4]
        
        # Convert to tan-norm representation (6D), then extract roll-pitch (first 2 or derive)
        # Use a simpler approach: compute projected gravity direction
        gravity = torch.tensor([0, 0, -1], device=self.env.device, dtype=torch.float32)
        gravity = gravity.unsqueeze(0).expand(root_rot.shape[0], 3)
        
        # Rotate gravity into local frame to get roll-pitch info
        local_gravity = quat_rotate_inverse(root_rot, gravity, w_last=True)  # [num_envs, 3]
        
        # Roll and pitch from projected gravity (standard approach)
        # roll ~ atan2(gy, gz), pitch ~ atan2(-gx, sqrt(gy^2 + gz^2))
        roll = torch.atan2(local_gravity[:, 1], local_gravity[:, 2])
        pitch = torch.atan2(
            -local_gravity[:, 0],
            torch.sqrt(local_gravity[:, 1] ** 2 + local_gravity[:, 2] ** 2),
        )
        roll_pitch = torch.stack([roll, pitch], dim=-1)  # [num_envs, 2]
        obs_list.append(roll_pitch)

        # 3. Base linear velocity in local frame (3 dims)
        root_vel = ref_state.rigid_body_vel[:, 0, :]  # [num_envs, 3]
        local_root_vel = quat_rotate_inverse(root_rot, root_vel, w_last=True)
        obs_list.append(local_root_vel)

        # 4. Base yaw velocity (1 dim)
        root_ang_vel = ref_state.rigid_body_ang_vel[:, 0, :]  # [num_envs, 3]
        local_root_ang_vel = quat_rotate_inverse(root_rot, root_ang_vel, w_last=True)
        yaw_vel = local_root_ang_vel[:, 2:3]  # z-component is yaw
        obs_list.append(yaw_vel)

        # 5. DOF positions (num_dofs dims)
        dof_pos = ref_state.dof_pos  # [num_envs, num_dofs]
        obs_list.append(dof_pos)

        # 6. Local key body positions (num_key_bodies * 3 dims)
        # Key body positions relative to root, in root's local frame
        key_body_pos = ref_state.rigid_body_pos[
            :, self.key_body_indices, :
        ]  # [num_envs, num_key_bodies, 3]
        root_pos = ref_state.rigid_body_pos[:, 0:1, :]  # [num_envs, 1, 3]

        # Compute relative position
        rel_key_body_pos = key_body_pos - root_pos  # [num_envs, num_key_bodies, 3]

        # Rotate to local frame (root's heading frame, not full rotation)
        # Use heading quaternion (yaw only) for local frame
        heading_quat = calc_heading_quat(root_rot, w_last=True)  # [num_envs, 4]

        # Apply inverse rotation to each key body
        num_key_bodies = len(self.key_body_indices)
        local_key_body_pos = torch.zeros_like(rel_key_body_pos)
        for i in range(num_key_bodies):
            local_key_body_pos[:, i, :] = quat_rotate_inverse(
                heading_quat, rel_key_body_pos[:, i, :], w_last=True
            )

        # Flatten key body positions
        local_key_body_pos_flat = local_key_body_pos.view(-1, num_key_bodies * 3)
        obs_list.append(local_key_body_pos_flat)

        # Concatenate all observations
        return torch.cat(obs_list, dim=-1)

    def get_obs(self) -> Dict[str, torch.Tensor]:
        """Get future motion observation dictionary.

        Returns:
            Dictionary with future_motion_targets observation
        """
        if not self._initialized:
            self.compute_observations(
                torch.arange(self.env.num_envs, device=self.env.device)
            )

        return {"future_motion_targets": self.future_motion_targets.clone()}

    def get_obs_dim(self) -> int:
        """Get the total dimension of future motion observations.

        Returns:
            Total observation dimension
        """
        return self.total_dim

