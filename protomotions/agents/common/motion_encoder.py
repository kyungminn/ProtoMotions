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
"""Motion Encoder module for encoding future motion targets.

This module provides a Conv1D-based encoder that processes future motion target
observations and produces a latent embedding. This embedding is then concatenated
with the actor/critic observations to provide motion-aware context.

Key Classes:
    - Conv1dMotionEncoder: 1D convolutional encoder for temporal motion features
    - MotionEncoderWrapper: TensorDict wrapper for the motion encoder
"""

import torch
from torch import nn
from tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase
from typing import List, Optional
from dataclasses import dataclass, field
from protomotions.utils.config_builder import ConfigBuilder
from protomotions.agents.utils.training import get_activation_func


@dataclass
class Conv1dMotionEncoderConfig(ConfigBuilder):
    """Configuration for Conv1D motion encoder.
    
    The encoder uses a linear layer to embed each timestep's features,
    followed by 1D convolutions across the time dimension to capture
    temporal patterns in the motion trajectory.
    
    Attributes:
        in_key: Input key for future motion targets
        out_key: Output key for motion embedding
        num_timesteps: Number of future timesteps in the input
        input_dim: Dimension of features per timestep (will be computed if None)
        hidden_dim: Hidden dimension after initial embedding
        output_dim: Dimension of output motion embedding
        activation: Activation function name
    """
    _target_: str = "protomotions.agents.common.motion_encoder.MotionEncoderWrapper"
    
    in_keys: List[str] = field(default_factory=lambda: ["future_motion_targets"])
    out_keys: List[str] = field(default_factory=lambda: ["motion_embedding"])
    
    num_timesteps: int = 20
    input_dim: Optional[int] = None  # Will be inferred from input if None
    hidden_dim: int = 60
    output_dim: int = 128
    activation: str = "SiLU"


class Conv1dMotionEncoder(nn.Module):
    """1D Convolutional encoder for temporal motion features.
    
    Architecture:
    1. Linear embedding layer: input_dim -> hidden_dim (applied per timestep)
    2. Conv1D layers that reduce temporal dimension
    3. Flatten and final linear layer to output_dim
    
    The convolution architecture is adapted based on the number of timesteps.
    
    Args:
        config: Encoder configuration
    """
    
    def __init__(self, config: Conv1dMotionEncoderConfig):
        super().__init__()
        self.config = config
        self.num_timesteps = config.num_timesteps
        self.hidden_dim = config.hidden_dim
        self.output_dim = config.output_dim
        
        # Input dimension will be set lazily
        self.input_dim = config.input_dim
        self._input_encoder = None
        self._conv_module = None
        self._output_layer = None
        self._built = False
        
        # Build with known input dim if provided
        if self.input_dim is not None:
            self._build_layers()
    
    def _build_layers(self):
        """Build network layers based on input dimension."""
        if self._built:
            return
            
        # Initial linear embedding per timestep
        self._input_encoder = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            get_activation_func(self.config.activation),
        )
        
        # Get conv layer configuration based on num_timesteps
        conv_config = self._get_conv_config(self.num_timesteps)
        
        # Build conv layers
        layers = []
        in_ch = self.hidden_dim
        activation = get_activation_func(self.config.activation)
        
        for i in range(len(conv_config["out_channels"])):
            layers.append(
                nn.Conv1d(
                    in_ch,
                    conv_config["out_channels"][i],
                    conv_config["kernel_sizes"][i],
                    conv_config["strides"][i],
                )
            )
            layers.append(activation)
            in_ch = conv_config["out_channels"][i]
        
        self._conv_module = nn.Sequential(*layers)
        
        # Compute output size after convolutions
        # We'll compute this dynamically based on a dummy forward pass
        dummy_input = torch.zeros(1, self.num_timesteps, self.hidden_dim)
        dummy_input = dummy_input.permute(0, 2, 1)  # [B, C, T]
        with torch.no_grad():
            conv_out = self._conv_module(dummy_input)
            conv_out_size = conv_out.flatten(start_dim=1).shape[1]
        
        # Final output layer
        self._output_layer = nn.Linear(conv_out_size, self.output_dim)
        
        self._built = True
    
    def _get_conv_config(self, num_timesteps: int):
        """Get convolution layer configuration based on number of timesteps."""
        if num_timesteps == 4:
            return {
                "out_channels": [20, 10],
                "kernel_sizes": [2, 1],
                "strides": [1, 1],
            }
        elif num_timesteps == 5:
            return {
                "out_channels": [20, 10],
                "kernel_sizes": [2, 2],
                "strides": [1, 1],
            }
        elif num_timesteps == 10:
            return {
                "out_channels": [20, 10],
                "kernel_sizes": [4, 2],
                "strides": [2, 1],
            }
        elif num_timesteps == 20:
            return {
                "out_channels": [40, 20],
                "kernel_sizes": [6, 4],
                "strides": [2, 2],
            }
        elif num_timesteps <= 30:
            # General config for timesteps up to 30
            return {
                "out_channels": [40, 20],
                "kernel_sizes": [8, 4],
                "strides": [2, 2],
            }
        else:
            # General config for larger timesteps
            return {
                "out_channels": [64, 32],
                "kernel_sizes": [8, 6],
                "strides": [4, 2],
            }
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the motion encoder.
        
        Args:
            x: Input tensor [batch_size, num_timesteps * input_dim]
            
        Returns:
            Motion embedding [batch_size, output_dim]
        """
        batch_size = x.shape[0]
        
        # Lazy build if input_dim wasn't provided
        if not self._built:
            total_dim = x.shape[-1]
            self.input_dim = total_dim // self.num_timesteps
            self._build_layers()
            # Move to same device as input
            device = x.device
            self._input_encoder = self._input_encoder.to(device)
            self._conv_module = self._conv_module.to(device)
            self._output_layer = self._output_layer.to(device)
        
        # Reshape to [batch * num_timesteps, input_dim]
        x = x.view(batch_size * self.num_timesteps, self.input_dim)
        
        # Apply input encoder
        x = self._input_encoder(x)  # [batch * num_timesteps, hidden_dim]
        
        # Reshape for conv1d: [batch, hidden_dim, num_timesteps]
        x = x.view(batch_size, self.num_timesteps, self.hidden_dim)
        x = x.permute(0, 2, 1)  # [batch, hidden_dim, num_timesteps]
        
        # Apply conv layers
        x = self._conv_module(x)
        
        # Flatten and apply output layer
        x = x.flatten(start_dim=1)
        x = self._output_layer(x)
        
        return x


class MotionEncoderWrapper(TensorDictModuleBase):
    """TensorDict wrapper for motion encoder.
    
    Wraps the Conv1dMotionEncoder to work with TensorDict inputs/outputs.
    
    Args:
        config: Motion encoder configuration
    """
    
    def __init__(self, config: Conv1dMotionEncoderConfig):
        super().__init__()
        self.config = config
        self.encoder = Conv1dMotionEncoder(config)
        
        self.in_keys = config.in_keys
        self.out_keys = config.out_keys
    
    def forward(self, tensordict: TensorDict) -> TensorDict:
        """Forward pass through motion encoder.
        
        Args:
            tensordict: TensorDict containing future_motion_targets
            
        Returns:
            TensorDict with motion_embedding added
        """
        # Get input from first in_key
        x = tensordict[self.in_keys[0]]
        
        # Encode
        embedding = self.encoder(x)
        
        # Store output
        tensordict[self.out_keys[0]] = embedding
        
        return tensordict

