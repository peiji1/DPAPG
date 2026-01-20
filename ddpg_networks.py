"""
DDPG Network Architectures
==========================

This module contains the Actor and Critic network definitions for the 
Deep Deterministic Policy Gradient (DDPG) algorithm, used as a baseline
comparison in the paper.
"""

import torch
import torch.nn as nn


class DDPG_Actor(nn.Module):
    """
    Actor Network for DDPG
    
    Architecture:
    - Conv2d: 1→32 channels, kernel 4×4, stride 3, ReLU
    - Flatten
    - Linear: size_linear*32 → mid_linear, ReLU
    - Linear: mid_linear → output_dim
    - Linear: output_dim → 1
    """
    def __init__(self, state_dim, output_dim):
        super().__init__()
        c, h, w = state_dim
        self.size_linear = (w - 4) // 3 + 1
        self.mid_linear = (output_dim + self.size_linear * 32) // 2
        
        self.online = nn.Sequential(
            nn.Conv2d(in_channels=c, out_channels=32, kernel_size=(4, 4), stride=3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(self.size_linear * 32, self.mid_linear),
            nn.ReLU(),
            nn.Linear(self.mid_linear, output_dim),
        )
        self.fc1 = nn.Linear(output_dim, 1)

    def forward(self, state):
        x = self.online(state)
        x = self.fc1(x)
        return x


class DDPG_Critic(nn.Module):
    """
    Critic Network for DDPG
    
    Architecture:
    - Conv2d: 1→32 channels, kernel 4×4, stride 3, ReLU
    - Flatten
    - Linear: size_linear*32 → mid_linear, ReLU
    - Concatenate state feature with action
    - Linear: mid_linear+1 → output_dim, ReLU
    - Linear: output_dim → 1
    """
    def __init__(self, state_dim, output_dim):
        super().__init__()
        c, h, w = state_dim
        self.size_linear = (w - 4) // 3 + 1
        self.mid_linear = (output_dim + self.size_linear * 32) // 2
        
        self.fc1 = nn.Sequential(
            nn.Conv2d(in_channels=c, out_channels=32, kernel_size=(4, 4), stride=3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(self.size_linear * 32, self.mid_linear),
            nn.ReLU(),
        )
        self.fc2 = nn.Linear(self.mid_linear + 1, output_dim)
        self.fc3 = nn.Linear(output_dim, 1)
        self.relu = nn.ReLU()

    def forward(self, state, action):
        s = self.fc1(state)
        x = torch.cat([s, action], dim=1)  # Concatenate state feature and action
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


