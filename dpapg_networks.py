"""
DPAPG Network Architectures
===========================

This module contains the Actor and Critic network definitions for the 
Deterministic Proximal Advantage Policy Gradient (DPAPG) algorithm.

Reference: "Proximal advantage policy gradient optimization method based on 
deep reinforcement learning for Time-Triggered Ethernet"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TTENet(nn.Module):
    """
    Shared feature extraction module for both Actor and Critic networks.
    
    Architecture:
    - Conv2d: 1→32 channels, kernel 3×3, stride 1, padding 1, ReLU
    - Conv2d: 32→4 channels, kernel 3×3, stride 4, padding 1
    """
    def __init__(self, input_dim, output_dim):
        super().__init__()
        c, h, w = input_dim
        
        self.online = nn.Sequential(
            nn.Conv2d(in_channels=c, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=4, kernel_size=3, stride=4, padding=1),
        )
        self.Flat = nn.Flatten()

    def forward(self, state):
        return self.online(state)


class Actor(nn.Module):
    """
    Actor Network for DPAPG
    
    Outputs a deterministic policy π(s_t|θ^μ) that maps states to actions.
    The action represents the scheduling time offset for TTE flow scheduling.
    
    Architecture:
    - Shared feature extraction (TTENet)
    - Conv2d: 4→1 channels, kernel 3×3, stride 1, padding 1
    - AdaptiveMaxPool2d(1)
    - Flatten
    - Output: 1-dimensional continuous action
    """
    def __init__(self, state_dim, output_dim):
        super(Actor, self).__init__()
        self.feature_extractor = TTENet(state_dim, output_dim)
        self.AdaptiveMax = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_channels=4, out_channels=1, kernel_size=3, stride=1, padding=1)
        self.Flat = nn.Flatten()

    def forward(self, state):
        x = self.feature_extractor(state)
        x = self.fc1(x)
        x = self.AdaptiveMax(x)
        x = self.Flat(x)
        return x


class Critic(nn.Module):
    """
    Critic Network for DPAPG
    
    Estimates the Q-value Q(s_t, a_t|θ^Q) for state-action pairs.
    
    Architecture:
    - Shared feature extraction (TTENet)
    - Conv2d: 4→1 channels, kernel 3×3, stride 1, padding 1
    - AdaptiveMaxPool2d(1)
    - Flatten
    - Concatenate state feature with action
    - Linear: (state_feature_dim + action_dim) → 1 (outputs scalar Q-value)
    """
    def __init__(self, state_dim, output_dim):
        super(Critic, self).__init__()
        self.feature_extractor = TTENet(state_dim, output_dim)
        self.AdaptiveMax = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_channels=4, out_channels=1, kernel_size=3, stride=1, padding=1)
        self.Flat = nn.Flatten()
        
        # Dynamically compute state feature dimension
        dummy_state = torch.randn(1, *state_dim)
        with torch.no_grad():
            dummy_feature = self.feature_extractor(dummy_state)
            dummy_feature = self.fc1(dummy_feature)
            dummy_feature = self.AdaptiveMax(dummy_feature)
            dummy_feature = self.Flat(dummy_feature)
            state_feature_dim = dummy_feature.shape[1]
        
        # Ensure action is 1D
        action_dim = 1
        self.fc3 = nn.Linear(state_feature_dim + action_dim, 1)

    def forward(self, state, action):
        x = self.feature_extractor(state)
        x = self.fc1(x)
        x = self.AdaptiveMax(x)
        x = self.Flat(x)
        
        # Ensure action has correct shape: (batch_size, 1)
        if action.dim() == 1:
            action = action.unsqueeze(1)
        elif action.dim() > 2:
            action = action.view(action.size(0), -1)
            # If action is still too large, take mean or first element
            if action.size(1) > 1:
                action = action[:, :1]  # Take first dimension
        
        x = torch.cat([x, action], dim=1)  # Concatenate state feature and action
        x = self.fc3(x)
        return x


class PerturbationNetwork(nn.Module):
    """
    Perturbation Network for DPAPG
    
    Generates state-dependent adaptive exploration noise P(σ|s_t;θ^ω).
    The network takes state s_t as input and outputs perturbation variance σ.
    
    Architecture:
    - Shared feature extraction (TTENet)
    - Conv2d: 4→1 channels, kernel 3×3, stride 1, padding 1
    - AdaptiveMaxPool2d(1)
    - Flatten
    - Linear: 1→1 (outputs variance parameter)
    - Softplus activation to ensure positive variance (with minimum bound)
    
    The output variance is used to sample Gaussian noise: N(0, σ²)
    """
    def __init__(self, state_dim, output_dim, min_variance=0.1, max_variance=10.0):
        super(PerturbationNetwork, self).__init__()
        self.feature_extractor = TTENet(state_dim, output_dim)
        self.AdaptiveMax = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_channels=4, out_channels=1, kernel_size=3, stride=1, padding=1)
        self.Flat = nn.Flatten()
        self.fc2 = nn.Linear(1, 1)  # Output variance parameter
        self.min_variance = min_variance
        self.max_variance = max_variance

    def forward(self, state):
        """
        Forward pass: compute perturbation variance σ from state.
        
        Args:
            state: Input state tensor
            
        Returns:
            variance: Perturbation variance σ (scalar, clamped to [min_variance, max_variance])
        """
        x = self.feature_extractor(state)
        x = self.fc1(x)
        x = self.AdaptiveMax(x)
        x = self.Flat(x)
        # Use softplus to ensure positive output, then clamp to reasonable range
        variance = F.softplus(self.fc2(x)) + self.min_variance
        variance = torch.clamp(variance, self.min_variance, self.max_variance)
        return variance.squeeze()

