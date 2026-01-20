"""
PPO Network Architectures
==========================

This module contains the Actor and Critic network definitions for the 
Proximal Policy Optimization (PPO) algorithm, used as a baseline
comparison in the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta


class TTENet_PPO(nn.Module):
    """
    Shared feature extraction module for PPO (same as DPAPG).
    """
    def __init__(self, state_dim, output_dim):
        super().__init__()
        c, h, w = state_dim
        
        self.online = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=4, kernel_size=3, stride=4, padding=1),
        )
        self.Flat = nn.Flatten()
        self.target = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=4, kernel_size=3, stride=4, padding=1),
        )

    def forward(self, state, model="online"):
        if model == "online":
            return self.online(state)
        elif model == "target":
            return self.target(state)


class BetaActor(nn.Module):
    """
    Actor Network for PPO using Beta distribution policy.
    
    Outputs alpha and beta parameters for Beta distribution over actions.
    """
    def __init__(self, state_dim, output_dim, action_dim):
        super(BetaActor, self).__init__()
        self.feature_extractor = TTENet_PPO(state_dim, output_dim)
        self.alpha_head = nn.Linear(output_dim, action_dim)
        self.beta_head = nn.Linear(output_dim, action_dim)

    def forward(self, state, model="online"):
        if model == "online":
            a = torch.tanh(self.feature_extractor.Flat(self.feature_extractor.online(state)))
        elif model == "target":
            a = torch.tanh(self.feature_extractor.Flat(self.feature_extractor.target(state)))
        
        alpha = F.relu(self.alpha_head(a)) + 1.0
        beta = F.softplus(self.beta_head(a)) + 1.0
        return alpha, beta

    def get_dist(self, state, rate, model="online"):
        """Get Beta distribution for action sampling."""
        alpha, beta = self.forward(state, model)
        dist = Beta(alpha, beta)
        return dist

    def dist_mode(self, state, model="online"):
        """Get mode of Beta distribution (for deterministic action)."""
        alpha, beta = self.forward(state, model)
        mode = alpha / (alpha + beta)
        return mode


class PPO_Critic(nn.Module):
    """
    Critic Network for PPO.
    
    Estimates state value V(s).
    """
    def __init__(self, state_dim, output_dim):
        super(PPO_Critic, self).__init__()
        self.feature_extractor = TTENet_PPO(state_dim, output_dim)
        self.C1 = nn.Linear(output_dim, 1)

    def forward(self, state, model="online"):
        if model == "online":
            v = self.feature_extractor.Flat(torch.tanh(self.feature_extractor.online(state)))
        elif model == "target":
            v = self.feature_extractor.Flat(torch.tanh(self.feature_extractor.target(state)))
        v = self.C1(v)
        return v





