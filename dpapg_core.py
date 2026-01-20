"""
DPAPG Core Algorithm Implementation
===================================

This module implements the core training logic of the Deterministic Proximal 
Advantage Policy Gradient (DPAPG) algorithm, including:
- Experience replay mechanism
- Proximal advantage loss (L^PA)
- Soft target network updates
- Adaptive exploration

Reference: "Proximal advantage policy gradient optimization method based on 
deep reinforcement learning for Time-Triggered Ethernet"
"""

import torch
import torch.nn.functional as F
from torch.distributions import Normal
from collections import deque
import random
import numpy as np

from dpapg_networks import Actor, Critic, PerturbationNetwork


class DPAPG:
    """
    Deterministic Proximal Advantage Policy Gradient (DPAPG) Algorithm
    
    DPAPG combines DDPG with PPO-inspired proximal advantage loss to stabilize
    policy updates in deterministic actor settings.
    """
    
    def __init__(self, state_dim, action_dim, device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize DPAPG algorithm.
        
        Args:
            state_dim: Tuple (C, H, W) representing state dimensions
            action_dim: Action space dimension (not used in current implementation)
            device: Computing device ('cuda' or 'cpu')
        """
        self.device = device
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Hyperparameters (as specified in the paper)
        self.batch_size = 16
        self.gamma = 0.09  # Discount factor
        self.tau = 0.001   # Soft update coefficient
        self.learning_rate = 3e-5
        self.perturbation_clip_rate = 0.2  # Clipping rate for perturbation network updates (similar to PPO)
        self.grad_clip_norm = 1.0  # Gradient clipping norm for perturbation network
        
        # Exploration parameters
        self.exploration_rate = 1.0  # η: perturbation proportion
        self.exploration_rate_decay = 0.99999979
        self.exploration_rate_min = 0.3
        
        # Training parameters
        self.burnin = 2000  # Minimum experiences before learning
        self.learn_every = 10  # Update frequency
        self.curr_step = 0
        
        # Experience replay buffers
        self.memory = deque(maxlen=100000)  # General experience buffer
        self.memoryok = deque(maxlen=1000000)  # High-reward experience buffer
        self.cache = deque(maxlen=100000)  # Temporary cache
        
        # Networks
        self.actor = Actor(state_dim, action_dim).to(device)
        self.actor_target = Actor(state_dim, action_dim).to(device)
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.perturbation = PerturbationNetwork(state_dim, action_dim).to(device)  # P(σ|s_t;θ^ω)
        self.perturbation_target = PerturbationNetwork(state_dim, action_dim).to(device)
        
        # Initialize target networks with same weights as online networks
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.perturbation_target.load_state_dict(self.perturbation.state_dict())
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.learning_rate)
        self.perturbation_optimizer = torch.optim.Adam(self.perturbation.parameters(), lr=self.learning_rate)
        
        # Tracking
        self.maxreward = 0
        
    def act(self, state, period, is_train=True):
        """
        Select action using deterministic policy with state-dependent adaptive perturbation.
        
        The action is computed as:
        a_t' = ⌈π(s_t|θ^μ) + η * P(σ|s_t;θ^ω)⌉
        
        where:
        - π(s_t|θ^μ) is the deterministic policy output
        - P(σ|s_t;θ^ω) samples from N(0, σ²) where σ is output by perturbation network
        - η is the perturbation proportion (exploration_rate)
        
        Args:
            state: Current state (numpy array or tensor)
            period: Maximum action value (for clipping)
            is_train: Whether in training mode (affects exploration)
            
        Returns:
            action_idx: Selected action (integer)
        """
        if not isinstance(state, torch.Tensor):
            state = torch.tensor(state, dtype=torch.float32)
        
        state = state.to(self.device).unsqueeze(0)  # Add batch dimension
        
        with torch.no_grad():
            # Deterministic policy output: π(s_t|θ^μ)
            deterministic_action = self.actor(state).squeeze()
            
            # Add state-dependent adaptive exploration noise
            if is_train:
                # Get perturbation variance from perturbation network: σ = P(σ|s_t;θ^ω)
                variance = self.perturbation(state).squeeze()
                
                # Sample noise from Gaussian distribution: N(0, σ²)
                noise_dist = Normal(0, variance)
                perturbation_sample = noise_dist.sample().to(self.device)
                
                # Combine: a_t' = π(s_t|θ^μ) + η * P(σ|s_t;θ^ω)
                action_value = deterministic_action + self.exploration_rate * perturbation_sample
            else:
                action_value = deterministic_action
            
            # Clip to valid action range and convert to integer
            action_idx = int(torch.clamp(action_value, 0, period).item())
        
        # Decay exploration rate (η)
        self.exploration_rate *= self.exploration_rate_decay
        self.exploration_rate = max(self.exploration_rate_min, self.exploration_rate)
        
        self.curr_step += 1
        return action_idx
    
    def cache_experience(self, state, next_state, action, reward, done, state_xy, state_nxy):
        """
        Cache experience tuple before processing.
        
        Args:
            state: Current state
            next_state: Next state
            action: Action taken
            reward: Reward received
            done: Whether episode is done
            state_xy: Additional state information
            state_nxy: Additional next state information
        """
        self.cache.append((state, next_state, action, reward, done, state_xy, state_nxy))
    
    def store_experiences(self):
        """
        Process cached experiences and store in replay buffers.
        
        High-reward experiences are stored in both general and high-reward buffers
        to prioritize learning from successful trajectories.
        """
        discount_factor = 0.9
        nowrew = 0
        flag = 0
        
        while len(self.cache) > 0:
            try:
                state, next_state, action, reward, done, state_xy, state_nxy = self.cache.pop()
                
                # Track maximum reward for prioritizing experiences
                if reward > self.maxreward:
                    flag = 1
                    self.maxreward = reward
                
                # Apply reward discounting for high-reward trajectories
                if flag:
                    reward = reward + discount_factor * nowrew
                    nowrew = reward
                
                # Convert to tensors
                state = torch.tensor(state, dtype=torch.float32).to(self.device)
                next_state = torch.tensor(next_state, dtype=torch.float32).to(self.device)
                action = torch.tensor([action], dtype=torch.float32).to(self.device)
                reward = torch.tensor([reward], dtype=torch.float32).to(self.device)
                done = torch.tensor([done], dtype=torch.float32).to(self.device)
                state_xy = torch.tensor(state_xy, dtype=torch.float32).to(self.device)
                state_nxy = torch.tensor(state_nxy, dtype=torch.float32).to(self.device)
                
                # Store in general buffer
                self.memory.append((state, next_state, action, reward, done, state_xy, state_nxy))
                
                # Store high-reward experiences in separate buffer
                if flag:
                    self.memoryok.append((state, next_state, action, reward, done, state_xy, state_nxy))
                    
            except Exception as e:
                break
        
        self.cache.clear()
    
    def sample_batch(self):
        """
        Sample a batch from experience replay buffers.
        
        Prioritizes high-reward experiences if available.
        
        Returns:
            Tuple of (state, next_state, action, reward, done, state_xy, state_nxy)
        """
        # Prioritize high-reward experiences if available
        if len(self.memoryok) > self.batch_size * 2:
            batch = random.sample(self.memoryok, self.batch_size * 2)
        else:
            batch = random.sample(self.memory, self.batch_size)
        
        # Stack experiences into tensors
        state, next_state, action, reward, done, state_xy, state_nxy = map(
            torch.stack, zip(*batch)
        )
        
        return state, next_state, action, reward, done, state_xy, state_nxy
    
    def compute_proximal_advantage_loss(self, new_action, old_action, advantage):
        """
        Compute Proximal Advantage Loss (L^PA).
        
        L^PA = [π(s_t|θ^μ) - a_old]^2 * Â_π
        
        This loss constrains policy updates within a trust region, similar to
        PPO's clipping mechanism but applied directly in action space for
        deterministic policies.
        
        Args:
            new_action: Action from current policy π(s_t|θ^μ)
            old_action: Reference action a_old from previous policy
            advantage: Advantage estimate Â_π
            
        Returns:
            Proximal advantage loss value
        """
        action_diff = new_action - old_action
        l_pa = (action_diff ** 2) * advantage
        return l_pa
    
    def compute_advantage(self, state, action, reward, next_state, done):
        """
        Compute advantage estimate Â_π(s_t, a_t').
        
        Â_π(s_t, a_t') = y - Q(s_t, a_t'|θ^Q)
        
        where y = r + γ * Q(s_{t+1}, π(s_{t+1}|θ^μ)|θ^Q)
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
            
        Returns:
            Advantage estimate
        """
        with torch.no_grad():
            # Compute target Q-value
            next_action = self.actor_target(next_state)
            # Ensure next_action has correct shape: (batch_size, 1)
            if next_action.dim() == 1:
                next_action = next_action.unsqueeze(1)
            elif next_action.dim() > 2:
                next_action = next_action.view(next_action.size(0), -1)
                if next_action.size(1) > 1:
                    next_action = next_action[:, :1]
            Q_next = self.critic_target(next_state, next_action)
            y = reward + self.gamma * Q_next
        
        # Current Q-value estimate
        # Ensure action has correct shape: (batch_size, 1)
        if action.dim() == 1:
            action = action.unsqueeze(1)
        elif action.dim() > 2:
            action = action.view(action.size(0), -1)
            if action.size(1) > 1:
                action = action[:, :1]
        Q_current = self.critic(state, action)
        
        # Advantage = TD target - current Q estimate
        advantage = y - Q_current
        
        return advantage, y
    
    def soft_update(self, target_network, source_network, tau):
        """
        Soft update target network parameters.
        
        θ_target ← τ * θ_target + (1 - τ) * θ_source
        
        Args:
            target_network: Target network to update
            source_network: Source network with latest parameters
            tau: Soft update coefficient
        """
        for target_param, source_param in zip(target_network.parameters(), 
                                             source_network.parameters()):
            target_param.data.copy_(
                tau * target_param.data + (1 - tau) * source_param.data
            )
    
    def learn(self):
        """
        Perform one step of learning.
        
        This function:
        1. Samples a batch from experience replay
        2. Updates Critic network using TD error
        3. Updates Actor network using policy gradient with proximal advantage loss
        4. Soft updates target networks
        
        Returns:
            Tuple of (critic_loss, actor_loss, perturbation_loss) or (None, None, None) if not learning
        """
        # Check if enough experiences collected
        if self.curr_step < self.burnin:
            return None, None, None
        
        # Check if it's time to learn
        if self.curr_step % self.learn_every != 0:
            return None, None, None
        
        # Check if enough experiences in buffer
        if len(self.memory) < self.burnin and len(self.memoryok) <= self.batch_size * 2:
            return None, None, None
        
        # Sample batch
        state, next_state, action, reward, done, state_xy, state_nxy = self.sample_batch()
        
        # ========== Update Critic Network ==========
        with torch.no_grad():
            # Compute target Q-value
            next_action = self.actor_target(next_state)
            Q_next = self.critic_target(next_state, next_action)
            Q_target = reward * self.gamma * Q_next
        
        # Current Q-value estimate
        Q_current = self.critic(state, action)
        
        # Critic loss (MSE between target and current Q-values)
        critic_loss = F.mse_loss(Q_current, Q_target)
        
        # Update Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # ========== Update Actor Network ==========
        # Compute advantage for proximal advantage loss
        advantage, _ = self.compute_advantage(state, action, reward, next_state, done)
        
        # Get action from current policy
        new_action = self.actor(state)
        # Ensure new_action has correct shape: (batch_size, 1)
        if new_action.dim() == 1:
            new_action = new_action.unsqueeze(1)
        elif new_action.dim() > 2:
            new_action = new_action.view(new_action.size(0), -1)
            if new_action.size(1) > 1:
                new_action = new_action[:, :1]
        
        # Compute proximal advantage loss
        # Note: In the actual implementation, this is combined with the policy gradient
        # Here we show the conceptual form. The actual implementation uses:
        # actor_loss = -0.3 * critic(state, new_action) + 0.7 * MSE(new_action, action) * (reward + (1-done))
        l_pa = self.compute_proximal_advantage_loss(new_action, action, advantage)
        
        # Actor loss combines policy gradient and proximal advantage loss
        # Policy gradient: maximize Q(s, π(s|θ^μ))
        policy_gradient = -self.critic(state, new_action)
        
        # Combined loss (simplified version from actual implementation)
        actor_loss = 0.3 * policy_gradient.mean() + 0.7 * F.mse_loss(new_action, action) * (reward + (1 - done))
        actor_loss = actor_loss.mean()
        
        # Update Actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # ========== Update Perturbation Network ==========
        # Compute gradient for perturbation network: ∂J/∂θ^ω
        # According to chain rule: ∂J/∂θ^ω = E_s[∂Q/∂a_t' * ∂a_t'/∂P * ∂P/∂θ^ω]
        # where a_t' = π(s_t|θ^μ) + η * P(σ|s_t;θ^ω)
        # 
        # Note: To stabilize updates and prevent misleading gradients from noisy perturbations
        # (as mentioned in the paper), we apply trust-region constraints through:
        # 1. Variance change constraint (similar to PPO's trust region)
        # 2. Gradient clipping to prevent exploding gradients
        
        # Get old perturbation variance (from target network, representing old policy)
        with torch.no_grad():
            perturbation_variance_old = self.perturbation_target(state)
        
        # Get new perturbation variance from current network
        perturbation_variance_new = self.perturbation(state)
        
        # Constrain variance change to stay within trust region
        # Similar to PPO: limit the change ratio to [1-ε, 1+ε]
        variance_change_ratio = perturbation_variance_new / (perturbation_variance_old + 1e-8)
        clipped_variance_ratio = torch.clamp(
            variance_change_ratio,
            1 - self.perturbation_clip_rate,
            1 + self.perturbation_clip_rate
        )
        # Use clipped variance for sampling (ensures bounded exploration)
        perturbation_variance_clipped = perturbation_variance_old * clipped_variance_ratio
        
        # Sample perturbation using reparameterization trick for gradient computation
        # For Gaussian: P(σ|s_t;θ^ω) = σ * ε, where ε ~ N(0,1)
        epsilon = torch.randn_like(perturbation_variance_new)
        perturbation_sample = perturbation_variance_clipped * epsilon
        
        # Reconstruct perturbed action for gradient flow
        deterministic_action = self.actor(state)
        # Ensure perturbation_sample has same shape as deterministic_action
        if deterministic_action.dim() > 1:
            perturbation_sample = perturbation_sample.unsqueeze(1)
        perturbed_action = deterministic_action + self.exploration_rate * perturbation_sample
        
        # Compute Q-value with perturbed action
        # According to formula (13): ∂J/∂θ^ω = E_s[∂Q/∂a_t' * ∂a_t'/∂P * ∂P/∂θ^ω]
        # We need to maximize Q(s_t, a_t') to encourage good exploration
        Q_perturbed = self.critic(state, perturbed_action)
        
        # Perturbation network objective with trust-region constraint
        # Objective: maximize Q(s, a_t') while constraining variance changes
        # Apply PPO-style clipping: use min of clipped and unclipped objectives
        # The variance ratio acts as a trust-region constraint on the perturbation network update
        unclipped_objective = variance_change_ratio * Q_perturbed
        clipped_objective = clipped_variance_ratio * Q_perturbed
        
        # Use minimum (similar to PPO) to ensure conservative updates
        perturbation_loss = -torch.min(unclipped_objective, clipped_objective).mean()
        
        # Update Perturbation Network with gradient clipping
        self.perturbation_optimizer.zero_grad()
        perturbation_loss.backward()
        # Apply gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.perturbation.parameters(), self.grad_clip_norm)
        self.perturbation_optimizer.step()
        
        # ========== Soft Update Target Networks ==========
        self.soft_update(self.actor_target, self.actor, self.tau * 0.1)
        self.soft_update(self.critic_target, self.critic, self.tau * 0.1)
        self.soft_update(self.perturbation_target, self.perturbation, self.tau * 0.1)
        
        # Clear high-reward buffer if it gets too large
        if len(self.memoryok) >= self.memoryok.maxlen // 10:
            self.memoryok.clear()
            self.maxreward = 0
        
        return critic_loss.item(), actor_loss.item(), perturbation_loss.item()
    
    def save(self, filepath):
        """
        Save model checkpoints.
        
        Args:
            filepath: Path to save the model
        """
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_target_state_dict': self.actor_target.state_dict(),
            'critic_target_state_dict': self.critic_target.state_dict(),
            'perturbation_state_dict': self.perturbation.state_dict(),
            'perturbation_target_state_dict': self.perturbation_target.state_dict(),
            'exploration_rate': self.exploration_rate,
            'curr_step': self.curr_step,
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """
        Load model checkpoints.
        
        Args:
            filepath: Path to load the model from
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_target.load_state_dict(checkpoint['actor_target_state_dict'])
        self.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
        # Handle backward compatibility: old checkpoints may not have perturbation network
        if 'perturbation_state_dict' in checkpoint:
            self.perturbation.load_state_dict(checkpoint['perturbation_state_dict'])
            self.perturbation_target.load_state_dict(checkpoint['perturbation_target_state_dict'])
        self.exploration_rate = checkpoint['exploration_rate']
        self.curr_step = checkpoint['curr_step']
        print(f"Model loaded from {filepath}")

