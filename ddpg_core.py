"""
DDPG Core Algorithm Implementation
===================================

Deep Deterministic Policy Gradient (DDPG) algorithm implementation,
used as a baseline comparison in the paper.

Reference: "Proximal advantage policy gradient optimization method based on 
deep reinforcement learning for Time-Triggered Ethernet"
"""

import torch
import torch.nn.functional as F
from torch.distributions import Normal
from collections import deque
import random

from ddpg_networks import DDPG_Actor, DDPG_Critic


class DDPG:
    """
    Deep Deterministic Policy Gradient (DDPG) Algorithm
    
    Baseline algorithm for comparison with DPAPG.
    """
    
    def __init__(self, state_dim, action_dim, device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize DDPG algorithm.
        
        Args:
            state_dim: Tuple (C, H, W) representing state dimensions
            action_dim: Action space dimension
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
        
        # Exploration parameters
        self.exploration_rate = 1.0
        self.exploration_rate_decay = 0.99999979
        self.exploration_rate_min = 0.1  # Different from DPAPG (0.3)
        self.noise_dist = Normal(0, 5)  # Gaussian noise for exploration
        
        # Training parameters
        self.burnin = 2000
        self.learn_every = 10
        self.curr_step = 0
        
        # Experience replay buffers
        self.memory = deque(maxlen=100000)
        self.memoryok = deque(maxlen=1000000)
        self.cache = deque(maxlen=100000)
        
        # Networks
        self.actor = DDPG_Actor(state_dim, action_dim).to(device)
        self.actor_target = DDPG_Actor(state_dim, action_dim).to(device)
        self.critic = DDPG_Critic(state_dim, action_dim).to(device)
        self.critic_target = DDPG_Critic(state_dim, action_dim).to(device)
        
        # Initialize target networks
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.learning_rate)
        
        # Tracking
        self.maxreward = 0
        
    def act(self, state, period, is_train=True):
        """Select action using deterministic policy with exploration noise."""
        if not isinstance(state, torch.Tensor):
            state = torch.tensor(state, dtype=torch.float32)
        
        state = state.to(self.device).unsqueeze(0)
        
        with torch.no_grad():
            deterministic_action = self.actor(state).squeeze()
            
            if is_train:
                noise = self.exploration_rate * self.noise_dist.sample([1]).squeeze(0).to(self.device)
                action_value = deterministic_action + noise
            else:
                action_value = deterministic_action
            
            action_idx = int(torch.clamp(action_value, 0, period).item())
        
        self.exploration_rate *= self.exploration_rate_decay
        self.exploration_rate = max(self.exploration_rate_min, self.exploration_rate)
        
        self.curr_step += 1
        return action_idx
    
    def cache_experience(self, state, next_state, action, reward, done, state_xy, state_nxy):
        """Cache experience tuple."""
        self.cache.append((state, next_state, action, reward, done, state_xy, state_nxy))
    
    def store_experiences(self):
        """Process cached experiences and store in replay buffers."""
        discount_factor = 0.9
        nowrew = 0
        flag = 0
        
        while len(self.cache) > 0:
            try:
                state, next_state, action, reward, done, state_xy, state_nxy = self.cache.pop()
                
                if reward > self.maxreward:
                    flag = 1
                    self.maxreward = reward
                
                if flag:
                    reward = reward + discount_factor * nowrew
                    nowrew = reward
                
                state = torch.tensor(state, dtype=torch.float32).to(self.device)
                next_state = torch.tensor(next_state, dtype=torch.float32).to(self.device)
                action = torch.tensor([action], dtype=torch.float32).to(self.device)
                reward = torch.tensor([reward], dtype=torch.float32).to(self.device)
                done = torch.tensor([done], dtype=torch.float32).to(self.device)
                state_xy = torch.tensor(state_xy, dtype=torch.float32).to(self.device)
                state_nxy = torch.tensor(state_nxy, dtype=torch.float32).to(self.device)
                
                self.memory.append((state, next_state, action, reward, done, state_xy, state_nxy))
                
                if flag:
                    self.memoryok.append((state, next_state, action, reward, done, state_xy, state_nxy))
                    
            except Exception as e:
                break
        
        self.cache.clear()
    
    def sample_batch(self):
        """Sample a batch from experience replay buffers."""
        if len(self.memoryok) > self.batch_size * 2:
            batch = random.sample(self.memoryok, self.batch_size * 2)
        else:
            batch = random.sample(self.memory, self.batch_size)
        
        state, next_state, action, reward, done, state_xy, state_nxy = map(
            torch.stack, zip(*batch)
        )
        
        return state, next_state, action, reward, done, state_xy, state_nxy
    
    def soft_update(self, target_network, source_network, tau):
        """Soft update target network parameters."""
        for target_param, source_param in zip(target_network.parameters(), 
                                             source_network.parameters()):
            target_param.data.copy_(
                tau * target_param.data + (1 - tau) * source_param.data
            )
    
    def learn(self):
        """Perform one step of learning."""
        if self.curr_step < self.burnin:
            return None, None
        
        if self.curr_step % self.learn_every != 0:
            return None, None
        
        if len(self.memory) < self.burnin and len(self.memoryok) <= self.batch_size * 2:
            return None, None
        
        state, next_state, action, reward, done, state_xy, state_nxy = self.sample_batch()
        
        # Update Critic
        with torch.no_grad():
            next_action = self.actor_target(next_state)
            Q_next = self.critic_target(next_state, next_action)
            Q_target = reward.float() + (1 - done.float()) * self.gamma * Q_next
        
        Q_current = self.critic(state, action)
        critic_loss = F.mse_loss(Q_current, Q_target)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # Update Actor (standard DDPG: maximize Q(s, π(s)))
        self.critic.eval()
        new_action = self.actor(state)
        actor_loss = -self.critic(state, new_action).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        self.critic.train()
        
        # Soft update target networks
        self.soft_update(self.actor_target, self.actor, self.tau * 0.1)
        self.soft_update(self.critic_target, self.critic, self.tau * 0.1)
        
        if len(self.memoryok) >= self.memoryok.maxlen // 10:
            self.memoryok.clear()
            self.maxreward = 0
        
        return critic_loss.item(), actor_loss.item()
    
    def save(self, filepath):
        """Save model checkpoints."""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_target_state_dict': self.actor_target.state_dict(),
            'critic_target_state_dict': self.critic_target.state_dict(),
            'exploration_rate': self.exploration_rate,
            'curr_step': self.curr_step,
        }, filepath)
    
    def load(self, filepath):
        """Load model checkpoints."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_target.load_state_dict(checkpoint['actor_target_state_dict'])
        self.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
        self.exploration_rate = checkpoint['exploration_rate']
        self.curr_step = checkpoint['curr_step']





