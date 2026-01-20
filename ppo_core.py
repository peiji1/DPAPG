"""
PPO Core Algorithm Implementation
==================================

Proximal Policy Optimization (PPO) algorithm implementation,
used as a baseline comparison in the paper.

Reference: "Proximal advantage policy gradient optimization method based on 
deep reinforcement learning for Time-Triggered Ethernet"
"""

import torch
import torch.nn.functional as F
from collections import deque
import random
import numpy as np

from ppo_networks import BetaActor, PPO_Critic


class PPO:
    """
    Proximal Policy Optimization (PPO) Algorithm
    
    Baseline algorithm for comparison with DPAPG.
    Uses Beta distribution policy and PPO clipping mechanism.
    """
    
    def __init__(self, state_dim, output_dim, action_dim, device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize PPO algorithm.
        
        Args:
            state_dim: Tuple (C, H, W) representing state dimensions
            output_dim: Output dimension for feature extractor
            action_dim: Action space dimension
            device: Computing device ('cuda' or 'cpu')
        """
        self.device = device
        self.state_dim = state_dim
        self.output_dim = output_dim
        self.action_dim = action_dim
        self.CC = output_dim
        
        # Hyperparameters (as specified in the paper)
        self.batch_size = 32
        self.gamma = 0.9  # Discount factor
        self.lambd = 0.9  # GAE lambda
        self.clip_rate = 0.2  # PPO clipping rate
        self.entropy_coef = 1e-3
        self.entropy_coef_decay = 0.99
        self.l2_reg = 1e-3  # L2 regularization for critic
        self.learning_rate = 2.5e-4
        
        # Exploration parameters
        self.exploration_rate = 1.0
        self.exploration_rate_decay = 0.99999975
        self.exploration_rate_min = 0.3
        
        # Training parameters
        self.burnin = 2000
        self.learn_every = 3
        self.curr_step = 0
        
        # Experience replay buffers
        self.memory = deque(maxlen=100005)
        self.memoryok = deque(maxlen=100005)
        self.cache = deque(maxlen=20000)
        
        # Networks
        self.actor = BetaActor(state_dim, output_dim, action_dim).to(device)
        self.critic = PPO_Critic(state_dim, output_dim).to(device)
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.learning_rate)
        
        # Tracking
        self.rewarmax = 0
        
    def act(self, state, period, is_train=True):
        """Select action using Beta distribution policy."""
        if not isinstance(state, torch.Tensor):
            state = torch.tensor(state, dtype=torch.float32)
        
        state = state.to(self.device).unsqueeze(0)
        
        if is_train:
            dist = self.actor.get_dist(state, self.exploration_rate, "online")
            action = dist.sample()
            logprob_a = dist.log_prob(action).cpu().numpy().flatten() / (self.CC * self.CC)
            action_idx = int(torch.clamp(action * period, 0, period).item())
        else:
            mode = self.actor.dist_mode(state, "online")
            action_idx = int(torch.clamp(mode * period, 0, period).item())
            logprob_a = 0.0
        
        self.exploration_rate *= self.exploration_rate_decay
        self.exploration_rate = max(self.exploration_rate_min, self.exploration_rate)
        
        self.curr_step += 1
        return action_idx, logprob_a
    
    def cache_experience(self, state, next_state, a, action, reward, done, logprob_a):
        """Cache experience tuple."""
        self.cache.append((state, next_state, a, action, reward, done, logprob_a))
    
    def store_experiences(self):
        """Process cached experiences and store in replay buffers."""
        discount_factor = 0.1
        nowrew = 0
        flag = 0
        
        while len(self.cache) > 0:
            try:
                state, next_state, a, action, reward, done, logprob_a = self.cache.pop()
                
                if reward > self.rewarmax:
                    flag = 1
                    self.rewarmax = reward
                
                if flag:
                    reward = reward + discount_factor * nowrew
                    nowrew = reward
                
                state = torch.tensor(state, dtype=torch.float32).to(self.device)
                next_state = torch.tensor(next_state, dtype=torch.float32).to(self.device)
                a = torch.tensor([a], dtype=torch.float32).to(self.device)
                action = torch.tensor([action], dtype=torch.float32).to(self.device)
                reward = torch.tensor([reward], dtype=torch.float32).to(self.device)
                done = torch.tensor([done], dtype=torch.float32).to(self.device)
                logprob_a = torch.tensor(np.array([logprob_a]), dtype=torch.float32).to(self.device)
                
                self.memory.appendleft((state, next_state, a, action, reward, done, logprob_a))
                
                if flag:
                    self.memoryok.appendleft((state, next_state, a, action, reward, done, logprob_a))
                    
            except Exception as e:
                break
        
        self.cache.clear()
    
    def recall_all(self):
        """Recall all experiences from buffers."""
        state, next_state, a, action, reward, done, logprob_a = map(
            torch.stack, zip(*(list(self.memory) + list(self.memoryok)))
        )
        self.memory.clear()
        return state, next_state, a.squeeze(), action.squeeze(), reward.squeeze(), done.squeeze(), logprob_a.squeeze()
    
    def calc_advantage(self, state, next_state, reward, done):
        """Calculate advantage using GAE (Generalized Advantage Estimation)."""
        with torch.no_grad():
            vs = self.critic(state, "online")
            vs_next = self.critic(next_state, "online")
            td_target = ((reward.float() + (1 - done.float())) + self.gamma * vs_next.T).T
            adv = td_target - vs
        return td_target, adv
    
    def learn(self):
        """Perform one step of learning."""
        if self.curr_step < self.burnin or len(self.memory) < self.burnin:
            return None, None
        
        if self.curr_step % self.learn_every != 0:
            return None, None
        
        self.entropy_coef *= self.entropy_coef_decay
        
        # Get all experiences
        state, next_state, a, action, reward, done, logprob_a = self.recall_all()
        td_target, adv = self.calc_advantage(state, next_state, reward, done)
        
        # Update Critic
        perm = np.arange(state.shape[0])
        np.random.shuffle(perm)
        perm = torch.LongTensor(perm).to(self.device)
        s, td_target2 = state[perm].clone(), td_target[perm].clone()
        
        batch_size = len(td_target) // self.batch_size
        critic_losses = []
        for i in range(self.batch_size):
            index = slice(i * batch_size, min((i + 1) * batch_size, s.shape[0]))
            c_loss = (self.critic(s[index], "online") - td_target2[index]).pow(2).mean()
            
            # L2 regularization
            for name, param in self.critic.named_parameters():
                if 'weight' in name:
                    c_loss += param.pow(2).sum() * self.l2_reg
            
            self.critic_optimizer.zero_grad()
            c_loss.backward()
            self.critic_optimizer.step()
            critic_losses.append(c_loss.item())
        
        # Update Actor (PPO with clipping)
        perm = np.arange(state.shape[0])
        np.random.shuffle(perm)
        perm = torch.LongTensor(perm).to(self.device)
        s, a2, action2, adv2, lo_a = state[perm].clone(), a[perm].clone(), action[perm].clone(), adv[perm].clone(), logprob_a[perm].clone()
        
        actor_losses = []
        for i in range(self.batch_size):
            index = slice(i * batch_size, min((i + 1) * batch_size, s.shape[0]))
            
            distribution = self.actor.get_dist(s[index], self.exploration_rate, "online")
            dist_entropy = distribution.entropy().sum(1, keepdim=True)
            logprob_a_now = (distribution.log_prob(a2[index]) / (self.CC * self.CC))[0, ...]
            
            # Importance sampling ratio
            ratio = torch.exp(logprob_a_now - lo_a[index])
            
            # PPO clipped objective
            surr1 = ratio * adv2[index].T
            surr2 = torch.clamp(ratio, 1 - self.clip_rate, 1 + self.clip_rate) * adv2[index].T
            
            # Actor loss: PPO objective + entropy bonus
            a_loss = -torch.min(surr1, surr2) - self.entropy_coef * dist_entropy
            a_loss = a_loss.mean()
            
            self.actor_optimizer.zero_grad()
            a_loss.backward()
            self.actor_optimizer.step()
            actor_losses.append(a_loss.item())
        
        if len(self.memoryok) >= self.memoryok.maxlen // 10:
            self.memoryok.clear()
            self.rewarmax = 0
        
        return np.mean(critic_losses), np.mean(actor_losses)
    
    def save(self, filepath):
        """Save model checkpoints."""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'exploration_rate': self.exploration_rate,
            'curr_step': self.curr_step,
        }, filepath)
    
    def load(self, filepath):
        """Load model checkpoints."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.exploration_rate = checkpoint['exploration_rate']
        self.curr_step = checkpoint['curr_step']





