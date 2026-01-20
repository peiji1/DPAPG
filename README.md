# Reinforcement Learning Algorithms for TTE Flow Scheduling

This repository contains core code implementations of four reinforcement learning algorithms for Time-Triggered Ethernet (TTE) flow scheduling:

1. **DPAPG** (Deterministic Proximal Advantage Policy Gradient) - **Proposed method**
2. **DDPG** (Deep Deterministic Policy Gradient) - Baseline
3. **PPO** (Proximal Policy Optimization) - Baseline  
4. **PG** (Policy Gradient) - Baseline

## Reference

**Paper:** "Proximal advantage policy gradient optimization method based on deep reinforcement learning for Time-Triggered Ethernet"

## Overview

### DPAPG (Proposed)
DPAPG combines the Deep Deterministic Policy Gradient (DDPG) algorithm with a Proximal Advantage Loss (L^PA) inspired by Proximal Policy Optimization (PPO). The key innovation is a state-dependent adaptive perturbation network that generates exploration noise, replacing the fixed Gaussian noise used in standard DDPG. This combination provides stable policy updates for deterministic actors in constrained scheduling problems.

### Baseline Algorithms
- **DDPG**: Standard deep deterministic policy gradient with Gaussian exploration noise
- **PPO**: Proximal policy optimization with Beta distribution policy and clipping mechanism
- **PG**: Policy gradient algorithm (PPO without clipping) for comparison

## Files Description

### DPAPG Files
- **`dpapg_networks.py`**: Actor, Critic, and Perturbation network architectures
- **`dpapg_core.py`**: Core DPAPG algorithm implementation

### DDPG Files
- **`ddpg_networks.py`**: Actor and Critic network architectures
- **`ddpg_core.py`**: Core DDPG algorithm implementation

### PPO Files
- **`ppo_networks.py`**: Actor (Beta distribution) and Critic network architectures
- **`ppo_core.py`**: Core PPO algorithm implementation

### PG Files
- **`pg_core.py`**: Core PG algorithm implementation (uses PPO networks)

### Common Files
- **`example_usage.py`**: Demonstrates how to use all algorithms
- **`requirements.txt`**: Python dependencies

## Algorithm Comparison

### Network Architectures

| Algorithm | Actor Type | Critic Type | Perturbation Network | Feature Extractor |
|-----------|-----------|-------------|---------------------|-------------------|
| **DPAPG** | Deterministic (Conv2d-based) | Q-value (State+Action) | State-dependent adaptive (outputs variance σ) | Conv2d (3×3, stride 1→4) |
| **DDPG** | Deterministic (Conv2d-based) | Q-value (State+Action) | Fixed Gaussian noise (σ=5) | Conv2d (4×4, stride 3) |
| **PPO** | Stochastic (Beta distribution) | Value (State only) | N/A (stochastic policy) | Conv2d (3×3, stride 1→4) |
| **PG** | Stochastic (Beta distribution) | Value (State only) | N/A (stochastic policy) | Conv2d (3×3, stride 1→4) |

### Hyperparameters

| Parameter | DPAPG | DDPG | PPO | PG |
|-----------|-------|------|-----|-----|
| **Learning Rate** | 3×10⁻⁵ | 3×10⁻⁵ | 2.5×10⁻⁴ | 2.5×10⁻⁴ |
| **Batch Size** | 32 | 32 | 32 | 32 |
| **Discount Factor (γ)** | 0.09 | 0.09 | 0.9 | 0.9 |
| **Soft Update (τ)** | 0.001 | 0.001 | - | - |
| **Exploration Rate Min** | 0.3 | 0.1 | 0.3 | 0.3 |
| **Replay Buffer** | 100K/1M | 100K/1M | 100K | 100K |
| **Burn-in** | 2000 | 2000 | 2000 | 2000 |
| **Update Frequency** | Every 10 | Every 10 | Every 3 | Every 3 |
| **Clip Rate** | 0.2 | - | 0.2 | - |
| **GAE Lambda** | - | - | 0.9 | 0.9 |

### Key Differences

1. **DPAPG vs DDPG**: 
   - DPAPG uses a state-dependent adaptive perturbation network P(σ|s_t;θ^ω) that learns to generate exploration noise, while DDPG uses fixed Gaussian noise (σ=5)
   - DPAPG uses proximal advantage loss (L^PA) for stable policy updates with trust-region constraints
   - DPAPG applies PPO-style clipping to perturbation network updates to prevent misleading gradients
   - Different network architectures (smaller kernels, different stride)
   - Higher minimum exploration rate (0.3 vs 0.1)

2. **PPO vs PG**:
   - PPO uses clipping mechanism to constrain policy updates
   - PG uses standard policy gradient without clipping
   - Both use Beta distribution for stochastic policies

3. **DPAPG/DDPG vs PPO/PG**:
   - DPAPG/DDPG: Deterministic policies, continuous actions
   - PPO/PG: Stochastic policies (Beta distribution), continuous actions
   - Different batch sizes and update frequencies

## Installation

### Requirements

```bash
torch >= 1.13.0
numpy >= 1.21.5
```

### Setup

```bash
# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision

# Install other dependencies
pip install numpy
```

Or install from requirements.txt:

```bash
pip install -r requirements.txt
```

## Usage

### Basic Training

```python
from dpapg_core import DPAPG
from ddpg_core import DDPG
from ppo_core import PPO
from pg_core import PG
import numpy as np

# Initialize any algorithm
state_dim = (1, 4, 8000)  # Adjust MC based on your network
action_dim = 1
output_dim = 4  # For PPO and PG

# DPAPG
agent = DPAPG(state_dim=state_dim, action_dim=action_dim)

# DDPG
agent = DDPG(state_dim=state_dim, action_dim=action_dim)

# PPO
agent = PPO(state_dim=state_dim, output_dim=output_dim, action_dim=action_dim)

# PG
agent = PG(state_dim=state_dim, output_dim=output_dim, action_dim=action_dim)

# Training loop (same interface for all algorithms)
for episode in range(num_episodes):
    state = env.reset()  # Your TTE environment
    
    while not done:
        # Select action (interface differs slightly for PPO/PG)
        if isinstance(agent, (PPO, PG)):
            action, logprob = agent.act(state, period=MC, is_train=True)
        else:
            action = agent.act(state, period=MC, is_train=True)
        
        # Execute in environment
        next_state, reward, done, info = env.step(action)
        
        # Cache experience (interface differs for PPO/PG)
        if isinstance(agent, (PPO, PG)):
            agent.cache_experience(state, next_state, a_norm, action, reward, done, logprob)
        else:
            agent.cache_experience(state, next_state, action, reward, done, state_xy, state_nxy)
        
        state = next_state
    
    # Store and learn
    agent.store_experiences()
    # Note: DPAPG returns (critic_loss, actor_loss, perturbation_loss)
    # Other algorithms return (critic_loss, actor_loss) or (None, None)
    losses = agent.learn()
    if losses[0] is not None:
        if isinstance(agent, DPAPG):
            critic_loss, actor_loss, perturbation_loss = losses
        else:
            critic_loss, actor_loss = losses
```

### Comparing All Algorithms

```python
from example_usage import example_compare_algorithms

# Train all algorithms and compare
example_compare_algorithms()
```

### Inference

```python
# Load trained model
agent.load("DPAPG_final_model.pth")

# Set to evaluation mode
agent.exploration_rate = 0.0

# Generate action
state = env.get_state()
action = agent.act(state, period=MC, is_train=False)
```

## Implementation Notes

### State Representation

All algorithms use the same state representation: a 3D tensor with dimensions (1, 4, MC):
- Channel 1: Link load information
- Height 4: Different network metrics
- Width MC: Matrix Cycle time slots

For detailed state encoding, refer to Section IV-B of the paper.

### DPAPG Architecture Details

DPAPG consists of three neural networks:

1. **Actor Network (θ^μ)**: Outputs deterministic policy π(s_t|θ^μ)
2. **Critic Network (θ^Q)**: Estimates Q-value Q(s_t, a_t|θ^Q)
3. **Perturbation Network (θ^ω)**: Generates state-dependent variance σ = P(σ|s_t;θ^ω) for adaptive exploration

The perturbation network uses the same feature extractor as Actor and Critic, followed by a simple linear layer that outputs variance. The variance is constrained to [0.1, 10.0] using Softplus activation and clamping.

During training, the perturbation network is updated using a trust-region constraint (similar to PPO clipping) to prevent misleading gradients from noisy perturbations, as described in Section IV-D of the paper.

### Action Space

- **DPAPG**: Continuous values representing scheduling time offsets. The action is computed as a_t' = ⌈π(s_t|θ^μ) + η * P(σ|s_t;θ^ω)⌉, where P(σ|s_t;θ^ω) is state-dependent adaptive noise from the perturbation network, and η is the exploration rate. Actions are clipped to [0, period].
- **DDPG**: Continuous values representing scheduling time offsets. Uses fixed Gaussian noise for exploration: a_t = π(s_t|θ^μ) + η * N(0, 5²). Actions are clipped to [0, period].
- **PPO/PG**: Continuous values sampled from Beta distribution, scaled to [0, period]

### Reward Function

All algorithms use the same reward function (Equation 10 in the paper):
- Negative reward for scheduling failures (scaled by failure position)
- Small positive reward for successful local scheduling
- Large positive reward for complete scheduling (scaled by load balance metric)

### Experience Replay

- **DPAPG/DDPG**: Two replay buffers (general + high-reward experiences)
- **PPO/PG**: Single replay buffer with all experiences

## Reproducing Results

To reproduce the experimental results from the paper:

1. Implement the TTE environment according to Section III
2. Implement state encoding according to Section IV-B
3. Use the hyperparameters specified above (matching Section V-A)
4. Follow the training procedure for each algorithm
5. Compare results using the same evaluation metrics

## Limitations of This Demo

This demo includes only the core algorithm components. The following are **not included**:

1. **TTE Environment Implementation**: The complete TTE scheduling environment with constraint checking, conflict detection, etc.
2. **Data Processing**: Code for parsing TTE network topology files (.prj, .xml)
3. **State Encoding**: Full implementation of the state space feature engineering described in Section IV-B
4. **Complete Training Scripts**: Full experimental setup with logging, visualization, etc.

However, the algorithm descriptions in the paper (Section IV), network architectures (Section V-A), and hyperparameter settings provided here enable full reproduction of the results.

## Contact

For questions about the algorithms or requests for the complete implementation, please contact the corresponding authors.

## License

This code is provided for research purposes. Please refer to the paper for algorithm details and cite appropriately if used in your work.
