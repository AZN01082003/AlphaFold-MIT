"""
RL Agent for Molecular Docking Optimization
Actor-Critic architecture optimized for hackathon constraints
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict, List
from collections import deque
import random

class ActorNetwork(nn.Module):
    """
    Policy network (Actor) for molecular pose actions
    Outputs continuous actions for 6D pose (translation + rotation)
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128,
                 max_action: float = 1.0):
        super().__init__()
        
        self.max_action = max_action
        
        # Policy network layers
        self.layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim, action_dim)
        )
        
        # Initialize weights for stable training
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through policy network
        
        Args:
            state: Current state representation
            
        Returns:
            Action tensor (bounded by tanh)
        """
        x = self.layers(state)
        # Bound actions to [-max_action, max_action]
        action = torch.tanh(x) * self.max_action
        return action

class CriticNetwork(nn.Module):
    """
    Value network (Critic) for state-action value estimation
    Estimates Q-values for state-action pairs
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        # State encoder
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim//2),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim//2)
        )
        
        # Action encoder
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, hidden_dim//2),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim//2)
        )
        
        # Combined Q-value estimator
        self.q_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(),
            
            nn.Linear(hidden_dim//2, 1)  # Single Q-value output
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through value network
        
        Args:
            state: Current state representation
            action: Action taken in this state
            
        Returns:
            Q-value estimate
        """
        state_features = self.state_encoder(state)
        action_features = self.action_encoder(action)
        
        # Combine state and action features
        combined = torch.cat([state_features, action_features], dim=-1)
        q_value = self.q_network(combined)
        
        return q_value

class ReplayBuffer:
    """
    Experience replay buffer for off-policy learning
    Stores transitions for batch training
    """
    
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
    
    def push(self, state: torch.Tensor, action: torch.Tensor, reward: float,
             next_state: torch.Tensor, done: bool):
        """Add experience to buffer"""
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Sample batch of experiences"""
        batch = random.sample(self.buffer, batch_size)
        
        states = torch.stack([exp[0] for exp in batch])
        actions = torch.stack([exp[1] for exp in batch])
        rewards = torch.tensor([exp[2] for exp in batch], dtype=torch.float32)
        next_states = torch.stack([exp[3] for exp in batch])
        dones = torch.tensor([exp[4] for exp in batch], dtype=torch.bool)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        return len(self.buffer)

class DrugDiscoveryAgent:
    """
    Main RL Agent for molecular docking optimization
    Implements DDPG-style continuous control with enhancements
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128,
                 actor_lr: float = 3e-4, critic_lr: float = 3e-4,
                 gamma: float = 0.99, tau: float = 0.005,
                 noise_std: float = 0.1, device: str = "cpu"):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.noise_std = noise_std
        self.device = device
        
        # Create networks
        self.actor = ActorNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.critic = CriticNetwork(state_dim, action_dim, hidden_dim).to(device)
        
        # Target networks for stable training
        self.target_actor = ActorNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.target_critic = CriticNetwork(state_dim, action_dim, hidden_dim).to(device)
        
        # Initialize target networks
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        
        # Experience replay
        self.replay_buffer = ReplayBuffer(capacity=50000)
        
        # Training statistics
        self.training_stats = {
            'actor_loss': [],
            'critic_loss': [],
            'q_values': [],
            'rewards': []
        }
        
        print(f" Drug Discovery Agent initialized on {device}")
        print(f"   State dim: {state_dim}, Action dim: {action_dim}")
        print(f"   Networks: {self._count_parameters():,} parameters")
    
    def _count_parameters(self) -> int:
        """Count total trainable parameters"""
        actor_params = sum(p.numel() for p in self.actor.parameters() if p.requires_grad)
        critic_params = sum(p.numel() for p in self.critic.parameters() if p.requires_grad)
        return actor_params + critic_params
    
    def select_action(self, state: torch.Tensor, add_noise: bool = True,
                      noise_scale: float = 1.0) -> torch.Tensor:
        """
        Select action using current policy
        
        Args:
            state: Current state representation
            add_noise: Whether to add exploration noise
            noise_scale: Scale factor for exploration noise
            
        Returns:
            Selected action
        """
        with torch.no_grad():
            state = state.to(self.device)
            action = self.actor(state)
            
            if add_noise:
                # Add Gaussian noise for exploration
                noise = torch.normal(0, self.noise_std, size=action.shape).to(self.device)
                action = action + noise_scale * noise
                action = torch.clamp(action, -1.0, 1.0)  # Keep actions bounded
        
        return action
    
    def store_experience(self, state: torch.Tensor, action: torch.Tensor,
                        reward: float, next_state: torch.Tensor, done: bool):
        """Store experience in replay buffer"""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def update(self, batch_size: int = 32) -> Dict[str, float]:
        """
        Update actor and critic networks
        
        Args:
            batch_size: Size of training batch
            
        Returns:
            Training statistics
        """
        if len(self.replay_buffer) < batch_size:
            return {}
        
        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # Update Critic
        with torch.no_grad():
            # Target actions from target actor
            target_actions = self.target_actor(next_states)
            
            # Target Q-values
            target_q = self.target_critic(next_states, target_actions)
            target_q = rewards + (self.gamma * target_q * ~dones).squeeze()
        
        # Current Q-values
        current_q = self.critic(states, actions).squeeze()
        
        # Critic loss
        critic_loss = F.mse_loss(current_q, target_q)
        
        # Update critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()
        
        # Update Actor
        predicted_actions = self.actor(states)
        actor_loss = -self.critic(states, predicted_actions).mean()
        
        # Update actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        
        # Soft update target networks
        self._soft_update_targets()
        
        # Update statistics
        stats = {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'q_values': current_q.mean().item()
        }
        
        for key, value in stats.items():
            self.training_stats[key].append(value)
        
        return stats
    
    def _soft_update_targets(self):
        """Soft update target networks"""
        for target_param, param in zip(self.target_actor.parameters(), self.actor.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        for target_param, param in zip(self.target_critic.parameters(), self.critic.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    def save(self, filepath: str):
        """Save agent state"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'target_actor': self.target_actor.state_dict(),
            'target_critic': self.target_critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'training_stats': self.training_stats
        }, filepath)
        print(f" Agent saved to {filepath}")
    
    def load(self, filepath: str):
        """Load agent state"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.target_actor.load_state_dict(checkpoint['target_actor'])
        self.target_critic.load_state_dict(checkpoint['target_critic'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.training_stats = checkpoint['training_stats']
        
        print(f" Agent loaded from {filepath}")
    
    def get_training_stats(self) -> Dict[str, List[float]]:
        """Get training statistics"""
        return self.training_stats.copy()
    
    def set_training_mode(self, training: bool = True):
        """Set networks to training or evaluation mode"""
        self.actor.train(training)
        self.critic.train(training)

# Demonstration and testing
def test_agent():
    """Test agent with dummy data"""
    print(" Testing Drug Discovery Agent...")
    
    # Test configuration
    state_dim = 512
    action_dim = 6
    hidden_dim = 128
    
    # Create agent
    agent = DrugDiscoveryAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        device="cpu"
    )
    
    # Test action selection
    dummy_state = torch.randn(state_dim)
    action = agent.select_action(dummy_state, add_noise=True)
    print(f"Action shape: {action.shape}, values: {action}")
    
    # Test experience storage and update
    for i in range(100):
        state = torch.randn(state_dim)
        action = torch.randn(action_dim)
        reward = np.random.random()
        next_state = torch.randn(state_dim)
        done = np.random.random() > 0.9
        
        agent.store_experience(state, action, reward, next_state, done)
    
    # Test update
    stats = agent.update(batch_size=32)
    print(f"Training stats: {stats}")
    
    print(" Agent test completed!")

if __name__ == "__main__":
    test_agent()