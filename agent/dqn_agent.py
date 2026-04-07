"""
DQN Agent for Crop Management

This module implements the Deep Q-Network agent that learns
optimal fertilization and irrigation policies.

Features:
- Epsilon-greedy exploration
- Target network with soft updates
- Double DQN to reduce overestimation
- Experience replay

Based on: "Optimizing Crop Management with Reinforcement Learning 
          and Imitation Learning" (arXiv 2209.09991)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional, Tuple, Dict, List

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    STATE_DIM, NUM_ACTIONS, GAMMA, LEARNING_RATE, BATCH_SIZE,
    EPSILON_START, EPSILON_END, EPSILON_DECAY, TARGET_UPDATE_TAU,
    TARGET_UPDATE_FREQ, HIDDEN_DIMS, SEED, MODELS_DIR,
    get_action_from_index
)
from agent.networks import QNetwork, DuelingQNetwork
from agent.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer


class DQNAgent:
    """
    Deep Q-Network Agent for crop management.
    
    The agent learns to select optimal fertilization and irrigation
    actions based on the current state of the crop simulation.
    
    Key components:
    1. Online Q-network: Actively trained to predict Q-values
    2. Target Q-network: Slowly updated copy for stable targets
    3. Replay buffer: Stores and samples past experiences
    4. Epsilon-greedy policy: Balances exploration and exploitation
    """
    
    def __init__(self,
                 state_dim: int = STATE_DIM,
                 action_dim: int = NUM_ACTIONS,
                 gamma: float = GAMMA,
                 learning_rate: float = LEARNING_RATE,
                 batch_size: int = BATCH_SIZE,
                 buffer_size: int = 100000,
                 epsilon_start: float = EPSILON_START,
                 epsilon_end: float = EPSILON_END,
                 epsilon_decay: float = EPSILON_DECAY,
                 tau: float = TARGET_UPDATE_TAU,
                 use_double_dqn: bool = True,
                 use_dueling: bool = False,
                 use_prioritized: bool = False,
                 seed: Optional[int] = SEED,
                 device: Optional[str] = None):
        """
        Initialize the DQN agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Number of discrete actions
            gamma: Discount factor for future rewards
            learning_rate: Learning rate for optimizer
            batch_size: Mini-batch size for training
            buffer_size: Capacity of replay buffer
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Decay rate per episode
            tau: Soft update coefficient for target network
            use_double_dqn: Whether to use Double DQN
            use_dueling: Whether to use Dueling network architecture
            use_prioritized: Whether to use prioritized replay
            seed: Random seed for reproducibility
            device: Device to use ('cuda' or 'cpu')
        """
        # Set random seed
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            
        # Device selection
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        print(f"DQN Agent using device: {self.device}")
        
        # Store hyperparameters
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau = tau
        self.use_double_dqn = use_double_dqn
        
        # Exploration parameters
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        
        # Create Q-networks
        NetworkClass = DuelingQNetwork if use_dueling else QNetwork
        
        self.online_net = NetworkClass(state_dim, action_dim, HIDDEN_DIMS).to(self.device)
        self.target_net = NetworkClass(state_dim, action_dim, HIDDEN_DIMS).to(self.device)
        
        # Initialize target network with same weights
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()  # Target network is never trained directly
        
        # Optimizer
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=learning_rate)
        
        # Loss function
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss for stability
        
        # Replay buffer
        if use_prioritized:
            self.buffer = PrioritizedReplayBuffer(capacity=buffer_size)
        else:
            self.buffer = ReplayBuffer(capacity=buffer_size)
        self.use_prioritized = use_prioritized
        
        # Training statistics
        self.training_step = 0
        self.episode = 0
        self.losses = []
        self.q_values = []
        
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select an action using epsilon-greedy policy.
        
        Args:
            state: Current state observation
            training: If True, use epsilon-greedy; if False, use greedy
            
        Returns:
            Action index
        """
        # Epsilon-greedy exploration during training
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)
            
        # Greedy action selection
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.online_net(state_tensor)
            action = q_values.argmax(dim=1).item()
            
        return action
        
    def store_transition(self, state: np.ndarray, action: int, 
                         reward: float, next_state: np.ndarray, done: bool):
        """
        Store a transition in the replay buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
        """
        self.buffer.push(state, action, reward, next_state, done)
        
    def train_step(self) -> Optional[float]:
        """
        Perform one training step.
        
        Samples a batch from replay buffer and updates the online network.
        
        Returns:
            Loss value if training occurred, None otherwise
        """
        if not self.buffer.is_ready(self.batch_size):
            return None
            
        # Sample batch
        if self.use_prioritized:
            states, actions, rewards, next_states, dones, indices, weights = \
                self.buffer.sample(self.batch_size)
            weights = torch.FloatTensor(weights).to(self.device)
        else:
            states, actions, rewards, next_states, dones = \
                self.buffer.sample(self.batch_size)
            weights = None
            
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # Compute current Q-values
        current_q = self.online_net(states)
        current_q = current_q.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Compute target Q-values
        with torch.no_grad():
            if self.use_double_dqn:
                # Double DQN: select action with online net, evaluate with target net
                next_q_online = self.online_net(next_states)
                next_actions = next_q_online.argmax(dim=1)
                next_q_target = self.target_net(next_states)
                next_q = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            else:
                # Standard DQN
                next_q = self.target_net(next_states).max(dim=1)[0]
                
            target_q = rewards + (1 - dones) * self.gamma * next_q
            
        # Compute TD error
        td_error = current_q - target_q
        
        # Compute loss
        if weights is not None:
            # Weighted loss for prioritized replay
            loss = (weights * td_error.pow(2)).mean()
            
            # Update priorities
            self.buffer.update_priorities(indices, td_error.abs().cpu().numpy())
        else:
            loss = self.loss_fn(current_q, target_q)
            
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), 10.0)
        
        self.optimizer.step()
        
        # Update target network (soft update)
        self._soft_update()
        
        # Track statistics
        self.training_step += 1
        self.losses.append(loss.item())
        self.q_values.append(current_q.mean().item())
        
        return loss.item()
        
    def _soft_update(self):
        """
        Soft update target network parameters.
        
        θ_target = τ * θ_online + (1 - τ) * θ_target
        """
        for target_param, online_param in zip(
            self.target_net.parameters(), self.online_net.parameters()
        ):
            target_param.data.copy_(
                self.tau * online_param.data + (1 - self.tau) * target_param.data
            )
            
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.episode += 1
        
    def get_epsilon(self) -> float:
        """Get current exploration rate."""
        return self.epsilon
        
    def get_stats(self) -> Dict:
        """Get training statistics."""
        stats = {
            'episode': self.episode,
            'training_steps': self.training_step,
            'epsilon': self.epsilon,
            'buffer_size': len(self.buffer)
        }
        
        if self.losses:
            stats['avg_loss'] = np.mean(self.losses[-100:])
        if self.q_values:
            stats['avg_q_value'] = np.mean(self.q_values[-100:])
            
        return stats
        
    def save(self, filepath: Optional[str] = None):
        """
        Save the agent's state.
        
        Args:
            filepath: Path to save file (default: models/dqn_agent.pth)
        """
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, 'dqn_agent.pth')
            
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        checkpoint = {
            'online_net_state': self.online_net.state_dict(),
            'target_net_state': self.target_net.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'episode': self.episode,
            'training_step': self.training_step,
            'losses': self.losses[-1000:],  # Keep last 1000
            'q_values': self.q_values[-1000:]
        }
        
        torch.save(checkpoint, filepath)
        print(f"Agent saved to {filepath}")
        
    def load(self, filepath: Optional[str] = None):
        """
        Load the agent's state.
        
        Args:
            filepath: Path to load file
        """
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, 'dqn_agent.pth')
            
        if not os.path.exists(filepath):
            print(f"No checkpoint found at {filepath}")
            return False
            
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.online_net.load_state_dict(checkpoint['online_net_state'])
        self.target_net.load_state_dict(checkpoint['target_net_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.epsilon = checkpoint['epsilon']
        self.episode = checkpoint['episode']
        self.training_step = checkpoint['training_step']
        self.losses = checkpoint.get('losses', [])
        self.q_values = checkpoint.get('q_values', [])
        
        print(f"Agent loaded from {filepath}")
        print(f"  Episode: {self.episode}, Steps: {self.training_step}, Epsilon: {self.epsilon:.4f}")
        
        return True
        
    def evaluate_policy(self, env, num_episodes: int = 10) -> Dict:
        """
        Evaluate the current policy.
        
        Args:
            env: Gymnasium environment
            num_episodes: Number of evaluation episodes
            
        Returns:
            Dictionary with evaluation metrics
        """
        rewards = []
        yields = []
        profits = []
        n_applied_list = []
        water_applied_list = []
        
        for ep in range(num_episodes):
            state, _ = env.reset()
            episode_reward = 0
            done = False
            truncated = False
            
            while not (done or truncated):
                action = self.select_action(state, training=False)
                next_state, reward, done, truncated, info = env.step(action)
                episode_reward += reward
                state = next_state
                
            rewards.append(episode_reward)
            
            if 'yield' in info:
                yields.append(info['yield'])
            if 'profit' in info:
                profits.append(info['profit'])
            if 'total_n' in info:
                n_applied_list.append(info['total_n'])
            if 'total_water' in info:
                water_applied_list.append(info['total_water'])
                
        results = {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'min_reward': np.min(rewards),
            'max_reward': np.max(rewards)
        }
        
        if yields:
            results['mean_yield'] = np.mean(yields)
            results['std_yield'] = np.std(yields)
        if profits:
            results['mean_profit'] = np.mean(profits)
        if n_applied_list:
            results['mean_n_applied'] = np.mean(n_applied_list)
        if water_applied_list:
            results['mean_water_applied'] = np.mean(water_applied_list)
            
        return results
        
    def get_action_explanation(self, state: np.ndarray) -> str:
        """
        Get a human-readable explanation for the action selection.
        
        Args:
            state: Current state
            
        Returns:
            String explanation
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.online_net(state_tensor).squeeze().cpu().numpy()
            
        best_action = np.argmax(q_values)
        n_amount, water_amount = get_action_from_index(best_action)
        
        # Top 3 actions
        top_actions = np.argsort(q_values)[-3:][::-1]
        
        explanation = f"Best action: N={n_amount}kg/ha, Water={water_amount}mm\n"
        explanation += f"Q-value: {q_values[best_action]:.4f}\n"
        explanation += "Top 3 alternatives:\n"
        
        for i, action in enumerate(top_actions):
            n, w = get_action_from_index(action)
            explanation += f"  {i+1}. N={n}, W={w} (Q={q_values[action]:.4f})\n"
            
        return explanation


if __name__ == "__main__":
    # Test the DQN agent
    print("Testing DQN Agent...")
    
    # Create agent
    agent = DQNAgent(use_double_dqn=True, use_dueling=False)
    
    print(f"\nAgent configuration:")
    print(f"  State dim: {agent.state_dim}")
    print(f"  Action dim: {agent.action_dim}")
    print(f"  Device: {agent.device}")
    print(f"  Epsilon: {agent.epsilon:.4f}")
    
    # Test action selection
    test_state = np.random.randn(STATE_DIM).astype(np.float32)
    action = agent.select_action(test_state, training=True)
    print(f"\nTest action (training): {action}")
    
    action = agent.select_action(test_state, training=False)
    n, w = get_action_from_index(action)
    print(f"Test action (greedy): {action} (N={n}, W={w})")
    
    # Test storing transitions
    for i in range(100):
        state = np.random.randn(STATE_DIM).astype(np.float32)
        action = np.random.randint(NUM_ACTIONS)
        reward = np.random.randn()
        next_state = np.random.randn(STATE_DIM).astype(np.float32)
        done = i == 99
        
        agent.store_transition(state, action, reward, next_state, done)
        
    print(f"\nBuffer size: {len(agent.buffer)}")
    
    # Test training step
    loss = agent.train_step()
    print(f"Training loss: {loss:.6f}")
    
    # Test epsilon decay
    agent.decay_epsilon()
    print(f"Epsilon after decay: {agent.epsilon:.4f}")
    
    # Test stats
    stats = agent.get_stats()
    print(f"\nAgent stats: {stats}")
    
    # Test action explanation
    print(f"\nAction explanation:")
    print(agent.get_action_explanation(test_state))
    
    # Test save/load
    agent.save()
    agent.load()
    
    print("\nDQN Agent tests complete!")
