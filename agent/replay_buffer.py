"""
Experience Replay Buffer for DQN

This module implements the replay buffer that stores transitions
(state, action, reward, next_state, done) for training the DQN.

Experience replay is crucial for:
1. Breaking correlations between consecutive samples
2. Reusing past experiences multiple times
3. Stabilizing training
"""

import numpy as np
import random
from collections import deque, namedtuple
from typing import Tuple, List, Optional

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BUFFER_SIZE, BATCH_SIZE, STATE_DIM


# Named tuple for storing transitions
Transition = namedtuple('Transition', 
                        ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """
    Experience Replay Buffer for DQN training.
    
    Stores transitions and provides random sampling for mini-batch training.
    Uses a deque with fixed maximum size for memory efficiency.
    """
    
    def __init__(self, capacity: int = BUFFER_SIZE):
        """
        Initialize the replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
        
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool):
        """
        Add a transition to the buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
        """
        transition = Transition(
            state=np.array(state, dtype=np.float32),
            action=action,
            reward=float(reward),
            next_state=np.array(next_state, dtype=np.float32),
            done=done
        )
        self.buffer.append(transition)
        
    def sample(self, batch_size: int = BATCH_SIZE) -> Tuple[np.ndarray, ...]:
        """
        Sample a random batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
            Each is a numpy array with batch_size as first dimension
        """
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
            
        batch = random.sample(self.buffer, batch_size)
        
        states = np.array([t.state for t in batch])
        actions = np.array([t.action for t in batch])
        rewards = np.array([t.reward for t in batch])
        next_states = np.array([t.next_state for t in batch])
        dones = np.array([t.done for t in batch], dtype=np.float32)
        
        return states, actions, rewards, next_states, dones
        
    def __len__(self) -> int:
        """Return the current size of the buffer."""
        return len(self.buffer)
        
    def is_ready(self, batch_size: int = BATCH_SIZE) -> bool:
        """Check if buffer has enough samples for training."""
        return len(self.buffer) >= batch_size


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay Buffer (optional improvement).
    
    Samples transitions with probability proportional to their
    TD error, so more "surprising" transitions are replayed more often.
    """
    
    def __init__(self, capacity: int = BUFFER_SIZE, 
                 alpha: float = 0.6, beta: float = 0.4,
                 beta_increment: float = 0.001):
        """
        Initialize prioritized replay buffer.
        
        Args:
            capacity: Maximum buffer size
            alpha: Priority exponent (0 = uniform, 1 = full prioritization)
            beta: Importance sampling exponent
            beta_increment: How much to increase beta per sample call
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        
        # Storage
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.max_priority = 1.0
        
    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool):
        """Add a transition with maximum priority."""
        transition = Transition(
            state=np.array(state, dtype=np.float32),
            action=action,
            reward=float(reward),
            next_state=np.array(next_state, dtype=np.float32),
            done=done
        )
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
            
        # New transitions get maximum priority
        self.priorities[self.position] = self.max_priority
        self.position = (self.position + 1) % self.capacity
        
    def sample(self, batch_size: int = BATCH_SIZE) -> Tuple[np.ndarray, ...]:
        """
        Sample a batch with priority-based probabilities.
        
        Returns:
            Tuple of (states, actions, rewards, next_states, dones, indices, weights)
        """
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
            
        # Calculate sampling probabilities
        priorities = self.priorities[:len(self.buffer)]
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # Sample indices
        indices = np.random.choice(len(self.buffer), batch_size, 
                                   p=probabilities, replace=False)
        
        # Get transitions
        batch = [self.buffer[idx] for idx in indices]
        
        states = np.array([t.state for t in batch])
        actions = np.array([t.action for t in batch])
        rewards = np.array([t.reward for t in batch])
        next_states = np.array([t.next_state for t in batch])
        dones = np.array([t.done for t in batch], dtype=np.float32)
        
        # Calculate importance sampling weights
        weights = (len(self.buffer) * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize
        
        # Increase beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        return states, actions, rewards, next_states, dones, indices, weights
        
    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """
        Update priorities based on TD errors.
        
        Args:
            indices: Indices of sampled transitions
            td_errors: TD errors for those transitions
        """
        for idx, td_error in zip(indices, td_errors):
            priority = abs(td_error) + 1e-6  # Small constant to avoid zero priority
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)
            
    def __len__(self) -> int:
        return len(self.buffer)
        
    def is_ready(self, batch_size: int = BATCH_SIZE) -> bool:
        return len(self.buffer) >= batch_size


if __name__ == "__main__":
    # Test the replay buffers
    print("Testing Replay Buffers...")
    
    # Test standard buffer
    buffer = ReplayBuffer(capacity=1000)
    
    # Add some transitions
    for i in range(100):
        state = np.random.randn(STATE_DIM).astype(np.float32)
        action = np.random.randint(0, 35)
        reward = np.random.randn()
        next_state = np.random.randn(STATE_DIM).astype(np.float32)
        done = i % 20 == 19
        
        buffer.push(state, action, reward, next_state, done)
        
    print(f"\nReplayBuffer:")
    print(f"  Size: {len(buffer)}")
    print(f"  Ready for training: {buffer.is_ready()}")
    
    # Test sampling
    states, actions, rewards, next_states, dones = buffer.sample(32)
    print(f"  Sample shapes: states={states.shape}, actions={actions.shape}")
    
    # Test prioritized buffer
    p_buffer = PrioritizedReplayBuffer(capacity=1000)
    
    for i in range(100):
        state = np.random.randn(STATE_DIM).astype(np.float32)
        action = np.random.randint(0, 35)
        reward = np.random.randn()
        next_state = np.random.randn(STATE_DIM).astype(np.float32)
        done = i % 20 == 19
        
        p_buffer.push(state, action, reward, next_state, done)
        
    print(f"\nPrioritizedReplayBuffer:")
    print(f"  Size: {len(p_buffer)}")
    
    states, actions, rewards, next_states, dones, indices, weights = p_buffer.sample(32)
    print(f"  Sample shapes: states={states.shape}, weights={weights.shape}")
    
    # Test priority update
    td_errors = np.random.rand(32)
    p_buffer.update_priorities(indices, td_errors)
    print(f"  Max priority after update: {p_buffer.max_priority:.4f}")
    
    print("\nReplay buffer tests complete!")
