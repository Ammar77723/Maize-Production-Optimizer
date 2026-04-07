"""
Q-Network Architecture for DQN

This module implements the neural network that approximates
the Q-function for the crop management RL agent.

Based on standard DQN architecture with fully-connected layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import STATE_DIM, NUM_ACTIONS, HIDDEN_DIMS


class QNetwork(nn.Module):
    """
    Deep Q-Network for crop management.
    
    Architecture:
    - Input: State vector (8 features)
    - Hidden layers: Configurable fully-connected layers with ReLU
    - Output: Q-values for all actions (35 discrete actions)
    
    The network learns to predict the expected cumulative reward
    for each action given the current state.
    """
    
    def __init__(self, 
                 state_dim: int = STATE_DIM, 
                 action_dim: int = NUM_ACTIONS,
                 hidden_dims: List[int] = None):
        """
        Initialize the Q-Network.
        
        Args:
            state_dim: Dimension of state space (default: 8)
            action_dim: Number of discrete actions (default: 35)
            hidden_dims: List of hidden layer sizes (default: [128, 128, 64])
        """
        super(QNetwork, self).__init__()
        
        if hidden_dims is None:
            hidden_dims = HIDDEN_DIMS
            
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Build the network layers
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
            
        # Output layer
        layers.append(nn.Linear(prev_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights using Xavier initialization
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0.0)
                
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            state: State tensor of shape (batch_size, state_dim)
            
        Returns:
            Q-values tensor of shape (batch_size, action_dim)
        """
        return self.network(state)
        
    def get_action(self, state: torch.Tensor) -> int:
        """
        Get the greedy action for a given state.
        
        Args:
            state: State tensor of shape (state_dim,) or (1, state_dim)
            
        Returns:
            Action index with highest Q-value
        """
        with torch.no_grad():
            if state.dim() == 1:
                state = state.unsqueeze(0)
            q_values = self.forward(state)
            return q_values.argmax(dim=1).item()
            
    def get_q_value(self, state: torch.Tensor, action: int) -> float:
        """
        Get the Q-value for a specific state-action pair.
        
        Args:
            state: State tensor
            action: Action index
            
        Returns:
            Q-value as a float
        """
        with torch.no_grad():
            if state.dim() == 1:
                state = state.unsqueeze(0)
            q_values = self.forward(state)
            return q_values[0, action].item()


class DuelingQNetwork(nn.Module):
    """
    Dueling DQN architecture (optional improvement).
    
    Separates value and advantage streams:
    Q(s, a) = V(s) + A(s, a) - mean(A(s, :))
    
    This can improve learning especially when actions have
    similar effects in many states.
    """
    
    def __init__(self,
                 state_dim: int = STATE_DIM,
                 action_dim: int = NUM_ACTIONS,
                 hidden_dims: List[int] = None):
        """
        Initialize the Dueling Q-Network.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Number of discrete actions
            hidden_dims: List of hidden layer sizes
        """
        super(DuelingQNetwork, self).__init__()
        
        if hidden_dims is None:
            hidden_dims = HIDDEN_DIMS
            
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Shared feature layers
        feature_layers = []
        prev_dim = state_dim
        
        for i, hidden_dim in enumerate(hidden_dims[:-1]):
            feature_layers.append(nn.Linear(prev_dim, hidden_dim))
            feature_layers.append(nn.ReLU())
            prev_dim = hidden_dim
            
        self.feature_layer = nn.Sequential(*feature_layers)
        
        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(prev_dim, hidden_dims[-1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[-1], 1)
        )
        
        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(prev_dim, hidden_dims[-1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[-1], action_dim)
        )
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Initialize network weights."""
        for module in [self.feature_layer, self.value_stream, self.advantage_stream]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.constant_(layer.bias, 0.0)
                    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with dueling architecture.
        
        Args:
            state: State tensor of shape (batch_size, state_dim)
            
        Returns:
            Q-values tensor of shape (batch_size, action_dim)
        """
        features = self.feature_layer(state)
        
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        
        # Combine value and advantage
        # Q = V + (A - mean(A))
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        return q_values
        
    def get_action(self, state: torch.Tensor) -> int:
        """Get the greedy action for a given state."""
        with torch.no_grad():
            if state.dim() == 1:
                state = state.unsqueeze(0)
            q_values = self.forward(state)
            return q_values.argmax(dim=1).item()


if __name__ == "__main__":
    # Test the networks
    print("Testing Q-Networks...")
    
    # Create networks
    q_net = QNetwork()
    dueling_net = DuelingQNetwork()
    
    # Test forward pass
    batch_size = 32
    test_states = torch.randn(batch_size, STATE_DIM)
    
    q_values = q_net(test_states)
    dueling_q_values = dueling_net(test_states)
    
    print(f"\nQNetwork:")
    print(f"  Input shape: {test_states.shape}")
    print(f"  Output shape: {q_values.shape}")
    print(f"  Sample Q-values: {q_values[0, :5].detach().numpy()}")
    
    print(f"\nDuelingQNetwork:")
    print(f"  Output shape: {dueling_q_values.shape}")
    print(f"  Sample Q-values: {dueling_q_values[0, :5].detach().numpy()}")
    
    # Test action selection
    single_state = torch.randn(STATE_DIM)
    action = q_net.get_action(single_state)
    print(f"\nSelected action: {action}")
    print(f"Q-value for action: {q_net.get_q_value(single_state, action):.4f}")
    
    # Count parameters
    q_params = sum(p.numel() for p in q_net.parameters())
    dueling_params = sum(p.numel() for p in dueling_net.parameters())
    print(f"\nQNetwork parameters: {q_params:,}")
    print(f"DuelingQNetwork parameters: {dueling_params:,}")
    
    print("\nNetwork tests complete!")
