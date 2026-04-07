import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from typing import Optional

from config import (
    PARTIAL_STATE_DIM, NUM_ACTIONS, IL_LEARNING_RATE, 
    PARTIAL_STATE_INDICES
)

class StudentNetwork(nn.Module):
    """
    Student Network for Imitation Learning.
    Takes partial observations and predicts action probabilities.
    """
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list = [64, 64]):
        super(StudentNetwork, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
            
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)

class ImitationAgent:
    """
    Imitation Learning Agent (Student).
    Learns to mimic the Expert using partial observations.
    """
    def __init__(self, 
                 state_dim: int = PARTIAL_STATE_DIM,
                 action_dim: int = NUM_ACTIONS,
                 learning_rate: float = IL_LEARNING_RATE,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        
        self.device = device
        self.model = StudentNetwork(state_dim, action_dim).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()
        
    def train(self, states: np.ndarray, actions: np.ndarray, epochs: int = 10, batch_size: int = 64):
        """
        Train the student model on expert demonstrations.
        
        Args:
            states: Array of partial states (N, PARTIAL_STATE_DIM)
            actions: Array of expert actions (N,)
            epochs: Number of training epochs
            batch_size: Mini-batch size
        """
        self.model.train()
        
        # Convert to tensors
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)
        
        dataset_size = len(states)
        indices = np.arange(dataset_size)
        
        history = {'loss': [], 'accuracy': []}
        
        for epoch in range(epochs):
            np.random.shuffle(indices)
            epoch_loss = 0
            correct = 0
            
            for start_idx in range(0, dataset_size, batch_size):
                end_idx = min(start_idx + batch_size, dataset_size)
                batch_indices = indices[start_idx:end_idx]
                
                batch_states = states_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                
                # Forward pass
                logits = self.model(batch_states)
                loss = self.criterion(logits, batch_actions)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
                
                # Calculate accuracy
                preds = torch.argmax(logits, dim=1)
                correct += (preds == batch_actions).sum().item()
                
            avg_loss = epoch_loss / (dataset_size / batch_size)
            accuracy = correct / dataset_size
            
            history['loss'].append(avg_loss)
            history['accuracy'].append(accuracy)
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Acc: {accuracy:.4f}")
                
        return history
    
    def predict(self, state: np.ndarray) -> int:
        """
        Predict action for a given state (partial observation).
        """
        self.model.eval()
        with torch.no_grad():
            # Ensure state is partial
            if len(state) > PARTIAL_STATE_DIM:
                state = state[PARTIAL_STATE_INDICES]
                
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            logits = self.model(state_tensor)
            action = torch.argmax(logits, dim=1).item()
            
        return action
    
    def save(self, path: str):
        torch.save(self.model.state_dict(), path)
        print(f"Student model saved to {path}")
        
    def load(self, path: str):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        print(f"Student model loaded from {path}")
