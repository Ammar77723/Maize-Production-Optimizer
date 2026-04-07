import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from typing import Optional, Tuple, Dict, List

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    STATE_DIM, NUM_ACTIONS, HIDDEN_DIMS, SEED, MODELS_DIR,
    PPO_LEARNING_RATE, PPO_GAMMA, PPO_GAE_LAMBDA, PPO_CLIP_RATIO,
    PPO_UPDATE_EPOCHS, PPO_BATCH_SIZE, PPO_ENTROPY_COEF,
    PPO_VALUE_COEF, PPO_MAX_GRAD_NORM,
    get_action_from_index
)

class ActorCritic(nn.Module):
    """
    Actor-Critic Network for PPO.
    """
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int]):
        super(ActorCritic, self).__init__()
        
        # Shared feature extractor
        self.features = nn.Sequential(
            nn.Linear(state_dim, hidden_dims[0]),
            nn.Tanh(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.Tanh()
        )
        
        # Actor head (Policy)
        self.actor = nn.Sequential(
            nn.Linear(hidden_dims[1], action_dim),
            nn.Softmax(dim=-1)
        )
        
        # Critic head (Value)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dims[1], 1)
        )
        
    def forward(self, state):
        features = self.features(state)
        action_probs = self.actor(features)
        value = self.critic(features)
        return action_probs, value
        
    def evaluate(self, state, action):
        action_probs, value = self.forward(state)
        dist = Categorical(action_probs)
        
        action_log_probs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        
        return action_log_probs, value, dist_entropy

class PPOAgent:
    """
    Proximal Policy Optimization (PPO) Agent.
    """
    def __init__(self,
                 state_dim: int = STATE_DIM,
                 action_dim: int = NUM_ACTIONS,
                 lr: float = PPO_LEARNING_RATE,
                 gamma: float = PPO_GAMMA,
                 gae_lambda: float = PPO_GAE_LAMBDA,
                 clip_ratio: float = PPO_CLIP_RATIO,
                 update_epochs: int = PPO_UPDATE_EPOCHS,
                 batch_size: int = PPO_BATCH_SIZE,
                 entropy_coef: float = PPO_ENTROPY_COEF,
                 value_coef: float = PPO_VALUE_COEF,
                 max_grad_norm: float = PPO_MAX_GRAD_NORM,
                 seed: Optional[int] = SEED,
                 device: Optional[str] = None):
        
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        print(f"PPO Agent using device: {self.device}")
        
        self.policy = ActorCritic(state_dim, action_dim, HIDDEN_DIMS).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.update_epochs = update_epochs
        self.batch_size = batch_size
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        
        # Memory for trajectories
        self.memory = []
        
    def select_action(self, state: np.ndarray) -> Tuple[int, float]:
        """
        Select action from policy.
        Returns action and log probability.
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action_probs, _ = self.policy(state_tensor)
            dist = Categorical(action_probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            
        return action.item(), log_prob.item()
        
    def store_transition(self, transition):
        """Store transition (state, action, log_prob, reward, done)."""
        self.memory.append(transition)
        
    def update(self):
        """Update policy using PPO."""
        if not self.memory:
            return
            
        # Unpack memory
        states, actions, old_log_probs, rewards, dones = zip(*self.memory)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(np.array(actions)).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(old_log_probs)).to(self.device)
        rewards = torch.FloatTensor(np.array(rewards)).to(self.device)
        dones = torch.FloatTensor(np.array(dones)).to(self.device)
        
        # Calculate Returns and Advantages (GAE)
        with torch.no_grad():
            _, values = self.policy(states)
            values = values.squeeze()
            
        returns = []
        advantages = []
        gae = 0
        
        # Iterate backwards
        next_value = 0
        for i in reversed(range(len(rewards))):
            if i == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[i]
            else:
                next_non_terminal = 1.0 - dones[i]
                next_value = values[i+1]
                
            delta = rewards[i] + self.gamma * next_value * next_non_terminal - values[i]
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            
            returns.insert(0, gae + values[i])
            advantages.insert(0, gae)
            
        returns = torch.FloatTensor(returns).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO Update Loop
        dataset_size = len(states)
        indices = np.arange(dataset_size)
        
        for _ in range(self.update_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, dataset_size, self.batch_size):
                end = start + self.batch_size
                idx = indices[start:end]
                
                batch_states = states[idx]
                batch_actions = actions[idx]
                batch_old_log_probs = old_log_probs[idx]
                batch_returns = returns[idx]
                batch_advantages = advantages[idx]
                
                # Evaluate current policy
                new_log_probs, state_values, dist_entropy = self.policy.evaluate(batch_states, batch_actions)
                state_values = state_values.squeeze()
                
                # Ratio
                ratios = torch.exp(new_log_probs - batch_old_log_probs)
                
                # Surrogate Loss
                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1 - self.clip_ratio, 1 + self.clip_ratio) * batch_advantages
                
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = nn.MSELoss()(state_values, batch_returns)
                entropy_loss = -dist_entropy.mean()
                
                loss = actor_loss + self.value_coef * critic_loss + self.entropy_coef * entropy_loss
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
        # Clear memory
        self.memory = []
        
    def save(self, filepath: Optional[str] = None):
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, 'ppo_agent.pth')
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.policy.state_dict(), filepath)
        print(f"PPO Agent saved to {filepath}")
        
    def load(self, filepath: Optional[str] = None):
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, 'ppo_agent.pth')
        if os.path.exists(filepath):
            self.policy.load_state_dict(torch.load(filepath, map_location=self.device))
            print(f"PPO Agent loaded from {filepath}")
        else:
            print(f"No checkpoint found at {filepath}")
            
    def get_action_explanation(self, state: np.ndarray) -> str:
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs, _ = self.policy(state_tensor)
            probs = probs.squeeze().cpu().numpy()
            
        best_action = np.argmax(probs)
        n, w = get_action_from_index(best_action)
        
        explanation = f"PPO Selected Action: N={n}, W={w}\n"
        explanation += f"Probability: {probs[best_action]:.4f}\n"
        return explanation
