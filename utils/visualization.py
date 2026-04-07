"""
Visualization Utilities for RL Crop Management

This module provides plotting functions for:
- Training progress (rewards, losses)
- Policy analysis (action distributions)
- Episode summaries
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RESULTS_DIR, N_LEVELS, IRRIGATION_LEVELS, get_action_from_index


# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def plot_training_curves(rewards: List[float], 
                         losses: List[float] = None,
                         epsilons: List[float] = None,
                         window: int = 50,
                         save_path: Optional[str] = None):
    """
    Plot training progress curves.
    
    Args:
        rewards: List of episode rewards
        losses: List of training losses (optional)
        epsilons: List of epsilon values (optional)
        window: Moving average window size
        save_path: Path to save the figure (optional)
    """
    num_plots = 1 + (losses is not None) + (epsilons is not None)
    fig, axes = plt.subplots(num_plots, 1, figsize=(12, 4 * num_plots))
    
    if num_plots == 1:
        axes = [axes]
        
    # Plot rewards
    ax = axes[0]
    episodes = range(1, len(rewards) + 1)
    ax.plot(episodes, rewards, alpha=0.3, label='Episode Reward')
    
    # Moving average
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(rewards) + 1), moving_avg, 
                linewidth=2, label=f'{window}-Episode Moving Avg')
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Reward')
    ax.set_title('Training Reward Progress')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot losses if provided
    if losses is not None:
        ax = axes[1]
        ax.plot(losses, alpha=0.5)
        
        if len(losses) >= 100:
            moving_avg = np.convolve(losses, np.ones(100)/100, mode='valid')
            ax.plot(range(100, len(losses) + 1), moving_avg, linewidth=2)
            
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss')
        ax.grid(True, alpha=0.3)
        
    # Plot epsilon if provided
    if epsilons is not None:
        ax = axes[-1] if losses is not None else axes[1]
        ax.plot(epsilons, linewidth=2, color='orange')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Epsilon')
        ax.set_title('Exploration Rate (ε)')
        ax.grid(True, alpha=0.3)
        
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training curves to {save_path}")
        
    plt.show()
    

def plot_action_distribution(action_counts: Dict[int, int] = None,
                             action_history: List[int] = None,
                             save_path: Optional[str] = None):
    """
    Plot the distribution of actions taken by the agent.
    
    Args:
        action_counts: Dictionary mapping action index to count
        action_history: List of action indices taken
        save_path: Path to save the figure
    """
    if action_history is not None:
        action_counts = {}
        for action in action_history:
            action_counts[action] = action_counts.get(action, 0) + 1
            
    if action_counts is None:
        print("No action data provided")
        return
        
    # Create 2D heatmap for N × Irrigation combinations
    n_levels = len(N_LEVELS)
    irr_levels = len(IRRIGATION_LEVELS)
    
    heatmap = np.zeros((n_levels, irr_levels))
    
    for action, count in action_counts.items():
        n_idx = action // irr_levels
        irr_idx = action % irr_levels
        if n_idx < n_levels:
            heatmap[n_idx, irr_idx] = count
            
    # Normalize
    if heatmap.sum() > 0:
        heatmap = heatmap / heatmap.sum() * 100
        
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(heatmap, 
                annot=True, 
                fmt='.1f',
                xticklabels=IRRIGATION_LEVELS,
                yticklabels=N_LEVELS,
                cmap='YlOrRd',
                ax=ax)
    
    ax.set_xlabel('Irrigation (mm)')
    ax.set_ylabel('Nitrogen (kg/ha)')
    ax.set_title('Action Distribution (% of total)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved action distribution to {save_path}")
        
    plt.show()
    

def plot_episode_summary(n_applied: List[float],
                         water_applied: List[float],
                         yields: List[float],
                         profits: List[float] = None,
                         save_path: Optional[str] = None):
    """
    Plot summary of episode results.
    
    Args:
        n_applied: List of total N applied per episode
        water_applied: List of total water applied per episode
        yields: List of final yields per episode
        profits: List of profits per episode (optional)
        save_path: Path to save the figure
    """
    num_plots = 3 if profits is None else 4
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    episodes = range(1, len(n_applied) + 1)
    
    # N applied
    axes[0].plot(episodes, n_applied, 'g-', alpha=0.7)
    axes[0].axhline(np.mean(n_applied), color='g', linestyle='--', 
                    label=f'Mean: {np.mean(n_applied):.1f}')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('N Applied (kg/ha)')
    axes[0].set_title('Nitrogen Application')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Water applied
    axes[1].plot(episodes, water_applied, 'b-', alpha=0.7)
    axes[1].axhline(np.mean(water_applied), color='b', linestyle='--',
                    label=f'Mean: {np.mean(water_applied):.1f}')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Water Applied (mm)')
    axes[1].set_title('Irrigation')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Yields
    axes[2].plot(episodes, yields, 'orange', alpha=0.7)
    axes[2].axhline(np.mean(yields), color='orange', linestyle='--',
                    label=f'Mean: {np.mean(yields):.0f}')
    axes[2].set_xlabel('Episode')
    axes[2].set_ylabel('Yield (kg/ha)')
    axes[2].set_title('Crop Yield')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    # Profits or N vs Yield scatter
    if profits is not None:
        axes[3].plot(episodes, profits, 'purple', alpha=0.7)
        axes[3].axhline(np.mean(profits), color='purple', linestyle='--',
                        label=f'Mean: ${np.mean(profits):.2f}')
        axes[3].set_xlabel('Episode')
        axes[3].set_ylabel('Profit ($)')
        axes[3].set_title('Economic Profit')
        axes[3].legend()
    else:
        axes[3].scatter(n_applied, yields, alpha=0.5, c=water_applied, cmap='Blues')
        axes[3].set_xlabel('N Applied (kg/ha)')
        axes[3].set_ylabel('Yield (kg/ha)')
        axes[3].set_title('N Application vs Yield')
        plt.colorbar(axes[3].collections[0], ax=axes[3], label='Water (mm)')
        
    axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved episode summary to {save_path}")
        
    plt.show()


def plot_policy_comparison(baseline_results: Dict,
                          trained_results: Dict,
                          save_path: Optional[str] = None):
    """
    Compare trained policy against baseline.
    
    Args:
        baseline_results: Dictionary with baseline policy metrics
        trained_results: Dictionary with trained policy metrics
        save_path: Path to save the figure
    """
    metrics = ['mean_yield', 'mean_profit', 'mean_n_applied', 'mean_water_applied']
    labels = ['Yield\n(kg/ha)', 'Profit\n($)', 'N Applied\n(kg/ha)', 'Water\n(mm)']
    
    baseline_vals = [baseline_results.get(m, 0) for m in metrics]
    trained_vals = [trained_results.get(m, 0) for m in metrics]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars1 = ax.bar(x - width/2, baseline_vals, width, label='Baseline', color='gray', alpha=0.7)
    bars2 = ax.bar(x + width/2, trained_vals, width, label='DQN Trained', color='green', alpha=0.7)
    
    ax.set_ylabel('Value')
    ax.set_title('Policy Comparison: Baseline vs DQN Trained')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, val in zip(bars1, baseline_vals):
        ax.annotate(f'{val:.0f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha='center', va='bottom', fontsize=9)
    for bar, val in zip(bars2, trained_vals):
        ax.annotate(f'{val:.0f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha='center', va='bottom', fontsize=9)
        
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved policy comparison to {save_path}")
        
    plt.show()


def save_training_plots(training_history: Dict, save_dir: str = RESULTS_DIR):
    """
    Save all training plots to the results directory.
    
    Args:
        training_history: Dictionary containing training data
        save_dir: Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Training curves
    if 'rewards' in training_history:
        plot_training_curves(
            rewards=training_history['rewards'],
            losses=training_history.get('losses'),
            epsilons=training_history.get('epsilons'),
            save_path=os.path.join(save_dir, 'training_curves.png')
        )
        
    # Action distribution
    if 'actions' in training_history:
        plot_action_distribution(
            action_history=training_history['actions'],
            save_path=os.path.join(save_dir, 'action_distribution.png')
        )
        
    # Episode summary
    if all(k in training_history for k in ['n_applied', 'water_applied', 'yields']):
        plot_episode_summary(
            n_applied=training_history['n_applied'],
            water_applied=training_history['water_applied'],
            yields=training_history['yields'],
            profits=training_history.get('profits'),
            save_path=os.path.join(save_dir, 'episode_summary.png')
        )
        
    print(f"All plots saved to {save_dir}")


if __name__ == "__main__":
    # Test visualization functions with dummy data
    print("Testing visualization functions...")
    
    # Generate dummy data
    np.random.seed(42)
    n_episodes = 100
    
    rewards = np.cumsum(np.random.randn(n_episodes) * 0.1) + np.linspace(0, 5, n_episodes)
    losses = np.exp(-np.linspace(0, 3, n_episodes * 10)) + np.random.rand(n_episodes * 10) * 0.1
    epsilons = [max(0.01, 1.0 * (0.995 ** i)) for i in range(n_episodes)]
    
    actions = np.random.randint(0, 35, size=n_episodes * 10)
    n_applied = np.random.uniform(50, 150, n_episodes)
    water_applied = np.random.uniform(50, 200, n_episodes)
    yields = 8000 + n_applied * 20 + water_applied * 5 + np.random.randn(n_episodes) * 500
    profits = yields * 0.15 - n_applied * 1.1 - water_applied * 0.05
    
    print("\nPlotting training curves...")
    plot_training_curves(rewards.tolist(), losses.tolist(), epsilons)
    
    print("\nPlotting action distribution...")
    plot_action_distribution(action_history=actions.tolist())
    
    print("\nPlotting episode summary...")
    plot_episode_summary(n_applied.tolist(), water_applied.tolist(), 
                        yields.tolist(), profits.tolist())
    
    print("\nVisualization tests complete!")
