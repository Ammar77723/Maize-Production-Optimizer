"""
Evaluation Script for RL Crop Management

This script evaluates trained DQN policies against baseline policies
and generates comparison reports.

Usage:
    python evaluate.py [--model path] [--episodes N]
"""

import os
import sys
import argparse
import numpy as np
from typing import Dict

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import (
    MODELS_DIR, RESULTS_DIR, EVAL_EPISODES,
    N_LEVELS, IRRIGATION_LEVELS, get_action_from_index
)
from environment.dssat_gym_env import DSSATGymEnv
from agent.dqn_agent import DQNAgent
from utils.visualization import plot_policy_comparison, plot_episode_summary


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate trained DQN agent')
    
    parser.add_argument('--model', type=str, 
                        default=os.path.join(MODELS_DIR, 'best_model.pth'),
                        help='Path to trained model')
    parser.add_argument('--episodes', type=int, default=EVAL_EPISODES,
                        help=f'Number of evaluation episodes (default: {EVAL_EPISODES})')
    parser.add_argument('--use-mock', action='store_true',
                        help='Use mock environment')
    parser.add_argument('--compare-baseline', action='store_true', default=True,
                        help='Compare against baseline policies')
    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed episode information')
    
    return parser.parse_args()


class BaselinePolicy:
    """
    Baseline policies for comparison.
    
    These represent common management practices:
    1. Random: Random actions
    2. Fixed: Fixed schedule (N at specific days)
    3. Conservative: Low inputs
    4. Aggressive: High inputs
    """
    
    def __init__(self, policy_type: str = 'fixed'):
        """
        Initialize baseline policy.
        
        Args:
            policy_type: One of 'random', 'fixed', 'conservative', 'aggressive'
        """
        self.policy_type = policy_type
        self.step_count = 0
        
    def reset(self):
        """Reset for new episode."""
        self.step_count = 0
        
    def select_action(self, state: np.ndarray) -> int:
        """
        Select action based on policy type.
        
        Args:
            state: Current state (ignored for most baselines)
            
        Returns:
            Action index
        """
        self.step_count += 1
        
        if self.policy_type == 'random':
            return np.random.randint(len(N_LEVELS) * len(IRRIGATION_LEVELS))
            
        elif self.policy_type == 'fixed':
            # Apply N at weeks 2, 5, 8; irrigation when needed
            n_idx = 0
            irr_idx = 0
            
            if self.step_count in [2, 5, 8]:  # Key growth stages
                n_idx = 4  # 20 kg N/ha
            if self.step_count in [3, 6, 9, 12]:  # Regular irrigation
                irr_idx = 2  # 10 mm
                
            return n_idx * len(IRRIGATION_LEVELS) + irr_idx
            
        elif self.policy_type == 'conservative':
            # Low inputs
            n_idx = 1 if self.step_count % 4 == 0 else 0  # 5 kg N/ha every 4 weeks
            irr_idx = 1 if self.step_count % 3 == 0 else 0  # 5 mm every 3 weeks
            return n_idx * len(IRRIGATION_LEVELS) + irr_idx
            
        elif self.policy_type == 'aggressive':
            # High inputs
            n_idx = 5  # 25 kg N/ha
            irr_idx = 3  # 15 mm
            return n_idx * len(IRRIGATION_LEVELS) + irr_idx
            
        else:
            return 0  # No action


def evaluate_policy(env, agent, num_episodes: int, verbose: bool = False) -> Dict:
    """
    Evaluate a policy over multiple episodes.
    
    Args:
        env: Gymnasium environment
        agent: Agent with select_action method
        num_episodes: Number of episodes to run
        verbose: Whether to print episode details
        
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
        
        # Reset baseline if applicable
        if hasattr(agent, 'reset'):
            agent.reset()
            
        while not (done or truncated):
            if hasattr(agent, 'select_action'):
                if hasattr(agent, 'training_step'):  # DQN agent
                    action = agent.select_action(state, training=False)
                else:  # Baseline
                    action = agent.select_action(state)
            else:
                action = 0
                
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
            
        if verbose:
            print(f"Episode {ep + 1}: Reward={episode_reward:.4f}, "
                  f"Yield={info.get('yield', 'N/A')}, "
                  f"N={info.get('total_n', 'N/A'):.0f}")
            
    results = {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'min_reward': np.min(rewards),
        'max_reward': np.max(rewards),
        'rewards': rewards
    }
    
    if yields:
        results['mean_yield'] = np.mean(yields)
        results['std_yield'] = np.std(yields)
        results['yields'] = yields
    if profits:
        results['mean_profit'] = np.mean(profits)
        results['profits'] = profits
    if n_applied_list:
        results['mean_n_applied'] = np.mean(n_applied_list)
        results['n_applied'] = n_applied_list
    if water_applied_list:
        results['mean_water_applied'] = np.mean(water_applied_list)
        results['water_applied'] = water_applied_list
        
    return results


def main():
    """Main evaluation function."""
    args = parse_args()
    
    print("=" * 60)
    print("RL Crop Management Evaluation")
    print("=" * 60)
    
    # Create environment
    print("\nInitializing environment...")
    env = DSSATGymEnv(use_mock=args.use_mock)
    
    # Load trained agent
    print(f"Loading model from {args.model}...")
    agent = DQNAgent()
    
    if os.path.exists(args.model):
        agent.load(args.model)
    else:
        print(f"Warning: Model file not found at {args.model}")
        print("Evaluating untrained agent...")
        
    # Evaluate trained policy
    print(f"\nEvaluating trained DQN policy ({args.episodes} episodes)...")
    dqn_results = evaluate_policy(env, agent, args.episodes, args.verbose)
    
    print("\nDQN Policy Results:")
    print(f"  Mean reward: {dqn_results['mean_reward']:.4f} ± {dqn_results['std_reward']:.4f}")
    if 'mean_yield' in dqn_results:
        print(f"  Mean yield: {dqn_results['mean_yield']:.0f} ± {dqn_results.get('std_yield', 0):.0f} kg/ha")
    if 'mean_profit' in dqn_results:
        print(f"  Mean profit: ${dqn_results['mean_profit']:.2f}")
    if 'mean_n_applied' in dqn_results:
        print(f"  Mean N applied: {dqn_results['mean_n_applied']:.1f} kg/ha")
    if 'mean_water_applied' in dqn_results:
        print(f"  Mean water applied: {dqn_results['mean_water_applied']:.1f} mm")
        
    # Compare with baselines
    if args.compare_baseline:
        print("\n" + "-" * 60)
        print("Comparing with baseline policies...")
        
        baseline_results = {}
        
        for policy_type in ['random', 'fixed', 'conservative', 'aggressive']:
            print(f"\nEvaluating {policy_type} baseline...")
            baseline = BaselinePolicy(policy_type)
            results = evaluate_policy(env, baseline, args.episodes, False)
            baseline_results[policy_type] = results
            
            print(f"  {policy_type.capitalize()}: "
                  f"Reward={results['mean_reward']:.4f}, "
                  f"Yield={results.get('mean_yield', 'N/A')}")
            
        # Generate comparison table
        print("\n" + "=" * 60)
        print("Comparison Summary")
        print("=" * 60)
        print(f"{'Policy':<15} {'Reward':>12} {'Yield':>12} {'Profit':>12} {'N Applied':>12}")
        print("-" * 60)
        
        print(f"{'DQN Trained':<15} {dqn_results['mean_reward']:>12.4f} "
              f"{dqn_results.get('mean_yield', 0):>12.0f} "
              f"${dqn_results.get('mean_profit', 0):>11.2f} "
              f"{dqn_results.get('mean_n_applied', 0):>12.1f}")
              
        for policy_type, results in baseline_results.items():
            print(f"{policy_type.capitalize():<15} {results['mean_reward']:>12.4f} "
                  f"{results.get('mean_yield', 0):>12.0f} "
                  f"${results.get('mean_profit', 0):>11.2f} "
                  f"{results.get('mean_n_applied', 0):>12.1f}")
                  
        # Calculate improvements
        fixed_baseline = baseline_results['fixed']
        if 'mean_yield' in dqn_results and 'mean_yield' in fixed_baseline:
            yield_improvement = ((dqn_results['mean_yield'] - fixed_baseline['mean_yield']) 
                                / fixed_baseline['mean_yield'] * 100)
            print(f"\nDQN yield improvement over fixed baseline: {yield_improvement:+.1f}%")
            
        if 'mean_profit' in dqn_results and 'mean_profit' in fixed_baseline:
            profit_improvement = ((dqn_results['mean_profit'] - fixed_baseline['mean_profit'])
                                 / abs(fixed_baseline['mean_profit']) * 100)
            print(f"DQN profit improvement over fixed baseline: {profit_improvement:+.1f}%")
            
        # Generate comparison plot
        print("\nGenerating comparison plots...")
        plot_policy_comparison(
            fixed_baseline, dqn_results,
            save_path=os.path.join(RESULTS_DIR, 'policy_comparison.png')
        )
        
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
