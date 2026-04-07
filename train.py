"""
Training Script for RL Crop Management

This script trains the DQN agent to optimize fertilization and irrigation
decisions using the DSSAT crop simulation environment.

Usage:
    python train.py [--episodes N] [--eval-interval N] [--use-mock]

Based on: "Optimizing Crop Management with Reinforcement Learning 
          and Imitation Learning" (arXiv 2209.09991)
"""

import os
import sys
import argparse
import numpy as np
from datetime import datetime
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import (
    NUM_EPISODES, EVAL_INTERVAL, EVAL_EPISODES, SAVE_INTERVAL,
    SEED, RESULTS_DIR, LOGS_DIR, MODELS_DIR
)
from environment.dssat_gym_env import DSSATGymEnv
from agent.dqn_agent import DQNAgent
from utils.visualization import save_training_plots, plot_training_curves


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train DQN agent for crop management')
    
    parser.add_argument('--episodes', type=int, default=NUM_EPISODES,
                        help=f'Number of training episodes (default: {NUM_EPISODES})')
    parser.add_argument('--eval-interval', type=int, default=EVAL_INTERVAL,
                        help=f'Evaluate every N episodes (default: {EVAL_INTERVAL})')
    parser.add_argument('--save-interval', type=int, default=SAVE_INTERVAL,
                        help=f'Save model every N episodes (default: {SAVE_INTERVAL})')
    parser.add_argument('--use-mock', action='store_true',
                        help='Use mock DSSAT environment (for testing)')
    parser.add_argument('--seed', type=int, default=SEED,
                        help=f'Random seed (default: {SEED})')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--double-dqn', action='store_true', default=True,
                        help='Use Double DQN (default: True)')
    parser.add_argument('--dueling', action='store_true', default=False,
                        help='Use Dueling network architecture')
    
    return parser.parse_args()


def train(args):
    """
    Main training loop.
    
    Args:
        args: Command line arguments
    """
    print("=" * 60)
    print("RL Crop Management Training")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Episodes: {args.episodes}")
    print(f"  Eval interval: {args.eval_interval}")
    print(f"  Use mock: {args.use_mock}")
    print(f"  Double DQN: {args.double_dqn}")
    print(f"  Dueling: {args.dueling}")
    print(f"  Seed: {args.seed}")
    
    # Create environment
    print("\nInitializing environment...")
    env = DSSATGymEnv(use_mock=args.use_mock)
    
    # Create agent
    print("Initializing DQN agent...")
    agent = DQNAgent(
        use_double_dqn=args.double_dqn,
        use_dueling=args.dueling,
        seed=args.seed
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        agent.load(args.resume)
        start_episode = agent.episode
    else:
        start_episode = 0
        
    # Training history
    history = {
        'rewards': [],
        'losses': [],
        'epsilons': [],
        'n_applied': [],
        'water_applied': [],
        'yields': [],
        'profits': [],
        'actions': [],
        'eval_rewards': [],
        'eval_episodes': []
    }
    
    # Training loop
    print(f"\nStarting training from episode {start_episode + 1}...")
    print("-" * 60)
    
    best_eval_reward = float('-inf')
    
    for episode in tqdm(range(start_episode, args.episodes), 
                        desc="Training", unit="ep"):
        # Reset environment
        state, info = env.reset(seed=args.seed + episode)
        episode_reward = 0
        episode_actions = []
        done = False
        truncated = False
        
        # Episode loop
        while not (done or truncated):
            # Select action
            action = agent.select_action(state, training=True)
            episode_actions.append(action)
            
            # Take step
            next_state, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            
            # Store transition
            agent.store_transition(state, action, reward, next_state, done or truncated)
            
            # Train
            loss = agent.train_step()
            if loss is not None:
                history['losses'].append(loss)
                
            state = next_state
            
        # Episode complete
        history['rewards'].append(episode_reward)
        history['epsilons'].append(agent.get_epsilon())
        history['actions'].extend(episode_actions)
        
        # Store episode metrics
        if 'yield' in info:
            history['yields'].append(info['yield'])
        if 'profit' in info:
            history['profits'].append(info['profit'])
        if 'total_n' in info:
            history['n_applied'].append(info['total_n'])
        if 'total_water' in info:
            history['water_applied'].append(info['total_water'])
            
        # Decay epsilon
        agent.decay_epsilon()
        
        # Logging
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(history['rewards'][-10:])
            tqdm.write(f"Episode {episode + 1}: Reward={episode_reward:.4f}, "
                      f"Avg(10)={avg_reward:.4f}, ε={agent.get_epsilon():.4f}")
            
        # Evaluation
        if (episode + 1) % args.eval_interval == 0:
            eval_results = agent.evaluate_policy(env, num_episodes=EVAL_EPISODES)
            history['eval_rewards'].append(eval_results['mean_reward'])
            history['eval_episodes'].append(episode + 1)
            
            tqdm.write(f"\n{'='*40}")
            tqdm.write(f"Evaluation at episode {episode + 1}:")
            tqdm.write(f"  Mean reward: {eval_results['mean_reward']:.4f} ± {eval_results['std_reward']:.4f}")
            if 'mean_yield' in eval_results:
                tqdm.write(f"  Mean yield: {eval_results['mean_yield']:.0f} kg/ha")
            if 'mean_profit' in eval_results:
                tqdm.write(f"  Mean profit: ${eval_results['mean_profit']:.2f}")
            tqdm.write(f"{'='*40}\n")
            
            # Save best model
            if eval_results['mean_reward'] > best_eval_reward:
                best_eval_reward = eval_results['mean_reward']
                agent.save(os.path.join(MODELS_DIR, 'best_model.pth'))
                
        # Save checkpoint
        if (episode + 1) % args.save_interval == 0:
            agent.save(os.path.join(MODELS_DIR, f'checkpoint_ep{episode + 1}.pth'))
            
    # Training complete
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    
    # Final save
    agent.save(os.path.join(MODELS_DIR, 'final_model.pth'))
    
    # Save training history
    history_path = os.path.join(LOGS_DIR, 'training_history.npz')
    np.savez(history_path, **history)
    print(f"Training history saved to {history_path}")
    
    # Generate and save plots
    print("\nGenerating training plots...")
    save_training_plots(history, RESULTS_DIR)
    
    # Final statistics
    print("\nTraining Statistics:")
    print(f"  Total episodes: {args.episodes}")
    print(f"  Final epsilon: {agent.get_epsilon():.4f}")
    print(f"  Best eval reward: {best_eval_reward:.4f}")
    
    if history['yields']:
        print(f"  Mean yield: {np.mean(history['yields']):.0f} ± {np.std(history['yields']):.0f} kg/ha")
    if history['profits']:
        print(f"  Mean profit: ${np.mean(history['profits']):.2f}")
        
    return agent, history


def main():
    """Main entry point."""
    args = parse_args()
    
    # Create directories
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    try:
        agent, history = train(args)
        print("\nTraining completed successfully!")
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        print("Progress has been saved.")
        
    except Exception as e:
        print(f"\nError during training: {e}")
        raise


if __name__ == "__main__":
    main()
