"""
Configuration file for RL Crop Management with DSSAT48

This file contains all hyperparameters and settings for:
1. DSSAT48 simulator integration
2. Deep Q-Network (DQN) training
3. Environment configuration

Based on: "Optimizing Crop Management with Reinforcement Learning 
          and Imitation Learning" (arXiv 2209.09991)
"""

import os

# =============================================================================
# DSSAT48 Configuration
# =============================================================================

# Path to your DSSAT48 installation
DSSAT_PATH = r"C:\DSSAT48"

# DSSAT executable name
DSSAT_EXE = "DSCSM048.EXE"

# Crop model to use (MZCER = Maize CERES model)
CROP_MODEL = "MZCER048"

# Experiment file for Florida Maize
# Located in DSSAT48/Maize folder
EXPERIMENT_FILE = "UFGA8201.MZX"  # University of Florida, Gainesville

# Growing season parameters
PLANTING_DOY = 60   # Day of year for planting (early March)
HARVEST_DOY = 200   # Day of year for harvest (mid-July)
SEASON_LENGTH = HARVEST_DOY - PLANTING_DOY

# Decision frequency (days between management decisions)
DECISION_INTERVAL = 7  # Weekly decisions

# =============================================================================
# State Space Configuration (from paper Section 3.1)
# =============================================================================

# State variables extracted from DSSAT outputs
STATE_VARIABLES = [
    'DOY',      # Day of Year
    'DAP',      # Days After Planting
    'RAIN_CUM', # Cumulative Rainfall (mm)
    'SW',       # Soil Water content (fraction)
    'LAI',      # Leaf Area Index
    'CWAD',     # Crop Weight Above ground Dry matter (kg/ha)
    'NSTD',     # Nitrogen Stress Factor (0-1)
    'SWXD',     # Water Stress Factor (0-1)
]

STATE_DIM = len(STATE_VARIABLES)  # 8 state variables

# =============================================================================
# Action Space Configuration (from paper Section 3.2)
# =============================================================================

# Nitrogen fertilization levels (kg N/ha)
N_LEVELS = [0, 5, 10, 15, 20, 25, 30]

# Irrigation levels (mm)
IRRIGATION_LEVELS = [0, 5, 10, 15, 20]

# Total number of discrete actions
NUM_ACTIONS = len(N_LEVELS) * len(IRRIGATION_LEVELS)  # 7 * 5 = 35

# =============================================================================
# Reward Function Configuration (from paper Section 3.3)
# =============================================================================

# Economic parameters (USD)
MAIZE_PRICE = 0.15        # $/kg maize yield
N_COST = 1.10             # $/kg nitrogen applied
WATER_COST = 0.05         # $/mm irrigation water

# Environmental penalty
N_LEACHING_PENALTY = 2.0  # $/kg nitrogen leached

# Reward scaling
REWARD_SCALE = 0.001      # Scale rewards for stable training

# =============================================================================
# DQN Hyperparameters (from paper and standard DQN settings)
# =============================================================================

# Learning parameters
GAMMA = 0.99              # Discount factor
LEARNING_RATE = 1e-4      # Adam optimizer learning rate
BATCH_SIZE = 64           # Mini-batch size for training
BUFFER_SIZE = 100000      # Replay buffer capacity

# Exploration parameters (epsilon-greedy)
EPSILON_START = 1.0       # Initial exploration rate
EPSILON_END = 0.01        # Final exploration rate
EPSILON_DECAY = 0.995     # Decay rate per episode

# Target network
TARGET_UPDATE_TAU = 0.005  # Soft update coefficient
TARGET_UPDATE_FREQ = 1     # Update target every N steps

# Network architecture
HIDDEN_DIMS = [128, 128, 64]  # Hidden layer sizes

# =============================================================================
# Training Configuration
# =============================================================================

NUM_EPISODES = 500        # Total training episodes
EVAL_INTERVAL = 50        # Evaluate every N episodes
EVAL_EPISODES = 10        # Number of episodes for evaluation
SAVE_INTERVAL = 100       # Save model every N episodes

# Random seed for reproducibility
SEED = 42

# =============================================================================
# Paths and Directories
# =============================================================================

# Project root directory
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Results directory
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")

# Create directories if they don't exist
for dir_path in [RESULTS_DIR, MODELS_DIR, LOGS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# =============================================================================
# Imitation Learning Configuration (from paper Section 3.4)
# =============================================================================

# Partial State Variables (Student Observation)
# Excludes internal stress factors (NSTD, SWXD) which are hard to measure
PARTIAL_STATE_INDICES = [0, 1, 2, 3, 4, 5]  # DOY, DAP, RAIN_CUM, SW, LAI, CWAD
PARTIAL_STATE_DIM = len(PARTIAL_STATE_INDICES)

# IL Training Hyperparameters
IL_EPOCHS = 100
IL_BATCH_SIZE = 64
IL_LEARNING_RATE = 1e-3
IL_DATASET_SIZE = 10000  # Number of steps to collect from expert

# =============================================================================
# PPO Hyperparameters (Contribution)
# =============================================================================

PPO_LEARNING_RATE = 1e-3  # Increased from 3e-4
PPO_GAMMA = 0.99
PPO_GAE_LAMBDA = 0.95
PPO_CLIP_RATIO = 0.2
PPO_UPDATE_EPOCHS = 20    # Increased from 10
PPO_BATCH_SIZE = 64
PPO_ENTROPY_COEF = 0.05   # Increased from 0.01 for more exploration
PPO_VALUE_COEF = 0.5
PPO_MAX_GRAD_NORM = 0.5



def get_action_from_index(action_idx: int) -> tuple:
    """
    Convert discrete action index to (N_level, irrigation_level).
    
    Args:
        action_idx: Integer from 0 to NUM_ACTIONS-1
        
    Returns:
        Tuple of (nitrogen_amount, irrigation_amount)
    """
    n_idx = action_idx // len(IRRIGATION_LEVELS)
    irr_idx = action_idx % len(IRRIGATION_LEVELS)
    return N_LEVELS[n_idx], IRRIGATION_LEVELS[irr_idx]


def get_index_from_action(n_amount: int, irr_amount: int) -> int:
    """
    Convert (N_level, irrigation_level) to discrete action index.
    
    Args:
        n_amount: Nitrogen amount in kg/ha
        irr_amount: Irrigation amount in mm
        
    Returns:
        Action index from 0 to NUM_ACTIONS-1
    """
    n_idx = N_LEVELS.index(n_amount)
    irr_idx = IRRIGATION_LEVELS.index(irr_amount)
    return n_idx * len(IRRIGATION_LEVELS) + irr_idx


if __name__ == "__main__":
    # Print configuration summary
    print("=" * 60)
    print("RL Crop Management Configuration")
    print("=" * 60)
    print(f"\nDSSAT Path: {DSSAT_PATH}")
    print(f"Experiment: {EXPERIMENT_FILE}")
    print(f"\nState Space: {STATE_DIM} variables")
    print(f"Action Space: {NUM_ACTIONS} discrete actions")
    print(f"  - N levels: {N_LEVELS}")
    print(f"  - Irrigation levels: {IRRIGATION_LEVELS}")
    print(f"\nDQN Settings:")
    print(f"  - Learning rate: {LEARNING_RATE}")
    print(f"  - Batch size: {BATCH_SIZE}")
    print(f"  - Gamma: {GAMMA}")
    print(f"  - Episodes: {NUM_EPISODES}")
