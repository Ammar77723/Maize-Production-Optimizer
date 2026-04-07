# RL Crop Management with DSSAT48

## Overview

This project implements **Deep Reinforcement Learning (DQN)** for optimizing crop management decisions (nitrogen fertilization and irrigation) using the DSSAT48 crop simulation model.

**Based on:** "Optimizing Crop Management with Reinforcement Learning and Imitation Learning" (arXiv 2209.09991)

---

## 🚀 Quick Start Guide

### Step 1: Set Up Python Environment

```bash
# Create virtual environment
cd "d:\Uni\Semester 7\RL\Project"
python -m venv venv

# Activate virtual environment (Windows)
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Verify Installation

```bash
# Test configuration
python config.py

# Test environment (uses mock DSSAT for quick test)
python -c "from environment.dssat_gym_env import DSSATGymEnv; env = DSSATGymEnv(use_mock=True); print('Environment OK!')"

# Test agent
python -c "from agent.dqn_agent import DQNAgent; agent = DQNAgent(); print('Agent OK!')"
```

### Step 3: Train the Agent

```bash
# Quick test training (5 episodes with mock)
python train.py --episodes 5 --use-mock

# Full training with DSSAT
python train.py --episodes 500

# Resume from checkpoint
python train.py --resume models/checkpoint_ep100.pth
```

### Step 4: Evaluate the Agent

```bash
# Evaluate trained model
python evaluate.py --model models/best_model.pth

# Compare against baselines
python evaluate.py --compare-baseline
```

---

## 📁 Project Structure

```
RL_CROP_MANAGEMENT/
├── config.py              # Hyperparameters and DSSAT settings
├── train.py               # Main training script
├── evaluate.py            # Evaluation and comparison
├── requirements.txt       # Python dependencies
│
├── dssat_interface/       # DSSAT48 integration
│   ├── dssat_runner.py    # Subprocess control of DSSAT
│   ├── file_manager.py    # FileX manipulation
│   └── output_parser.py   # Parse DSSAT outputs
│
├── environment/           # Gymnasium environment
│   └── dssat_gym_env.py   # Gym wrapper for DSSAT
│
├── agent/                 # DQN implementation
│   ├── networks.py        # Q-network architectures
│   ├── replay_buffer.py   # Experience replay
│   └── dqn_agent.py       # Main DQN agent
│
├── utils/                 # Visualization
│   └── visualization.py   # Training plots
│
├── results/               # Output plots (created during training)
├── models/                # Saved models (created during training)
└── logs/                  # Training logs (created during training)
```

---

## 🎮 How It Works

### State Space (8 variables)
| Variable | Description | Range |
|----------|-------------|-------|
| DOY | Day of Year | 0-1 (normalized) |
| DAP | Days After Planting | 0-1 |
| RAIN_CUM | Cumulative Rainfall | 0-1 |
| SW | Soil Water Content | 0-1 |
| LAI | Leaf Area Index | 0-1 |
| CWAD | Crop Biomass | 0-1 |
| NSTD | Nitrogen Stress | 0-1 |
| SWXD | Water Stress | 0-1 |

### Action Space (35 discrete actions)
- **Nitrogen**: [0, 5, 10, 15, 20, 25, 30] kg N/ha
- **Irrigation**: [0, 5, 10, 15, 20] mm

### Reward Function
```
R = (yield × price) - (N × cost) - (water × cost) - (N_leached × penalty)
```

---

## ⚙️ Configuration

Edit `config.py` to modify:

```python
# DSSAT path (update this!)
DSSAT_PATH = r"C:\Users\hp\Desktop\DSSAT48\DSSAT48"

# Training hyperparameters
NUM_EPISODES = 500    # Total training episodes
LEARNING_RATE = 1e-4  # Neural network learning rate
GAMMA = 0.99          # Discount factor
BATCH_SIZE = 64       # Mini-batch size
```

---

## 📊 Expected Results

After training, you should see:
- **Reward curves** increasing over episodes
- **Yield improvement** of ~20-45% over baseline policies
- **Optimized N application** (~80-120 kg/ha total season)
- **Reduced environmental impact** (lower N leaching)

### Output Graphs and Training Results

Below are the visualizations showcasing the performance and outputs of the various agents trained:

#### Action Distribution
![Action Distribution](results/action_distribution.png)

#### Comparison Boxplot
![Comparison Boxplot](results/comparison_boxplot.png)

#### Episode Summary
![Episode Summary](results/episode_summary.png)

#### Imitation Learning Training Curves
![Imitation Learning Training Curves](results/il_training_curves.png)

#### PPO Training Curve
![PPO Training Curve](results/ppo_training_curve.png)

#### Overall Training Curves
![Training Curves](results/training_curves.png)

---

## 🔧 Troubleshooting

### DSSAT not found
- Verify `DSSAT_PATH` in `config.py` points to your installation
- Check that `DSCSM048.EXE` exists in the DSSAT folder

### GPU not detected
- Install PyTorch with CUDA: `pip install torch --index-url https://download.pytorch.org/whl/cu118`

### Training is slow
- Use `--use-mock` for quick testing without full DSSAT simulations
- Reduce `--episodes` for shorter runs

---

## 📚 References

- Paper: [arXiv 2209.09991](https://arxiv.org/abs/2209.09991)
- DSSAT: [https://dssat.net](https://dssat.net)
- DQN: Mnih et al., "Human-level control through deep reinforcement learning"

---

## 📝 License

This project is for educational purposes as part of a Reinforcement Learning course project.
