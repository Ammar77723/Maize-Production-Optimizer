"""
DSSAT Gymnasium Environment

This module provides a Gymnasium-compatible environment that wraps
the DSSAT48 crop simulation model for Reinforcement Learning.

Based on the paper's approach:
- Weekly decision steps during the growing season
- State: 8 crop/weather variables
- Actions: Discrete fertilizer + irrigation combinations
- Reward: Economic profit - costs - environmental penalty
"""

import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    DSSAT_PATH, EXPERIMENT_FILE, PLANTING_DOY, HARVEST_DOY,
    DECISION_INTERVAL, STATE_DIM, NUM_ACTIONS, N_LEVELS, IRRIGATION_LEVELS,
    get_action_from_index, REWARD_SCALE, MAIZE_PRICE, N_COST, WATER_COST,
    N_LEACHING_PENALTY
)
from dssat_interface.dssat_runner import DSSATRunner, MockDSSATRunner
from dssat_interface.file_manager import DSSATFileManager
from dssat_interface.output_parser import DSSATOutputParser


class DSSATGymEnv(gym.Env):
    """
    Gymnasium environment for crop management using DSSAT48.
    
    This environment simulates a growing season where an RL agent
    makes weekly decisions about nitrogen fertilization and irrigation.
    
    Observation Space:
        8-dimensional continuous space representing:
        [DOY, DAP, RAIN_CUM, SW, LAI, CWAD, NSTD, SWXD]
        All values are normalized to [0, 1] range.
        
    Action Space:
        Discrete(35): 7 N levels × 5 irrigation levels
        
    Reward:
        Based on yield, costs, and environmental impact.
        R = yield_revenue - n_cost - water_cost - n_leaching_penalty
    """
    
    metadata = {"render_modes": ["human", "ansi"]}
    
    def __init__(self, 
                 dssat_path: str = DSSAT_PATH,
                 experiment_file: str = EXPERIMENT_FILE,
                 use_mock: bool = False,
                 render_mode: Optional[str] = None):
        """
        Initialize the DSSAT Gym environment.
        
        Args:
            dssat_path: Path to DSSAT48 installation
            experiment_file: Name of the experiment file
            use_mock: If True, use mock runner (for testing without DSSAT)
            render_mode: Rendering mode ("human" or "ansi")
        """
        super().__init__()
        
        self.dssat_path = dssat_path
        self.experiment_file = experiment_file
        self.render_mode = render_mode
        
        # Initialize DSSAT components
        if use_mock:
            self.runner = MockDSSATRunner()
            self.file_manager = DSSATFileManager(
                dssat_path=dssat_path,
                experiment_file=experiment_file,
                working_dir=self.runner.get_working_dir()
            )
        else:
            # Check if DSSAT is available
            dssat_exe = os.path.join(dssat_path, "DSCSM048.EXE")
            if os.path.exists(dssat_exe):
                self.runner = DSSATRunner(dssat_path)
                self.file_manager = DSSATFileManager(
                    dssat_path=dssat_path,
                    experiment_file=experiment_file,
                    working_dir=self.runner.get_working_dir()
                )
            else:
                raise FileNotFoundError(
                    f"DSSAT executable not found at {dssat_exe}. "
                    "Please install DSSAT48 or use --use-mock for testing."
                )
                
        self.output_parser = DSSATOutputParser(self.runner.get_working_dir())
        
        # Define observation and action spaces
        # Observation: 8 normalized state variables
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(STATE_DIM,),
            dtype=np.float32
        )
        
        # Action: Discrete combination of N and irrigation levels
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        
        # Episode state
        self.current_doy = PLANTING_DOY
        self.current_step = 0
        self.max_steps = (HARVEST_DOY - PLANTING_DOY) // DECISION_INTERVAL
        self.cumulative_rain = 0.0
        self.prev_biomass = 0.0
        
        # Track applied inputs for reward calculation
        self.total_n_applied = 0.0
        self.total_water_applied = 0.0
        
        # Episode history (for analysis)
        self.history = {
            'states': [],
            'actions': [],
            'rewards': [],
            'n_applied': [],
            'water_applied': [],
            'doy': []
        }
        
    def reset(self, seed: Optional[int] = None, 
              options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment for a new episode.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional options (not used)
            
        Returns:
            Tuple of (initial_observation, info_dict)
        """
        super().reset(seed=seed)
        
        # Reset DSSAT components
        self.file_manager.reset()
        self.output_parser.reset()
        self.runner.clean_outputs()
        
        # Reset episode state
        self.current_doy = PLANTING_DOY
        self.current_step = 0
        self.cumulative_rain = 0.0
        self.prev_biomass = 0.0
        self.total_n_applied = 0.0
        self.total_water_applied = 0.0
        
        # Clear history
        self.history = {
            'states': [],
            'actions': [],
            'rewards': [],
            'n_applied': [],
            'water_applied': [],
            'doy': []
        }
        
        # Get initial observation
        # Initially, we have minimal information
        initial_obs = np.zeros(STATE_DIM, dtype=np.float32)
        initial_obs[0] = self.current_doy / 365.0  # Normalized DOY
        
        info = {
            'doy': self.current_doy,
            'step': self.current_step,
            'total_n': self.total_n_applied,
            'total_water': self.total_water_applied
        }
        
        return initial_obs, info
        
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Take a step in the environment.
        
        The agent selects a fertilizer and irrigation action.
        The environment:
        1. Applies the action to the DSSAT input files
        2. Advances the simulation by DECISION_INTERVAL days
        3. Parses outputs to get the new state
        4. Calculates the step reward
        
        Args:
            action: Integer action from 0 to NUM_ACTIONS-1
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Decode action to N and irrigation amounts
        n_amount, water_amount = get_action_from_index(action)
        
        # Apply action
        self.file_manager.apply_action(self.current_doy, n_amount, water_amount)
        self.total_n_applied += n_amount
        self.total_water_applied += water_amount
        
        # Record in history
        self.history['actions'].append(action)
        self.history['n_applied'].append(n_amount)
        self.history['water_applied'].append(water_amount)
        self.history['doy'].append(self.current_doy)
        
        # Advance time
        self.current_doy += DECISION_INTERVAL
        self.current_step += 1
        
        # Simulate rain (random for now, or could use weather data)
        step_rain = np.random.uniform(0, 20)  # mm per week
        self.cumulative_rain += step_rain
        
        # Check if episode is done
        terminated = self.current_doy >= HARVEST_DOY
        truncated = self.current_step >= self.max_steps
        
        # If episode ends, run the full DSSAT simulation
        if terminated or truncated:
            # Write all accumulated schedules to file
            self.file_manager.write_schedules()
            
            # Run DSSAT simulation
            success, msg = self.runner.run_simulation(self.experiment_file)
            
            if success:
                # Parse outputs
                self.output_parser.parse_plant_gro()
                self.output_parser.parse_summary()
                
                # Calculate final reward
                reward = self.output_parser.calculate_reward(
                    self.total_n_applied,
                    self.total_water_applied
                )
                
                # Get final observation
                observation = self.output_parser.get_state(
                    self.current_doy - DECISION_INTERVAL,
                    self.cumulative_rain
                )
                
                # Get yield for info
                final_yield = self.output_parser.get_yield()
                
            else:
                # Simulation failed - penalize
                reward = -1.0
                observation = np.zeros(STATE_DIM, dtype=np.float32)
                final_yield = 0
                
        else:
            # Intermediate step - give small reward based on expected progress
            # Use shaping reward based on time in season
            progress = self.current_step / self.max_steps
            reward = 0.01 * progress  # Small positive reward for surviving
            
            # Penalize excessive inputs
            if n_amount > 20:
                reward -= 0.01
            if water_amount > 15:
                reward -= 0.005
                
            # Create observation based on expected growth pattern
            observation = self._get_intermediate_state()
            final_yield = None
            
        # Store in history
        self.history['states'].append(observation.copy())
        self.history['rewards'].append(reward)
        
        # Info dict
        info = {
            'doy': self.current_doy,
            'step': self.current_step,
            'n_applied': n_amount,
            'water_applied': water_amount,
            'total_n': self.total_n_applied,
            'total_water': self.total_water_applied,
            'cumulative_rain': self.cumulative_rain
        }
        
        if final_yield is not None:
            info['yield'] = final_yield
            info['profit'] = self._calculate_profit(final_yield)
            
        return observation, reward, terminated, truncated, info
        
    def _get_intermediate_state(self) -> np.ndarray:
        """
        Get an intermediate state based on expected crop growth.
        Used when we haven't run DSSAT yet.
        """
        state = np.zeros(STATE_DIM, dtype=np.float32)
        
        # Progress through the season
        progress = (self.current_doy - PLANTING_DOY) / (HARVEST_DOY - PLANTING_DOY)
        dap = self.current_doy - PLANTING_DOY
        
        state[0] = self.current_doy / 365.0  # DOY normalized
        state[1] = dap / 150.0  # DAP normalized
        state[2] = self.cumulative_rain / 1000.0  # Rain normalized
        
        # Simulated growth curve
        # LAI increases then decreases
        if progress < 0.5:
            state[4] = progress * 2 * 0.9  # LAI up to 0.9 (max normalized)
        else:
            state[4] = (1 - progress) * 2 * 0.9
            
        # Biomass increases throughout
        state[5] = progress * 0.8
        
        # Stress factors (assume moderate)
        n_stress = 0.2 if self.total_n_applied > 50 else 0.5
        water_stress = 0.3 if self.total_water_applied > 30 else 0.4
        
        state[3] = 1 - water_stress  # Soil water proxy
        state[6] = n_stress  # N stress
        state[7] = water_stress  # Water stress
        
        return state
        
    def _calculate_profit(self, final_yield: float) -> float:
        """Calculate economic profit."""
        revenue = final_yield * MAIZE_PRICE
        n_cost = self.total_n_applied * N_COST
        water_cost = self.total_water_applied * WATER_COST
        
        return revenue - n_cost - water_cost
        
    def render(self):
        """Render the environment state."""
        if self.render_mode == "human":
            print(f"\n{'='*50}")
            print(f"Day of Year: {self.current_doy}")
            print(f"Step: {self.current_step}/{self.max_steps}")
            print(f"Total N Applied: {self.total_n_applied:.1f} kg/ha")
            print(f"Total Water Applied: {self.total_water_applied:.1f} mm")
            print(f"Cumulative Rain: {self.cumulative_rain:.1f} mm")
            print(f"{'='*50}")
            
        elif self.render_mode == "ansi":
            return (f"DOY:{self.current_doy} Step:{self.current_step} "
                   f"N:{self.total_n_applied:.0f} W:{self.total_water_applied:.0f}")
                   
    def close(self):
        """Clean up resources."""
        pass
        
    def get_action_meanings(self) -> Dict[int, str]:
        """Get human-readable action descriptions."""
        meanings = {}
        for i in range(NUM_ACTIONS):
            n, w = get_action_from_index(i)
            meanings[i] = f"N={n}kg/ha, Water={w}mm"
        return meanings


# Convenience function to create environment
def make_dssat_env(use_mock: bool = False, **kwargs) -> DSSATGymEnv:
    """
    Factory function to create a DSSAT environment.
    
    Args:
        use_mock: If True, use mock DSSAT (for testing)
        **kwargs: Additional arguments passed to DSSATGymEnv
        
    Returns:
        DSSATGymEnv instance
    """
    return DSSATGymEnv(use_mock=use_mock, **kwargs)


if __name__ == "__main__":
    # Test the environment
    print("Testing DSSATGymEnv...")
    
    # Use mock for quick testing
    env = DSSATGymEnv(use_mock=True, render_mode="human")
    
    # Test reset
    obs, info = env.reset(seed=42)
    print(f"\nInitial observation shape: {obs.shape}")
    print(f"Initial observation: {obs}")
    print(f"Info: {info}")
    
    # Test a few steps with random actions
    total_reward = 0
    for step in range(5):
        action = env.action_space.sample()
        n, w = get_action_from_index(action)
        print(f"\nStep {step + 1}: Action {action} (N={n}, Water={w})")
        
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        env.render()
        print(f"Reward: {reward:.4f}")
        
        if terminated or truncated:
            print(f"\nEpisode finished!")
            if 'yield' in info:
                print(f"Final yield: {info['yield']:.0f} kg/ha")
                print(f"Profit: ${info['profit']:.2f}")
            break
            
    print(f"\nTotal reward: {total_reward:.4f}")
    print("\nAction meanings:")
    for i, meaning in list(env.get_action_meanings().items())[:5]:
        print(f"  {i}: {meaning}")
        
    env.close()
    print("\nEnvironment test complete!")
