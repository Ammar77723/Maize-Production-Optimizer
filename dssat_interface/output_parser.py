"""
DSSAT Output Parser

This module parses DSSAT output files to extract state variables
and calculate rewards for RL training.

Key output files:
- PlantGro.OUT: Daily plant growth variables
- Summary.OUT: End-of-season summary (yield)
- SoilNi.OUT: Soil nitrogen dynamics (for environmental impact)
"""

import os
import re
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    STATE_VARIABLES, MAIZE_PRICE, N_COST, WATER_COST, 
    N_LEACHING_PENALTY, REWARD_SCALE
)


class DSSATOutputParser:
    """
    Parses DSSAT output files to extract state and reward information.
    
    State variables (from paper):
    - DOY: Day of Year
    - DAP: Days After Planting
    - RAIN_CUM: Cumulative Rainfall
    - SW: Soil Water content
    - LAI: Leaf Area Index
    - CWAD: Crop Weight Above ground Dry matter
    - NSTD: Nitrogen Stress Factor
    - SWXD: Water Stress Factor
    """
    
    def __init__(self, working_dir: str):
        """
        Initialize the output parser.
        
        Args:
            working_dir: Directory containing DSSAT output files
        """
        self.working_dir = working_dir
        self.plant_gro_file = os.path.join(working_dir, "PlantGro.OUT")
        self.summary_file = os.path.join(working_dir, "Summary.OUT")
        self.soil_ni_file = os.path.join(working_dir, "SoilNi.OUT")
        
        # Cached data
        self._plant_gro_data = None
        self._summary_data = None
        self._current_doy = None
        
    def reset(self):
        """Reset cached data for a new episode."""
        self._plant_gro_data = None
        self._summary_data = None
        self._current_doy = None
        
    def parse_plant_gro(self) -> Optional[pd.DataFrame]:
        """
        Parse the PlantGro.OUT file for daily crop variables.
        
        Returns:
            DataFrame with daily crop growth data, or None if file doesn't exist
        """
        if not os.path.exists(self.plant_gro_file):
            return None
            
        try:
            # Read the file and find data section
            with open(self.plant_gro_file, 'r') as f:
                lines = f.readlines()
                
            # Find header line (starts with @)
            header_idx = None
            for i, line in enumerate(lines):
                if line.strip().startswith('@'):
                    header_idx = i
                    break
                    
            if header_idx is None:
                return None
                
            # Parse header
            header_line = lines[header_idx].strip()
            columns = header_line.replace('@', '').split()
            
            # Parse data lines
            data = []
            for line in lines[header_idx + 1:]:
                if line.strip() and not line.strip().startswith('*'):
                    values = line.split()
                    if len(values) >= len(columns):
                        data.append(values[:len(columns)])
                        
            if not data:
                return None
                
            df = pd.DataFrame(data, columns=columns)
            
            # Convert numeric columns
            numeric_cols = ['DOY', 'DAS', 'DAP', 'CWAD', 'LWAD', 'SWAD', 'LAID', 
                          'SAID', 'CHTD', 'SLAD', 'RDPD', 'SWXD', 'NSTD', 'EWSD']
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                    
            self._plant_gro_data = df
            return df
            
        except Exception as e:
            print(f"Error parsing PlantGro.OUT: {e}")
            return None
            
    def parse_summary(self) -> Optional[Dict]:
        """
        Parse the Summary.OUT file for yield and final results.
        
        CRITICAL: Summary.OUT may contain MULTIPLE simulation results appended.
        We must read ALL data lines and take the LAST one (most recent simulation).
        
        Returns:
            Dictionary with summary data, or None if file doesn't exist
        """
        if not os.path.exists(self.summary_file):
            return None
            
        try:
            with open(self.summary_file, 'r') as f:
                lines = f.readlines()
                
            # Find header line
            header_idx = None
            for i, line in enumerate(lines):
                if line.strip().startswith('@'):
                    header_idx = i
                    break
                    
            if header_idx is None or header_idx + 1 >= len(lines):
                return None
                
            header_line = lines[header_idx]
            
            # Get ALL data lines after header (Summary.OUT appends results!)
            all_data_lines = []
            for line in lines[header_idx + 1:]:
                stripped = line.strip()
                # Valid data line: starts with number and is not a comment
                if stripped and not stripped.startswith('*') and not stripped.startswith('!'):
                    # Check if it's actually a data line (starts with a number)
                    if stripped[0].isdigit():
                        all_data_lines.append(line)
                        
            if not all_data_lines:
                return None
                
            # CRITICAL: Use the LAST data line (most recent simulation!)
            data_line = all_data_lines[-1]
                    
            if data_line is None:
                return None
                
            # Simple parsing - just extract key values we need
            # Split by whitespace and try to find HWAM by column name
            header_parts = header_line.replace('@', '').split()
            data_parts = data_line.split()
            
            summary = {}
            
            # Try to match columns (DSSAT output is space-separated but aligned)
            try:
                # Find HWAM index in header
                if 'HWAM' in header_parts:
                    hwam_idx = header_parts.index('HWAM')
                    if hwam_idx < len(data_parts):
                        hwam_val = float(data_parts[hwam_idx])
                        # Only accept if it's a reasonable yield (not -99)
                        if hwam_val > 0:
                            summary['HWAM'] = hwam_val
                        else:
                            # HWAM is often at index 27-28 in the data
                            # Try those specific indices as fallback
                            for idx in [27, 28, 26]:
                                if idx < len(data_parts):
                                    try:
                                        val = float(data_parts[idx])
                                        if 100 < val < 20000:
                                            summary['HWAM'] = val
                                            break
                                    except:
                                        pass
                else:
                    # Fallback: HWAM is typically around column 30-35
                    # Looking at the format, it's usually the 3rd or 4th value after the treatment info
                    # Let's try to extract it more carefully
                    for i, part in enumerate(data_parts):
                        try:
                            val = float(part)
                            # HWAM is typically a 3-4 digit number (yield in kg/ha)
                            # and usually appears after DWAP and CWAM
                            if 100 < val < 20000:  # Reasonable yield range
                                summary['HWAM'] = val
                                break
                        except:
                            continue
                            
                # Try to get other useful columns
                for col in ['CWAM', 'LAIX', 'NICM']:
                    if col in header_parts:
                        idx = header_parts.index(col)
                        if idx < len(data_parts):
                            try:
                                summary[col] = float(data_parts[idx])
                            except:
                                pass
                                
            except Exception as e:
                print(f"Column matching error: {e}")
                # Fallback - just try to find a reasonable yield value
                for val in data_parts:
                    try:
                        v = float(val)
                        if 100 < v < 20000:  # Reasonable yield range
                            summary['HWAM'] = v
                            break
                    except:
                        continue
                        
            self._summary_data = summary
            return summary if summary else None
            
        except Exception as e:
            print(f"Error parsing Summary.OUT: {e}")
            return None
            
    def parse_soil_nitrogen(self) -> Optional[pd.DataFrame]:
        """
        Parse SoilNi.OUT for nitrogen leaching data.
        
        Returns:
            DataFrame with soil nitrogen data
        """
        if not os.path.exists(self.soil_ni_file):
            return None
            
        try:
            with open(self.soil_ni_file, 'r') as f:
                lines = f.readlines()
                
            # Similar parsing to PlantGro
            header_idx = None
            for i, line in enumerate(lines):
                if line.strip().startswith('@'):
                    header_idx = i
                    break
                    
            if header_idx is None:
                return None
                
            header = lines[header_idx].replace('@', '').split()
            
            data = []
            for line in lines[header_idx + 1:]:
                if line.strip() and not line.strip().startswith('*'):
                    values = line.split()
                    if len(values) >= len(header):
                        data.append(values[:len(header)])
                        
            if not data:
                return None
                
            df = pd.DataFrame(data, columns=header)
            
            # Convert numeric columns
            for col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                
            return df
            
        except Exception as e:
            print(f"Error parsing SoilNi.OUT: {e}")
            return None
            
    def get_state(self, doy: int, cumulative_rain: float = 0.0) -> np.ndarray:
        """
        Get the state vector for a specific day of year.
        
        Args:
            doy: Day of year to get state for
            cumulative_rain: Cumulative rainfall so far
            
        Returns:
            State vector as numpy array of shape (8,)
        """
        # Parse data if needed
        if self._plant_gro_data is None:
            self.parse_plant_gro()
            
        # Default state (zeros)
        state = np.zeros(8, dtype=np.float32)
        
        # State indices:
        # 0: DOY, 1: DAP, 2: RAIN_CUM, 3: SW, 4: LAI, 5: CWAD, 6: NSTD, 7: SWXD
        
        state[0] = doy / 365.0  # Normalize DOY
        state[2] = cumulative_rain / 1000.0  # Normalize rainfall
        
        if self._plant_gro_data is not None and len(self._plant_gro_data) > 0:
            # Find the row for this DOY
            df = self._plant_gro_data
            if 'DOY' in df.columns:
                row = df[df['DOY'] == doy]
                if len(row) > 0:
                    row = row.iloc[-1]  # Get last entry for this DOY
                    
                    # Extract values with normalization
                    if 'DAP' in df.columns:
                        state[1] = float(row.get('DAP', 0)) / 150.0
                    if 'SWXD' in df.columns:
                        # SW from water stress (inverse)
                        swxd = float(row.get('SWXD', 0.5))
                        state[3] = 1.0 - swxd  # Convert stress to water content proxy
                    if 'LAID' in df.columns:
                        state[4] = float(row.get('LAID', 0)) / 6.0  # Max LAI ~6
                    elif 'LAI' in df.columns:
                        state[4] = float(row.get('LAI', 0)) / 6.0
                    if 'CWAD' in df.columns:
                        state[5] = float(row.get('CWAD', 0)) / 20000.0  # Normalize
                    if 'NSTD' in df.columns:
                        state[6] = float(row.get('NSTD', 0))
                    if 'SWXD' in df.columns:
                        state[7] = float(row.get('SWXD', 0))
                        
        return state
        
    def get_yield(self) -> float:
        """
        Get the final crop yield from Summary.OUT.
        
        Returns:
            Yield in kg/ha
        """
        if self._summary_data is None:
            self.parse_summary()
            
        if self._summary_data is None:
            return 0.0
            
        # HWAM = Harvested Weight at Maturity (kg/ha)
        yield_val = self._summary_data.get('HWAM', 0)
        if isinstance(yield_val, str):
            try:
                yield_val = float(yield_val)
            except:
                yield_val = 0
                
        return yield_val
        
    def get_n_leached(self) -> float:
        """
        Get total nitrogen leached from soil.
        
        Returns:
            N leached in kg/ha
        """
        soil_data = self.parse_soil_nitrogen()
        
        if soil_data is None:
            return 0.0
            
        # NL03 or similar column for N leached
        leach_cols = [col for col in soil_data.columns if 'NL' in col.upper()]
        if leach_cols:
            return soil_data[leach_cols[0]].sum()
            
        return 0.0
        
    def calculate_reward(self, n_applied: float, water_applied: float) -> float:
        """
        Calculate the reward based on yield, costs, and environmental impact.
        
        Reward = (yield * price) - (N_cost) - (water_cost) - (leaching_penalty)
        
        Args:
            n_applied: Total nitrogen applied (kg/ha)
            water_applied: Total irrigation water applied (mm)
            
        Returns:
            Scalar reward value
        """
        # Get yield
        yield_kg = self.get_yield()
        
        # Get N leached (environmental impact)
        n_leached = self.get_n_leached()
        
        # Calculate reward components
        yield_revenue = yield_kg * MAIZE_PRICE
        n_cost = n_applied * N_COST
        water_cost = water_applied * WATER_COST
        env_penalty = n_leached * N_LEACHING_PENALTY
        
        # Total reward
        reward = yield_revenue - n_cost - water_cost - env_penalty
        
        # Scale for stable training
        reward = reward * REWARD_SCALE
        
        return reward
        
    def get_step_reward(self, prev_biomass: float = 0.0) -> float:
        """
        Calculate a step-wise reward based on biomass increase.
        Used for intermediate rewards during the growing season.
        
        Args:
            prev_biomass: Previous step's biomass (kg/ha)
            
        Returns:
            Intermediate reward
        """
        if self._plant_gro_data is None:
            self.parse_plant_gro()
            
        if self._plant_gro_data is None or len(self._plant_gro_data) == 0:
            return 0.0
            
        # Get current biomass
        current_biomass = 0.0
        if 'CWAD' in self._plant_gro_data.columns:
            current_biomass = float(self._plant_gro_data['CWAD'].iloc[-1])
            
        # Reward is biomass increase (normalized)
        biomass_increase = (current_biomass - prev_biomass) / 1000.0
        
        return biomass_increase


if __name__ == "__main__":
    # Test the output parser
    print("Testing DSSATOutputParser...")
    
    # Use a hypothetical working directory
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    working_dir = os.path.join(project_root, "dssat_work")
    
    parser = DSSATOutputParser(working_dir)
    
    # Test if files exist
    if os.path.exists(parser.plant_gro_file):
        df = parser.parse_plant_gro()
        if df is not None:
            print(f"PlantGro data shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
    else:
        print("PlantGro.OUT not found (expected - run DSSAT first)")
        
    if os.path.exists(parser.summary_file):
        summary = parser.parse_summary()
        if summary:
            print(f"Yield: {summary.get('HWAM', 'N/A')} kg/ha")
    else:
        print("Summary.OUT not found (expected - run DSSAT first)")
        
    print("Parser test complete!")
