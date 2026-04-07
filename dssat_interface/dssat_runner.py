"""
DSSAT Runner

This module controls DSSAT48 execution via subprocess.
It runs the DSSAT crop simulation model in batch mode.

DSSAT48 executable: DSCSM048.EXE
Batch mode requires a DSSBatch.v48 control file.
"""

import os
import subprocess
import shutil
import time
from typing import Optional, Tuple

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DSSAT_PATH, DSSAT_EXE, CROP_MODEL


class DSSATRunner:
    """
    Runs DSSAT48 simulations via subprocess.
    
    DSSAT requires:
    1. Working directory with input files
    2. DSSBatch.v48 control file
    3. DSCSM048.EXE execution
    
    The runner manages the simulation lifecycle for RL training.
    """
    
    def __init__(self, dssat_path: str = DSSAT_PATH, working_dir: Optional[str] = None):
        """
        Initialize the DSSAT runner.
        
        Args:
            dssat_path: Path to DSSAT installation
            working_dir: Working directory for simulations
        """
        self.dssat_path = dssat_path
        self.dssat_exe = os.path.join(dssat_path, DSSAT_EXE)
        
        # Set up working directory
        if working_dir is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            working_dir = os.path.join(project_root, "dssat_work")
            
        self.working_dir = working_dir
        os.makedirs(self.working_dir, exist_ok=True)
        
        # Verify DSSAT installation
        self._verify_installation()
        
    def _verify_installation(self):
        """Verify that DSSAT48 is properly installed."""
        if not os.path.exists(self.dssat_path):
            raise FileNotFoundError(f"DSSAT path not found: {self.dssat_path}")
            
        if not os.path.exists(self.dssat_exe):
            # Try alternative locations
            alt_exe = os.path.join(self.dssat_path, "DSCSM048.EXE")
            if os.path.exists(alt_exe):
                self.dssat_exe = alt_exe
            else:
                print(f"Warning: DSSAT executable not found at {self.dssat_exe}")
                print("You may need to specify the correct path.")
                
    def _create_batch_file(self, experiment_file: str, treatment: int = 1) -> str:
        """
        Create the DSSBatch.v48 control file required by DSSAT.
        
        Args:
            experiment_file: Name of the experiment file (e.g., UFGA8201.MZX)
            treatment: Treatment number to run (default: 1)
            
        Returns:
            Path to the created batch file
        """
        batch_file = os.path.join(self.working_dir, "DSSBatch.v48")
        
        # DSSAT batch file uses RELATIVE filename, not full path
        # The experiment file should already be in the working directory
        
        # DSSBatch.v48 format - use relative filename only
        batch_content = f"""$BATCH(MAIZE)
!
! Directory    : {self.working_dir}
! Command Line : MZCER048 B DSSBatch.v48
! Crop         : Maize
! Model        : MZCER048
! FileX        : {experiment_file}
! Run          : {treatment}
!
@FILEX                                                                                        TRTNO     RP     SQ     OP     CO
{experiment_file:<92}     {treatment}      1      0      0      0
"""
        
        with open(batch_file, 'w') as f:
            f.write(batch_content)
            
        return batch_file
        
    def _copy_required_files(self):
        """Copy necessary DSSAT files to working directory."""
        # Files to copy from DSSAT installation to working directory
        required_subdirs = ['Genotype', 'Soil', 'Weather', 'Pest', 'StandardData']
        
        for subdir in required_subdirs:
            src_dir = os.path.join(self.dssat_path, subdir)
            if os.path.exists(src_dir):
                # For StandardData, copy DATA.CDE
                if subdir == 'StandardData':
                    data_file = os.path.join(src_dir, 'DATA.CDE')
                    if os.path.exists(data_file):
                        shutil.copy2(data_file, self.working_dir)
                        
        # Copy DSSATPRO.v48 if exists
        pro_file = os.path.join(self.dssat_path, "DSSATPRO.v48")
        if os.path.exists(pro_file):
            shutil.copy2(pro_file, self.working_dir)
            
    def run_simulation(self, experiment_file: str, treatment: int = 1,
                      timeout: int = 60) -> Tuple[bool, str]:
        """
        Run a DSSAT simulation.
        
        Args:
            experiment_file: Name of the experiment file
            treatment: Treatment number to simulate
            timeout: Maximum seconds to wait for completion
            
        Returns:
            Tuple of (success, message)
        """
        try:
            # CRITICAL: Clean old output files first!
            # Otherwise DSSAT might not overwrite them and we'll read stale data
            self.clean_outputs()
            
            # Create batch file
            batch_file = self._create_batch_file(experiment_file, treatment)
            
            # Build command
            # DSSAT expects to be run from the working directory
            # Use only the filename, not the full path (to avoid space issues)
            cmd = [
                self.dssat_exe,
                CROP_MODEL,  # Crop model (e.g., MZCER048)
                'B',         # Batch mode
                'DSSBatch.v48'   # Just the filename, not full path
            ]
            
            # Alternative command format (some versions)
            cmd_alt = [
                self.dssat_exe,
                'B',
                'DSSBatch.v48'   # Just the filename
            ]
            
            # Run the simulation
            result = subprocess.run(
                cmd,
                cwd=self.working_dir,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            
            # Check for success
            if result.returncode == 0:
                return True, "Simulation completed successfully"
            else:
                # Try alternative command
                result = subprocess.run(
                    cmd_alt,
                    cwd=self.working_dir,
                    capture_output=True,
                    text=True,
                    timeout=timeout
                )
                
                if result.returncode == 0:
                    return True, "Simulation completed successfully"
                else:
                    return False, f"DSSAT returned error code {result.returncode}: {result.stderr}"
                    
        except subprocess.TimeoutExpired:
            return False, f"Simulation timed out after {timeout} seconds"
        except FileNotFoundError:
            return False, f"DSSAT executable not found: {self.dssat_exe}"
        except Exception as e:
            return False, f"Error running simulation: {str(e)}"
            
    def run_seasonal_simulation(self, experiment_file: str, 
                                 start_doy: int, end_doy: int) -> Tuple[bool, str]:
        """
        Run a simulation for a specific period of the growing season.
        
        Note: DSSAT typically runs full seasons. For RL step-by-step control,
        we run the full season and extract daily outputs.
        
        Args:
            experiment_file: Experiment file name
            start_doy: Starting day of year
            end_doy: Ending day of year
            
        Returns:
            Tuple of (success, message)
        """
        # For now, just run the full simulation
        # The Gym environment will handle stepping through days
        return self.run_simulation(experiment_file)
        
    def check_outputs_exist(self) -> bool:
        """Check if DSSAT output files were created."""
        output_files = ['PlantGro.OUT', 'Summary.OUT']
        
        for filename in output_files:
            filepath = os.path.join(self.working_dir, filename)
            if os.path.exists(filepath):
                return True
                
        return False
        
    def clean_outputs(self):
        """Remove old output files before a new run."""
        output_files = [
            'PlantGro.OUT', 'Summary.OUT', 'SoilNi.OUT',
            'Weather.OUT', 'SoilWat.OUT', 'Overview.OUT',
            'Evaluate.OUT', 'ERROR.OUT', 'WARNING.OUT'
        ]
        
        for filename in output_files:
            filepath = os.path.join(self.working_dir, filename)
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except Exception as e:
                    # Try again after a brief wait
                    time.sleep(0.1)
                    try:
                        os.remove(filepath)
                    except:
                        # If still fails, just continue
                        print(f"Warning: Could not delete {filename}")
                    
    def get_working_dir(self) -> str:
        """Return the working directory path."""
        return self.working_dir


# For environments where DSSAT isn't available, provide a mock runner
class MockDSSATRunner:
    """
    Mock DSSAT runner for testing when DSSAT isn't installed.
    Generates synthetic data similar to real DSSAT outputs.
    """
    
    def __init__(self, working_dir: Optional[str] = None):
        if working_dir is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            working_dir = os.path.join(project_root, "dssat_work")
            
        self.working_dir = working_dir
        os.makedirs(self.working_dir, exist_ok=True)
        
        # Simulation state
        self.n_applied = 0
        self.water_applied = 0
        
    def run_simulation(self, experiment_file: str, treatment: int = 1,
                      timeout: int = 60) -> Tuple[bool, str]:
        """Generate mock output files."""
        self._generate_mock_outputs()
        return True, "Mock simulation completed"
        
    def _generate_mock_outputs(self):
        """Generate mock PlantGro.OUT and Summary.OUT files."""
        import numpy as np
        
        # Generate mock PlantGro.OUT
        plant_gro = os.path.join(self.working_dir, "PlantGro.OUT")
        with open(plant_gro, 'w') as f:
            f.write("*PLANT GROWTH SIMULATION OUTPUT\n")
            f.write("@YEAR DOY   DAS   DAP   CWAD   LWAD   SWAD   LAID   SAID   CHTD   SLAD   RDPD   SWXD   NSTD   EWSD\n")
            
            # Generate 140 days of data
            for day in range(140):
                doy = 60 + day
                growth = min(1.0, day / 100)  # Growth curve
                cwad = int(20000 * growth * (1 + 0.1 * np.random.randn()))
                lai = 6.0 * growth * (1 - day/200)  # Peak then decline
                nstd = max(0.1, 1 - 0.005 * day + 0.1 * np.random.rand())
                swxd = max(0.2, 0.8 + 0.2 * np.random.rand())
                
                f.write(f"  1982 {doy:3d} {day+1:5d} {day+1:5d} {cwad:6d}  5000  1000  {lai:.2f}  0.50  120.  0.50  50.0  {swxd:.2f}  {nstd:.2f}  0.00\n")
                
        # Generate mock Summary.OUT
        summary = os.path.join(self.working_dir, "Summary.OUT")
        with open(summary, 'w') as f:
            f.write("*SUMMARY SIMULATION OUTPUT\n")
            f.write("@RUNNO  TRNO    TRT    HWAM    HWUM    H#AM   LAIX   CWAM   BWAM   AESSION\n")
            
            # Yield depends on N and water applied
            base_yield = 8000
            n_effect = min(1.0, self.n_applied / 150) * 3000
            water_effect = min(1.0, self.water_applied / 200) * 2000
            final_yield = int(base_yield + n_effect + water_effect + 500 * np.random.randn())
            
            f.write(f"     1     1      1  {final_yield:6d}   0.250   1000   6.2  15000   500  1\n")
            
    def clean_outputs(self):
        """Remove old output files."""
        for filename in ['PlantGro.OUT', 'Summary.OUT', 'SoilNi.OUT']:
            filepath = os.path.join(self.working_dir, filename)
            if os.path.exists(filepath):
                os.remove(filepath)
                
    def check_outputs_exist(self) -> bool:
        return os.path.exists(os.path.join(self.working_dir, 'PlantGro.OUT'))
        
    def get_working_dir(self) -> str:
        return self.working_dir


if __name__ == "__main__":
    # Test the DSSAT runner
    print("Testing DSSATRunner...")
    
    try:
        runner = DSSATRunner()
        print(f"DSSAT path: {runner.dssat_path}")
        print(f"DSSAT exe: {runner.dssat_exe}")
        print(f"Working dir: {runner.working_dir}")
        
        if os.path.exists(runner.dssat_exe):
            print("DSSAT executable found!")
        else:
            print("DSSAT executable NOT found - using mock runner for testing")
            runner = MockDSSATRunner()
            
    except Exception as e:
        print(f"Error: {e}")
        print("Using mock runner...")
        runner = MockDSSATRunner()
        
    # Test with mock
    runner.clean_outputs()
    success, msg = runner.run_simulation("UFGA8201.MZX")
    print(f"Simulation result: {success}, {msg}")
    print(f"Outputs exist: {runner.check_outputs_exist()}")
