"""
DSSAT File Manager

This module handles manipulation of DSSAT input files for RL training.
It modifies FileX files to apply fertilizer and irrigation actions.

Based on DSSAT48 file format specifications.
"""

import os
import re
import shutil
from datetime import datetime, timedelta
from typing import Optional

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DSSAT_PATH, EXPERIMENT_FILE, PLANTING_DOY


class DSSATFileManager:
    """
    Manages DSSAT input files for RL training.
    
    Key responsibilities:
    1. Create working copies of experiment files
    2. Modify fertilizer applications
    3. Modify irrigation schedules
    4. Reset files for new episodes
    
    DSSAT FileX Structure:
    - *TREATMENTS: Treatment definitions
    - *FERTILIZERS: Fertilizer application schedule
    - *IRRIGATION: Irrigation schedule
    """
    
    def __init__(self, dssat_path: str = DSSAT_PATH, 
                 experiment_file: str = EXPERIMENT_FILE,
                 working_dir: Optional[str] = None):
        """
        Initialize the file manager.
        
        Args:
            dssat_path: Path to DSSAT installation
            experiment_file: Name of the experiment file (e.g., UFGA8201.MZX)
            working_dir: Directory for working copies (default: temp folder)
        """
        self.dssat_path = dssat_path
        self.experiment_file = experiment_file
        
        # Find the experiment file in DSSAT Maize folder
        self.maize_dir = os.path.join(dssat_path, "Maize")
        self.original_file = os.path.join(self.maize_dir, experiment_file)
        
        # Set up working directory
        if working_dir is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            working_dir = os.path.join(project_root, "dssat_work")
        
        self.working_dir = working_dir
        os.makedirs(self.working_dir, exist_ok=True)
        
        # Working copy of the experiment file
        self.working_file = os.path.join(self.working_dir, experiment_file)
        
        # Track applied actions for the current episode
        self.fertilizer_schedule = []  # List of (DOY, N_amount)
        self.irrigation_schedule = []  # List of (DOY, water_amount)
        
        # Year for date calculations (DSSAT uses 2-digit years)
        self.year = 82  # 1982 for UFGA8201 experiment
        
    def reset(self):
        """
        Reset for a new episode.
        Creates a copy of original with MODIFIED treatment and CLEARED management schedules.
        
        CRITICAL INSIGHT: DSSAT FERTILIZERS/IRRIGATION sections use numbered management levels.
        - Lines starting with "1" belong to MF=1 (or MI=1)
        - Lines starting with "2" belong to MF=2 (or MI=2)
        - If treatment has MF=0, DSSAT ignores ALL numbered management lines!
        
        SOLUTION: Set MF=1, MI=1 in treatment, DELETE all existing level-1 schedules,
        so only OUR RL-applied schedules (labeled as "1") will be read!
        """
        # Clear schedules
        self.fertilizer_schedule = []
        self.irrigation_schedule = []
        
        # Copy original file and modify
        if os.path.exists(self.original_file):
            with open(self.original_file, 'r') as f:
                lines = f.readlines()
            
            # 1. Change treatment to use MI=1, MF=1 (so it reads management level 1)
            for i, line in enumerate(lines):
                if ' 1 1 0 0 RAINFED LOW NITROGEN' in line or ' 1 1 0 0 RL CONTROL' in line:
                    # Set MI=1, MF=1 (columns 61-62 and 64-65)
                    lines[i] = ' 1 1 0 0 RL CONTROL TREATMENT      1  1  0  1  1  1  1  0  0  0  0  0  1\n'
                    break
                    
            # 2. Delete all existing fertilizer applications for management level 1
            fert_idx = [i for i, l in enumerate(lines) if '*FERTILIZERS' in l][0]
            # Find where fertilizer section ends  
            fert_end = fert_idx + 2  # Start after header
            while fert_end < len(lines) and not lines[fert_end].startswith('*'):
                if lines[fert_end].strip().startswith('1 '):  # Management level 1
                    lines[fert_end] = ''  # Delete this line
                fert_end += 1
                
            # 3. Delete all existing irrigation applications for management level 1
            irr_idx = [i for i, l in enumerate(lines) if '*IRRIGATION' in l][0]
            # Find the @I IDATE line (start of irrigation events)
            idate_idx = irr_idx
            while idate_idx < len(lines) and '@I IDATE' not in lines[idate_idx]:
                idate_idx += 1
            # Delete level-1 irrigation events
            irr_end = idate_idx + 1
            while irr_end < len(lines) and not lines[irr_end].startswith('*'):
                if lines[irr_end].strip().startswith('1 '):  # Management level 1
                    lines[irr_end] = ''  # Delete this line
                irr_end += 1
                    
            # Write modified file
            with open(self.working_file, 'w') as f:
                f.writelines(lines)
        else:
            # Fallback: create template if original doesn't exist
            self._create_template_file()
            
        # Copy required supporting files
        self._copy_supporting_files()
        
    def _copy_supporting_files(self):
        """Copy weather, soil, and other required files to working directory."""
        # List of file patterns to copy
        patterns = [
            "*.WTH",  # Weather files
            "*.SOL",  # Soil files
            "MZCER048.CUL",  # Cultivar file
            "MZCER048.ECO",  # Ecotype file
            "MZCER048.SPE",  # Species file
        ]
        
        # Copy from Maize directory
        for pattern in patterns:
            import glob
            for filepath in glob.glob(os.path.join(self.maize_dir, pattern)):
                dest = os.path.join(self.working_dir, os.path.basename(filepath))
                if not os.path.exists(dest):
                    shutil.copy2(filepath, dest)
                    
        # Copy weather files from Weather directory
        weather_dir = os.path.join(self.dssat_path, "Weather")
        if os.path.exists(weather_dir):
            for filepath in glob.glob(os.path.join(weather_dir, "UFGA*.WTH")):
                dest = os.path.join(self.working_dir, os.path.basename(filepath))
                if not os.path.exists(dest):
                    shutil.copy2(filepath, dest)
                    
        # Copy soil file
        soil_dir = os.path.join(self.dssat_path, "Soil")
        if os.path.exists(soil_dir):
            soil_file = os.path.join(soil_dir, "SOIL.SOL")
            if os.path.exists(soil_file):
                shutil.copy2(soil_file, os.path.join(self.working_dir, "SOIL.SOL"))
    
    def add_fertilizer(self, doy: int, n_amount: float):
        """
        Add a fertilizer application to the schedule.
        
        Args:
            doy: Day of year for application
            n_amount: Amount of nitrogen to apply (kg N/ha)
        """
        if n_amount > 0:
            self.fertilizer_schedule.append((doy, n_amount))
            
    def add_irrigation(self, doy: int, water_amount: float):
        """
        Add an irrigation event to the schedule.
        
        Args:
            doy: Day of year for irrigation
            water_amount: Amount of water to apply (mm)
        """
        if water_amount > 0:
            self.irrigation_schedule.append((doy, water_amount))
            
    def apply_action(self, doy: int, n_amount: float, water_amount: float):
        """
        Apply a management action (combined fertilizer + irrigation).
        
        Args:
            doy: Day of year for the action
            n_amount: Nitrogen amount (kg N/ha)
            water_amount: Irrigation amount (mm)
        """
        self.add_fertilizer(doy, n_amount)
        self.add_irrigation(doy, water_amount)
        
    def write_schedules(self):
        """
        Write the accumulated schedules to the working file.
        This modifies the *FERTILIZERS and *IRRIGATION sections.
        """
        if not os.path.exists(self.working_file):
            self.reset()
            
        with open(self.working_file, 'r') as f:
            content = f.read()
            
        # Modify fertilizer section
        content = self._update_fertilizer_section(content)
        
        # Modify irrigation section
        content = self._update_irrigation_section(content)
        
        with open(self.working_file, 'w') as f:
            f.write(content)
            
    def _update_fertilizer_section(self, content: str) -> str:
        """Update the *FERTILIZERS section in the FileX content."""
        # Find the fertilizer section
        fert_pattern = r'(\*FERTILIZERS.*?)(?=\*[A-Z]|\Z)'
        
        # Build new fertilizer section
        fert_lines = ["*FERTILIZERS (INORGANIC)"]
        fert_lines.append("@F FDATE  FMCD  FACD  FDEP  FAMN  FAMP  FAMK  FAMC  FAMO  FOCD FERNAME")
        
        # CRITICAL: All fertilizers must be labeled as management level 1 (not 1,2,3...)
        # because treatment has MF=1, which means "read all level-1 fertilizers"
        for doy, n_amount in self.fertilizer_schedule:
            # Use exact DSSAT format: spacing matters!
            # Format: " 1 82097 FE001 AP001    10    27     0     0     0     0   -99 -99"
            date_str = f"{self.year}{doy:03d}"
            n_int = int(round(n_amount))  # DSSAT expects integers
            fert_lines.append(
                f" 1 {date_str} FE001 AP001    10  {n_int:4d}     0     0     0     0   -99 -99"
            )
            
        if not self.fertilizer_schedule:
            # Add a dummy entry if no fertilizer
            fert_lines.append(" 1     -99   -99   -99   -99    -1    -1    -1    -1    -1   -99 -99")
            
        fert_section = '\n'.join(fert_lines) + '\n\n'
        
        if re.search(fert_pattern, content, re.DOTALL):
            content = re.sub(fert_pattern, fert_section, content, flags=re.DOTALL)
        else:
            # Insert before *IRRIGATION or at end
            irr_match = re.search(r'\*IRRIGATION', content)
            if irr_match:
                content = content[:irr_match.start()] + fert_section + content[irr_match.start():]
            else:
                content += fert_section
                
        return content
    
    def _update_irrigation_section(self, content: str) -> str:
        """Update the *IRRIGATION section in the FileX content."""
        # Find the irrigation section
        irr_pattern = r'(\*IRRIGATION.*?)(?=\*[A-Z]|\Z)'
        
        # Build new irrigation section
        irr_lines = ["*IRRIGATION AND WATER MANAGEMENT"]
        irr_lines.append("@I  EFIR  IDEP  ITHR  IEPT  IOFF  IAME  IAMT IRNAME")
        irr_lines.append(" 1   .75    30    50   100 GS000 IR001    10 RL_IRRIGATION")
        irr_lines.append("@I IDATE  IROP IRVAL")
        
        # CRITICAL: All irrigations must be labeled as management level 1
        # because treatment has MI=1, which means "read all level-1 irrigations"
        for doy, water in self.irrigation_schedule:
            date_str = f"{self.year}{doy:03d}"
            irr_lines.append(f" 1 {date_str} IR001 {water:5.1f}")
            
        if not self.irrigation_schedule:
            irr_lines.append(" 1     -99   -99    -1")
            
        irr_section = '\n'.join(irr_lines) + '\n\n'
        
        if re.search(irr_pattern, content, re.DOTALL):
            content = re.sub(irr_pattern, irr_section, content, flags=re.DOTALL)
        else:
            content += irr_section
            
        return content
    
    def _create_template_file(self):
        """Create a minimal template FileX for RL control - NO fixed management schedules!"""
        template = """*EXP.DETAILS: UFGA8201MZ GAINESVILLE 1982, RL CONTROL

*GENERAL
@PEOPLE
RL Agent
@ADDRESS
RL Crop Management Project
@SITE
Gainesville, Florida

*TREATMENTS                        -------------FACTOR LEVELS------------
@N R O C TNAME.................... CU FL SA IC MP MI MF MR MC MT ME MH SM
 1 1 0 0 RL CONTROL TREATMENT      1  1  0  1  1  0  0  0  0  0  0  0  1

*CULTIVARS
@C CR INGENO CNAME
 1 MZ IB0001 McCurdy 84aa

*FIELDS
@L ID_FIELD WSTA....  FLSA  FLOB  FLDT  FLDD  FLDS  FLST SLTX  SLDP  ID_SOIL    FLNAME
 1 UFGA0001 UFGA8201   -99   -99   -99   -99   -99   -99 -99    180  IBMZ910014 Gainesville Field

*PLANTING DETAILS
@P PDATE EDATE  PPOP  PPOE  PLME  PLDS  PLRS  PLRD  PLDP  PLWT  PAGE  PENV  PLPH  SPRL
 1 82060   -99   7.1   7.1     S     R    76   -99     5   -99   -99   -99   -99   -99

*FERTILIZERS (INORGANIC)
@F FDATE  FMCD  FACD  FDEP  FAMN  FAMP  FAMK  FAMC  FAMO  FOCD FERNAME
 1     -99   -99   -99   -99    -1    -1    -1    -1    -1   -99 -99

*IRRIGATION AND WATER MANAGEMENT
@I  EFIR  IDEP  ITHR  IEPT  IOFF  IAME  IAMT IRNAME
 1   .75    30    50   100 GS000 IR001    10 RL-Irrigation
@I IDATE  IROP IRVAL
 1     -99   -99    -1

*SIMULATION CONTROLS
@N GENERAL     NYERS NREPS START SDATE RSESSION SEED1 SEED2 SEED3
 1 GE              1     1     S 82060      1    1234  5678 9123
@N OPTIONS     WATER NITRO SYMBI PHOSP POTAS DTEFX CHEMIC  TILL   CO2
 1 OP              Y     Y     N     N     N     N      N     N     M
@N METHODS     WTEFX NTEFX ITEFX MTEFX ETEFX
 1 ME              M     1     1     1     1     M
@N MANAGEMENT  PLANT IRRIG FERTI RESID HARVS
 1 MA              R     R     R     N     M
@N OUTPUTS     FNAME OVVEW SUMRY FROPT GROUT CATEFX WATEFX NITEFX MITEFX DITEFX VTEFX CHTEFX OPTEFX
 1 OU              N     Y     Y     1     N      N      Y      Y      N      N     N      N      N
"""
        with open(self.working_file, 'w') as f:
            f.write(template)
            
    def get_total_n_applied(self) -> float:
        """Get total nitrogen applied this episode."""
        return sum(n for _, n in self.fertilizer_schedule)
    
    def get_total_water_applied(self) -> float:
        """Get total irrigation water applied this episode."""
        return sum(w for _, w in self.irrigation_schedule)
    
    def get_working_file_path(self) -> str:
        """Return the path to the working experiment file."""
        return self.working_file
    
    def get_working_dir(self) -> str:
        """Return the working directory path."""
        return self.working_dir


if __name__ == "__main__":
    # Test the file manager
    print("Testing DSSATFileManager...")
    
    fm = DSSATFileManager()
    fm.reset()
    
    # Add some test actions
    fm.apply_action(doy=70, n_amount=25, water_amount=15)
    fm.apply_action(doy=85, n_amount=30, water_amount=20)
    fm.apply_action(doy=100, n_amount=20, water_amount=10)
    
    fm.write_schedules()
    
    print(f"Working file: {fm.get_working_file_path()}")
    print(f"Total N applied: {fm.get_total_n_applied()} kg/ha")
    print(f"Total water applied: {fm.get_total_water_applied()} mm")
    print("File manager test complete!")
