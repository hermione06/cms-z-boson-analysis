"""
Data loading utilities for CMS Open Data analysis.
"""

import uproot
import awkward as ak
import numpy as np
import pandas as pd
from pathlib import Path

class CMSDataLoader:
    """Load and process CMS Open Data ROOT files."""
    
    def __init__(self, filepath):
        """
        Initialize data loader.
        
        Parameters:
        -----------
        filepath : str or Path
            Path to ROOT file
        """
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")
        
        self.tree = None
        self.events = None
        
    def load_tree(self, tree_name="Events"):
        """
        Load ROOT TTree.
        
        Parameters:
        -----------
        tree_name : str
            Name of the tree to load (default: "Events")
        """
        print(f"Loading tree '{tree_name}' from {self.filepath.name}...")
        file = uproot.open(self.filepath)
        self.tree = file[tree_name]
        print(f"✓ Loaded tree with {self.tree.num_entries} entries")
        return self
    
    def load_muon_data(self, max_events=None):
        """
        Load muon data from the tree.
        
        Parameters:
        -----------
        max_events : int, optional
            Maximum number of events to load
            
        Returns:
        --------
        dict : Dictionary containing muon arrays
        """
        # Define branches to load
        branches = [
            "nMuon",           # Number of muons per event
            "Muon_pt",         # Transverse momentum
            "Muon_eta",        # Pseudorapidity
            "Muon_phi",        # Azimuthal angle
            "Muon_mass",       # Mass
            "Muon_charge",     # Electric charge
        ]
        
        # Try to load - branch names may vary by dataset
        print("Loading muon branches...")
        arrays = self.tree.arrays(
            branches, 
            entry_stop=max_events,
            library="ak"
        )
        
        n_events = len(arrays)
        print(f"✓ Loaded {n_events} events")
        
        self.events = arrays
        return arrays
    
    def to_dataframe(self, flatten=True):
        """
        Convert awkward arrays to pandas DataFrame.
        
        Parameters:
        -----------
        flatten : bool
            If True, flatten nested structure (one row per muon)
            If False, keep one row per event
            
        Returns:
        --------
        pd.DataFrame : Muon data as DataFrame
        """
        if self.events is None:
            raise ValueError("No events loaded. Call load_muon_data() first.")
        
        if flatten:
            # Flatten: one row per muon
            df = ak.to_dataframe(self.events, how="outer")
            df = df.reset_index()
            print(f"✓ Created DataFrame with {len(df)} muon entries")
        else:
            # Keep nested structure: one row per event
            df = pd.DataFrame({
                key: ak.to_numpy(ak.flatten(self.events[key], axis=None))
                for key in self.events.fields
            })
            print(f"✓ Created DataFrame with {len(df)} events")
        
        return df

# Utility function for quick loading
def quick_load(filepath, max_events=50000):
    """
    Quickly load CMS data into a DataFrame.
    
    Parameters:
    -----------
    filepath : str
        Path to ROOT file
    max_events : int
        Maximum events to load
        
    Returns:
    --------
    pd.DataFrame : Muon data
    """
    loader = CMSDataLoader(filepath)
    loader.load_tree()
    loader.load_muon_data(max_events=max_events)
    return loader.to_dataframe()

if __name__ == "__main__":
    # Test the loader
    data_path = "data/raw/Run2012B_DoubleMuParked.root"
    
    print("=" * 60)
    print("CMS Data Loader Test")
    print("=" * 60)
    
    try:
        df = quick_load(data_path, max_events=1000)
        print("\nDataFrame Info:")
        print(df.info())
        print("\nFirst few rows:")
        print(df.head())
        print("\n✓ Data loader working correctly!")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("\nMake sure you've downloaded the data file to data/raw/")