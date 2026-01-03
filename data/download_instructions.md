# CMS Open Data Download Instructions

## Option 1: Direct Download (Recommended)

1. Visit the CMS Open Data Portal:  
   http://opendata.cern.ch/record/6004

2. Download one of these files:
   - `Run2012B_DoubleMuParked_AOD.root` (~2-3 GB)
   - Any file from the DoubleMuParked dataset

3. Place the downloaded file in this directory: `data/raw/`

## Option 2: Command Line (Linux/Mac)
```bash
# Create directory
mkdir -p data/raw

# Download using wget
wget -O data/raw/Run2012B_DoubleMuParked.root \
  "http://opendata.cern.ch/record/6004/files/assets/cms/Run2012B_DoubleMuParked_AOD.root"
```

## Option 3: Python Script
```python
import urllib.request
from pathlib import Path

# Create directory
Path("data/raw").mkdir(parents=True, exist_ok=True)

# Download
url = "http://opendata.cern.ch/record/6004/files/assets/cms/Run2012B_DoubleMuParked_AOD.root"
output = "data/raw/Run2012B_DoubleMuParked.root"

print("Downloading CMS data...")
urllib.request.urlretrieve(url, output)
print(f"✓ Downloaded to {output}")
```

## Dataset Details

- **Experiment**: CMS at Large Hadron Collider
- **Year**: 2012 Run B
- **Energy**: √s = 8 TeV
- **Process**: Proton-proton collisions
- **Trigger**: DoubleMu (dimuon trigger)
- **Format**: AOD (Analysis Object Data)
- **Size**: ~2-3 GB per file
- **Events**: ~100,000 - 200,000 per file

## What's in the ROOT file?

The file contains a TTree called "Events" with branches for:
- `nMuon`: Number of muons per event
- `Muon_pt`: Transverse momentum
- `Muon_eta`: Pseudorapidity
- `Muon_phi`: Azimuthal angle
- `Muon_mass`: Invariant mass
- `Muon_charge`: Electric charge
- And many more...

## Verification

After downloading, verify the file:
```python
import uproot

file = uproot.open("data/raw/Run2012B_DoubleMuParked.root")
tree = file["Events"]
print(f"Events in file: {tree.num_entries}")
print(f"Branches: {tree.keys()[:10]}")  # Show first 10 branches
```
