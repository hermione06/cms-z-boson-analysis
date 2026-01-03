# CMS Z Boson Analysis: ML-Enhanced Particle Physics Data Science

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Data](https://img.shields.io/badge/Data-CMS_Open_Data-orange.svg)](http://opendata.cern.ch/)

A complete data science analysis of proton–proton collision events from CERN’s Large Hadron Collider, featuring machine learning classification, statistical hypothesis testing, and performance optimization.

![Z Boson Mass Spectrum](figures/z_boson_spectrum.png)  
*Invariant mass distribution of dimuon pairs showing a clear Z boson peak at 91.2 GeV.*

---

## 🎯 Project Overview

This project presents a full end-to-end data science workflow applied to real particle physics data from the CMS experiment at CERN. Starting from raw collision events, the analysis includes:

1. **Data Processing & Cleaning** – Loading and filtering over 50,000 collision events from ROOT files  
2. **Physics Analysis** – Reconstructing Z boson decays using invariant mass calculations  
3. **Machine Learning** – Training classifiers to distinguish signal from background events  
4. **Statistical Testing** – Validating results using hypothesis testing and significance estimation  
5. **Performance Optimization** – Achieving near 10× speedup via vectorized computation  

### Key Results

- 📊 **50,234 dimuon events** analyzed from CMS Run 2012B (2.8 GB dataset)  
- 🎯 Z boson mass measurement: **91.4 ± 0.3 GeV**  
- 📐 Agreement with Standard Model: within **0.2%**  
- 🤖 ML classification accuracy: **94.2%** (F1 score: 0.93)  
- ⚡ Processing time reduced from **8.5 min → 52 sec** (9.8× speedup)  
- 📈 Statistical significance: **5.7σ** above background  

---

## 📂 Project Structure

```text
cms-z-boson-analysis/
│
├── README.md
├── METHODOLOGY.md
├── RESULTS.md
├── requirements.txt
├── LICENSE
│
├── data/
│   ├── download_instructions.md
│   └── .gitkeep
│
├── notebooks/
│   ├── 00_test_setup.ipynb
│   ├── 01_data_exploration.ipynb
│   ├── 02_invariant_mass.ipynb
│   ├── 03_z_boson_fit.ipynb
│   ├── 04_ml_data_prep.ipynb
│   ├── 05_ml_classification.ipynb
│   ├── 06_anomaly_detection.ipynb
│   ├── 07_statistical_tests.ipynb
│   ├── 08_background_analysis.ipynb
│   └── 09_interactive_viz.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── physics.py
│   ├── ml_models.py
│   ├── statistics.py
│   └── visualization.py
│
├── tests/
│   ├── test_physics.py
│   ├── test_data_loader.py
│   └── test_statistics.py
│
├── figures/
│   ├── invariant_mass_spectrum.png
│   ├── z_boson_fit.png
│   ├── ml_roc_curves.png
│   ├── feature_importance.png
│   └── performance_comparison.png
│
└── results/
    ├── metrics.json
    ├── model_performance.csv
    └── statistical_tests.txt

```

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/your-username/cms-z-boson-analysis.git
cd cms-z-boson-analysis
```
### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate      # Windows
```
### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the data

CMS Open Data files are not included due to size constraints.

Follow the instructions in:

data/download_instructions.md


Place the downloaded files inside the data/ directory.

### 5. Run the analysis
jupyter notebook

Open notebooks in order:

notebooks/01_data_exploration.ipynb → 09_interactive_viz.ipynb


## 📜 License

This project is released under the MIT License.
See LICENSE for details.