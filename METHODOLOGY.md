# Methodology

## Physics Motivation

The Z boson is a neutral electroweak gauge boson with a precisely measured mass
(~91.19 GeV). Its decay into oppositely charged muon pairs provides a clean and
well-understood experimental signature.

---

## Data Processing

- CMS ROOT files are accessed using `uproot`
- Event-level data is stored using `awkward arrays`
- Muon-level data is flattened for analysis

---

## Event Selection

Muon candidates are selected based on:
- Transverse momentum (pT)
- Pseudorapidity (η)
- Electric charge

Oppositely charged muon pairs are used to reconstruct Z boson candidates.

---

## Invariant Mass Reconstruction

The invariant mass of muon pairs is calculated using relativistic four-vector
formalism:

m² = (E₁ + E₂)² − |p⃗₁ + p⃗₂|²

---

## Statistical Analysis

- Histogram-based analysis
- Gaussian + background fitting
- Hypothesis testing
- Uncertainty estimation

---

## Machine Learning

Supervised and unsupervised ML models are applied for:
- Signal/background separation
- Anomaly detection
- Feature importance analysis
