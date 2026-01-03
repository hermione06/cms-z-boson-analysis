"""
Physics calculations for particle analysis.

This module contains functions for computing kinematic quantities,
invariant masses, and other physics-related calculations.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Union
from scipy.optimize import curve_fit

# Physical constants
MUON_MASS = 0.105658  # GeV/c²
Z_BOSON_MASS_PDG = 91.1876  # GeV/c²
Z_BOSON_WIDTH_PDG = 2.4952  # GeV/c²
SPEED_OF_LIGHT = 1.0  # Natural units


def calculate_four_momentum(
    pt: np.ndarray,
    eta: np.ndarray,
    phi: np.ndarray,
    mass: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate four-momentum (E, px, py, pz) from kinematic variables.
    
    Parameters:
        pt: Transverse momentum [GeV]
        eta: Pseudorapidity
        phi: Azimuthal angle [radians]
        mass: Particle mass [GeV]
        
    Returns:
        Tuple of (E, px, py, pz) arrays
        
    Physics:
        px = pt * cos(φ)
        py = pt * sin(φ)
        pz = pt * sinh(η)
        E = √(p² + m²)
    """
    # Momentum components
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    
    # Total momentum magnitude
    p_squared = px**2 + py**2 + pz**2
    
    # Energy from relativistic energy-momentum relation
    E = np.sqrt(p_squared + mass**2)
    
    return E, px, py, pz


def invariant_mass(
    E1: np.ndarray, px1: np.ndarray, py1: np.ndarray, pz1: np.ndarray,
    E2: np.ndarray, px2: np.ndarray, py2: np.ndarray, pz2: np.ndarray
) -> np.ndarray:
    """
    Calculate invariant mass of two particles.
    
    Parameters:
        E1, px1, py1, pz1: Four-momentum of particle 1
        E2, px2, py2, pz2: Four-momentum of particle 2
        
    Returns:
        Invariant mass [GeV]
        
    Formula:
        M² = (E₁+E₂)² - (p⃗₁+p⃗₂)²
    """
    # Sum four-momenta
    E_total = E1 + E2
    px_total = px1 + px2
    py_total = py1 + py2
    pz_total = pz1 + pz2
    
    # Invariant mass squared
    m_squared = E_total**2 - px_total**2 - py_total**2 - pz_total**2
    
    # Take square root (handle numerical errors)
    m_inv = np.sqrt(np.maximum(m_squared, 0))
    
    return m_inv


def invariant_mass_from_kinematics(
    pt1: np.ndarray, eta1: np.ndarray, phi1: np.ndarray, m1: np.ndarray,
    pt2: np.ndarray, eta2: np.ndarray, phi2: np.ndarray, m2: np.ndarray
) -> np.ndarray:
    """
    Calculate invariant mass directly from kinematic variables.
    
    Convenience function that combines four-momentum calculation
    and invariant mass computation.
    
    Parameters:
        pt1, eta1, phi1, m1: Kinematics of particle 1
        pt2, eta2, phi2, m2: Kinematics of particle 2
        
    Returns:
        Invariant mass [GeV]
    """
    E1, px1, py1, pz1 = calculate_four_momentum(pt1, eta1, phi1, m1)
    E2, px2, py2, pz2 = calculate_four_momentum(pt2, eta2, phi2, m2)
    
    return invariant_mass(E1, px1, py1, pz1, E2, px2, py2, pz2)


def delta_phi(phi1: np.ndarray, phi2: np.ndarray) -> np.ndarray:
    """
    Calculate difference in azimuthal angle.
    
    Accounts for 2π periodicity, returning values in [-π, π].
    
    Parameters:
        phi1, phi2: Azimuthal angles [radians]
        
    Returns:
        Δφ in range [-π, π]
    """
    dphi = phi1 - phi2
    # Wrap to [-π, π]
    dphi = np.where(dphi > np.pi, dphi - 2*np.pi, dphi)
    dphi = np.where(dphi < -np.pi, dphi + 2*np.pi, dphi)
    return dphi


def delta_R(eta1: np.ndarray, phi1: np.ndarray, 
            eta2: np.ndarray, phi2: np.ndarray) -> np.ndarray:
    """
    Calculate angular separation ΔR in η-φ space.
    
    ΔR = √(Δη² + Δφ²)
    
    Parameters:
        eta1, phi1: η and φ of particle 1
        eta2, phi2: η and φ of particle 2
        
    Returns:
        ΔR angular separation
    """
    deta = eta1 - eta2
    dphi = delta_phi(phi1, phi2)
    return np.sqrt(deta**2 + dphi**2)


def transverse_mass(
    pt1: np.ndarray, phi1: np.ndarray,
    pt2: np.ndarray, phi2: np.ndarray
) -> np.ndarray:
    """
    Calculate transverse mass (useful for events with missing energy).
    
    Parameters:
        pt1, phi1: Transverse momentum and angle of particle 1
        pt2, phi2: Transverse momentum and angle of particle 2
        
    Returns:
        Transverse mass [GeV]
    """
    dphi = delta_phi(phi1, phi2)
    mt_squared = 2 * pt1 * pt2 * (1 - np.cos(dphi))
    return np.sqrt(np.maximum(mt_squared, 0))


def boost_to_com_frame(
    E1: np.ndarray, px1: np.ndarray, py1: np.ndarray, pz1: np.ndarray,
    E2: np.ndarray, px2: np.ndarray, py2: np.ndarray, pz2: np.ndarray
) -> Tuple[float, float, float]:
    """
    Calculate boost parameters to center-of-mass frame.
    
    Parameters:
        E1, px1, py1, pz1: Four-momentum of particle 1
        E2, px2, py2, pz2: Four-momentum of particle 2
        
    Returns:
        Tuple of (βx, βy, βz) boost velocities
    """
    E_total = E1 + E2
    px_total = px1 + px2
    py_total = py1 + py2
    pz_total = pz1 + pz2
    
    # Boost velocities
    beta_x = px_total / E_total
    beta_y = py_total / E_total
    beta_z = pz_total / E_total
    
    return beta_x, beta_y, beta_z


# Fitting functions for resonances

def gaussian(x: np.ndarray, A: float, mu: float, sigma: float) -> np.ndarray:
    """
    Gaussian function for fitting peaks.
    
    Parameters:
        x: Independent variable
        A: Amplitude
        mu: Mean (peak position)
        sigma: Standard deviation (width)
        
    Returns:
        Gaussian values
    """
    return A * np.exp(-(x - mu)**2 / (2 * sigma**2))


def breit_wigner(x: np.ndarray, A: float, M: float, Gamma: float) -> np.ndarray:
    """
    Breit-Wigner (relativistic) function for resonance fitting.
    
    Parameters:
        x: Mass values [GeV]
        A: Amplitude
        M: Resonance mass [GeV]
        Gamma: Resonance width [GeV]
        
    Returns:
        Breit-Wigner distribution values
        
    Formula:
        BW(x) = A * (MΓ)² / [(x²-M²)² + (MΓ)²]
    """
    numerator = A * (M * Gamma)**2
    denominator = (x**2 - M**2)**2 + (M * Gamma)**2
    return numerator / denominator


def breit_wigner_plus_poly(
    x: np.ndarray, 
    A_bw: float, M: float, Gamma: float,
    c0: float, c1: float, c2: float
) -> np.ndarray:
    """
    Breit-Wigner + polynomial background.
    
    Used for fitting resonance peaks with smooth background.
    
    Parameters:
        x: Mass values
        A_bw, M, Gamma: Breit-Wigner parameters
        c0, c1, c2: Polynomial coefficients (background)
        
    Returns:
        Signal + background
    """
    signal = breit_wigner(x, A_bw, M, Gamma)
    background = c0 + c1*x + c2*x**2
    return signal + background


def fit_z_peak(
    masses: np.ndarray,
    bins: int = 50,
    mass_range: Tuple[float, float] = (80, 100)
) -> dict:
    """
    Fit Z boson peak in invariant mass distribution.
    
    Performs Breit-Wigner + polynomial fit and extracts
    Z mass, width, and uncertainties.
    
    Parameters:
        masses: Array of invariant masses
        bins: Number of histogram bins
        mass_range: (min, max) mass range for fitting
        
    Returns:
        Dictionary with fit results
    """
    # Create histogram
    hist, bin_edges = np.histogram(masses, bins=bins, range=mass_range)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    # Initial parameter guesses
    p0 = [
        hist.max() * 2,  # A_bw
        91.2,  # M (Z mass)
        2.5,   # Gamma (Z width)
        hist.min(),  # c0
        0,  # c1
        0   # c2
    ]
    
    # Fit
    try:
        popt, pcov = curve_fit(
            breit_wigner_plus_poly,
            bin_centers,
            hist,
            p0=p0,
            maxfev=10000
        )
        
        perr = np.sqrt(np.diag(pcov))
        
        results = {
            'mass': popt[1],
            'mass_error': perr[1],
            'width': popt[2],
            'width_error': perr[2],
            'amplitude': popt[0],
            'chi2_ndf': None,  # Calculate if needed
            'fit_success': True,
            'parameters': popt,
            'covariance': pcov,
            'bin_centers': bin_centers,
            'hist': hist
        }
        
    except Exception as e:
        print(f"Fit failed: {e}")
        results = {'fit_success': False, 'error': str(e)}
    
    return results


def calculate_significance(
    n_signal: float,
    n_background: float
) -> float:
    """
    Calculate statistical significance using simple formula.
    
    Significance = S / √(S + B)
    
    where S = signal events, B = background events
    
    Parameters:
        n_signal: Number of signal events
        n_background: Number of background events
        
    Returns:
        Significance in units of σ (standard deviations)
    """
    if n_signal + n_background <= 0:
        return 0.0
    
    significance = n_signal / np.sqrt(n_signal + n_background)
    return significance


def select_opposite_sign_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select opposite-sign muon pairs from event data.
    
    Parameters:
        df: DataFrame with muon data (must have 'event_id' and 'Muon_charge')
        
    Returns:
        DataFrame with one row per valid muon pair
    """
    pairs = []
    
    # Group by event
    for event_id, event_muons in df.groupby('event_id'):
        # Need at least 2 muons
        if len(event_muons) < 2:
            continue
        
        # Separate by charge
        mu_plus = event_muons[event_muons['Muon_charge'] > 0]
        mu_minus = event_muons[event_muons['Muon_charge'] < 0]
        
        # Form all opposite-sign pairs
        for idx1, muon1 in mu_plus.iterrows():
            for idx2, muon2 in mu_minus.iterrows():
                pair = {
                    'event': event_id,
                    'mu1_pt': muon1['Muon_pt'],
                    'mu1_eta': muon1['Muon_eta'],
                    'mu1_phi': muon1['Muon_phi'],
                    'mu1_mass': muon1['Muon_mass'],
                    'mu1_charge': muon1['Muon_charge'],
                    'mu2_pt': muon2['Muon_pt'],
                    'mu2_eta': muon2['Muon_eta'],
                    'mu2_phi': muon2['Muon_phi'],
                    'mu2_mass': muon2['Muon_mass'],
                    'mu2_charge': muon2['Muon_charge'],
                }
                pairs.append(pair)
    
    df_pairs = pd.DataFrame(pairs)
    return df_pairs


# Testing
if __name__ == "__main__":
    print("Testing physics.py module...")
    
    # Test four-momentum calculation
    pt = np.array([30.0, 40.0])
    eta = np.array([0.5, -0.3])
    phi = np.array([1.0, 2.0])
    mass = np.array([MUON_MASS, MUON_MASS])
    
    E, px, py, pz = calculate_four_momentum(pt, eta, phi, mass)
    print(f"\nFour-momentum test:")
    print(f"  E: {E}")
    print(f"  px: {px}")
    print(f"  py: {py}")
    print(f"  pz: {pz}")
    
    # Test invariant mass
    m_inv = invariant_mass(E[0], px[0], py[0], pz[0],
                          E[1], px[1], py[1], pz[1])
    print(f"\nInvariant mass: {m_inv:.2f} GeV")
    
    # Test angular calculations
    dR = delta_R(eta[0], phi[0], eta[1], phi[1])
    print(f"ΔR: {dR:.3f}")
    
    print("\n✓ Physics module test complete")