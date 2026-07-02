"""
harmonic_analysis.py

Core functions for power quality / harmonic analysis:
- Load waveform data (voltage or current, time-domain samples)
- Compute harmonic spectrum via FFT
- Compute Total Harmonic Distortion (THD)
- Check compliance against IEEE 519-2014 limits

Author: Rucha Gurav
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# IEEE 519-2014 reference limit tables (simplified, commonly-used subset)
# ---------------------------------------------------------------------------

# Voltage THD limits (%) by bus voltage level (Table 1, IEEE 519-2014)
VOLTAGE_THD_LIMITS = {
    "low_voltage_under_1kV": 8.0,       # <= 1 kV
    "medium_voltage_1_to_69kV": 5.0,    # 1 kV < V <= 69 kV
    "sub_transmission_69_to_161kV": 2.5,
    "transmission_above_161kV": 1.5,
}

# Current TDD (Total Demand Distortion) limits (%) by Isc/IL ratio
# (Table 2, IEEE 519-2014, general distribution systems 120V-69kV)
CURRENT_TDD_LIMITS = [
    # (Isc/IL upper bound, TDD limit %)
    (20, 5.0),
    (50, 8.0),
    (100, 12.0),
    (1000, 15.0),
    (float("inf"), 20.0),
]


def load_waveform_csv(filepath, time_col="time_s", signal_col="value"):
    """Load a time-domain waveform from CSV. Returns (time, signal) arrays."""
    df = pd.read_csv(filepath)
    return df[time_col].to_numpy(), df[signal_col].to_numpy()


def generate_synthetic_waveform(
    fundamental_hz=50.0,
    sample_rate_hz=10000,
    duration_s=0.1,
    harmonics=None,
    noise_level=0.0,
):
    """
    Generate a synthetic distorted waveform for testing.

    harmonics: dict mapping harmonic order -> amplitude fraction of fundamental
               e.g. {3: 0.15, 5: 0.10, 7: 0.05} for a 15%/10%/5% 3rd/5th/7th harmonic
    """
    if harmonics is None:
        harmonics = {3: 0.15, 5: 0.10, 7: 0.05, 11: 0.03}

    t = np.arange(0, duration_s, 1.0 / sample_rate_hz)
    signal = np.sin(2 * np.pi * fundamental_hz * t)

    for order, amplitude in harmonics.items():
        signal += amplitude * np.sin(2 * np.pi * fundamental_hz * order * t)

    if noise_level > 0:
        signal += np.random.normal(0, noise_level, size=t.shape)

    return t, signal


def compute_harmonic_spectrum(time, signal, fundamental_hz=50.0, max_harmonic=25):
    """
    Compute magnitude of each harmonic (1st through max_harmonic) via FFT.

    Returns a dict: {harmonic_order: magnitude}
    """
    n = len(signal)
    sample_rate = 1.0 / (time[1] - time[0])

    fft_vals = np.fft.rfft(signal)
    fft_freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    fft_mag = np.abs(fft_vals) * 2.0 / n  # single-sided amplitude

    spectrum = {}
    for order in range(1, max_harmonic + 1):
        target_freq = fundamental_hz * order
        idx = np.argmin(np.abs(fft_freqs - target_freq))
        spectrum[order] = fft_mag[idx]

    return spectrum


def compute_thd(spectrum, fundamental_order=1):
    """
    Compute Total Harmonic Distortion (%) from a harmonic spectrum dict.

    THD = sqrt(sum(H_n^2 for n >= 2)) / H_1 * 100
    """
    fundamental = spectrum.get(fundamental_order)
    if not fundamental or fundamental == 0:
        raise ValueError("Fundamental magnitude is zero or missing; cannot compute THD.")

    harmonic_sum_sq = sum(
        mag ** 2 for order, mag in spectrum.items() if order != fundamental_order
    )
    thd = (np.sqrt(harmonic_sum_sq) / fundamental) * 100
    return thd


def compute_individual_harmonic_distortion(spectrum, fundamental_order=1):
    """Return {harmonic_order: %distortion relative to fundamental} for each harmonic."""
    fundamental = spectrum.get(fundamental_order)
    if not fundamental or fundamental == 0:
        raise ValueError("Fundamental magnitude is zero or missing.")

    return {
        order: (mag / fundamental) * 100
        for order, mag in spectrum.items()
        if order != fundamental_order
    }


def check_voltage_thd_compliance(thd_percent, voltage_level="low_voltage_under_1kV"):
    """
    Check measured voltage THD against IEEE 519 limit for a given voltage level.

    Returns dict with limit, measured value, and pass/fail.
    """
    limit = VOLTAGE_THD_LIMITS.get(voltage_level)
    if limit is None:
        raise ValueError(f"Unknown voltage_level '{voltage_level}'. "
                          f"Choose from {list(VOLTAGE_THD_LIMITS)}")

    return {
        "voltage_level": voltage_level,
        "limit_percent": limit,
        "measured_percent": round(thd_percent, 3),
        "compliant": thd_percent <= limit,
    }


def check_current_tdd_compliance(tdd_percent, isc_over_il_ratio):
    """
    Check measured current TDD against IEEE 519 limit based on Isc/IL ratio.

    Returns dict with limit, measured value, and pass/fail.
    """
    for upper_bound, limit in CURRENT_TDD_LIMITS:
        if isc_over_il_ratio <= upper_bound:
            return {
                "isc_over_il_ratio": isc_over_il_ratio,
                "limit_percent": limit,
                "measured_percent": round(tdd_percent, 3),
                "compliant": tdd_percent <= limit,
            }

    raise RuntimeError("Could not determine TDD limit bracket.")
