"""
analyze_sample.py

End-to-end demo: generate (or load) a distorted waveform, compute THD,
check IEEE 519 compliance, and produce a visualization.

Run with:
    python examples/analyze_sample.py
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.harmonic_analysis import (
    generate_synthetic_waveform,
    load_waveform_csv,
    compute_harmonic_spectrum,
    compute_thd,
    compute_individual_harmonic_distortion,
    check_voltage_thd_compliance,
)
from src.visualize import plot_waveform_and_spectrum


def main():
    # --- Option A: use bundled sample data (a load with 3rd/5th/7th harmonics) ---
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_waveform.csv")
    time, signal = load_waveform_csv(csv_path)

    # --- Option B: generate your own synthetic case instead ---
    # time, signal = generate_synthetic_waveform(
    #     fundamental_hz=50.0,
    #     harmonics={3: 0.12, 5: 0.08, 7: 0.04, 11: 0.02},
    # )

    fundamental_hz = 50.0
    spectrum = compute_harmonic_spectrum(time, signal, fundamental_hz=fundamental_hz, max_harmonic=15)

    thd = compute_thd(spectrum)
    individual = compute_individual_harmonic_distortion(spectrum)
    compliance = check_voltage_thd_compliance(thd, voltage_level="low_voltage_under_1kV")

    print("=" * 55)
    print("POWER QUALITY / HARMONIC ANALYSIS REPORT")
    print("=" * 55)
    print(f"Fundamental frequency : {fundamental_hz} Hz")
    print(f"Total THD             : {thd:.2f} %")
    print(f"IEEE 519 limit ({compliance['voltage_level']}) : {compliance['limit_percent']} %")
    print(f"Compliant             : {'YES' if compliance['compliant'] else 'NO — exceeds limit'}")
    print("-" * 55)
    print("Individual harmonic distortion (relative to fundamental):")
    for order, pct in sorted(individual.items()):
        if pct > 0.5:  # skip near-zero noise bins
            print(f"  Harmonic {order:>2}: {pct:5.2f} %")
    print("=" * 55)

    os.makedirs(os.path.join(os.path.dirname(__file__), "..", "assets"), exist_ok=True)
    out_path = os.path.join(os.path.dirname(__file__), "..", "assets", "sample_output.png")
    plot_waveform_and_spectrum(
        time, signal, spectrum, thd,
        title="Sample Load — Harmonic Analysis",
        save_path=out_path,
    )


if __name__ == "__main__":
    main()
