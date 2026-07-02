"""
visualize.py

Plotting helpers for waveform and harmonic spectrum visualization.
"""

import matplotlib.pyplot as plt


def plot_waveform_and_spectrum(time, signal, spectrum, thd_percent,
                                title="Power Quality Analysis", save_path=None):
    """
    Plot the time-domain waveform and the harmonic spectrum bar chart side by side.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Time-domain waveform (zoom to first 2 cycles for readability)
    n_show = min(len(time), int(len(time) * 0.4))
    ax1.plot(time[:n_show] * 1000, signal[:n_show], color="#1F3864", linewidth=1.3)
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Amplitude (p.u.)")
    ax1.set_title("Distorted Waveform")
    ax1.grid(alpha=0.3)

    # Harmonic spectrum bar chart
    orders = list(spectrum.keys())
    mags = list(spectrum.values())
    colors = ["#1F3864" if o == 1 else "#C0504D" for o in orders]
    ax2.bar(orders, mags, color=colors)
    ax2.set_xlabel("Harmonic Order")
    ax2.set_ylabel("Magnitude (p.u.)")
    ax2.set_title(f"Harmonic Spectrum (THD = {thd_percent:.2f}%)")
    ax2.set_xticks(orders)
    ax2.grid(alpha=0.3, axis="y")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {save_path}")

    return fig
