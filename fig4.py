# -*- coding: utf-8 -*-
"""
fig4-final.py  (Final camera-ready version for Fig.4)

Key improvements for reviewers:
1) Peak markers in (b3): orange hollow circles (no extra color).
2) Half-spectrum note: explicitly stated in caption.
3) Terminology unified: "Normalized DCT Energy Spectrum" + "Energy redistribution".
4) DoS annotation is band-wise: highlight k>=k_split band and point to energy-ratio box (not a single point).
5) Axis symbolization: time uses sample index n (window length N); frequency uses k (DCT coefficient index).
6) Colorblind/print friendly: baseline dashed with alpha=0.4; solid lines for attacks.
7) Vector outputs: PDF + EPS for submission; PNG for preview.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import dct
from scipy.signal import find_peaks
import matplotlib.patheffects as pe

# -------------------------
# 0) Plot style (academic)
# -------------------------
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['lines.linewidth'] = 1.6
plt.rcParams['figure.dpi'] = 300

EPS = 1e-12


# -------------------------
# 1) Signal synthesis (demo)
# -------------------------
def generate_signals(length=256, seed=42):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, length, endpoint=False)

    # Normal: low-frequency + small noise
    normal = 0.6 * np.sin(2 * np.pi * 3 * t) + 0.3 * np.sin(2 * np.pi * 7 * t)
    normal += 0.03 * rng.standard_normal(length)

    # DoS: localized burst + high-frequency disturbance (Hann window to reduce artifacts)
    dos = normal.copy()
    burst_start, burst_end = 100, 160
    win = np.zeros(length)
    win[burst_start:burst_end] = np.hanning(burst_end - burst_start)

    f_burst = 50
    phase = rng.uniform(0, 2*np.pi)

    envelope = rng.random(burst_end - burst_start)
    burst = 1.3 * np.sin(2 * np.pi * f_burst * t + phase)
    burst = burst * win
    burst[burst_start:burst_end] *= envelope

    spikes = np.zeros(length)
    spike_idx = rng.integers(burst_start, burst_end, size=6)
    spikes[spike_idx] = rng.uniform(1.0, 2.0, size=6) * rng.choice([-1, 1], size=6)

    dos += burst + spikes

    # PortScan: periodic pulses
    scan = normal.copy()
    period = 25
    width = 3
    amp = 1.5
    for i in range(10, length, period):
        scan[i:i+width] += amp
    scan += 0.02 * rng.standard_normal(length)

    meta = dict(
        burst_start=burst_start, burst_end=burst_end,
        period=period, width=width,
        length=length
    )
    return normal, dos, scan, meta


# -------------------------
# 2) Normalized DCT energy spectrum
#    e[k] = |DCT(x)[k]|^2 / sum_k |DCT(x)[k]|^2
# -------------------------
def dct_energy_norm(x: np.ndarray) -> np.ndarray:
    spec = np.abs(dct(x, norm='ortho'))
    e = spec**2
    return e / (e.sum() + EPS)

def band_energy_ratio(e: np.ndarray, k_split: int, k_plot: int):
    e_use = e[:k_plot]
    total = e_use.sum() + EPS
    low = e_use[:k_split].sum() / total
    high = e_use[k_split:].sum() / total
    return float(low), float(high)


# -------------------------
# 3) Annotation helper (white box + stroke)
# -------------------------
def text_box(ax, x, y, s, color='black', ha='left', va='top'):
    txt = ax.text(
        x, y, s,
        transform=ax.transAxes,
        ha=ha, va=va,
        color=color, fontweight='bold', fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", alpha=0.92)
    )
    txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])
    return txt

def annotate_to_box(ax, label, xy, xytext, color):
    ann = ax.annotate(
        label,
        xy=xy, xycoords='data',
        xytext=xytext, textcoords='axes fraction',
        arrowprops=dict(arrowstyle="->", color=color, lw=1.6),
        fontsize=10, color=color, fontweight='bold',
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.92)
    )
    ann.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])
    return ann


# -------------------------
# 4) Main plotting
# -------------------------
def plot_fig4_final(save_prefix="fig4-final"):
    N = 256
    normal, dos, scan, meta = generate_signals(length=N, seed=42)

    en = dct_energy_norm(normal)
    ed = dct_energy_norm(dos)
    es = dct_energy_norm(scan)

    # show only first half for readability
    k_plot = N // 2
    ks = np.arange(k_plot)

    # split threshold (must be consistent with paper discussion)
    k_split = 25

    # colors (keep attack colors, baseline grey)
    c_norm = '#2c7bb6'  # blue
    c_dos  = '#d7191c'  # red
    c_scan = '#e66101'  # orange
    c_base = '#7f7f7f'  # grey

    # baseline style for colorblind/print
    base_alpha = 0.40
    base_ls = '--'

    # unified y-range for spectrum panels
    ymax = 1.10 * max(en[:k_plot].max(), ed[:k_plot].max(), es[:k_plot].max())

    # time axis uses sample index n
    n = np.arange(N)

    fig, axes = plt.subplots(3, 2, figsize=(14, 10), constrained_layout=True)

    # ---------- styling helpers ----------
    def style_time(ax):
        ax.grid(True, linestyle='--', alpha=0.28)
        ax.set_xlim(0, N-1)
        ax.set_ylabel("Amplitude")

    def style_freq(ax, title, xlabel=False):
        ax.set_title(title, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.28)
        ax.set_xlim(0, k_plot-1)
        ax.set_ylim(0, ymax)
        ax.set_ylabel(r"Normalized energy  $|X_k|^2 / \sum_j |X_j|^2$")
        if xlabel:
            ax.set_xlabel(r"$k$ (DCT coefficient index)")

        # low/high band shading
        ax.axvspan(0, k_split, color='green', alpha=0.08, lw=0)
        ax.axvspan(k_split, k_plot, color='red', alpha=0.05, lw=0)
        ax.axvline(k_split, color='k', ls='--', lw=1, alpha=0.55)

        # band labels (axis fraction coordinates)
        text_box(ax, 0.02, 0.96, f"Low-Freq band: $k<{k_split}$", color='green', va='top')
        text_box(ax, 0.52, 0.96, f"High-Freq band: $k\\geq {k_split}$", color='red', va='top')

    # unified time ylim for symmetry
    y_all = np.concatenate([normal, dos, scan])
    pad = 0.10 * (y_all.max() - y_all.min() + EPS)
    ylim = (y_all.min() - pad, y_all.max() + pad)

    # ---------- Row 1: Normal ----------
    axes[0, 0].plot(n, normal, color=c_norm)
    axes[0, 0].set_title(r"(a1) Normal Traffic (Time Domain)", fontweight='bold')
    style_time(axes[0, 0])
    axes[0, 0].set_ylim(*ylim)

    axes[0, 1].plot(ks, en[:k_plot], color=c_norm)
    style_freq(axes[0, 1], r"(b1) Normal Traffic (Normalized DCT Energy Spectrum)")
    r_low, r_high = band_energy_ratio(en, k_split, k_plot)
    text_box(axes[0, 1], 0.02, 0.80, f"Energy(low)={r_low*100:.1f}%\nEnergy(high)={r_high*100:.1f}%")

    # ---------- Row 2: DoS ----------
    axes[1, 0].plot(n, dos, color=c_dos)
    axes[1, 0].set_title(r"(a2) DoS Attack (Time Domain)", fontweight='bold')
    style_time(axes[1, 0])
    axes[1, 0].set_ylim(*ylim)

    bs, be = meta["burst_start"], meta["burst_end"]
    axes[1, 0].axvspan(bs, be-1, color=c_dos, alpha=0.10, lw=0)
    text_box(axes[1, 0], 0.50, 0.88, "Burst window (irregular)", color=c_dos, ha='center', va='top')

    axes[1, 1].plot(ks, en[:k_plot], color=c_base, ls=base_ls, lw=1.3, alpha=base_alpha, label="Normal baseline")
    axes[1, 1].plot(ks, ed[:k_plot], color=c_dos, label="DoS")
    style_freq(axes[1, 1], r"(b2) DoS Attack (Normalized DCT Energy Spectrum)")
    r_low, r_high = band_energy_ratio(ed, k_split, k_plot)
    # energy box (we will point arrow to this box, not to a single spectral point)
    box = text_box(axes[1, 1], 0.02, 0.80, f"Energy(low)={r_low*100:.1f}%\nEnergy(high)={r_high*100:.1f}%")
    axes[1, 1].legend(loc="upper right", frameon=True)

    # ---- DoS band-wise highlight (k >= k_split) + arrow pointing to the energy-ratio box
    # emphasize high-frequency band (band-wise evidence)
    axes[1, 1].axvspan(k_split, k_plot, color=c_dos, alpha=0.06, lw=0)

    # arrow: point to top-left energy box area (axes fraction), from a high-freq band center
    # choose a representative xy in the middle of high-freq band at small y
    xy_rep = (int(0.75 * k_plot), 0.06 * ymax)
    annotate_to_box(
        axes[1, 1],
        "High-frequency energy\nredistribution (band-wise)",
        xy=xy_rep,
        xytext=(0.35, 0.55),  # axes fraction; avoids overlaps
        color=c_dos
    )

    # ---------- Row 3: PortScan ----------
    axes[2, 0].plot(n, scan, color=c_scan)
    axes[2, 0].set_title(r"(a3) PortScan Attack (Time Domain)", fontweight='bold')
    style_time(axes[2, 0])
    axes[2, 0].set_ylim(*ylim)

    # show period note
    text_box(axes[2, 0], 0.50, 0.88, rf"Period $\approx$ {meta['period']} samples", ha='center', va='top')

    axes[2, 1].plot(ks, en[:k_plot], color=c_base, ls=base_ls, lw=1.3, alpha=base_alpha, label="Normal baseline")
    axes[2, 1].plot(ks, es[:k_plot], color=c_scan, label="PortScan")
    style_freq(axes[2, 1], r"(b3) PortScan Attack (Normalized DCT Energy Spectrum)", xlabel=True)
    r_low, r_high = band_energy_ratio(es, k_split, k_plot)
    text_box(axes[2, 1], 0.02, 0.80, f"Energy(low)={r_low*100:.1f}%\nEnergy(high)={r_high*100:.1f}%")
    axes[2, 1].legend(loc="upper right", frameon=True)

    # ---- PortScan peaks: orange hollow circles (no new color)
    dyn = float(es[:k_plot].max() - es[:k_plot].min() + EPS)
    peaks, props = find_peaks(es[2:k_plot], prominence=0.10 * dyn, distance=6)
    peaks = peaks + 2

    if len(peaks) > 0:
        prom = props["prominences"]
        idx = np.argsort(prom)[::-1]
        peaks = np.sort(peaks[idx[:3]])

        # hollow circles: edge in orange, face none
        axes[2, 1].scatter(
            peaks, es[peaks],
            s=55, facecolors='none', edgecolors=c_scan, linewidths=1.8, zorder=6
        )

        # annotate to the first peak (still acceptable; peaks are objectively detected)
        annotate_to_box(
            axes[2, 1],
            "Harmonic peaks\n(periodic scanning)",
            xy=(int(peaks[0]), float(es[int(peaks[0])])) ,
            xytext=(0.22, 0.58),
            color=c_scan
        )

    # ---------- common x-label for left column (consistency) ----------
    # Only set x-label on bottom-left; this is standard and avoids redundancy
    axes[2, 0].set_xlabel(r"Sample index $n$ (window length $N=256$)")

    # ---------- figure caption (reviewer-proof) ----------
    fig.suptitle(
        "Figure 4. Comparative time–frequency analysis: normal vs. malicious traffic.\n"
        "Left: time-domain window; Right: normalized DCT energy spectrum highlighting energy redistribution and harmonic peaks.\n"
        r"Note: DCT is a global transform; we compare overall spectral energy distribution. "
        r"For readability, only the first half of DCT coefficients ($k \leq N/2$) is shown. "
        r"$k_{\mathrm{split}}$ denotes a key threshold used for multi-scale analysis.",
        fontsize=13, fontweight='bold'
    )

    # ---------- outputs ----------
    pdf_path = f"{save_prefix}.pdf"
    eps_path = f"{save_prefix}.eps"
    png_path = f"{save_prefix}.png"

    plt.savefig(pdf_path, bbox_inches='tight')              # vector
    plt.savefig(eps_path, bbox_inches='tight')              # vector (some venues like EPS)
    plt.savefig(png_path, dpi=600, bbox_inches='tight')     # preview bitmap (600 is sufficient)
    print(f"[Success] Saved: {pdf_path}, {eps_path}, {png_path}")
    plt.show()


if __name__ == "__main__":
    plot_fig4_final(save_prefix="fig4-final")





















