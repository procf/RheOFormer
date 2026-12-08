"""Shared helpers of the rheometric-flow figure scripts (Figs. 2, 3, 6, S2-S5, S8-S11).

Prediction files are written by scripts/evaluate_rheometric.py and hold
inputs, ground_truth, predictions [samples, time, channels] and time, in physical units.
"""

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)
from rheoformer.metrics import relative_error_series  # noqa: E402,F401

PREDICTIONS = os.path.join(REPO, "predictions", "rheometric")
FIGURES = os.path.join(REPO, "results", "figures")
NUMBERS = os.path.join(REPO, "results", "numbers")

# Colors of the original figure scripts (colorblind-friendly palette)
BLUE, VERMILION, GREEN = "#0072B2", "#D55E00", "#009E73"
CHANNEL_COLORS = [BLUE, VERMILION, GREEN]
TEVP_CHANNELS = [r"$\lambda(t)$", r"$\sigma_{12}(t)$ [Pa]"]
GIESEKUS_CHANNELS = [r"$\sigma_{11}(t)$ [Pa]", r"$\sigma_{22}(t)$ [Pa]", r"$\sigma_{12}(t)$ [Pa]"]


def setup_style():
    """Times New Roman (falls back to another serif font if absent), Computer Modern math."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
        "legend.fontsize": 11, "axes.linewidth": 1.2,
    })


def load(name, directory=PREDICTIONS):
    """One prediction file, as float64 arrays."""
    with np.load(os.path.join(directory, f"{name}.npz")) as d:
        return {k: d[k].astype(np.float64) for k in d.files}


def channel_errors(d):
    """Per-sample, per-channel E_c over the time series: [samples, channels]."""
    return relative_error_series(d["predictions"], d["ground_truth"])


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.join(FIGURES, name) + ".png/.pdf")


def write_csv(name, header, rows):
    os.makedirs(NUMBERS, exist_ok=True)
    with open(os.path.join(NUMBERS, f"{name}.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print("saved", os.path.join(NUMBERS, f"{name}.csv"))


def panel_label(ax, label, x=-0.12, y=1.02, size=16):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=size, va="bottom")


def per_channel_bars(ax, errors, channel_names):
    """Grouped bars of the sample-mean E_c, one group per N_train (Figs. S2, S4).

    errors: {N_train: [samples, channels]}. The original figures show no error bars.
    """
    ns = list(errors)
    n_ch = len(channel_names)
    width = 0.8 / n_ch
    x = np.arange(len(ns))
    for c in range(n_ch):
        ax.bar(x + (c - (n_ch - 1) / 2) * width, [errors[n][:, c].mean() for n in ns], width,
               label=channel_names[c], color=CHANNEL_COLORS[c], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel(r"$N_{\mathrm{train}}$")
    ax.set_ylabel(r"Relative $L^2$ Error")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3, axis="y")


def per_channel_rows(errors, tag):
    """CSV rows (tag, N_train, channel, mean, std, n_samples) for per_channel_bars data."""
    return [[tag, n, c, e[:, c].mean(), e[:, c].std(), len(e)] for n, e in errors.items() for c in range(e.shape[1])]


def timeseries_by_ntrain(axes, runs, channel_names, sample=0, legend_ax=0):
    """Prediction of one test sample for several N_train against the exact solution (Figs. S3, S5).

    runs: list of (N_train, color, prediction file dict); axes: one per channel.
    """
    for n, color, d in runs:
        for c, ax in enumerate(axes):
            ax.plot(d["time"], d["predictions"][sample, :, c], color=color, linewidth=2,
                    label=rf"RheOFormer $N_{{\mathrm{{train}}}}$ = {n}")
    d = runs[-1][2]
    for c, ax in enumerate(axes):
        ax.plot(d["time"], d["ground_truth"][sample, :, c], "k--", linewidth=2, label="Exact")
        ax.set_ylabel(channel_names[c], fontsize=13)
        ax.set_xlabel("t (s)")
    axes[legend_ax].legend(frameon=False, loc="upper right")


def per_channel_vs_scale(ax, errors, channel_names, train_scale=1.0):
    """Sample-mean E_c +- one std vs GRF output scale S (Figs. S8, S10). errors: {S: [samples, channels]}."""
    scales = list(errors)
    ax.axvline(train_scale, color="gray", linestyle="--", linewidth=1.5, alpha=0.7,
               label=f"Training scale ({train_scale})")
    for c, name in enumerate(channel_names):
        ax.errorbar(scales, [errors[s][:, c].mean() for s in scales], yerr=[errors[s][:, c].std() for s in scales],
                    fmt="o-", color=CHANNEL_COLORS[c], linewidth=2, markersize=7, capsize=4, label=name)
    ax.set_xlabel("GRF Output Scale")
    ax.set_ylabel(r"Relative $L^2$ Error")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)


def timeseries_by_scale(axes, runs, channel_names, train_scale=1.0):
    """One test sample per GRF output scale: columns = scales, rows = channels (Figs. S9, S11).

    runs: list of (S, sample index, prediction file dict). In-distribution predictions are green,
    extrapolations red, as in the published figures.
    """
    for col, (s, sample, d) in enumerate(runs):
        color = "#2ca02c" if s <= train_scale else "red"
        for c in range(len(channel_names)):
            ax = axes[c, col]
            ax.plot(d["time"], d["predictions"][sample, :, c], color=color, linewidth=2, label="RheOFormer")
            ax.plot(d["time"], d["ground_truth"][sample, :, c], "k--", linewidth=2, label="Exact")
            if col == 0:
                ax.set_ylabel(channel_names[c], fontsize=12)
            if c == len(channel_names) - 1:
                ax.set_xlabel("t (s)")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper left")
