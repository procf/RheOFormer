"""
Plotting utilities for RheOFormer rheometric flow results.

Reproduces the paper figures (Fig. 2 and Fig. 3) from saved .npz evaluation files.

Usage:
    # ── TEVP figures (Fig. 2) ───────────────────────────────────────────
    # First run evaluations (writes .npz files to <log_dir>/results/):
    #   python evaluate_1d.py --checkpoint TEVP_Results/checkpoints/tevp_final.pt --protocol oscillatory
    #   python evaluate_1d.py --checkpoint TEVP_Results/checkpoints/tevp_final.pt --protocol steady_shear
    #   python evaluate_1d.py --checkpoint TEVP_Results/checkpoints/tevp_final.pt --protocol step_down
    # Then plot (reads from <log_dir>/results/, writes to <log_dir>/figures/):
    python plot_1d_results.py --model tevp --config configs/1d_tevp.yaml

    # ── Giesekus figures (Fig. 3) ───────────────────────────────────────
    # First run evaluations:
    #   python evaluate_1d.py --checkpoint Giesekus_Results/checkpoints/giesekus_final.pt --protocol extensional
    #   python evaluate_1d.py --checkpoint Giesekus_Results/checkpoints/giesekus_final.pt --protocol simple_shear
    # Then plot:
    python plot_1d_results.py --model giesekus --config configs/1d_giesekus.yaml

    # ── Individual plots ────────────────────────────────────────────────
    python plot_1d_results.py --model tevp --plot grf_training --config configs/1d_tevp.yaml
    python plot_1d_results.py --model tevp --plot oscillatory_lissajous --config configs/1d_tevp.yaml
    python plot_1d_results.py --model giesekus --plot extensional_vs_shear --config configs/1d_giesekus.yaml

    # Override the directories explicitly (skip --config):
    python plot_1d_results.py --model tevp --results_dir my_results --save_dir my_figures
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import MaxNLocator, FixedLocator

# ── Style setup ─────────────────────────────────────────────────────────────
# Use Times New Roman if available, otherwise fall back to serif
try:
    import matplotlib.font_manager as fm
    if any("Times New Roman" in f.name for f in fm.fontManager.ttflist):
        mpl.rcParams["font.family"] = "Times New Roman"
    else:
        mpl.rcParams["font.family"] = "serif"
except Exception:
    mpl.rcParams["font.family"] = "serif"

LABEL_SIZE = 12
TITLE_SIZE = 15
LINEWIDTH = 2
DPI = 600


def _load_results(results_dir, model, protocol):
    """Load a .npz results file."""
    path = os.path.join(results_dir, f"{model}_{protocol}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Results file not found: {path}\n"
            f"Run: python evaluate.py --checkpoint checkpoints/{model}_final.pt "
            f"--protocol {protocol}"
        )
    return np.load(path)


# =============================================================================
# TEVP Plots (Fig. 2 in paper)
# =============================================================================

def plot_tevp_grf_training(results_dir, save_dir, n_curves=7):
    """
    Fig. 2(a,b): GRF-based training — sample input shear rate profiles and
    corresponding predicted stress outputs.

    Uses steady_shear results (or any GRF-based test) as representative examples.
    """
    data = _load_results(results_dir, "tevp", "steady_shear")
    inputs = data["inputs"]       # (N, res, 1)
    preds = data["predictions"]   # (N, res, 2)
    time = data["time"]

    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    n_curves = min(n_curves, inputs.shape[0])

    for i in range(n_curves):
        ax[0].plot(time, inputs[i, :, 0], linewidth=LINEWIDTH)
        ax[1].plot(time, preds[i, :, 1], linewidth=LINEWIDTH)

    # Labels
    ax[0].set_xlabel("t (s)", fontsize=LABEL_SIZE)
    ax[0].set_ylabel(r"$\dot{\gamma}_{12} \ [s^{-1}]$", fontsize=LABEL_SIZE)
    ax[1].set_xlabel("t (s)", fontsize=LABEL_SIZE)
    ax[1].set_ylabel(r"$\sigma_{12} \ [Pa]$", fontsize=LABEL_SIZE)
    ax[0].set_title("GRF-based Training", fontsize=TITLE_SIZE, x=1.1, y=1.05)

    ax[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax[0].yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax[1].yaxis.set_major_locator(MaxNLocator(nbins=6))

    # Add legend on first curve only
    ax[0].plot([], [], linewidth=LINEWIDTH, label="Input")
    ax[0].legend(frameon=False, fontsize=LABEL_SIZE, loc="upper left")
    ax[1].plot([], [], linewidth=LINEWIDTH, label="Output")
    ax[1].legend(frameon=False, fontsize=LABEL_SIZE, loc="upper left")

    # Panel labels
    for j, label in enumerate(["(a)", "(b)"]):
        ax[j].text(-0.1, 0.97, label, ha="left", transform=ax[j].transAxes, fontsize=LABEL_SIZE)

    fig.subplots_adjust(left=0.08, bottom=0.15, right=0.98, top=0.9, wspace=0.2)
    _save_fig(fig, save_dir, "tevp_grf_training.png")


def plot_tevp_oscillatory_lissajous(results_dir, save_dir, omega=3.0):
    """
    Fig. 2(c,d): Oscillatory test — shear rate profile and Lissajous curve
    (σ₁₂ vs strain γ).
    """
    data = _load_results(results_dir, "tevp", "oscillatory")
    inputs = data["inputs"]
    preds = data["predictions"]
    gt = data["ground_truth"]
    time = data["time"]

    strain = np.sin(omega * time) / omega

    fig, ax = plt.subplots(1, 2, figsize=(8, 4))

    # (c) Shear rate vs time
    ax[0].plot(time, inputs[0, :, 0], color="#FF0000", linewidth=LINEWIDTH)
    ax[0].set_xlabel("t (s)", fontsize=LABEL_SIZE)
    ax[0].set_ylabel(r"$\dot{\gamma}_{12} \ [s^{-1}]$", fontsize=LABEL_SIZE)

    # (d) Lissajous: σ₁₂ vs strain
    ax[1].plot(strain, preds[0, :, 1], color="r", linewidth=LINEWIDTH, label="RheOFormer")
    ax[1].plot(strain, gt[0, :, 1], "k--", label="Exact")
    ax[1].set_xlabel(r"strain $\gamma$", fontsize=LABEL_SIZE)
    ax[1].set_ylabel(r"$\sigma_{12} \ [Pa]$", fontsize=LABEL_SIZE)
    ax[1].legend(frameon=False, fontsize=LABEL_SIZE)

    ax[0].set_title("Oscillatory Test", fontsize=TITLE_SIZE, x=1.1, y=1.05)
    ax[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax[0].yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax[1].yaxis.set_major_locator(MaxNLocator(nbins=6))

    for j, label in enumerate(["(c)", "(d)"]):
        ax[j].text(-0.1, 0.97, label, ha="left", transform=ax[j].transAxes, fontsize=LABEL_SIZE)

    fig.subplots_adjust(left=0.08, bottom=0.15, right=0.98, top=0.9, wspace=0.2)
    _save_fig(fig, save_dir, "tevp_oscillatory_lissajous.png")


def plot_tevp_3x3_comparison(results_dir, save_dir):
    """
    Combined 3×3 grid: Steady Shear | Step-down | Oscillatory
    Rows: input γ̇(t), structure parameter λ(t), shear stress σ₁₂(t).
    """
    protocols = [
        ("steady_shear", "Steady Shear"),
        ("step_down", "Step-down"),
        ("oscillatory", "Oscillatory"),
    ]
    datasets = {}
    for proto, _ in protocols:
        datasets[proto] = _load_results(results_dir, "tevp", proto)

    fig, ax = plt.subplots(3, 3, figsize=(10, 10))
    panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)", "(i)"]

    for col, (proto, title) in enumerate(protocols):
        d = datasets[proto]
        inputs = d["inputs"]
        preds = d["predictions"]
        gt = d["ground_truth"]
        time = d["time"]
        n_samples = inputs.shape[0]

        for i in range(n_samples):
            # Row 0: input shear rate
            ax[0, col].plot(time, inputs[i, :, 0], linewidth=LINEWIDTH)
            # Row 1: λ(t) — pred vs ground truth
            ax[1, col].plot(time, preds[i, :, 0], linewidth=LINEWIDTH,
                            label="RheOFormer" if i == 0 else None)
            ax[1, col].plot(time, gt[i, :, 0], "k--",
                            label="Exact" if i == 0 else None)
            # Row 2: σ₁₂(t)
            ax[2, col].plot(time, preds[i, :, 1], linewidth=LINEWIDTH)
            ax[2, col].plot(time, gt[i, :, 1], "k--")

        ax[0, col].set_title(title, fontsize=TITLE_SIZE)

        # Y-labels (left column only for cleanliness, but matching original)
        ax[0, col].set_ylabel(r"$\dot{\gamma}_{12} \ [s^{-1}]$", fontsize=LABEL_SIZE)
        ax[1, col].set_ylabel(r"$\lambda$", fontsize=LABEL_SIZE)
        ax[2, col].set_ylabel(r"$\sigma_{12} \ [Pa]$", fontsize=LABEL_SIZE)
        ax[2, col].set_xlabel("t (s)", fontsize=LABEL_SIZE)

        # Formatting
        ax[0, col].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}"))
        ax[1, col].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}"))
        ax[2, col].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}"))
        ax[0, col].yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax[2, col].yaxis.set_major_locator(MaxNLocator(nbins=6))

        # Panel labels
        for row in range(3):
            idx = row * 3 + col
            ax[row, col].text(
                -0.1, 1.0, panel_labels[idx],
                ha="left", transform=ax[row, col].transAxes, fontsize=LABEL_SIZE,
            )

    # Legend on first column, row 1
    ax[1, 0].legend(frameon=False, fontsize=LABEL_SIZE, loc="lower left")

    fig.subplots_adjust(left=0.08, bottom=0.06, right=0.98, top=0.96, wspace=0.3, hspace=0.15)
    _save_fig(fig, save_dir, "tevp_3x3_comparison.png")


# =============================================================================
# Giesekus Plots (Fig. 3 in paper)
# =============================================================================

def plot_giesekus_extensional_vs_shear(results_dir, save_dir):
    """
    Fig. 3: Giesekus predictions — Pure Extensional (left) vs Simple Shear (right).
    Rows: input deformation rate, N₁ = σ₁₁ - σ₂₂, σ₁₂.
    """
    ext = _load_results(results_dir, "giesekus", "extensional")
    shear = _load_results(results_dir, "giesekus", "simple_shear")

    fig, ax = plt.subplots(3, 2, figsize=(8, 10))
    panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

    # ── Left column: Pure Extensional ────────────────────────────────────
    time_ext = ext["time"]
    n_ext = ext["inputs"].shape[0]
    for i in range(n_ext):
        inp = ext["inputs"][i]     # (res, 4): [v12, v21, v11, v22]
        pred = ext["predictions"][i]  # (res, 3): [σ11, σ22, σ12]
        gt = ext["ground_truth"][i]

        # Row 0: extensional rate (γ̇₁₁ = 2·∇u₁₁)
        ax[0, 0].plot(time_ext, inp[:, 2], linewidth=LINEWIDTH)
        # Row 1: N₁ = σ₁₁ - σ₂₂
        ax[1, 0].plot(time_ext, pred[:, 0] - pred[:, 1], linewidth=LINEWIDTH,
                       label="RheOFormer" if i == 0 else None)
        ax[1, 0].plot(time_ext, gt[:, 0] - gt[:, 1], "k--",
                       label="Exact" if i == 0 else None)
        # Row 2: σ₁₂
        ax[2, 0].plot(time_ext, pred[:, 2], linewidth=LINEWIDTH,
                       label="RheOFormer" if i == 0 else None)
        ax[2, 0].plot(time_ext, gt[:, 2], "k--",
                       label="Exact" if i == 0 else None)

    ax[0, 0].set_title("Pure Extensional", fontsize=TITLE_SIZE)
    ax[0, 0].set_ylabel(r"$\dot{\gamma}_{11} = -\dot{\gamma}_{22} \ [s^{-1}]$", fontsize=LABEL_SIZE)
    ax[1, 0].set_ylabel(r"$N_1 \ [Pa]$", fontsize=LABEL_SIZE)
    ax[2, 0].set_ylabel(r"$\sigma_{12} \ [Pa]$", fontsize=LABEL_SIZE)
    ax[2, 0].set_xlabel("t (s)", fontsize=LABEL_SIZE)
    ax[2, 0].legend(frameon=False, fontsize=LABEL_SIZE, loc="upper left")

    # ── Right column: Simple Shear ───────────────────────────────────────
    time_sh = shear["time"]
    n_sh = shear["inputs"].shape[0]
    for i in range(n_sh):
        inp = shear["inputs"][i]
        pred = shear["predictions"][i]
        gt = shear["ground_truth"][i]

        # Row 0: shear rate (γ̇₁₂)
        ax[0, 1].plot(time_sh, inp[:, 0], linewidth=LINEWIDTH)
        # Row 1: N₁
        ax[1, 1].plot(time_sh, pred[:, 0] - pred[:, 1], linewidth=LINEWIDTH,
                       label="RheOFormer" if i == 0 else None)
        ax[1, 1].plot(time_sh, gt[:, 0] - gt[:, 1], "k--",
                       label="Exact" if i == 0 else None)
        # Row 2: σ₁₂
        ax[2, 1].plot(time_sh, pred[:, 2], linewidth=LINEWIDTH)
        ax[2, 1].plot(time_sh, gt[:, 2], "k--")

    ax[0, 1].set_title("Simple Shear", fontsize=TITLE_SIZE)
    ax[0, 1].set_ylabel(r"$\dot{\gamma}_{12} \ [s^{-1}]$", fontsize=LABEL_SIZE)
    ax[1, 1].set_ylabel(r"$N_1 \ [Pa]$", fontsize=LABEL_SIZE)
    ax[2, 1].set_ylabel(r"$\sigma_{12} \ [Pa]$", fontsize=LABEL_SIZE)
    ax[2, 1].set_xlabel("t (s)", fontsize=LABEL_SIZE)

    # Formatting for all panels
    for row in range(3):
        for col in range(2):
            ax[row, col].yaxis.set_major_formatter(
                plt.FuncFormatter(lambda v, _: f"{v:.1f}")
            )
            ax[row, col].yaxis.set_major_locator(MaxNLocator(nbins=6))
            idx = row * 2 + col
            ax[row, col].text(
                -0.1, 1.0, panel_labels[idx],
                ha="left", transform=ax[row, col].transAxes, fontsize=LABEL_SIZE,
            )

    fig.subplots_adjust(left=0.08, bottom=0.06, right=0.98, top=0.96, wspace=0.2, hspace=0.15)
    _save_fig(fig, save_dir, "giesekus_extensional_vs_shear.png")


# =============================================================================
# Training loss curve
# =============================================================================

def plot_training_loss(checkpoint_path, save_dir):
    """Plot training and test MSE loss curves from a checkpoint."""
    import torch

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_name = os.path.splitext(os.path.basename(checkpoint_path))[0].split("_")[0]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Training loss
    train_losses = ckpt.get("train_losses", [])
    if train_losses:
        axes[0].plot(train_losses)
        axes[0].set_yscale("log")
        axes[0].set_xlabel("Iteration", fontsize=LABEL_SIZE)
        axes[0].set_ylabel("Training MSE", fontsize=LABEL_SIZE)
        axes[0].set_title("Training Loss", fontsize=TITLE_SIZE)
        axes[0].xaxis.set_major_locator(MaxNLocator(nbins=5))

    # Test loss
    test_losses = ckpt.get("test_mse_losses", [])
    if test_losses:
        axes[1].plot(test_losses)
        axes[1].set_yscale("log")
        axes[1].set_xlabel("Evaluation step", fontsize=LABEL_SIZE)
        axes[1].set_ylabel("Test MSE", fontsize=LABEL_SIZE)
        axes[1].set_title("Test Loss", fontsize=TITLE_SIZE)
        axes[1].xaxis.set_major_locator(MaxNLocator(nbins=5))

    fig.tight_layout()
    _save_fig(fig, save_dir, f"{model_name}_loss_curves.png")


# =============================================================================
# Helpers
# =============================================================================

def _save_fig(fig, save_dir, filename):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    fig.savefig(path, dpi=DPI, transparent=False, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


# =============================================================================
# CLI
# =============================================================================

PLOT_REGISTRY = {
    "tevp": {
        "grf_training": plot_tevp_grf_training,
        "oscillatory_lissajous": plot_tevp_oscillatory_lissajous,
        "3x3_comparison": plot_tevp_3x3_comparison,
    },
    "giesekus": {
        "extensional_vs_shear": plot_giesekus_extensional_vs_shear,
    },
}


def main():
    parser = argparse.ArgumentParser(description="Plot RheOFormer results")
    parser.add_argument("--model", type=str, required=True, choices=["tevp", "giesekus"])
    parser.add_argument(
        "--plot", type=str, default=None,
        help="Specific plot name (omit to generate all plots for the model)",
    )
    parser.add_argument("--config", type=str, default=None,
                        help="YAML config; results_dir/save_dir default to <log_dir>/results and <log_dir>/figures")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="Override results directory (defaults to <log_dir>/results from --config)")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Override figure directory (defaults to <log_dir>/figures from --config)")
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to checkpoint (for loss curves only)",
    )
    args = parser.parse_args()

    log_dir = None
    if args.config is not None:
        from utils.rheometric_utils import load_config
        cfg = load_config(args.config)
        log_dir = cfg.get("log_dir")

    if args.results_dir is None:
        args.results_dir = os.path.join(log_dir, "results") if log_dir else "results"
    if args.save_dir is None:
        args.save_dir = os.path.join(log_dir, "figures") if log_dir else "figures"
    print(f"Reading results from: {args.results_dir}")
    print(f"Saving figures to:    {args.save_dir}")

    if args.checkpoint:
        plot_training_loss(args.checkpoint, args.save_dir)
        return

    registry = PLOT_REGISTRY[args.model]

    if args.plot:
        if args.plot not in registry:
            available = ", ".join(registry.keys())
            raise ValueError(f"Unknown plot '{args.plot}'. Available for {args.model}: {available}")
        registry[args.plot](args.results_dir, args.save_dir)
    else:
        print(f"Generating all {args.model} plots...")
        for name, fn in registry.items():
            try:
                fn(args.results_dir, args.save_dir)
            except FileNotFoundError as e:
                print(f"  Skipping {name}: {e}")


if __name__ == "__main__":
    main()
