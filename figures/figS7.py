"""Fig. S7: wake behind a triangular obstacle, E_c vs predicted time step for each N_train.

At each predicted frame the relative L2 error over the mesh nodes is computed per field; lines are
the mean over the 24 test simulations, bands one standard deviation over simulations.

Inputs : predictions/flow2d/wake_N{15,25,50,100,200}.npz
Outputs: results/figures/figS7.png/.pdf, results/numbers/figS7.csv
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

import wake_plots as wp

N_COLORS = {15: "#d62728", 25: "#ff7f0e", 50: "#2ca02c", 100: "#1f77b4", 200: "#9467bd"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=wp.PREDICTIONS)
    args = parser.parse_args()
    wp.setup_style()

    errors = {}  # N -> [samples, frames, channels]
    for n in N_COLORS:
        d = wp.load(f"wake_N{n}", args.predictions)
        errors[n] = wp.relative_error_per_frame(d["pred"], d["gt"])

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.5))
    rows = []
    for c, (ax, name) in enumerate(zip(axes, wp.FIELDS)):
        for n, color in N_COLORS.items():
            mean, std = errors[n][:, :, c].mean(axis=0), errors[n][:, :, c].std(axis=0)
            steps = np.arange(len(mean))
            ax.plot(steps, mean, color=color, label=f"N={n}")
            ax.fill_between(steps, mean - std, mean + std, alpha=0.1, color=color)
            rows += [[n, wp.FIELD_KEYS[c], k, mean[k], std[k]] for k in steps]
        ax.set_xlabel("Predicted Time Step")
        ax.set_title(name, fontsize=15)
        ax.grid(True, alpha=0.3, linestyle="--")
    axes[0].set_ylabel(r"Relative $L^2$ Error")
    axes[-1].legend(loc="best", framealpha=0.9, fontsize=11)
    fig.tight_layout()
    wp.save(fig, "figS7")
    wp.write_csv("figS7", ["N_train", "field", "predicted_step", "E_mean", "E_std"], rows)


if __name__ == "__main__":
    main()
