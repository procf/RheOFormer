"""Fig. S12: wake behind a triangular obstacle, per-field E_c vs Wi for the sparse-data model.

The model (wake_sparse) was trained on 54 simulations with Wi <= 0.4 plus 10 with 0.4 < Wi <= 0.7
and is tested on 127 simulations with Wi = 0.12-1.0. E_c of each test simulation is the relative
L2 error over the mesh nodes of each predicted frame, averaged over the 46 predicted frames.
Wi is read from the test file names (Wi = 50 u_in).

Two choices of the published figure are kept so that it is reproduced exactly:
* Outlier filter: in the sparse band 0.4 < Wi < 0.5, a test simulation is not plotted if, for any
  field, its E_c exceeds 1.5 times the median E_c of that field over the band. This drops 4 of the
  127 simulations (listed in the output CSV, column "plotted"); all other figures use every test
  simulation.
* Trend lines: 10-point running mean of E_c over the Wi-sorted simulations; its first four points
  are replaced by the raw E_c of the 1st, 3rd, 5th and 7th simulation (lowest Wi), so that the
  line starts at the first data point.

Inputs : predictions/flow2d/wake_sparse.npz
Outputs: results/figures/figS12.png/.pdf,
         results/numbers/figS12.csv (E_c per test simulation), figS12_trend.csv (trend lines)
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

import wake_plots as wp

WI_DENSE, WI_TRAIN_MAX = 0.4, 0.7   # dense / sparse training ranges
OUTLIER_BAND, OUTLIER_FACTOR = (0.4, 0.5), 1.5
WINDOW = 10


def outlier_mask(wi, err):
    """True for simulations kept in the plot (see module docstring)."""
    band = (wi > OUTLIER_BAND[0]) & (wi < OUTLIER_BAND[1])
    keep = np.ones(len(wi), bool)
    for c in range(err.shape[1]):
        keep &= ~(band & (err[:, c] > OUTLIER_FACTOR * np.median(err[band, c])))
    return keep


def trend(wi, err):
    """Running mean of the Wi-sorted values, starting from raw points (see module docstring)."""
    kernel = np.ones(WINDOW) / WINDOW
    return (np.concatenate([wi[0:7:2], np.convolve(wi, kernel, "valid")[5:]]),
            np.concatenate([err[0:7:2], np.convolve(err, kernel, "valid")[5:]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=wp.PREDICTIONS)
    args = parser.parse_args()
    wp.setup_style()

    d = wp.load("wake_sparse", args.predictions)
    order = np.argsort(d["wi"], kind="stable")
    wi, files = d["wi"][order], d["files"][order]
    err = wp.relative_error_field(d["pred"], d["gt"])[order]   # [simulations, fields]
    keep = outlier_mask(wi, err)
    print(f"outlier filter drops {np.sum(~keep)} of {len(wi)} simulations:", list(files[~keep]))

    fig, ax = plt.subplots(figsize=(6, 4.5))
    trend_rows = []
    for c, (name, color) in enumerate(zip(wp.FIELDS, wp.FIELD_COLORS)):
        ax.scatter(wi[keep], err[keep, c], s=15, alpha=0.4, color=color, zorder=3)
        tw, te = trend(wi[keep], err[keep, c])
        ax.plot(tw, te, color=color, linewidth=2, label=name, zorder=4)
        trend_rows += [[wp.FIELD_KEYS[c], a, b] for a, b in zip(tw, te)]
    for x in (WI_DENSE, WI_TRAIN_MAX):
        ax.axvline(x, color="gray", linestyle="--", linewidth=1.5, zorder=5, alpha=0.7)
    ax.axvspan(0, WI_DENSE, alpha=0.06, color="green")
    ax.axvspan(WI_DENSE, WI_TRAIN_MAX, alpha=0.06, color="orange")
    ax.axvspan(WI_TRAIN_MAX, 1.5, alpha=0.06, color="red")
    for x, text, color in ((0.2, "Interp.", "green"), (0.5, "Sparse Interp.", "#d2691e"), (0.81, "Extrapolation", "red")):
        ax.text(x, 0.61, text, transform=ax.transAxes, fontsize=12, color=color, ha="center", va="top")
    ax.set_xlabel("Weissenberg Number (Wi)", fontsize=13)
    ax.set_ylabel(r"Relative $L^2$ Error", fontsize=13)
    ax.set_yscale("log")
    ax.set_xlim(0.08, 1.05)
    ax.legend(fontsize=12, framealpha=0.9, loc="lower right")
    ax.grid(True, alpha=0.3, linestyle="--")
    fig.tight_layout()
    wp.save(fig, "figS12")

    regime = np.where(wi <= WI_DENSE, "interpolation", np.where(wi <= WI_TRAIN_MAX, "sparse", "extrapolation"))
    wp.write_csv("figS12", ["file", "Wi", "regime", "plotted", *[f"E_{k}" for k in wp.FIELD_KEYS]],
                 [[f, w, r, int(k), *e] for f, w, r, k, e in zip(files, wi, regime, keep, err)])
    wp.write_csv("figS12_trend", ["field", "Wi", "E_trend"], trend_rows)


if __name__ == "__main__":
    main()
