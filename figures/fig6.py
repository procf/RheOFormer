"""Fig. 6: data efficiency and extrapolation (revised version, channel-averaged errors in (a) and (c)).

(a) E_c averaged over channels vs N_train: TEVP on startup of steady shear, Giesekus on startup of
    simple shear (20 test samples each; mean +- one std over samples).
(b) Oldroyd-B 4:1 contraction, per-field E_c vs N_train (per-frame norm over the mesh nodes,
    averaged over the predicted frames; mean over test simulations +- std over simulations).
(c) E_c averaged over channels vs GRF output scale S (TEVP N_train = 1000, Giesekus N_train = 7000;
    S scales the GRF variance), S = 0.5-6 as in the paper.
(d) Oldroyd-B contraction model trained on Wi <= 0.3 plus 10 samples in 0.3-0.5: per-field E_c of every
    test simulation vs Wi, with a running mean. Wi = 40 u_in (the manuscript scale), read from the
    test file names "..._Wi<value>.npz" (the "Wi" key inside the data files is 10 u_in
    and is not used).

Inputs : predictions/rheometric/tevp_N{50,...,7000}_startup_shear.npz, giesekus_N{100,...,7000}_simple_shear.npz,
         tevp_N1000_grf_S*.npz, giesekus_N7000_grf_S*.npz
         predictions/flow2d/contraction_oldroydb_N{8,16,32,64}.npz, contraction_oldroydb_sparse.npz
         (keys gt, pred [simulations, frames, nodes, 5]; files = test file names, needed for (d))
Outputs: results/figures/fig6.png/.pdf, results/numbers/fig6.csv
"""

import argparse
import os
import re

import matplotlib.pyplot as plt
import numpy as np

import rheometric_plots as rp
from rheoformer.metrics import relative_error_field

TEVP_N = [50, 100, 250, 500, 1000, 7000]
GIESEKUS_N = [100, 250, 500, 1000, 3000, 7000]
FLOW2D_N = [8, 16, 32, 64]
SCALES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]
MODEL_COLORS = {"TEVP": "#2d2d2d", "Giesekus": "#AA2230"}
FIELDS = [r"$u_x$", r"$u_y$", r"$\sigma_{xx}$", r"$\sigma_{yy}$", r"$\sigma_{xy}$"]
FIELD_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def errbar(ax, x, mean, std, color, label):
    _, caps, bars = ax.errorbar(x, mean, yerr=std, fmt="o-", color=color, capsize=4, capthick=1.2,
                                markeredgecolor="white", markeredgewidth=0.8, markersize=8, linewidth=1.8, label=label)
    for artist in (*bars, *caps):
        artist.set_alpha(0.5)


def channel_average(directory, name):
    """Per-sample E_c averaged over channels."""
    return rp.channel_errors(rp.load(name, directory)).mean(axis=1)


def load_flow2d(path):
    with np.load(path) as d:
        return d["pred"].astype(np.float64), d["gt"].astype(np.float64), d["files"] if "files" in d.files else None


def panel_a(ax, data):
    for name, ns in (("TEVP", TEVP_N), ("Giesekus", GIESEKUS_N)):
        errbar(ax, ns, [data[name][n].mean() for n in ns], [data[name][n].std() for n in ns], MODEL_COLORS[name], name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = sorted(set(TEVP_N + GIESEKUS_N))
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(n) for n in ticks])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel(r"$N_{\mathrm{train}}$")
    ax.set_ylabel(r"Relative $L^2$ Error")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(framealpha=0.9, loc="upper right")


def panel_b(ax, data):
    for f in range(5):
        errbar(ax, FLOW2D_N, [data[n][:, f].mean() for n in FLOW2D_N], [data[n][:, f].std() for n in FLOW2D_N],
               FIELD_COLORS[f], FIELDS[f])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(FLOW2D_N)
    ax.set_xticklabels([str(n) for n in FLOW2D_N])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel(r"$N_{\mathrm{train}}$")
    ax.set_ylabel(r"Relative $L^2$ Error")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(framealpha=0.9)


def panel_c(ax, data):
    for name in ("TEVP", "Giesekus"):
        errbar(ax, SCALES, [data[name][s].mean() for s in SCALES], [data[name][s].std() for s in SCALES],
               MODEL_COLORS[name], name)
    ax.axvline(1.0, color="gray", linestyle="--", linewidth=1.5, alpha=0.7)
    ax.axvspan(0, 1.0, alpha=0.06, color="green")
    ax.axvspan(1.0, 7, alpha=0.06, color="red")
    ax.set_xlim(0.25, 6.25)
    ax.set_yscale("log")
    ax.set_xlabel("GRF Output Scale")
    ax.set_ylabel(r"Relative $L^2$ Error")
    ax.grid(True, alpha=0.3)
    ax.legend(framealpha=0.9, loc="lower right")
    ax.text(0.065, 0.97, "Interp.", transform=ax.transAxes, color="green", ha="center", va="top")
    ax.text(0.55, 0.97, "Extrapolation", transform=ax.transAxes, color="red", ha="center", va="top")


def panel_d(ax, wi, err):
    window = max(5, len(wi) // 20)
    smooth = lambda v: np.convolve(v, np.ones(window) / window, "valid")  # noqa: E731
    for f in range(5):
        ax.scatter(wi, err[:, f], s=15, alpha=0.4, color=FIELD_COLORS[f], zorder=3)
        ax.plot(smooth(wi), smooth(err[:, f]), color=FIELD_COLORS[f], linewidth=2, label=FIELDS[f], zorder=4)
    for x in (0.3, 0.5):
        ax.axvline(x, color="gray", linestyle="--", linewidth=1.5, alpha=0.7, zorder=5)
    ax.axvspan(0.1, 0.3, alpha=0.06, color="green")
    ax.axvspan(0.3, 0.5, alpha=0.06, color="orange")
    ax.axvspan(0.5, 0.9, alpha=0.06, color="red")
    ax.text(0.085, 0.97, "Interp.", transform=ax.transAxes, color="green", ha="center", va="top")
    ax.text(0.31, 0.97, "Sparse Interp.", transform=ax.transAxes, color="#d2691e", ha="center", va="top")
    ax.text(0.65, 0.97, "Extrapolation", transform=ax.transAxes, color="red", ha="center", va="top")
    ax.set_yscale("log")
    ax.set_ylim(ax.get_ylim()[0], 1)
    ax.set_xlim(0.19, 0.85)
    ax.set_xlabel("Weissenberg Number (Wi)")
    ax.set_ylabel(r"Relative $L^2$ Error")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(framealpha=0.9)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rheometric", default=rp.PREDICTIONS, help="folder of the rheometric prediction files")
    parser.add_argument("--flow2d", default=os.path.join(rp.REPO, "predictions", "flow2d"),
                        help="folder of the 2D prediction files")
    parser.add_argument("--n_sweep", default="contraction_oldroydb_N{n}.npz", help="file pattern of panel (b)")
    parser.add_argument("--wi_sweep", default="contraction_oldroydb_sparse.npz", help="file of panel (d)")
    args = parser.parse_args()
    rp.setup_style()
    plt.rcParams.update({"axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14,
                         "legend.fontsize": 13, "font.size": 14})
    rows = []

    a = {"TEVP": {n: channel_average(args.rheometric, f"tevp_N{n}_startup_shear") for n in TEVP_N},
         "Giesekus": {n: channel_average(args.rheometric, f"giesekus_N{n}_simple_shear") for n in GIESEKUS_N}}
    rows += [["a", m, n, "", "channel_avg", e.mean(), e.std(), len(e)] for m, d in a.items() for n, e in d.items()]

    c = {"TEVP": {s: channel_average(args.rheometric, f"tevp_N1000_grf_S{s}") for s in SCALES},
         "Giesekus": {s: channel_average(args.rheometric, f"giesekus_N7000_grf_S{s}") for s in SCALES}}
    rows += [["c", m, {"TEVP": 1000, "Giesekus": 7000}[m], s, "channel_avg", e.mean(), e.std(), len(e)]
             for m, d in c.items() for s, e in d.items()]

    b = {}
    for n in FLOW2D_N:
        pred, gt, _ = load_flow2d(os.path.join(args.flow2d, args.n_sweep.format(n=n)))
        b[n] = relative_error_field(pred, gt)          # [simulations, fields]
        rows += [["b", "Oldroyd-B contraction", n, "", f"field{f}", b[n][:, f].mean(), b[n][:, f].std(), len(b[n])]
                 for f in range(5)]

    pred, gt, files = load_flow2d(os.path.join(args.flow2d, args.wi_sweep))
    wi = np.array([float(re.search(r"_Wi([0-9]+\.[0-9]+)\.npz$", str(f)).group(1)) for f in files])
    err = relative_error_field(pred, gt)
    order = np.argsort(wi)
    wi, err = wi[order], err[order]
    rows += [["d", "Oldroyd-B contraction", "", w, f"field{f}", e[f], "", 1] for w, e in zip(wi, err) for f in range(5)]

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.2))
    panel_a(axes[0, 0], a)
    panel_b(axes[0, 1], b)
    panel_c(axes[1, 0], c)
    panel_d(axes[1, 1], wi, err)
    for ax, label in zip(axes.flat, ("(a)", "(b)", "(c)", "(d)")):
        ax.text(-0.15, 1.0, label, transform=ax.transAxes, fontsize=20, va="top")
    fig.tight_layout(w_pad=0.8, h_pad=1.8)
    rp.save(fig, "fig6")
    rp.write_csv("fig6", ["panel", "model", "N_train", "S_or_Wi", "metric", "mean", "std", "n_samples"], rows)


if __name__ == "__main__":
    main()
