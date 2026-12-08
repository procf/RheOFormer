"""Fig. 3: Giesekus model (N_train = 7000, trained on GRF velocity gradients) on constant-rate tests.

Five test rates, each the value at t = 0 of a GRF realization (seed 5, as in the original notebook).
Left column, planar extension du11 = -du22: (a) rate, (b) sigma_11 - sigma_22, (c) sigma_12.
Right column, simple shear du12 (flow along x2): (d) rate, (e) N1 = sigma_22 - sigma_11, (f) sigma_12.
Solid: RheOFormer; dashed: exact solution.

Inputs : predictions/rheometric/giesekus_fig3_extension.npz, giesekus_fig3_simple_shear.npz
         (inputs channels: du12, du21, du11, du22; outputs: sigma_11, sigma_22, sigma_12)
Outputs: results/figures/fig3.png/.pdf, results/numbers/fig3.csv (E_c per test and channel; sigma_12 is
         identically zero in planar extension, so its E_c is undefined there and the largest |sigma_12|
         predicted is given instead)
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

import rheometric_plots as rp

DU12, DU11 = 0, 2      # input channels
S11, S22, S12 = 0, 1, 2


def column(ax, d, rate_channel, difference, title, rate_label, difference_label):
    t, u, pred, gt = d["time"], d["inputs"], d["predictions"], d["ground_truth"]
    for i in range(len(u)):
        ax[0].plot(t, u[i, :, rate_channel], linewidth=2)
        ax[1].plot(t, difference(pred[i]), linewidth=2, label="RheOFormer")
        ax[1].plot(t, difference(gt[i]), "k--", label="Exact")
        ax[2].plot(t, pred[i, :, S12], linewidth=2, label="RheOFormer")
        ax[2].plot(t, gt[i, :, S12], "k--", label="Exact")
    ax[0].set_title(title, fontsize=15)
    for a, label in zip(ax, (rate_label, difference_label, r"$\sigma_{12} \ [Pa]$")):
        a.set_ylabel(label, labelpad=0, fontsize=12)
        a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%.1f" % v))
        a.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax[2].set_xlabel("t (s)", fontsize=12)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=rp.PREDICTIONS)
    args = parser.parse_args()
    rp.setup_style()
    ext = rp.load("giesekus_fig3_extension", args.predictions)
    shear = rp.load("giesekus_fig3_simple_shear", args.predictions)

    fig, ax = plt.subplots(3, 2, figsize=(8, 10), sharex=True)
    column(ax[:, 0], ext, DU11, lambda s: s[:, S11] - s[:, S22], "Pure Extensional",
           r"$\dot{\gamma}_{11} = -\dot{\gamma}_{22} \ [s^{-1}]$", r"$\sigma_{11}-\sigma_{22} \ [Pa]$")
    column(ax[:, 1], shear, DU12, lambda s: s[:, S22] - s[:, S11], "Simple Shear",
           r"$\dot{\gamma}_{12} \ [s^{-1}]$", r"$N_1 \ [Pa]$")
    ax[2, 0].set_ylim(-1, 1)
    handles, labels = ax[2, 0].get_legend_handles_labels()
    ax[2, 0].legend(handles[:2], labels[:2], frameon=False, fontsize=12, loc="upper left")
    for a, label in zip(ax.T.flat, ("(a)", "(b)", "(c)", "(d)", "(e)", "(f)")):
        a.text(-0.1, 1, label, ha="left", transform=a.transAxes, fontsize=12)
        a.tick_params(labelsize=10)
    fig.subplots_adjust(left=0.08, bottom=0.06, right=0.98, top=0.96, wspace=0.2, hspace=0.01)
    rp.save(fig, "fig3")

    rows = []
    for name, d in (("extension", ext), ("simple_shear", shear)):
        with np.errstate(divide="ignore", invalid="ignore"):
            e = rp.channel_errors(d)
        if name == "extension":
            e[:, S12] = np.nan
        rate = d["inputs"][:, 0, DU11 if name == "extension" else DU12]
        rows += [[name, i, rate[i], *e[i], np.abs(d["predictions"][i, :, S12]).max()] for i in range(len(e))]
        rows.append([name, "mean", "", *e.mean(axis=0), np.abs(d["predictions"][:, :, S12]).max()])
    rp.write_csv("fig3", ["test", "sample", "rate", "E_sigma11", "E_sigma22", "E_sigma12", "max_abs_pred_sigma12"], rows)


if __name__ == "__main__":
    main()
