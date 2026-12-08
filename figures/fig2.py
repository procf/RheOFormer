"""Fig. 2: TEVP model trained on GRF shear-rate histories (N_train = 1000).

(a) The first seven GRF training inputs gdot_12(t) and (b) their predicted (solid) and exact (dashed)
    sigma_12(t). As in the published panels, only the first second of the 10-s histories is shown.
(c) The oscillatory test gdot_12 = cos(3t) and (d) predicted and exact sigma_12 vs strain
    gamma = sin(3t)/3.

Inputs : predictions/rheometric/tevp_fig2_grf_train.npz (the 1000 training inputs, seed 15),
         predictions/rheometric/tevp_fig2_cosine.npz
Outputs: results/figures/fig2.png/.pdf, results/numbers/fig2.csv (E_c of every plotted case and of the
         whole training set)
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

import rheometric_plots as rp

N_SHOWN = 7          # training samples shown in (a, b)
T_WINDOW = 1.0       # s, time window of (a, b)
OMEGA = 3.0          # rad/s of the oscillatory test


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=rp.PREDICTIONS)
    args = parser.parse_args()
    rp.setup_style()
    train = rp.load("tevp_fig2_grf_train", args.predictions)
    cosine = rp.load("tevp_fig2_cosine", args.predictions)

    fig, ax = plt.subplots(2, 2, figsize=(8, 8))
    t = train["time"]
    window = t <= T_WINDOW + 1e-9
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i in range(N_SHOWN):
        ax[0, 0].plot(t[window], train["inputs"][i, window, 0], color=colors[i], linewidth=2)
        ax[0, 1].plot(t[window], train["predictions"][i, window, 1], color=colors[i], linewidth=2,
                      label="RheOFormer" if i == 0 else None)
        ax[0, 1].plot(t[window], train["ground_truth"][i, window, 1], "k--", linewidth=1.2,
                      label="Exact" if i == 0 else None)
    t = cosine["time"]
    strain = np.sin(OMEGA * t) / OMEGA
    ax[1, 0].plot(t, cosine["inputs"][0, :, 0], color="r", linewidth=2)
    ax[1, 1].plot(strain, cosine["predictions"][0, :, 1], color="r", linewidth=2, label="RheOFormer")
    ax[1, 1].plot(strain, cosine["ground_truth"][0, :, 1], "k--", label="Exact")

    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.set_xlabel("t (s)", fontsize=12)
    ax[1, 1].set_xlabel(r"strain $\gamma$", fontsize=12)
    for a in (ax[0, 0], ax[1, 0]):
        a.set_ylabel(r"$\dot{\gamma}_{12} \ [s^{-1}]$", labelpad=0, fontsize=12)
        a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%.2f" % v))
    for a in (ax[0, 1], ax[1, 1]):
        a.set_ylabel(r"$\sigma_{12} \ [Pa]$", labelpad=0, fontsize=12)
        a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%.1f" % v))
        a.legend(frameon=False, fontsize=12, loc="upper left")
    for a, label in zip(ax.flat, ("(a)", "(b)", "(c)", "(d)")):
        a.yaxis.set_major_locator(MaxNLocator(nbins=6))
        a.tick_params(labelsize=10)
        a.text(-0.12, 1.01, label, ha="left", va="bottom", transform=a.transAxes, fontsize=12)
    low, high = ax[0, 1].get_ylim()
    ax[0, 1].set_ylim(low, high + 0.3 * (high - low))     # room for the legend
    ax[0, 0].set_title("GRF-based Training", fontsize=15, x=1.1, y=1.08)
    ax[1, 0].set_title("Oscillatory Test", fontsize=15, x=1.1, y=1.08)
    fig.subplots_adjust(left=0.08, bottom=0.07, right=0.98, top=0.93, wspace=0.2, hspace=0.38)
    rp.save(fig, "fig2")

    e_train, e_cos = rp.channel_errors(train), rp.channel_errors(cosine)
    rows = [["grf_train", i, "full 10 s", *e_train[i]] for i in range(N_SHOWN)]
    rows += [["grf_train", "mean of 1000", "full 10 s", *e_train.mean(0)], ["cosine", 0, "full 10 s", *e_cos[0]]]
    rp.write_csv("fig2", ["case", "sample", "window", "E_lambda", "E_sigma12"], rows)


if __name__ == "__main__":
    main()
