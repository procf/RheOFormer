"""Fig. S1: wake behind a triangular obstacle, u_x at the last predicted frame (t = 10 s),
ground truth (left) and RheOFormer prediction (right) for Wi = 0.13, 0.21, 0.35 and 0.94
(held-out test simulations). Model: wake_fig5. Each row shares the colour range of its ground truth.

Inputs : predictions/flow2d/wake_fig5.npz
Outputs: results/figures/figS1.png/.pdf, results/numbers/figS1.csv (E_c of u_x at the plotted frame
         and over all predicted frames, per row)
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

import wake_plots as wp

WI = [0.13214, 0.21429, 0.35065, 0.94059]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=wp.PREDICTIONS)
    args = parser.parse_args()
    wp.setup_style()

    d = wp.load("wake_fig5", args.predictions)
    e_all = wp.relative_error_field(d["pred"], d["gt"])[:, 0]
    e_last = wp.relative_error_per_frame(d["pred"], d["gt"])[:, -1, 0]
    fig, axes = plt.subplots(4, 2, figsize=(13.5, 16), gridspec_kw={"wspace": 0.04, "hspace": 0.3})
    rows = []
    for r, wi in enumerate(WI):
        k = wp.sample_index(d, wi)
        pos, (gt, pred) = wp.refine(d["pos"], 100 * np.stack([d["gt"][k, -1, :, 0], d["pred"][k, -1, :, 0]]))
        for c, (values, title) in enumerate(((gt, "Ground Truth"), (pred, "Prediction"))):
            ax = axes[r, c]
            image = wp.field_map(ax, pos, values, gt.min(), gt.max())
            ax.set_title(f"{title} (Wi = {d['wi'][k]:.2f})", fontsize=16)
            ax.text(-0.02, 1.02, "abcdefgh"[2 * r + c] + ")", transform=ax.transAxes, fontsize=15, va="bottom")
        axes[r, 1].set_ylabel("")
        axes[r, 1].set_yticklabels([])
        cax = make_axes_locatable(axes[r, 1]).append_axes("right", size="4%", pad=0.1)
        make_axes_locatable(axes[r, 0]).append_axes("right", size="4%", pad=0.1).set_visible(False)  # equal panel sizes
        fig.colorbar(image, cax=cax).ax.set_title(r"$u_x$ (cm/s)", fontsize=13, pad=8)
        rows.append([str(d["files"][k]), d["wi"][k], e_last[k], e_all[k]])
    wp.save(fig, "figS1")
    wp.write_csv("figS1", ["file", "Wi", "E_u_x_last_frame", "E_u_x_all_frames"], rows)


if __name__ == "__main__":
    main()
