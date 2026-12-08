"""Fig. 5: wake behind a triangular obstacle at Wi = 0.94 (held-out test case), last predicted frame (t = 10 s).

(a) ground-truth u_x, (b) RheOFormer prediction, (c) pointwise error u_x^GT - u_x^pred (signed; the
panel is titled "Absolute Error" as in the paper). Model: wake_fig5 (all 200 training simulations).
Maps are drawn on the mesh refined twice by triangle centroids (wake_plots.refine), as published;
the colour range of (c) is +-10 % of the maximum ground-truth u_x.

Also checks the text claim on (c) (error < 0.2 cm/s, < 7 % of u_x,max ~ 3 cm/s) on the mesh nodes.

Inputs : predictions/flow2d/wake_fig5.npz
Outputs: results/figures/fig5.png/.pdf, results/numbers/fig5.json
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable

import wake_plots as wp

WI = 0.94059


def colorbar(fig, ax, image, label):
    cax = make_axes_locatable(ax).append_axes("right", size="2.5%", pad=0.1)
    cbar = fig.colorbar(image, cax=cax)
    cbar.ax.set_title(label, fontsize=12, pad=5)
    return cbar


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=wp.PREDICTIONS)
    args = parser.parse_args()
    wp.setup_style()

    d = wp.load("wake_fig5", args.predictions)
    k = wp.sample_index(d, WI)
    gt, pred = 100 * d["gt"][k, -1, :, 0], 100 * d["pred"][k, -1, :, 0]   # cm/s
    pos, (gt_r, pred_r) = wp.refine(d["pos"], np.stack([gt, pred]))
    err_r = gt_r - pred_r
    lim = 0.1 * gt_r.max()

    fig, axes = plt.subplots(1, 4, figsize=(21, 4), gridspec_kw={"wspace": 0.06, "width_ratios": [1, 1, 0.22, 1]})
    axes[2].axis("off")
    axes = axes[[0, 1, 3]]
    for ax, values, title in ((axes[0], gt_r, "Ground Truth"), (axes[1], pred_r, "Prediction")):
        image = wp.field_map(ax, pos, values, gt_r.min(), gt_r.max())
        ax.set_title(title, fontsize=15)
    axes[1].set_ylabel("")
    axes[1].set_yticklabels([])
    colorbar(fig, axes[1], image, r"$u_x$ (cm/s)")
    make_axes_locatable(axes[0]).append_axes("right", size="2.5%", pad=0.1).set_visible(False)  # equal panel sizes
    image = wp.field_map(axes[2], pos, err_r, -lim, lim, cmap="bwr_r", obstacle_edge="k")
    axes[2].set_title("Absolute Error", fontsize=15)
    colorbar(fig, axes[2], image, r"$u_x$ (cm/s)")
    for ax, label in zip(axes, "abc"):
        ax.text(0.0, 1.02, f"({label})", transform=ax.transAxes, fontsize=14, va="bottom")
    fig.canvas.draw()
    box_b, box_c = axes[1].get_position(), axes[2].get_position()
    x_sep = box_b.x1 + 0.62 * (box_c.x0 - box_b.x1)  # between the colour bar of (b) and panel (c)
    fig.add_artist(Line2D([x_sep, x_sep], [box_c.y0 - 0.1, box_c.y1 + 0.05], color="k", linewidth=2,
                          transform=fig.transFigure))
    wp.save(fig, "fig5", dpi=600)

    err = np.abs(gt - pred)
    wp.write_json("fig5", {
        "file": str(d["files"][k]), "Wi": float(d["wi"][k]), "frame": "last predicted frame, t = 10 s",
        "u_x_max_gt_cm_s": float(gt.max()),
        "abs_error_max_cm_s": float(err.max()),
        "abs_error_max_over_u_x_max": float(err.max() / gt.max()),
        "abs_error_p99_cm_s": float(np.percentile(err, 99)),
        "fraction_of_nodes_above_0.2_cm_s": float(np.mean(err > 0.2)),
        "abs_error_max_refined_mesh_cm_s": float(np.abs(err_r).max()),
        "colour_limit_panel_c_cm_s": float(lim),
        "n_nodes": int(gt.size),
    })


if __name__ == "__main__":
    main()
