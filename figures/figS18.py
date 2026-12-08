"""Fig. S18: Giesekus 4:1 contraction, Wi = 3.9, final time: predicted vs reference stress profiles.

Top row: sigma_xx across the channel (along y) at x = +0.5 cm and x = +2 cm, and along the centerline y = 0.
Bottom row: sigma_xy at the same two cross-sections, and along y = 0.5 cm (sigma_xy vanishes on the
centerline by symmetry). Each row shares one y-range.
Fields are interpolated linearly on the Delaunay triangulation of the mesh nodes (triangles in the solid
corner x > 0, y > 1 removed); the centerline profile uses the mesh nodes on y = 0 directly.

Input  : predictions/flow2d/contraction_giesekus.npz (scripts/predict_flow2d.py)
Outputs: results/figures/figS18.png/.pdf, results/numbers/figS18.json (relative L2, max abs error and
         max abs reference value of each profile)
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402

from fig4 import PRED, REPO, load_case, setup_style  # noqa: E402

CASE = "giesekus_contraction_Wi3.90000.npz"
STRESS = {2: (r"$\sigma_{xx}$", "sxx"), 4: (r"$\sigma_{xy}$", "sxy")}   # channel index in (u_x, u_y, s_xx, s_yy, s_xy)


def profiles(pos, gt, pred, ci):
    """(abscissa, gt, pred, x-label, title, key) of the three profiles of one stress channel."""
    tri = mtri.Triangulation(pos[:, 0], pos[:, 1])
    cx, cy = pos[tri.triangles, 0].mean(axis=1), pos[tri.triangles, 1].mean(axis=1)
    tri.set_mask((cx > 0) & (cy > 1))
    lab, key = STRESS[ci]

    def interp(xs, ys):
        return (np.asarray(mtri.LinearTriInterpolator(tri, gt[:, ci])(xs, ys)),
                np.asarray(mtri.LinearTriInterpolator(tri, pred[:, ci])(xs, ys)))

    out = []
    for x0 in (0.5, 2.0):
        s = np.linspace(0, 1, 401)
        out.append((s, *interp(np.full_like(s, x0), s), "y (cm)", f"{lab} at x = +{x0:g} cm", f"{key}_x{x0:g}"))
    if key == "sxx":
        on = np.isclose(pos[:, 1], 0)
        order = np.argsort(pos[on, 0])
        out.append((pos[on, 0][order], gt[on, ci][order], pred[on, ci][order], "x (cm)",
                    f"{lab} along centerline (y = 0)", "sxx_centerline"))
    else:
        s = np.linspace(-10, 10, 2001)
        out.append((s, *interp(s, np.full_like(s, 0.5)), "x (cm)", f"{lab} along y = 0.5 cm", "sxy_y0.5"))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=os.path.join(PRED, "contraction_giesekus.npz"))
    parser.add_argument("--out", default=os.path.join(REPO, "results"))
    args = parser.parse_args()
    setup_style()
    plt.rcParams.update({"axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
                         "legend.fontsize": 12, "axes.linewidth": 1.2})

    gt, pred, pos = load_case(args.predictions, CASE)
    gt, pred = gt[-1], pred[-1]                                    # final predicted frame [nodes, 5]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    metrics = {}
    for row, ci in enumerate(STRESS):
        for ax, (s, g, q, xlabel, title, key) in zip(axes[row], profiles(pos, gt, pred, ci)):
            ax.plot(s, g, "k--", lw=2, label="Ground truth")
            ax.plot(s, q, color="#AA2230", lw=2, label="RheOFormer")
            ax.set_title(title, fontsize=15)
            ax.set_xlabel(xlabel)
            ax.grid(True, alpha=0.3)
            metrics[key] = {"rel_l2": float(np.linalg.norm(q - g) / np.linalg.norm(g)),
                            "max_abs_err": float(np.abs(q - g).max()), "gt_max_abs": float(np.abs(g).max())}
        axes[row, 0].set_ylabel(f"{STRESS[ci][0]} (Pa)")
        lo = min(a.get_ylim()[0] for a in axes[row])
        hi = max(a.get_ylim()[1] for a in axes[row])
        for a in axes[row]:
            a.set_ylim(lo, hi)
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()

    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "numbers"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, "figures", f"figS18.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")
    with open(os.path.join(args.out, "numbers", "figS18.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
