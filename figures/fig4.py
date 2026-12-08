"""Fig. 4: velocity magnitude |u| in the 4:1 contraction at the final time, ground truth (upper half)
vs RheOFormer prediction (lower half, mirrored), and the contraction errors quoted in the main text.

(a) Oldroyd-B, Wi = 0.35 (test simulation Wi = 0.35082), model contraction_oldroydb_N64
(b) Giesekus,  Wi = 3.9, model contraction_giesekus
The original panel (a) was drawn from one of the N_train = 16/32/64 models (its colour scale ends at the
reference maximum, which excludes the sparse model, and its colours exclude N_train = 8); the three are
indistinguishable at the image resolution, and N64, the model of Fig. 6b and Table S1, is used.

The simulations cover the half channel y >= 0 (y = 0 is the symmetry line); the prediction is drawn
mirrored below it. Coordinates are in cm, |u| is shown in cm/s (the data are in m/s).

Also written: the per-channel E_c (per-frame relative L2 over the nodes, averaged over the predicted
frames, physical units) of both displayed cases and the mean over each test set. The main text quotes
the Giesekus Wi = 3.9 values (velocity < 1 %, stress about 1.4 %).

Inputs : predictions/flow2d/contraction_oldroydb_N64.npz, predictions/flow2d/contraction_giesekus.npz
         (written by scripts/predict_flow2d.py)
Outputs: results/figures/fig4.png/.pdf, results/numbers/fig4.json
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)
from rheoformer.flows2d import CHANNELS  # noqa: E402
from rheoformer.metrics import relative_error_field  # noqa: E402

PRED = os.path.join(REPO, "predictions", "flow2d")
CASES = (("Oldroyd-B", "contraction_oldroydb_N64", "ob_contraction_Wi0.35082.npz"),
         ("Giesekus", "contraction_giesekus", "giesekus_contraction_Wi3.90000.npz"))


def setup_style():
    """Times New Roman (falls back to another Times-like serif font if absent)."""
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                         "mathtext.fontset": "cm"})


def load_case(path, case):
    """gt, pred [frames, nodes, 5] of one simulation, pos [nodes, 2], all float64."""
    with np.load(path) as d:
        k = list(d["files"]).index(case)
        return d["gt"][k].astype(np.float64), d["pred"][k].astype(np.float64), d["pos"].astype(np.float64)


def mirrored_triangulation(pos):
    """Triangulation of the full channel: nodes (x, y) for the ground truth and (x, -y) for the prediction.

    Delaunay triangles whose centroid lies in the solid corner downstream of the contraction plane
    (x > 0, |y| > 1) are masked, as in the original plotting code.
    """
    x = np.concatenate([pos[:, 0], pos[:, 0]])
    y = np.concatenate([pos[:, 1], -pos[:, 1]])
    tri = mtri.Triangulation(x, y)
    cx, cy = x[tri.triangles].mean(axis=1), y[tri.triangles].mean(axis=1)
    tri.set_mask((cx > 0) & (np.abs(cy) > 1))
    return tri


def draw_mirrored(ax, tri, gt, pred, fluid, cbar_label, norm=None, vmin=None, vmax=None):
    """GT on top, prediction below (gt, pred: [nodes]); returns the tripcolor artist."""
    tpc = ax.tripcolor(tri, np.concatenate([gt, pred]), shading="gouraud", cmap="jet", norm=norm, vmin=vmin, vmax=vmax)
    cax = ax.inset_axes([0.585, 0.90, 0.32, 0.04])
    cbar = plt.colorbar(tpc, cax=cax, orientation="horizontal")
    cbar.set_label(cbar_label, fontsize=12, labelpad=-38)
    cbar.ax.xaxis.set_label_position("top")
    ax.axhline(0, color="white", linestyle="--", linewidth=2)
    stroke = [pe.withStroke(linewidth=3, foreground="black")]
    xmin, ymax = tri.x.min(), tri.y.max()
    ax.text(xmin + 1, 0.5, f"{fluid} Ground Truth", color="white", fontsize=15, fontweight="bold", path_effects=stroke)
    ax.text(xmin + 1, -1.0, "RheOFormer Prediction", color="white", fontsize=15, fontweight="bold", path_effects=stroke)
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.set_xlim(xmin, tri.x.max())
    ax.set_ylim(-ymax, ymax)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    return tpc


def speed_cm(f):
    return 100 * np.hypot(f[..., 0], f[..., 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=PRED)
    parser.add_argument("--out", default=os.path.join(REPO, "results"))
    args = parser.parse_args()
    setup_style()

    fig, axes = plt.subplots(1, 2, figsize=(20, 4))
    numbers = {}
    for ax, label, (fluid, model, case) in zip(axes, "ab", CASES):
        path = os.path.join(args.predictions, f"{model}.npz")
        gt, pred, pos = load_case(path, case)
        g, p = speed_cm(gt[-1]), speed_cm(pred[-1])   # final predicted frame
        draw_mirrored(ax, mirrored_triangulation(pos), g, p, fluid, "|u| (cm/s)", vmin=0, vmax=max(g.max(), p.max()))
        ax.text(-0.06, 1.02, f"({label})", transform=ax.transAxes, fontsize=16)

        with np.load(path) as d:
            err = relative_error_field(d["pred"].astype(np.float64), d["gt"].astype(np.float64))   # [samples, 5]
        k = list(np.load(path)["files"]).index(case)
        numbers[fluid] = {"model": model, "case": case,
                          "E_c_case": dict(zip(CHANNELS, err[k].tolist())),
                          "E_c_test_mean": dict(zip(CHANNELS, err.mean(axis=0).tolist())),
                          "n_test": int(err.shape[0])}
    fig.tight_layout()

    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "numbers"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, "figures", f"fig4.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")
    with open(os.path.join(args.out, "numbers", "fig4.json"), "w") as f:
        json.dump(numbers, f, indent=1)
    for fluid, n in numbers.items():
        print(fluid, n["case"], "E_c", " ".join(f"{c} {v:.4f}" for c, v in n["E_c_case"].items()))


if __name__ == "__main__":
    main()
