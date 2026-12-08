"""Shared helpers of the wake (flow past a triangular obstacle) figure scripts
(Figs. 5, S1, S6, S7, S12, Movies S2, S3).

Prediction files are written by scripts/predict_flow2d.py: gt, pred [samples, predicted frames,
nodes, 5] in physical units (velocity in m/s, stress in Pa), pos [nodes, 2] in cm, files [samples].
The mesh spans x in [-4, 0], y in [-1, 1]; the maps are drawn with x shifted by +4 (x in [0, 4]),
as in the paper, and velocities are shown in cm/s.
"""

import csv
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)
from rheoformer.metrics import relative_error_field, relative_error_per_frame  # noqa: E402,F401

PREDICTIONS = os.path.join(REPO, "predictions", "flow2d")
FIGURES = os.path.join(REPO, "results", "figures")
NUMBERS = os.path.join(REPO, "results", "numbers")

FIELDS = [r"$u_x$", r"$u_y$", r"$\sigma_{xx}$", r"$\sigma_{yy}$", r"$\sigma_{xy}$"]
FIELD_KEYS = ["u_x", "u_y", "s_xx", "s_yy", "s_xy"]
FIELD_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
X_SHIFT = 4.0
OBSTACLE = np.array([[-3.0, 0.1], [-3.0, -0.1], [-2.8, 0.1]])  # right triangle, mesh coordinates (cm)
TW, DT = 5, 0.2  # input snapshots and time between used snapshots (s): predicted frame k is at t = (TW + k) DT


def setup_style():
    """Times New Roman (falls back to another serif font if absent), Computer Modern math."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
        "legend.fontsize": 11, "axes.linewidth": 1.2,
    })


def load(name, directory=PREDICTIONS):
    """One prediction file: gt, pred as float64, pos, files, and Wi of every sample."""
    with np.load(os.path.join(directory, f"{name}.npz")) as d:
        out = {k: d[k] for k in d.files}
    out["gt"], out["pred"] = out["gt"].astype(np.float64), out["pred"].astype(np.float64)
    out["wi"] = wi_from_names(out["files"])
    return out


def wi_from_names(files):
    """Wi = 50 x inlet velocity, carried by the file names ob_wake_Wi<value>.npz (5 decimals)."""
    return np.array([float(re.search(r"Wi([0-9.]+)\.npz$", str(f)).group(1)) for f in files])


def sample_index(d, wi):
    """Index of the test simulation with the Weissenberg number closest to wi."""
    return int(np.argmin(np.abs(d["wi"] - wi)))


def in_obstacle(x, y):
    """Points strictly inside the triangular obstacle (mesh coordinates)."""
    return (x > -3.0) & (y < 0.1) & (y > x + 2.9)


def refine(pos, values, levels=2):
    """Smoother maps: add the centroid of every fluid Delaunay triangle as a node, with the mean of
    its corner values (the linear interpolant), and repeat. This is how the published maps were
    drawn (two refinements, 833 -> 7061 nodes). values [..., nodes] -> (pos [n', 2], values [..., n'])."""
    for _ in range(levels):
        tri = mtri.Triangulation(pos[:, 0], pos[:, 1]).triangles
        centroids = pos[tri].mean(axis=1)
        tri = tri[~in_obstacle(centroids[:, 0], centroids[:, 1])]
        pos = np.concatenate([pos, pos[tri].mean(axis=1)])
        values = np.concatenate([values, values[..., tri].mean(axis=-1)], axis=-1)
    return pos, values


def field_map(ax, pos, values, vmin, vmax, cmap="jet", obstacle_edge="none"):
    """Gouraud-shaded map of one nodal field on the refined mesh, obstacle masked in white."""
    triang = mtri.Triangulation(pos[:, 0] + X_SHIFT, pos[:, 1])
    image = ax.tripcolor(triang, values, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.add_patch(Polygon(OBSTACLE + [X_SHIFT, 0], closed=True, facecolor="white", edgecolor=obstacle_edge, zorder=3))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_xlim(0, 4)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return image


def save(fig, name, dpi=300):
    os.makedirs(FIGURES, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES, f"{name}.{ext}"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.join(FIGURES, name) + ".png/.pdf")


def write_csv(name, header, rows):
    os.makedirs(NUMBERS, exist_ok=True)
    with open(os.path.join(NUMBERS, f"{name}.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print("saved", os.path.join(NUMBERS, f"{name}.csv"))


def write_json(name, data):
    os.makedirs(NUMBERS, exist_ok=True)
    with open(os.path.join(NUMBERS, f"{name}.json"), "w") as f:
        json.dump(data, f, indent=1)
    print("saved", os.path.join(NUMBERS, f"{name}.json"))
