"""Fig. S14: RheOFormer vs linear interpolation in Wi for the wake, model trained on 25 simulations (wake_N25).

(a) per-frame relative L2 error (norm over the nodes of each frame) vs time, mean over the 24 held-out cases
(b) u_y fluctuation amplitude (std over t = 1-10 s) along y = 0.15 cm at the held-out Wi = 0.94
(c-f) u_x and u_y at t = 10 s at probes A and B vs Wi; grey line: the 200 simulations of the pool (sweepA);
      the inset of (c) is u_x at Wi = 0.94, t = 10 s with both probes marked.

Inputs   results/numbers/interp_wake_N25_{error_vs_time,amplitude,probes}.csv
         (experiments/interpolation_baseline/evaluate_wake.py); predictions/flow2d/wake_N25.npz (inset)
Outputs  results/figures/figS14.png, .pdf

    python figures/figS14.py
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NUMBERS = os.path.join(REPO, "results", "numbers")
C_MODEL, C_BASE = "#1f5fa8", "#c62828"
FIELD_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
FIELDS = [r"$u_x$", r"$u_y$", r"$\sigma_{xx}$", r"$\sigma_{yy}$", r"$\sigma_{xy}$"]
CHANNELS = ("u_x", "u_y", "s_xx", "s_yy", "s_xy")


def read(name):
    with open(os.path.join(NUMBERS, name)) as f:
        return list(csv.DictReader(f))


def column(rows, key, **sel):
    return np.array([float(r[key]) for r in rows if all(r[k] == v for k, v in sel.items())])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", default=os.path.join(REPO, "predictions", "flow2d", "wake_N25.npz"))
    p.add_argument("--out", default=os.path.join(REPO, "results", "figures", "figS14"))
    args = p.parse_args()
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "cm", "font.size": 16, "axes.labelsize": 18,
                         "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 16})
    fig, ax = plt.subplots(3, 2, figsize=(18, 14.5))

    # (a) error vs time: solid RheOFormer, dashed interpolation
    e = read("interp_wake_N25_error_vs_time.csv")
    a = ax[0, 0]
    for c, ch in enumerate(CHANNELS):
        a.plot(column(e, "t_s", method="RheOFormer"), column(e, ch, method="RheOFormer"), "-", color=FIELD_COLORS[c],
               lw=3.0, label=FIELDS[c])
        a.plot(column(e, "t_s", method="interpolation"), column(e, ch, method="interpolation"), "--",
               color=FIELD_COLORS[c], lw=2.6)
    a.plot([], [], "k-", lw=3.0, label="RheOFormer")
    a.plot([], [], "k--", lw=2.6, label="Baseline")
    a.set_yscale("log")
    a.set_ylim(1e-4, 1)
    a.set_xlabel("t (s)")
    a.set_ylabel("Relative $L^2$ error")
    a.legend(frameon=False, loc="lower right", labelspacing=0.3)

    # (b) u_y fluctuation amplitude along y = 0.15 cm
    am = read("interp_wake_N25_amplitude.csv")
    x = column(am, "x_cm")
    a = ax[0, 1]
    a.axvspan(1.0, 1.2, color="#cccccc", alpha=0.6, lw=0)
    a.text(1.1, 0.5, "obstacle", transform=a.get_xaxis_transform(), rotation=90, ha="center", va="center",
           fontsize=15, color="#444444")
    a.plot(x, column(am, "exact_cm_s"), "o", color="k", ms=7, mfc="white", mew=1.5, label="Exact")
    a.plot(x, column(am, "RheOFormer_cm_s"), "-", color=C_MODEL, lw=2.2, label="RheOFormer")
    a.plot(x, column(am, "interpolation_cm_s"), "--", color=C_BASE, lw=2.2, label="Baseline")
    a.set_xlabel("x (cm)")
    a.set_ylabel("$u_y$ fluctuation amplitude (cm/s)")
    a.legend(frameon=False, loc="upper left")

    # (c-f) probes A (row 2) and B (row 3)
    pr = read("interp_wake_N25_probes.csv")
    for row, probe in ((1, "A"), (2, "B")):
        for k, (key, lab) in enumerate((("u_x_cm_s", "$u_x$ (cm/s)"), ("u_y_cm_s", "$u_y$ (cm/s)"))):
            a = ax[row, k]
            sel = lambda s, m: (column(pr, "Wi", set=s, method=m, probe=probe), column(pr, key, set=s, method=m, probe=probe))  # noqa: E731
            a.plot(*sel("pool", "exact"), "-", color="#9aa5b5", lw=1.3, label="Exact (all simulations)")
            a.plot(*sel("test", "exact"), "o", ms=10, mfc="white", mec="k", mew=1.6, label="Exact (test cases)")
            a.plot(*sel("test", "RheOFormer"), "o", ms=6.5, color=C_MODEL, label="RheOFormer")
            a.plot(*sel("test", "interpolation"), "s", ms=6.5, color=C_BASE, label="Baseline")
            a.set_xlabel("Wi")
            a.set_ylabel(f"{lab} at probe {probe}")
        ax[row, 1].legend(frameon=False, loc="lower left")

    # inset of (c): u_x at Wi = 0.94, t = 10 s, obstacle masked, probes marked
    z = np.load(args.predictions)
    i = int(np.argmin([abs(float(str(f).split("Wi")[1][:-4]) - 0.94) for f in z["files"]]))
    pos = z["pos"].astype(np.float64)
    tri = mtri.Triangulation(pos[:, 0] + 4, pos[:, 1])
    cx, cy = (pos[tri.triangles, 0] + 4).mean(1), pos[tri.triangles, 1].mean(1)
    tri.set_mask((cx > 1) & (cy < 0.1) & (cy > cx - 1.1))
    ins = ax[1, 0].inset_axes([0.03, 0.63, 0.34, 0.34])
    ins.tripcolor(tri, 100 * z["gt"][i, -1, :, 0], shading="gouraud", cmap="jet")
    for probe in "AB":
        px, py = (column(pr, k, set="pool", probe=probe)[0] for k in ("x_cm", "y_cm"))
        ins.plot(px, py, "o", mfc="none", mec="black", ms=8, mew=2)
        ins.annotate(probe, (px, py), xytext=(6, 3), textcoords="offset points", fontsize=13, fontweight="bold")
    ins.set_aspect("equal")
    ins.set_xticks([])
    ins.set_yticks([])
    for s in ins.spines.values():
        s.set_visible(False)

    for k, a in enumerate(ax.flat):
        a.grid(alpha=0.3, ls="--")
        a.text(-0.12, 1.03, f"({'abcdef'[k]})", transform=a.transAxes, fontsize=20, fontweight="bold")
    fig.tight_layout(h_pad=-0.3)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=250, bbox_inches="tight")


if __name__ == "__main__":
    main()
