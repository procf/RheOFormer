"""Movie S1: Giesekus 4:1 contraction at Wi = 3.9, time evolution of the reference simulation (upper half)
and the RheOFormer prediction (lower half, mirrored) over the predicted frames:
(a) |u|, (b) sigma_xy, (c) sigma_xx, (d) sigma_yy.

Color limits are fixed over all frames; the stresses, which change sign and span several decades, use a
symmetric-log scale (linear for |sigma| < 1e-4 Pa), as in the original animations.
Frame k of the prediction is at t = (tw + k) * dt with tw = 10 input frames and dt = 0.2 s
(every second stored snapshot), i.e. t = 2.0 ... 8.0 s.
Rendered with matplotlib's ffmpeg writer (H.264 by default); ffmpeg must be on the PATH or given with --ffmpeg.

Input  : predictions/flow2d/contraction_giesekus.npz (scripts/predict_flow2d.py)
Output : results/movies/movieS1.mp4 (not version-controlled)
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation  # noqa: E402

from fig4 import PRED, REPO, draw_mirrored, load_case, mirrored_triangulation, setup_style, speed_cm  # noqa: E402

CASE = "giesekus_contraction_Wi3.90000.npz"
# (panel label, colorbar label, field function of [frames, nodes, 5])
PANELS = (("(a)", "|u| (cm/s)", speed_cm),
          ("(b)", r"$\sigma_{xy}$ (Pa)", lambda f: f[..., 4]),
          ("(c)", r"$\sigma_{xx}$ (Pa)", lambda f: f[..., 2]),
          ("(d)", r"$\sigma_{yy}$ (Pa)", lambda f: f[..., 3]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=os.path.join(PRED, "contraction_giesekus.npz"))
    parser.add_argument("--out", default=os.path.join(REPO, "results", "movies", "movieS1.mp4"))
    parser.add_argument("--tw", type=int, default=10, help="number of input frames")
    parser.add_argument("--dt", type=float, default=0.2, help="time between frames (s)")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--ffmpeg", help="path of the ffmpeg executable")
    parser.add_argument("--codec", default="libx264", help="video codec (e.g. libopenh264 if ffmpeg lacks libx264)")
    args = parser.parse_args()
    if args.ffmpeg:
        plt.rcParams["animation.ffmpeg_path"] = args.ffmpeg
    setup_style()

    gt, pred, pos = load_case(args.predictions, CASE)
    tri = mirrored_triangulation(pos)
    fig, axes = plt.subplots(2, 2, figsize=(20, 8.5))
    artists = []
    for ax, (label, cbar_label, field) in zip(axes.flat, PANELS):
        g, p = field(gt), field(pred)
        if label == "(a)":
            kw = {"vmin": 0, "vmax": max(g.max(), p.max())}
        else:
            vmax = max(np.abs(g).max(), np.abs(p).max())
            kw = {"norm": mcolors.SymLogNorm(linthresh=1e-4, linscale=1.0, vmin=-vmax, vmax=vmax, base=10)}
        tpc = draw_mirrored(ax, tri, g[0], p[0], "Giesekus", cbar_label, **kw)
        ax.text(-0.06, 1.02, label, transform=ax.transAxes, fontsize=16)
        artists.append((tpc, g, p))
    title = fig.suptitle("", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    def update(k):
        for tpc, g, p in artists:
            tpc.set_array(np.concatenate([g[k], p[k]]))
        title.set_text(f"Wi = 3.9,  t = {(args.tw + k) * args.dt:.1f} s")
        return [a[0] for a in artists]

    anim = FuncAnimation(fig, update, frames=gt.shape[0], blit=False)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    writer = FFMpegWriter(fps=args.fps, codec=args.codec,
                          extra_args=["-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"])
    anim.save(args.out, writer=writer, dpi=args.dpi)
    print("saved", args.out)


if __name__ == "__main__":
    main()
