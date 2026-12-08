"""Movies S2 and S3: wake behind a triangular obstacle at Wi = 0.94 (held-out test case, model wake_fig5),
ground truth (left) and RheOFormer prediction (right) over the 46 predicted frames (t = 1.0-10.0 s).

Movie S2: (a) u_x, (b) u_y (cm/s).  Movie S3: sigma_xy (Pa).
Maps are drawn on the mesh refined twice by triangle centroids, as in Fig. 5; each field keeps one
colour range for the whole movie: the 0.1 and 99.9 percentiles of the ground truth over all predicted
frames (the stress peaks at the obstacle corners would otherwise wash out the wake).
Rendering needs ffmpeg (--ffmpeg to give its path). The mp4 files are not tracked by git.

Inputs : predictions/flow2d/wake_fig5.npz
Outputs: results/movies/movieS2.mp4, results/movies/movieS3.mp4
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from mpl_toolkits.axes_grid1 import make_axes_locatable

import wake_plots as wp

WI = 0.94059
MOVIES = {  # name -> rows of (channel, scale to plot units, colorbar label)
    "movieS2": [(0, 100.0, r"$u_x$ (cm/s)"), (1, 100.0, r"$u_y$ (cm/s)")],
    "movieS3": [(4, 1.0, r"$\sigma_{xy}$ (Pa)")],
}


def render(d, k, rows, out, fps, dpi, codec):
    fields = []  # per row: refined gt and pred [frames, nodes']
    for channel, scale, _ in rows:
        values = scale * np.stack([d["gt"][k, :, :, channel], d["pred"][k, :, :, channel]])
        pos, refined = wp.refine(d["pos"], values)
        fields.append(refined)
    fig, axes = plt.subplots(len(rows), 2, figsize=(14, 3.6 * len(rows)), squeeze=False,
                             gridspec_kw={"wspace": 0.05, "hspace": 0.35})
    images = []
    for r, ((_, _, label), (gt, pred)) in enumerate(zip(rows, fields)):
        vmin, vmax = np.percentile(gt, [0.1, 99.9])
        for c, values in enumerate((gt, pred)):
            images.append((wp.field_map(axes[r, c], pos, values[-1], vmin, vmax), values))
        axes[r, 1].set_ylabel("")
        axes[r, 1].set_yticklabels([])
        cax = make_axes_locatable(axes[r, 1]).append_axes("right", size="2.5%", pad=0.1)
        fig.colorbar(images[-1][0], cax=cax, extend="both").ax.set_title(label, fontsize=12, pad=6)
        make_axes_locatable(axes[r, 0]).append_axes("right", size="2.5%", pad=0.1).set_visible(False)
        if len(rows) > 1:
            axes[r, 0].text(-0.1, 1.05, f"({'ab'[r]})", transform=axes[r, 0].transAxes, fontsize=14)

    def update(frame):
        t = (wp.TW + frame) * wp.DT
        for r in range(len(rows)):
            axes[r, 0].set_title(f"Ground Truth: t = {t:.1f} s", fontsize=14)
            axes[r, 1].set_title(f"Prediction: t = {t:.1f} s", fontsize=14)
        for image, values in images:
            image.set_array(values[frame])
        return [image for image, _ in images]

    n_frames = d["gt"].shape[1]
    writer = animation.FFMpegWriter(fps=fps, codec=codec, bitrate=8000,
                                    extra_args=["-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"])
    animation.FuncAnimation(fig, update, frames=n_frames).save(out, writer=writer, dpi=dpi)
    plt.close(fig)
    print("saved", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=wp.PREDICTIONS)
    parser.add_argument("--out_dir", default=os.path.join(wp.REPO, "results", "movies"))
    parser.add_argument("--movies", nargs="+", default=list(MOVIES), choices=list(MOVIES))
    parser.add_argument("--ffmpeg", help="path of the ffmpeg executable (default: ffmpeg on PATH)")
    parser.add_argument("--codec", default="libx264", help="H.264 encoder of your ffmpeg build (e.g. libopenh264)")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    if args.ffmpeg:
        plt.rcParams["animation.ffmpeg_path"] = args.ffmpeg
    wp.setup_style()

    d = wp.load("wake_fig5", args.predictions)
    k = wp.sample_index(d, WI)
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.movies:
        render(d, k, MOVIES[name], os.path.join(args.out_dir, f"{name}.mp4"), args.fps, args.dpi, args.codec)


if __name__ == "__main__":
    main()
