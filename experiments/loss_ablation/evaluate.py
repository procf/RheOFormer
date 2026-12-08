"""Per-sample test errors of the 12 loss-ablation models (SI Section B; input of Fig. S13, Tables S2, S3).

Every quantity is computed per test simulation and channel on the denormalized fields over the
16 predicted frames and all mesh nodes:
  rel_l2         ||pred - gt|| / ||gt||, one norm jointly over frames and nodes. This is the
                 "test relative L2 error" of Fig. S13 and Table S2 (and of the test error logged
                 during training, Fig. S13b). It differs slightly from E_c of Section III.C, which
                 averages per-frame norms; that value is written as E_c for reference.
  rmse           sqrt(mean over frames and nodes of (pred - gt)^2)
  rmse_nearzero, rmse_bulk, nearzero_frac
                 RMSE over the nodes with |gt| < 0.01 max|gt| (near-zero region) and over the
                 others; the threshold uses the maximum over the frames and nodes of that
                 simulation and channel (Table S3).
Wi = 40 u_in, read from the test file names.

Inputs : predictions/loss_ablation/<loss>_s<seed>.npz (scripts/predict_flow2d.py with
         checkpoints/loss_ablation/<loss>_s<seed>.pt)
Output : results/numbers/loss_ablation_per_sample.csv

    python experiments/loss_ablation/evaluate.py
"""

import argparse
import csv
import os
import re
import sys

import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, REPO)
from rheoformer.flows2d import CHANNELS  # noqa: E402
from rheoformer.metrics import relative_error_field, relative_error_series  # noqa: E402

LOSSES = ("pointwise_relative", "mse", "relative_l2", "joint_relative")
SEEDS = (0, 1, 2)
NEAR_ZERO = 0.01


def sample_errors(pred, gt):
    """pred, gt [samples, frames, nodes, channels] -> dict of [samples, channels] arrays."""
    s, c = len(gt), gt.shape[-1]
    d2 = (pred - gt) ** 2
    near = np.abs(gt) < NEAR_ZERO * np.abs(gt).max(axis=(1, 2), keepdims=True)
    n_near = near.sum(axis=(1, 2))
    return {"rel_l2": relative_error_series(pred.reshape(s, -1, c), gt.reshape(s, -1, c)),
            "E_c": relative_error_field(pred, gt),
            "rmse": np.sqrt(d2.mean(axis=(1, 2))),
            "rmse_nearzero": np.sqrt((d2 * near).sum(axis=(1, 2)) / n_near),
            "rmse_bulk": np.sqrt((d2 * ~near).sum(axis=(1, 2)) / (~near).sum(axis=(1, 2))),
            "nearzero_frac": n_near / (gt.shape[1] * gt.shape[2])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=os.path.join(REPO, "predictions", "loss_ablation"))
    parser.add_argument("--out", default=os.path.join(REPO, "results", "numbers", "loss_ablation_per_sample.csv"))
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        keys = ["rel_l2", "E_c", "rmse", "rmse_nearzero", "rmse_bulk", "nearzero_frac"]
        w.writerow(["loss", "seed", "file", "Wi", "channel"] + keys)
        for loss in LOSSES:
            for seed in SEEDS:
                with np.load(os.path.join(args.predictions, f"{loss}_s{seed}.npz")) as d:
                    pred, gt, files = d["pred"].astype(np.float64), d["gt"].astype(np.float64), d["files"]
                m = sample_errors(pred, gt)
                for i, name in enumerate(files):
                    wi = float(re.search(r"Wi([0-9.]+)\.npz$", str(name)).group(1))
                    for c, ch in enumerate(CHANNELS):
                        w.writerow([loss, seed, name, f"{wi:.5f}", ch] + [f"{m[k][i, c]:.8g}" for k in keys])
                print(f"{loss}_s{seed}: rel L2 " + " ".join(f"{e:.4f}" for e in m["rel_l2"].mean(axis=0)))


if __name__ == "__main__":
    main()
