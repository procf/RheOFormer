"""Wake behind a triangle, N_train = 25: RheOFormer vs linear interpolation in Wi (SI Section D, Figs. S14-S16).

For each of the seven N = 25 models (the main set wake_N25, its second initialization wake_N25_ctrl and the
five anchored random sets wake_N25_anchored_s0..s4) and each of the 24 held-out test cases, the predictions and
the interpolation baseline (built from that model's own training simulations) are scored with
    full      Eq. 5 over the whole predicted window (t = 1-10 s)
    full_Ec   frame-averaged E_c of Section III.C (for comparison)
    last25    Eq. 5 over the last quarter of the window (last ceil(T/4) = 12 frames, t = 7.8-10 s)
    mean, amp, amp_ratio   time-mean error, fluctuation-amplitude error, fluctuation-energy ratio
    freq_err_Hz            |shedding frequency - exact| on y = 0.15 cm
    line_amp_err           relative error of the fluctuation-amplitude profile along y = 0.15 cm
For the main model (wake_N25) it also writes the per-frame error (Fig. S14a), the u_y amplitude profile at
Wi = 0.94 (Fig. S14b) and the velocities at the two probe points at t = 10 s (Fig. S14c-f), including the
200 simulations (Wi = 0.1-1.0) for the grey line.

Inputs   predictions/flow2d/<model>.npz (scripts/predict_flow2d.py), configs/flow2d/<model>.yaml, data/
Outputs  results/numbers/interp_wake_N25_metrics.csv     one row per model, method, test case, metric, channel
         results/numbers/interp_wake_N25_error_vs_time.csv, interp_wake_N25_amplitude.csv, interp_wake_N25_probes.csv

    python experiments/interpolation_baseline/evaluate_wake.py
"""

import argparse
import csv
import math
import os
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from interpolation import (REPO, WAKE_DT, WAKE_X0, LINE_X, manifest_wi, model_setup, load_simulations,  # noqa: E402
                           interpolate, relative_error_joint, fluctuation_metrics, wake_line, peak_frequency)
from rheoformer.flows2d import CHANNELS, load_fields, read_split  # noqa: E402
from rheoformer.metrics import relative_error_per_frame  # noqa: E402

MODELS = ["wake_N25", "wake_N25_ctrl"] + [f"wake_N25_anchored_s{s}" for s in range(5)]
MAIN = "wake_N25"
AMPLITUDE_WI = 0.94                       # test case of Fig. S14b (Wi = 0.94059)
# Probe A is the mesh node chosen for Fig. S14 (largest baseline/RheOFormer error ratio among the nodes with
# strong shedding); probe B is the point used in the earlier probe analysis, interpolated on the mesh.
# Data coordinates (x in [-4, 0] cm); the figure shows x + 4.
PROBE_A_NODE_XY = (-1.198497, 0.39893577)
PROBE_B_XY = (-1.42, -0.22)
POOL_SPLIT = "splits/wake_fig5.json"     # its training list = the 200 simulations (grey line of Fig. S14c-f)


def probe_values(fields, pos, node):
    """u_x, u_y [cm/s] at probe A (mesh node) and probe B (interpolated) for fields [..., n, 5] -> [..., 2, 2]."""
    a = fields[..., node, :2]
    flat = np.moveaxis(fields[..., :2], -2, 0)                      # [n, ..., 2]
    b = LinearNDInterpolator(pos, flat.reshape(len(pos), -1))(np.array([PROBE_B_XY]))[0].reshape(flat.shape[1:])
    return 100 * np.stack([a, b], axis=-2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default=os.path.join(REPO, "data"))
    p.add_argument("--manifest", help="Wi of every simulation; default: <data_root>/MANIFEST.csv")
    p.add_argument("--predictions", default=os.path.join(REPO, "predictions", "flow2d"))
    p.add_argument("--configs", default=os.path.join(REPO, "configs", "flow2d"))
    p.add_argument("--out", default=os.path.join(REPO, "results", "numbers"))
    args = p.parse_args()
    wi_table = manifest_wi(args.manifest or os.path.join(args.data_root, "MANIFEST.csv"))
    rows = []
    for model in MODELS:
        tw, interval, split = model_setup(os.path.join(args.configs, f"{model}.yaml"), args.data_root)
        wi_tr, train, _, pos, _ = load_simulations(args.data_root, split, "train", tw, interval, wi_table)
        wi_te, _, _, _, names = load_simulations(args.data_root, split, "test", tw, interval, wi_table)
        z = np.load(os.path.join(args.predictions, f"{model}.npz"))
        assert np.array_equal(z["pos"], pos), "prediction mesh differs from training mesh"
        idx = {str(f): i for i, f in enumerate(z["files"])}
        order = [idx[n] for n in names]                               # prediction rows sorted by Wi
        gt, pred = z["gt"][order].astype(np.float64), z["pred"][order].astype(np.float64)
        base = np.stack([interpolate(wi_tr, train, w) for w in wi_te])
        T = gt.shape[1]
        q = math.ceil(T / 4)
        for s in range(len(wi_te)):
            g_line = wake_line(gt[s], pos)
            f_exact = [peak_frequency(g_line[..., c]) for c in range(5)]
            a_exact = g_line.std(0)
            for method, f in (("RheOFormer", pred[s]), ("interpolation", base[s])):
                met = {"full": relative_error_joint(f, gt[s]),
                       "full_Ec": relative_error_per_frame(f[None], gt[s][None]).mean(1)[0],
                       "last25": relative_error_joint(f[-q:], gt[s][-q:]), **fluctuation_metrics(f, gt[s])}
                line = wake_line(f, pos)
                met["freq_err_Hz"] = np.abs([peak_frequency(line[..., c]) - f_exact[c] for c in range(5)])
                met["line_amp_err"] = np.linalg.norm(line.std(0) - a_exact, axis=0) / np.linalg.norm(a_exact, axis=0)
                for k, v in met.items():
                    for c, ch in enumerate(CHANNELS):
                        rows.append(dict(model=model, method=method, Wi=f"{wi_te[s]:.5f}", file=names[s],
                                         metric=k, channel=ch, value=f"{v[c]:.8e}"))
        print(model, "done", flush=True)
        if model == MAIN:
            main_model_outputs(args, gt, pred, base, wi_te, wi_tr, pos, tw, wi_table)
    with open(os.path.join(args.out, "interp_wake_N25_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main_model_outputs(args, gt, pred, base, wi_te, wi_tr, pos, tw, wi_table):
    """Per-frame error, amplitude profile at Wi = 0.94 and probe values of the main N = 25 model."""
    t = (tw + np.arange(gt.shape[1])) * WAKE_DT                        # t = 1.0 ... 10.0 s
    err = {m: relative_error_per_frame(f, gt).mean(0) for m, f in (("RheOFormer", pred), ("interpolation", base))}
    with open(os.path.join(args.out, "interp_wake_N25_error_vs_time.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "method"] + list(CHANNELS))
        for m, e in err.items():
            for i in range(len(t)):
                w.writerow([f"{t[i]:.1f}", m] + [f"{v:.6e}" for v in e[i]])
    s = int(np.argmin(np.abs(wi_te - AMPLITUDE_WI)))
    amp = {m: 100 * wake_line(f[s], pos)[..., 1].std(0) for m, f in (("exact", gt), ("RheOFormer", pred), ("interpolation", base))}
    with open(os.path.join(args.out, "interp_wake_N25_amplitude.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Wi", "x_cm", "exact_cm_s", "RheOFormer_cm_s", "interpolation_cm_s"])
        for i, x in enumerate(LINE_X):
            w.writerow([f"{wi_te[s]:.5f}", f"{x:.2f}"] + [f"{amp[m][i]:.6e}" for m in amp])
    node = int(np.argmin(np.hypot(*(pos - np.array(PROBE_A_NODE_XY)).T)))
    pool = sorted(os.path.relpath(p, args.data_root) for p in read_split(args.data_root, POOL_SPLIT, "train"))
    pool_vals = np.stack([load_fields(os.path.join(args.data_root, k))[0][-1] for k in pool]).astype(np.float64)
    with open(os.path.join(args.out, "interp_wake_N25_probes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "method", "Wi", "probe", "x_cm", "y_cm", "u_x_cm_s", "u_y_cm_s"])
        xy = {"A": (pos[node, 0] + WAKE_X0, pos[node, 1]), "B": (PROBE_B_XY[0] + WAKE_X0, PROBE_B_XY[1])}
        sets = [("pool", "exact", [wi_table[k] for k in pool], probe_values(pool_vals, pos, node))]
        sets += [("test", m, wi_te, probe_values(f[:, -1], pos, node))
                 for m, f in (("exact", gt), ("RheOFormer", pred), ("interpolation", base))]
        for name, m, wis, v in sets:
            for i, wi in enumerate(wis):
                for j, pr in enumerate("AB"):
                    w.writerow([name, m, f"{wi:.5f}", pr, f"{xy[pr][0]:.4f}", f"{xy[pr][1]:.4f}",
                                f"{v[i, j, 0]:.6e}", f"{v[i, j, 1]:.6e}"])
    print(f"probe A node {node} at x = {xy['A'][0]:.3f} cm, y = {xy['A'][1]:.3f} cm; amplitude case Wi = {wi_te[s]:.5f}")


if __name__ == "__main__":
    main()
