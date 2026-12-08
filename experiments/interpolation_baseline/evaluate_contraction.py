"""Contraction flows: RheOFormer vs linear interpolation in Wi and vs persistence (SI Section D, Table S5).

Models: Oldroyd-B contraction_oldroydb_N{8,16,32,64} (16 held-out test cases each) and contraction_giesekus
(N = 24, 4 test cases). Each test case is scored with the frame-averaged E_c of Section III.C (Table S5) and with
Eq. 5 (norm jointly over frames and nodes), for
    RheOFormer     the model's prediction (it sees the first ten snapshots of the test case)
    interpolation  linear in Wi between the two neighbouring training simulations of that model
    persistence    the last input snapshot held fixed over the predicted window

Inputs   predictions/flow2d/<model>.npz (scripts/predict_flow2d.py), configs/flow2d/<model>.yaml, data/
Outputs  results/numbers/interp_contraction.csv   one row per model, method, test case, measure (E_c, eq5)

    python experiments/interpolation_baseline/evaluate_contraction.py
"""

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from interpolation import (REPO, manifest_wi, model_setup, load_simulations, interpolate,  # noqa: E402
                           persistence, relative_error_joint)
from rheoformer.flows2d import CHANNELS  # noqa: E402
from rheoformer.metrics import relative_error_field  # noqa: E402

MODELS = [f"contraction_oldroydb_N{n}" for n in (8, 16, 32, 64)] + ["contraction_giesekus"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default=os.path.join(REPO, "data"))
    p.add_argument("--manifest", help="Wi of every simulation; default: <data_root>/MANIFEST.csv")
    p.add_argument("--predictions", default=os.path.join(REPO, "predictions", "flow2d"))
    p.add_argument("--configs", default=os.path.join(REPO, "configs", "flow2d"))
    p.add_argument("--out", default=os.path.join(REPO, "results", "numbers", "interp_contraction.csv"))
    args = p.parse_args()
    wi_table = manifest_wi(args.manifest or os.path.join(args.data_root, "MANIFEST.csv"))
    rows = []
    for model in MODELS:
        tw, interval, split = model_setup(os.path.join(args.configs, f"{model}.yaml"), args.data_root)
        wi_tr, train, _, pos, _ = load_simulations(args.data_root, split, "train", tw, interval, wi_table)
        wi_te, _, inputs, _, names = load_simulations(args.data_root, split, "test", tw, interval, wi_table)
        z = np.load(os.path.join(args.predictions, f"{model}.npz"))
        assert np.array_equal(z["pos"], pos), "prediction mesh differs from training mesh"
        idx = {str(f): i for i, f in enumerate(z["files"])}
        order = [idx[n] for n in names]
        gt, pred = z["gt"][order].astype(np.float64), z["pred"][order].astype(np.float64)
        methods = {"RheOFormer": pred,
                   "interpolation": np.stack([interpolate(wi_tr, train, w) for w in wi_te]),
                   "persistence": np.stack([persistence(x, gt.shape[1]) for x in inputs])}
        for method, f in methods.items():
            ec = relative_error_field(f, gt)
            eq5 = np.stack([relative_error_joint(f[s], gt[s]) for s in range(len(gt))])
            for s in range(len(gt)):
                for measure, e in (("Ec", ec), ("eq5", eq5)):
                    rows.append(dict(model=model, n_train=len(wi_tr), method=method, Wi=f"{wi_te[s]:.5f}",
                                     file=names[s], measure=measure,
                                     **{ch: f"{e[s, c]:.8e}" for c, ch in enumerate(CHANNELS)}))
        print(model, "done", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
