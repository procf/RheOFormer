"""Convert a baseline checkpoint of the original comparison runs (R3C5) into the format of train.py.

The original runs stored {"state": state_dict, "rec": run record}; the FNO normalization is
in rec["norm"] (Ref. 1 recipe runs) or rec["xstats"], rec["ystats"] (parameter-matched runs).
The run record is kept as provenance.

    python experiments/neural_operator_baselines/export_original.py --source <run>/model_best.pt \
        --variant fno_pm --n_train 1000 --seed 0 --out checkpoints/baselines/fno_pm_N1000_seed0.pt
"""

import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from models import VARIANTS, build, real_parameters  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True)
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--n_train", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--loss", default="native", choices=["native", "eq5"])
    parser.add_argument("--note", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    src = torch.load(args.source, map_location="cpu", weights_only=False)
    rec = src["rec"]
    model = build(args.variant)
    model.load_state_dict(src["state"], strict=True)
    norm = {}
    if VARIANTS[args.variant]["family"] == "fno":
        xs, ys = (rec["norm"], rec["norm"]) if "norm" in rec else (rec["xstats"], rec["ystats"])
        norm = {"x_mean": xs["xm"], "x_std": xs["xs"], "y_mean": ys["ym"], "y_std": ys["ys"]}
        norm = {k: np.asarray(v, dtype=np.float32) for k, v in norm.items()}
    torch.save({"variant": args.variant, "loss": args.loss, "n_train": args.n_train, "seed": args.seed,
                "state_dict": model.state_dict(), "normalization": norm,
                "t": np.linspace(0, 10.0, 500, dtype=np.float32),
                "best_step": rec.get("best_step", rec.get("best_epoch")), "best_validation_error": rec["best_val_E"],
                "provenance": {"source": os.path.abspath(args.source), "record": rec, "note": args.note}}, args.out)
    print(f"{args.out}: {real_parameters(model):,} real parameters, best validation E {rec['best_val_E']:.4f}")


if __name__ == "__main__":
    main()
