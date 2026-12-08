"""Evaluate the multi-alpha Giesekus models on the test sets of SI Section F (Fig. S17).

    python experiments/multialpha/evaluate.py      # all three released models

For each checkpoint checkpoints/multialpha/<name>.pt writes predictions/multialpha/<name>.npz with
predictions and exact solutions in physical units (sigma_11, sigma_22, sigma_12):
    grf_pred, grf_exact          [13, 200, 100, 3]   GRF test set at each test alpha
    paired_pred, paired_exact    [13, 50, 100, 3]    the same 50 GRF inputs at each test alpha
    shear_pred, shear_exact      [13, 4, 100, 3]     start-up simple shear at Wi = 0.1, 0.3, 0.5, 0.9
    alpha [13], Wi [4], time [100]
and prints the channel-averaged relative L2 error per alpha.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multialpha import REPO, model_inputs  # noqa: E402
from rheoformer.metrics import relative_error_series  # noqa: E402
from rheoformer.models import build_rheometric_model  # noqa: E402
from rheoformer.training import predict_rheometric  # noqa: E402
from rheoformer.utils import load_checkpoint  # noqa: E402

MODELS = ["giesekus_5levels", "giesekus_3levels", "giesekus_noalpha"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--checkpoints", default=os.path.join(REPO, "checkpoints/multialpha"))
    parser.add_argument("--data", default=os.path.join(REPO, "data/multialpha"))
    parser.add_argument("--out", default=os.path.join(REPO, "predictions/multialpha"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tests = {k: np.load(os.path.join(args.data, f"test_{k}.npz")) for k in ("grf", "paired", "startup_shear")}
    alphas = tests["grf"]["alpha"]
    os.makedirs(args.out, exist_ok=True)

    for name in args.models:
        ckpt = load_checkpoint(os.path.join(args.checkpoints, f"{name}.pt"))
        cfg, norm = ckpt["config"], ckpt["normalization"]
        res = cfg["data"]["resolution"]
        encoder, decoder = build_rheometric_model(cfg["model"], res)
        encoder.load_state_dict(ckpt["encoder"])
        decoder.load_state_dict(ckpt["decoder"])
        encoder, decoder = encoder.to(device), decoder.to(device)
        grid = torch.linspace(0, cfg["data"]["tmax"], res).reshape(1, res, 1).to(device)

        def predict(u, a):
            x = model_inputs(u, a, norm)
            return predict_rheometric(encoder, decoder, x, grid).numpy() * norm["y_std"] + norm["y_mean"]

        out = {"grf_pred": np.stack([predict(tests["grf"]["u"][i], a) for i, a in enumerate(alphas)]),
               "paired_pred": np.stack([predict(tests["paired"]["u"], a) for a in alphas]),
               "shear_pred": np.stack([predict(tests["startup_shear"]["u"][i], a) for i, a in enumerate(alphas)])}
        for k, t in (("grf", "grf"), ("paired", "paired"), ("shear", "startup_shear")):
            out[f"{k}_exact"] = tests[t]["y"]
        np.savez(os.path.join(args.out, f"{name}.npz"), **{k: v.astype(np.float32) for k, v in out.items()},
                 alpha=alphas, Wi=tests["startup_shear"]["Wi"], time=np.linspace(0, cfg["data"]["tmax"], res))
        err = [relative_error_series(p, y).mean() for p, y in zip(out["grf_pred"], out["grf_exact"])]
        print(f"{name}: channel-averaged E on the GRF test sets "
              + ", ".join(f"{a:g}: {e:.4f}" for a, e in zip(alphas, err)))


if __name__ == "__main__":
    main()
