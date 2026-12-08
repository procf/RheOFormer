"""Evaluate RheOFormer and the FNO/DeepONet baselines on the TEVP tests of Table S4.

Tests (same inputs and exact solutions for every model, configs/rheometric/tevp.yaml)
  T1  startup of steady shear, 20 constant rates (JAX seed 0), as in Fig. 6(a)
  T2  oscillatory shear gdot = cos(3t), one sample
  T3  GRF inputs from the training distribution, 20 samples (JAX seed 0)
Metric: E_c = ||pred_c - true_c|| / ||true_c|| over the full time series, physical units,
per sample and channel (lambda, sigma12), in plain fp32 (TF32 off).

Inputs:  checkpoints/baselines/*.pt  (RheOFormer: rheoformer_N<n>_seed<s>.pt in the release
         format; baselines: <variant>[_eq5]_N<n>_seed<s>.pt written by train.py)
Output:  results/numbers/tableS4_per_sample.csv

    python experiments/neural_operator_baselines/evaluate.py
"""

import argparse
import csv
import glob
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from models import Predictor  # noqa: E402
from rheoformer import rheometric  # noqa: E402
from rheoformer.metrics import relative_error_series  # noqa: E402
from rheoformer.models import build_rheometric_model  # noqa: E402
from rheoformer.training import predict_rheometric  # noqa: E402
from rheoformer.utils import load_checkpoint, load_config  # noqa: E402


def test_sets(cfg):
    res, tmax, mat = cfg["data"]["resolution"], cfg["data"]["tmax"], cfg["material"]
    return {"T1": rheometric.tevp_startup_shear(rheometric.split_keys(0, 20), res, tmax, mat),
            "T2": rheometric.tevp_cosine(res, tmax, params=mat),
            "T3": rheometric.tevp_grf(rheometric.split_keys(0, 20), res, tmax, mat, cfg["grf"])}


def rheoformer_predictor(path, device):
    ckpt = load_checkpoint(path)
    cfg, norm = ckpt["config"], ckpt["normalization"]
    res = cfg["data"]["resolution"]
    encoder, decoder = build_rheometric_model(cfg["model"], res)
    encoder.load_state_dict(ckpt["encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    encoder, decoder = encoder.to(device), decoder.to(device)
    grid = torch.linspace(0, cfg["data"]["tmax"], res).reshape(1, res, 1).to(device)

    def predict(u):
        x = torch.tensor((u - norm["x_mean"]) / norm["x_std"], dtype=torch.float32)
        return predict_rheometric(encoder, decoder, x, grid).numpy() * norm["y_std"] + norm["y_mean"]
    return predict, "rheoformer", cfg["data"]["n_train"], cfg["seed"]


def baseline_predictor(path, device):
    p = Predictor(path, device)
    name = p.variant + ("_eq5" if p.ckpt["loss"] == "eq5" else "")
    return p, name, p.ckpt["n_train"], p.ckpt["seed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", default=os.path.join(REPO, "checkpoints", "baselines"))
    parser.add_argument("--config", default=os.path.join(REPO, "configs", "rheometric", "tevp.yaml"))
    parser.add_argument("--out", default=os.path.join(REPO, "results", "numbers", "tableS4_per_sample.csv"))
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tests = test_sets(load_config(args.config))

    rows = []
    for path in sorted(glob.glob(os.path.join(args.checkpoints, "*.pt"))):
        is_rheoformer = os.path.basename(path).startswith("rheoformer")
        predict, model, n_train, seed = (rheoformer_predictor if is_rheoformer else baseline_predictor)(path, device)
        for test, (u, y) in tests.items():
            err = relative_error_series(predict(u), y)
            rows += [dict(model=model, n_train=n_train, seed=seed, test=test, sample=i,
                          E_lambda=f"{e[0]:.7g}", E_sigma12=f"{e[1]:.7g}") for i, e in enumerate(err)]
            print(f"{model:12s} N={n_train:4d} seed {seed} {test}: E_c {err.mean(0).round(4).tolist()}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
