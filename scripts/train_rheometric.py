"""Train RheOFormer on a rheometric flow (TEVP or Giesekus).

Training and test inputs are GRF realizations generated on the fly; the outputs
are the exact solutions of the constitutive ODEs (rheoformer/rheometric.py).

    python scripts/train_rheometric.py --config configs/rheometric/tevp.yaml --out runs/tevp_N1000
    python scripts/train_rheometric.py --config configs/rheometric/giesekus.yaml --n_train 1000 --out runs/giesekus_N1000

Writes <out>/model.pt (weights, config, normalization) and <out>/history.csv.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rheoformer import rheometric  # noqa: E402
from rheoformer.models import build_rheometric_model, count_parameters  # noqa: E402
from rheoformer.training import fit_rheometric  # noqa: E402
from rheoformer.utils import load_config, save_checkpoint, set_seed  # noqa: E402

GENERATORS = {"tevp": rheometric.tevp_grf, "giesekus": rheometric.giesekus_grf}


def make_grf_set(cfg, seed, n):
    data = cfg["data"]
    keys = rheometric.split_keys(seed, n)
    return GENERATORS[cfg["model_type"]](keys, data["resolution"], data["tmax"], cfg["material"], cfg["grf"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--n_train", type=int, help="override data.n_train")
    parser.add_argument("--seed", type=int, help="override the PyTorch seed")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.n_train is not None:
        cfg["data"]["n_train"] = args.n_train
    if args.seed is not None:
        cfg["seed"] = args.seed
    set_seed(cfg["seed"])
    data = cfg["data"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_train, y_train = (torch.tensor(a) for a in make_grf_set(cfg, data["seed_train"], data["n_train"]))
    x_test, y_test = (torch.tensor(a) for a in make_grf_set(cfg, data["seed_test"], data["n_test"]))

    # Inputs: one mean/std over all input channels; outputs: per channel (training set).
    norm = {"x_mean": x_train.mean(), "x_std": x_train.std(),
            "y_mean": y_train.mean(dim=(0, 1)), "y_std": y_train.std(dim=(0, 1))}
    standardize = lambda a, m, s: (a - m) / s  # noqa: E731
    x_train, x_test = (standardize(a, norm["x_mean"], norm["x_std"]) for a in (x_train, x_test))
    y_train, y_test = (standardize(a, norm["y_mean"], norm["y_std"]) for a in (y_train, y_test))

    res = data["resolution"]
    grid = torch.linspace(0, data["tmax"], res).reshape(1, res, 1).to(device)
    encoder, decoder = build_rheometric_model(cfg["model"], res)
    encoder, decoder = encoder.to(device), decoder.to(device)
    print(f"{cfg['model_type']}: {data['n_train']} training samples, "
          f"{count_parameters(encoder, decoder):,} parameters, device {device}")

    history = fit_rheometric(encoder, decoder, x_train, y_train, grid, cfg["training"], x_test, y_test)

    os.makedirs(args.out, exist_ok=True)
    save_checkpoint(os.path.join(args.out, "model.pt"), encoder, decoder, cfg,
                    {k: v.numpy() for k, v in norm.items()}, cfg["training"]["iters"])
    np.savetxt(os.path.join(args.out, "history.csv"), np.array(history), delimiter=",",
               header="iteration,train_loss,test_loss", comments="")


if __name__ == "__main__":
    main()
