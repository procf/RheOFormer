"""Train a Giesekus rheometric model across the mobility parameter alpha (SI Section F, Fig. S17).

    python experiments/multialpha/train.py --config configs/rheometric/giesekus_multialpha.yaml --out runs/multialpha_5levels
    python experiments/multialpha/train.py --config configs/rheometric/giesekus_multialpha_sparse.yaml --out runs/multialpha_3levels
    python experiments/multialpha/train.py --config configs/rheometric/giesekus_multialpha_noalpha.yaml --out runs/multialpha_noalpha

Reads data/<data.train_file> (experiments/multialpha/generate_data.py). A fraction data.val_fraction
of each alpha level is held out and used only to log the validation loss. Inputs are standardized
with one mean/std over the four velocity-gradient channels of the training part; with
data.alpha_input the constant channel (alpha - shift) / scale (data.alpha_map) is appended.
Writes <out>/model.pt (release checkpoint format) and <out>/history.csv.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multialpha import REPO, model_inputs, stratified_split  # noqa: E402
from rheoformer.models import build_rheometric_model, count_parameters  # noqa: E402
from rheoformer.training import fit_rheometric  # noqa: E402
from rheoformer.utils import load_config, save_checkpoint, set_seed  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--data_root", default=os.path.join(REPO, "data"))
    parser.add_argument("--iters", type=int, help="override training.iters (e.g. a short test run)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.iters is not None:
        cfg["training"]["iters"] = args.iters
    data = cfg["data"]
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = np.load(os.path.join(args.data_root, data["train_file"]))
    u, y, alpha = d["u"], d["y"], d["alpha"]
    train, val = stratified_split(alpha, data["val_fraction"], cfg["seed"])

    norm = {"x_mean": u[train].mean(dtype=np.float32), "x_std": u[train].std(ddof=1, dtype=np.float32),
            "y_mean": y[train].mean(axis=(0, 1), dtype=np.float32),
            "y_std": y[train].std(axis=(0, 1), ddof=1, dtype=np.float32)}
    if data["alpha_input"]:
        norm["alpha_shift"], norm["alpha_scale"] = (np.float32(v) for v in data["alpha_map"])
    x_train, x_val = (model_inputs(u[i], alpha[i], norm) for i in (train, val))
    y_train, y_val = (torch.tensor((y[i] - norm["y_mean"]) / norm["y_std"]) for i in (train, val))

    res = data["resolution"]
    grid = torch.linspace(0, data["tmax"], res).reshape(1, res, 1).to(device)
    encoder, decoder = build_rheometric_model(cfg["model"], res)
    encoder, decoder = encoder.to(device), decoder.to(device)
    print(f"alpha levels {np.unique(alpha).tolist()}: {len(train)} training, {len(val)} validation samples, "
          f"alpha input {data['alpha_input']}, {count_parameters(encoder, decoder):,} parameters, device {device}")

    history = fit_rheometric(encoder, decoder, x_train, y_train, grid, cfg["training"], x_val, y_val)

    os.makedirs(args.out, exist_ok=True)
    save_checkpoint(os.path.join(args.out, "model.pt"), encoder, decoder, cfg, norm, cfg["training"]["iters"])
    np.savetxt(os.path.join(args.out, "history.csv"), np.array(history), delimiter=",",
               header="iteration,train_loss,validation_loss", comments="")


if __name__ == "__main__":
    main()
