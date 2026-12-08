"""Evaluate a trained rheometric RheOFormer on a test protocol.

Protocols
    TEVP      grf               GRF inputs (use --output_scale S for Fig. 6c, S8, S9)
              startup_shear     startup of steady shear (Fig. 6a, S2a, S3a)
              oscillatory       A cos(w t) with random A, w (Fig. S2b, S3b)
              cosine            cos(3t) (Fig. 2c,d)
    Giesekus  grf               GRF inputs (Fig. 6c, S10, S11)
              simple_shear      startup of simple shear (Fig. 6a, S4, S5)
              fig3_simple_shear, fig3_extension   the constant-rate tests of Fig. 3

    python scripts/evaluate_rheometric.py --checkpoint checkpoints/rheometric/tevp_N1000.pt \
        --protocol startup_shear --n_test 20 --out results/rheometric/tevp_startup_shear_N1000.npz

Writes inputs, ground truth and predictions in physical units, and prints E_c.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rheoformer import rheometric  # noqa: E402
from rheoformer.metrics import relative_error_series  # noqa: E402
from rheoformer.models import build_rheometric_model  # noqa: E402
from rheoformer.training import predict_rheometric  # noqa: E402
from rheoformer.utils import load_checkpoint  # noqa: E402


def generate(cfg, protocol, keys, output_scale):
    res, tmax = cfg["data"]["resolution"], cfg["data"]["tmax"]
    material = cfg["material"]
    grf = dict(cfg["grf"], output_scale=output_scale if output_scale is not None else cfg["grf"]["output_scale"])
    if cfg["model_type"] == "tevp":
        protocols = {
            "grf": lambda: rheometric.tevp_grf(keys, res, tmax, material, grf),
            "startup_shear": lambda: rheometric.tevp_startup_shear(keys, res, tmax, material),
            "oscillatory": lambda: rheometric.tevp_oscillatory(keys, res, tmax, material),
            "cosine": lambda: rheometric.tevp_cosine(res, tmax, params=material),
        }
    else:
        protocols = {
            "grf": lambda: rheometric.giesekus_grf(keys, res, tmax, material, grf),
            "simple_shear": lambda: rheometric.giesekus_simple_shear(keys, res, tmax, material),
            "fig3_simple_shear": lambda: rheometric.giesekus_fig3_simple_shear(keys, res, tmax, material, grf),
            "fig3_extension": lambda: rheometric.giesekus_fig3_extension(keys, res, tmax, material, grf),
        }
    if protocol not in protocols:
        raise ValueError(f"protocol must be one of {sorted(protocols)}")
    return protocols[protocol]()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--n_test", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0, help="seed of the test inputs")
    parser.add_argument("--output_scale", type=float, help="GRF output scale S of the test inputs")
    parser.add_argument("--out", required=True, help="output .npz")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(args.checkpoint)
    cfg, norm = ckpt["config"], ckpt["normalization"]
    res = cfg["data"]["resolution"]

    encoder, decoder = build_rheometric_model(cfg["model"], res)
    encoder.load_state_dict(ckpt["encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    encoder, decoder = encoder.to(device), decoder.to(device)

    u, y = generate(cfg, args.protocol, rheometric.split_keys(args.seed, args.n_test), args.output_scale)
    x = torch.tensor((u - norm["x_mean"]) / norm["x_std"], dtype=torch.float32)
    grid = torch.linspace(0, cfg["data"]["tmax"], res).reshape(1, res, 1).to(device)
    pred = predict_rheometric(encoder, decoder, x, grid).numpy() * norm["y_std"] + norm["y_mean"]

    err = relative_error_series(pred, y)
    print(f"{args.protocol}: E_c per channel {err.mean(0).round(4).tolist()}, channel mean {err.mean():.4f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, inputs=u, ground_truth=y, predictions=pred.astype(np.float32),
             time=np.linspace(0, cfg["data"]["tmax"], res))


if __name__ == "__main__":
    main()
