"""Generate the data of the multi-alpha Giesekus study (SI Section F, Fig. S17).

    python experiments/multialpha/generate_data.py train --config configs/rheometric/giesekus_multialpha.yaml
    python experiments/multialpha/generate_data.py train --config configs/rheometric/giesekus_multialpha_sparse.yaml
    python experiments/multialpha/generate_data.py test

train  data/<data.train_file>: u [N, 100, 4], y [N, 100, 3], alpha [N], seed [N]
       (n_per_alpha samples at each of data.alpha_levels; sample k uses seed data.seed_train + k).
       The no-alpha ablation uses the five-level file.
test   data/multialpha/test_grf.npz       200 GRF inputs at each of the 13 test alphas: u, y [13, 200, 100, *]
       data/multialpha/test_paired.npz    the same 50 GRF inputs at all 13 alphas: u [50, 100, 4], y [13, 50, 100, 3]
       data/multialpha/test_startup_shear.npz   start-up simple shear du12 = Wi / tau, Wi in {0.1, 0.3, 0.5, 0.9}:
                                                u, y [13, 4, 100, *]
Each set takes 1-3 min on 16 CPU cores (JAX, 64-bit).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multialpha import (ALPHA_TEST, N_PAIRED, N_TEST, REPO, SEED_PAIRED, SEED_TEST, WI_SHEAR,  # noqa: E402
                        grf_set, rheometric)
from rheoformer.utils import load_config  # noqa: E402


def startup_shear(wi, alpha, cfg):
    """Start-up of simple shear at constant du12 = Wi / tau (Fig. S17c); u [1, res, 4], y [1, res, 3]."""
    data, params = cfg["data"], dict(cfg["material"], alpha=float(alpha))
    return rheometric.giesekus_constant_shear(wi / params["tau"], data["resolution"], data["tmax"], params)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["train", "test"])
    parser.add_argument("--config", default=os.path.join(REPO, "configs/rheometric/giesekus_multialpha.yaml"),
                        help="train: config of the model; test: any multi-alpha config (material, GRF, time grid)")
    parser.add_argument("--data_root", default=os.path.join(REPO, "data"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    data = cfg["data"]

    if args.what == "train":
        n = data["n_per_alpha"]
        out = os.path.join(args.data_root, data["train_file"])
        us, ys, alphas, seeds = [], [], [], []
        for i, a in enumerate(data["alpha_levels"]):
            s = data["seed_train"] + i * n + np.arange(n)
            u, y = grf_set(s, a, cfg)
            us.append(u)
            ys.append(y)
            alphas.append(np.full(n, a))
            seeds.append(s)
            print(f"alpha {a}: {n} samples", flush=True)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, u=np.concatenate(us), y=np.concatenate(ys), alpha=np.concatenate(alphas),
                 seed=np.concatenate(seeds))
        print(f"wrote {out}")
        return

    out = os.path.join(args.data_root, "multialpha")
    os.makedirs(out, exist_ok=True)
    grf = [grf_set(SEED_TEST + 1000 * i + np.arange(N_TEST), a, cfg) for i, a in enumerate(ALPHA_TEST)]
    np.savez(os.path.join(out, "test_grf.npz"), u=np.stack([g[0] for g in grf]), y=np.stack([g[1] for g in grf]),
             alpha=np.array(ALPHA_TEST))
    paired_seeds = SEED_PAIRED + np.arange(N_PAIRED)
    paired = [grf_set(paired_seeds, a, cfg) for a in ALPHA_TEST]
    np.savez(os.path.join(out, "test_paired.npz"), u=paired[0][0], y=np.stack([p[1] for p in paired]),
             alpha=np.array(ALPHA_TEST))
    shear = [[startup_shear(wi, a, cfg) for wi in WI_SHEAR] for a in ALPHA_TEST]
    np.savez(os.path.join(out, "test_startup_shear.npz"), u=np.array([[s[0][0] for s in r] for r in shear]),
             y=np.array([[s[1][0] for s in r] for r in shear]), alpha=np.array(ALPHA_TEST), Wi=np.array(WI_SHEAR))
    print(f"wrote {out}/test_grf.npz, test_paired.npz, test_startup_shear.npz")


if __name__ == "__main__":
    main()
