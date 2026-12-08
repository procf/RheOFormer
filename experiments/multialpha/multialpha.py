"""Shared definitions of the multi-alpha Giesekus study (SI Section F, Fig. S17).

Data: GRF velocity-gradient histories (rheoformer.rheometric.giesekus_grf) with one integer
seed per sample, key = jax.random.PRNGKey(seed); the training and test seed ranges are disjoint.
Model input: the four velocity-gradient channels, standardized with one mean/std over all of
them (training part), followed by the constant channel (alpha - shift) / scale when the model
takes alpha. The checkpoint's normalization holds x_mean, x_std, y_mean, y_std and, for models
with the alpha channel, alpha_shift and alpha_scale.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from rheoformer import rheometric  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")

ALPHA_TRAIN = [0.1, 0.2, 0.3, 0.4, 0.5]
ALPHA_HELD_OUT = [0.15, 0.25, 0.35, 0.45]        # inside the training range
ALPHA_OUTSIDE = [0.05, 0.6, 0.7, 0.8]
ALPHA_TEST = sorted(ALPHA_TRAIN + ALPHA_HELD_OUT + ALPHA_OUTSIDE)   # 13 test values

N_TEST, SEED_TEST = 200, 20_000_000     # GRF test set: alpha index i, sample j -> seed SEED_TEST + 1000 i + j
N_PAIRED, SEED_PAIRED = 50, 30_000_000  # the same 50 inputs at every test alpha: seed SEED_PAIRED + j
WI_SHEAR = [0.1, 0.3, 0.5, 0.9]         # start-up simple shear, du12 = Wi / tau
CHUNK = 500                             # samples per vmap call (the floating-point result depends slightly on it)


def grf_set(seeds, alpha, cfg):
    """GRF inputs u [n, res, 4] and exact stresses y [n, res, 3] at one alpha."""
    data, params = cfg["data"], dict(cfg["material"], alpha=float(alpha))
    us, ys = [], []
    for i in range(0, len(seeds), CHUNK):
        u, y = rheometric.giesekus_grf(rheometric.seed_keys(seeds[i:i + CHUNK]), data["resolution"],
                                       data["tmax"], params, cfg["grf"])
        us.append(u)
        ys.append(y)
    return np.concatenate(us), np.concatenate(ys)


def stratified_split(alpha, fraction, seed):
    """Validation indices: round(fraction * n) samples drawn at random from each alpha level."""
    rng = np.random.default_rng(seed)
    val = np.sort(np.concatenate([rng.choice(np.where(alpha == a)[0], int(round(fraction * np.sum(alpha == a))),
                                             replace=False) for a in np.unique(alpha)]))
    return np.setdiff1d(np.arange(len(alpha)), val), val


def model_inputs(u, alpha, norm):
    """Standardized model input [n, res, 4 (+1)] from physical inputs u and the alpha of each sample."""
    x = (np.asarray(u, np.float32) - norm["x_mean"]) / norm["x_std"]
    if "alpha_shift" in norm:
        a = (np.broadcast_to(np.asarray(alpha, np.float64), (len(x),)) - norm["alpha_shift"]) / norm["alpha_scale"]
        x = np.concatenate([x, np.repeat(a[:, None, None], x.shape[1], axis=1)], axis=-1)
    return torch.tensor(x, dtype=torch.float32)
