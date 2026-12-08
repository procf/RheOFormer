"""Configuration files, checkpoints and random seeds."""

import os
import random

import numpy as np
import torch
import yaml


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, encoder, decoder, config, normalization, iteration, **extra):
    """Model weights, the full config and the normalization statistics (NumPy arrays)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(),
                "config": config,
                "normalization": {k: np.asarray(v) for k, v in normalization.items()},
                "iteration": iteration,
                **extra}, path)


def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=False)
