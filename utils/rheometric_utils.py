"""
Utility functions for RheOFormer training and evaluation.
"""

import torch
import yaml
import numpy as np


def central_diff(x: torch.Tensor, h: float) -> torch.Tensor:
    """
    Compute central finite difference with periodic boundary padding.

    Args:
        x: Tensor of shape (batch, seq_len, channels).
        h: Step size.

    Returns:
        Approximation of dx/dt with the same shape as x.
    """
    pad_left = x[:, -2:-1]
    pad_right = x[:, 1:2]
    x_padded = torch.cat([pad_left, x, pad_right], dim=1)
    return (x_padded[:, 2:] - x_padded[:, :-2]) / (2 * h)


def relative_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    p: int = 2,
    reduction: bool = True,
    size_average: bool = False,
    time_average: bool = False,
) -> torch.Tensor:
    """
    Relative Lp loss normalized by the target norm.

    Args:
        pred: Predicted tensor [b, t, c].
        target: Ground-truth tensor [b, t, c].
        p: Norm order.
        reduction: Average over batch.
        size_average: Additionally average over spatial dim.
        time_average: Additionally average over time dim.

    Returns:
        Scalar loss value.
    """
    eps = 1e-6
    diff_norms = torch.norm(pred - target, p=p, dim=1) / (
        torch.norm(target, p=p, dim=1) + eps
    )
    loss = diff_norms.sum()

    if reduction:
        loss = loss / pred.shape[0]
        if size_average:
            loss = loss / pred.shape[2]
        if time_average:
            loss = loss / pred.shape[1]
    return loss


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def normalize(x, mean, std):
    return (x - mean) / std


def denormalize(x, mean, std):
    return x * std + mean

def compute_normalization_stats(x_train, y_train):
    """Compute per-channel mean and std for input and output tensors."""
    x_mean = x_train.mean()
    x_std = x_train.std()

    n_out_channels = y_train.shape[-1]
    y_mean = torch.zeros(n_out_channels)
    y_std = torch.zeros(n_out_channels)
    for c in range(n_out_channels):
        y_mean[c] = y_train[..., c].mean()
        y_std[c] = y_train[..., c].std()

    return x_mean, x_std, y_mean, y_std
