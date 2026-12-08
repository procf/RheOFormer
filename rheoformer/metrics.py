"""Evaluation metrics (Section III.C of the paper).

Accuracy is the per-channel relative L2 error E_c in physical units, without
mean subtraction:

rheometric flows  E_c = ||f_hat_c - f_c|| / ||f_c||, norm over the full time series
canonical flows   E_c = (1/T) sum_t ||f_hat_{t,c} - f_{t,c}|| / ||f_{t,c}||,
                  norm over all mesh nodes at each predicted frame

Where one value is reported for a model, E_c is averaged over channels.
All functions take NumPy arrays and return one value per sample and channel.
"""

import numpy as np


def relative_error_series(pred, gt):
    """pred, gt: [samples, time, channels] -> [samples, channels]."""
    return np.linalg.norm(pred - gt, axis=1) / np.linalg.norm(gt, axis=1)


def relative_error_per_frame(pred, gt, eps=1e-10):
    """pred, gt: [samples, frames, nodes, channels] -> [samples, frames, channels]."""
    return np.linalg.norm(pred - gt, axis=2) / (np.linalg.norm(gt, axis=2) + eps)


def relative_error_field(pred, gt, eps=1e-10):
    """Frame-averaged canonical-flow error: [samples, frames, nodes, channels] -> [samples, channels]."""
    return relative_error_per_frame(pred, gt, eps).mean(axis=1)
