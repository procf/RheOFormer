"""Training losses.

All losses act on fields standardized channel-wise with the training-set mean
and standard deviation, with shape [batch, time, (nodes,) channels].

relative_l2         Eq. (5) of the paper, used to train every RheOFormer model:
                    one relative L2 norm per sample and channel, taken jointly over
                    time (and nodes), summed over channels and averaged over the batch.

The other three are used only in the loss ablation (SI Section B, Table S2):
pointwise_relative  Eq. (7): (x - y)^2 / (y^2 + eps) at every point, eps = 1e-5,
                    summed over channels and averaged over batch, time and nodes.
mse                 Mean squared error.
joint_relative      One relative L2 norm per sample over time, nodes and channels.
"""

import torch

EPS = 1e-6


def relative_l2(pred, target):
    dims = tuple(range(1, pred.ndim - 1))  # time (and nodes), not batch or channel
    diff = torch.norm(pred - target, p=2, dim=dims)
    norm = torch.norm(target, p=2, dim=dims) + EPS
    return (diff / norm).sum() / pred.shape[0]


def pointwise_relative(pred, target, eps=1e-5):
    ratio = (pred - target).pow(2) / (target.pow(2) + eps)
    return ratio.sum(dim=-1).mean()


def mse(pred, target):
    return ((pred - target) ** 2).mean()


def joint_relative(pred, target):
    dims = tuple(range(1, pred.ndim))
    diff = torch.norm(pred - target, p=2, dim=dims)
    norm = torch.norm(target, p=2, dim=dims) + EPS
    return (diff / norm).sum() / pred.shape[0]


LOSSES = {
    "relative_l2": relative_l2,
    "pointwise_relative": pointwise_relative,
    "mse": mse,
    "joint_relative": joint_relative,
}
