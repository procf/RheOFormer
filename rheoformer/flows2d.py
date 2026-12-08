"""Data for the canonical 2D flows (4:1 contraction, wake behind a triangle).

Each simulation is one .npz file with
    pos       [T, n, 2]     node coordinates (identical at every snapshot)
    vel       [T, n, 2]     velocity (u_x, u_y)
    Sigma_xx  [T, n, 1]     polymer stress components
    Sigma_yy  [T, n, 1]
    Sigma_xy  [T, n, 1]
Every `interval`-th stored snapshot is used. The first `tw` frames form the
model input, the remaining frames the target:
    x    [tw, n, 7]       (u_x, u_y, s_xx, s_yy, s_xy, x, y), fields standardized
    y    [T' - tw, n, 5]  (u_x, u_y, s_xx, s_yy, s_xy), standardized
    pos  [n, 2]           raw coordinates
Fields are standardized per channel with the mean and standard deviation of the
training set (one scalar per channel over samples, frames and nodes).
"""

import json
import os

import numpy as np
from torch.utils.data import Dataset

CHANNELS = ("u_x", "u_y", "s_xx", "s_yy", "s_xy")


def read_split(data_root, split_file, key):
    """Absolute paths of one list ("train", "test", ...) of a split file in data_root.

    Split files list simulations relative to the data root, e.g.
    {"train": ["contraction_oldroydb/ob_contraction_Wi0.00400.npz", ...], "test": [...]}.
    """
    with open(os.path.join(data_root, split_file)) as f:
        return [os.path.join(data_root, name) for name in json.load(f)[key]]


def load_fields(path, interval=2):
    """One simulation as (fields [T', n, 5] float32, pos [n, 2] float32)."""
    data = np.load(path)
    s = slice(None, None, interval)
    fields = np.concatenate([data["vel"][s], data["Sigma_xx"][s], data["Sigma_yy"][s],
                             data["Sigma_xy"][s]], axis=-1).astype(np.float32)
    return fields, data["pos"][0].astype(np.float32)


def compute_statistics(fields):
    """fields [samples, T, n, 5] -> {'mean': [5], 'std': [5]} (float32, population std)."""
    return {"mean": np.array([fields[..., c].mean() for c in range(fields.shape[-1])], np.float32),
            "std": np.array([fields[..., c].std() for c in range(fields.shape[-1])], np.float32)}


def normalize(fields, stats):
    return (fields - stats["mean"]) / stats["std"]


def denormalize(fields, stats):
    return fields * stats["std"] + stats["mean"]


class FlowDataset(Dataset):
    """Simulations listed in `files`, standardized with `stats`.

    stats=None computes the statistics from these files (training set);
    test sets must be given the training statistics.
    """

    def __init__(self, files, tw, interval=2, stats=None):
        self.files = list(files)
        loaded = [load_fields(f, interval) for f in self.files]
        fields = np.stack([f for f, _ in loaded])
        self.pos = np.stack([p for _, p in loaded])
        self.stats = compute_statistics(fields) if stats is None else stats
        self.fields = normalize(fields, self.stats)
        self.tw = tw

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        f, pos = self.fields[idx], self.pos[idx]
        x = np.concatenate([f[: self.tw], np.repeat(pos[None], self.tw, axis=0)], axis=-1)
        return x.astype(np.float32), f[self.tw:], pos
