"""Baselines and shedding diagnostics of SI Section D (comparison with interpolation between training simulations).

Baselines (all in physical units, on the predicted window of the model they are compared with):
    interpolation  f = (1 - w) f_k + w f_{k+1}, linear in Wi between the two training simulations that bracket
                   the test Wi, w = (Wi - Wi_k) / (Wi_{k+1} - Wi_k); complete training trajectories are used.
                   A test Wi outside the training range is extrapolated linearly from the two nearest simulations
                   (does not occur for the models of Section D).
    persistence    the last input snapshot of the test case, held fixed over the predicted window.
Meshes are identical within each flow configuration, so both baselines act node by node.

Error measures (per sample and channel; arrays [frames, nodes, channels]):
    relative_error_joint   ||f_hat - f|| / ||f|| with the norm over all predicted frames and nodes jointly
                           (Eq. 5 of the paper; the measure of the original Section D analysis, eps = 1e-6)
    fluctuation_metrics    time-mean error, fluctuation-amplitude error ||std_t f_hat - std_t f|| / ||std_t f||
                           and fluctuation-energy ratio ||std_t f_hat|| / ||std_t f|| (norms over nodes)
    peak_frequency         shedding frequency: peak of the power spectrum of a signal sampled on the line
                           y = 0.15 cm, averaged over the points x = 1.5-3.95 cm
The frame-averaged E_c of Section III.C is rheoformer.metrics.relative_error_field.
"""

import csv
import os
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
from rheoformer.flows2d import load_fields, read_split  # noqa: E402
from rheoformer.utils import load_config  # noqa: E402

EPS = 1e-6                 # as in the original analysis and the training loss
WAKE_DT = 0.2              # s, spacing of the predicted wake frames (every second stored snapshot)
WAKE_X0 = 4.0              # cm; wake data have x in [-4, 0], the SI figures use x + 4 in [0, 4]
LINE_X = np.round(np.arange(0.05, 4.0, 0.1), 3)     # sampling points on y = 0.15 cm (SI x, cm)
LINE_Y = 0.15
FREQ_POINTS = (LINE_X >= 1.5) & (LINE_X <= 3.95)    # downstream of the obstacle (x = 1.0-1.2 cm)


def manifest_wi(path):
    """{path relative to the data root: Wi} from data/MANIFEST.csv (the Wi conventions of each flow)."""
    with open(path) as f:
        return {r["file"]: float(r["Wi"]) for r in csv.DictReader(f)}


def model_setup(config_path, data_root):
    """(tw, interval, split file) of a 2D model config."""
    data = load_config(config_path)["data"]
    return data["tw"], data["interval"], data["split"]


def load_simulations(data_root, split, key, tw, interval, wi_table):
    """Simulations of one split list sorted by Wi: (Wi [S], target frames [S, T, n, 5] float64, inputs, pos, names)."""
    paths = read_split(data_root, split, key)
    wi = np.array([wi_table[os.path.relpath(p, data_root)] for p in paths])
    order = np.argsort(wi, kind="stable")
    fields, pos = [], None
    for i in order:
        f, p = load_fields(paths[i], interval)
        if pos is None:
            pos = p
        assert np.array_equal(p, pos), "mesh differs between simulations; node-by-node baselines need one mesh"
        fields.append(f)
    fields = np.stack(fields).astype(np.float64)
    return wi[order], fields[:, tw:], fields[:, :tw], pos, [os.path.basename(paths[i]) for i in order]


def interpolation_weights(wi_train, wi):
    """(k0, k1, w) with f = (1 - w) f_k0 + w f_k1; wi_train sorted ascending."""
    n = len(wi_train)
    if wi <= wi_train[0]:
        k0, k1 = 0, 1
    elif wi >= wi_train[-1]:
        k0, k1 = n - 2, n - 1
    else:
        k1 = int(np.searchsorted(wi_train, wi, side="left"))
        if wi_train[k1] == wi:
            return k1, k1, 0.0
        k0 = k1 - 1
    return k0, k1, float((wi - wi_train[k0]) / (wi_train[k1] - wi_train[k0]))


def interpolate(wi_train, train_fields, wi):
    k0, k1, w = interpolation_weights(wi_train, wi)
    return (1 - w) * train_fields[k0] + w * train_fields[k1]


def persistence(inputs, n_frames):
    """Last input snapshot [n, 5] repeated over the predicted window -> [n_frames, n, 5]."""
    return np.repeat(inputs[-1][None], n_frames, axis=0)


def relative_error_joint(pred, gt):
    """Eq. 5 per channel, norm over (frames, nodes): [T, n, C] -> [C]."""
    return np.sqrt(((pred - gt) ** 2).sum((0, 1))) / (np.sqrt((gt ** 2).sum((0, 1))) + EPS)


def fluctuation_metrics(pred, gt):
    """Time-mean error, fluctuation-amplitude error and fluctuation-energy ratio per channel ([T, n, C] -> [C])."""
    sp, sg = pred.std(0), gt.std(0)
    pm, gm = pred.mean(0), gt.mean(0)
    norm = lambda a: np.sqrt((a ** 2).sum(0))  # noqa: E731
    return {"mean": norm(pm - gm) / (norm(gm) + EPS),
            "amp": norm(sp - sg) / (norm(sg) + EPS),
            "amp_ratio": norm(sp) / (norm(sg) + EPS)}


def wake_line(fields, pos):
    """Fields [T, n, C] sampled on y = 0.15 cm at LINE_X (linear interpolation on the mesh) -> [T, P, C]."""
    pts = np.c_[LINE_X - WAKE_X0, np.full(len(LINE_X), LINE_Y)]
    T, n, C = fields.shape
    vals = LinearNDInterpolator(pos, fields.transpose(1, 0, 2).reshape(n, T * C))(pts)
    return vals.reshape(len(LINE_X), T, C).transpose(1, 0, 2)


def peak_frequency(signal, dt=WAKE_DT):
    """Shedding frequency [Hz] of signal [T, P]: power spectrum (Hann window, 32x zero padding) of the
    fluctuation at each point, averaged over the points x = 1.5-3.95 cm; parabolic refinement of the peak
    in log power (the window holds only a few shedding periods)."""
    x = signal[:, FREQ_POINTS]
    x = x - x.mean(0)
    nf = 32 * len(x)
    power = (np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], n=nf, axis=0)) ** 2).mean(1)
    k = int(np.argmax(power[1:])) + 1
    if k < len(power) - 1:
        a, b, c = np.log(power[k - 1:k + 2] + 1e-300)
        k = k + 0.5 * (a - c) / (a - 2 * b + c)
    return float(k / (nf * dt))
