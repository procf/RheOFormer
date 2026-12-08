"""FNO and DeepONet baselines of SI Section C (Table S4), ported from Ref. 1 (Mangal et al.).

FNO1d       The 1D Fourier neural operator of Ref. 1 (its main.py classes FNO1d and
            SpectralConv1d; parameter names kept so the trained weights load): lifting
            layer, three spectral layers with a pointwise convolution, two-layer ReLU
            projection. Input [gdot(t), t], output [lambda(t), sigma12(t)], both
            standardized per channel.
DeepONet    PyTorch port of the data-driven DeepONet of Ref. 1 (TensorFlow): branch MLP
            on gdot at n_sensors equally spaced times, trunk MLP on t [s], tanh, Glorot-normal
            weights, zero biases. The branch-trunk product is split into two halves that are
            summed to (o1, o2); the initial condition is imposed exactly,
            lambda = 1 + t o1, sigma12 = t o2. Physical units, no standardization.

VARIANTS lists the three baselines of Table S4 with their architecture and recipe
(see train.py). Parameter counts are real numbers: a complex spectral weight counts twice.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = {
    # Ref. 1 FNO with its own recipe, at the configuration chosen by validation error from
    # width {32, 64, 128} x modes {16, 32, 64} (6,358,146 real parameters).
    "fno_ref1": dict(family="fno", width=128, modes=64, epochs={1000: 1000, 250: 500}, ref1_schedule=True),
    # FNO with RheOFormer's parameter count (178,130), chosen by validation error from
    # (width, modes) = (24, 50), (32, 28), (48, 12).
    "fno_pm": dict(family="fno", width=24, modes=50, epochs={1000: 1000, 250: 1000}, ref1_schedule=False),
    # DeepONet with RheOFormer's parameter count (181,400), chosen by validation error from
    # (sensors, depth, width) = (500, 3, 158), (500, 4, 136), (500, 5, 122), (100, 3, 200).
    "deeponet_pm": dict(family="deeponet", n_sensors=100, depth=3, width=200, iters=50000),
}


class SpectralConv1d(nn.Module):
    """FFT, multiplication of the lowest `modes` Fourier modes by complex weights, inverse FFT."""

    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.in_channels = in_channels
        self.modes = modes
        scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes, dtype=torch.cfloat))

    def forward(self, x):
        x_ft = torch.fft.rfftn(x, dim=[2])
        # As in Ref. 1, the output has in_channels channels (all layers have the same width here).
        out_ft = torch.zeros(x.shape[0], self.in_channels, x.size(-1) // 2 + 1, device=x.device, dtype=torch.cfloat)
        out_ft[:, :, :self.modes] = torch.einsum("bix,iox->box", x_ft[:, :, :self.modes], self.weights1)
        return torch.fft.irfftn(out_ft, s=[x.size(-1)], dim=[2])


class FNO1d(nn.Module):
    def __init__(self, width, modes, n_layers=3, fc_dim=128, in_dim=2, out_dim=2):
        super().__init__()
        self.fc0 = nn.Linear(in_dim, width)
        self.sp_convs = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(n_layers)])
        self.fc1 = nn.Linear(width, fc_dim)
        self.fc2 = nn.Linear(fc_dim, out_dim)

    def forward(self, x):
        """x: [batch, time, in_dim] -> [batch, time, out_dim]."""
        x = self.fc0(x).permute(0, 2, 1)
        for i, (spectral, pointwise) in enumerate(zip(self.sp_convs, self.ws)):
            x = spectral(x) + pointwise(x)
            if i < len(self.ws) - 1:
                x = F.relu(x)
        return self.fc2(F.relu(self.fc1(x.permute(0, 2, 1))))


class DeepONet(nn.Module):
    def __init__(self, n_sensors, depth, width):
        super().__init__()

        def mlp(n_in):  # depth - 1 tanh layers and a linear output layer, all of size width
            dims = [n_in] + [width] * depth
            hidden = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(depth - 1)])
            out = nn.Linear(width, width)
            for layer in list(hidden) + [out]:
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
            return hidden, out

        self.Bh, self.Bo = mlp(n_sensors)
        self.Th, self.To = mlp(1)
        self.half = width // 2

    @staticmethod
    def _run(hidden, out, x):
        for layer in hidden:
            x = torch.tanh(layer(x))
        return out(x)

    def forward(self, u, t, paired):
        """u: [B, n_sensors] gdot at the sensors; t: [T, 1] times [s].

        paired=False: every input with every time -> [B, T, 2].
        paired=True: B = T, the i-th input with the i-th time -> [B, 2] (training on points).
        """
        b = self._run(self.Bh, self.Bo, u)
        tr = self._run(self.Th, self.To, t)
        p = b * tr if paired else b[:, None, :] * tr[None, :, :]
        o1, o2 = p[..., :self.half].sum(-1), p[..., self.half:].sum(-1)
        tt = t[:, 0] if paired else t[None, :, 0]
        return torch.stack([o1 * tt + 1.0, o2 * tt], -1)


def build(variant):
    v = VARIANTS[variant]
    if v["family"] == "fno":
        return FNO1d(v["width"], v["modes"])
    return DeepONet(v["n_sensors"], v["depth"], v["width"])


def real_parameters(model):
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters() if p.requires_grad)


def sensor_index(n_sensors, res):
    """Indices of n_sensors equally spaced points of the res-point time grid."""
    return torch.linspace(0, res - 1, n_sensors).round().long()


def batch_relative_l2(pred, target):
    """Ref. 1 FNO loss: one relative L2 norm over the whole batch (all samples, times, channels)."""
    return torch.norm(pred - target) / torch.norm(target)


class Predictor:
    """Loads a baseline checkpoint written by train.py and maps gdot [n, res, 1] to
    [lambda, sigma12] [n, res, 2] in physical units (NumPy in, NumPy out)."""

    def __init__(self, path, device="cpu"):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.ckpt, self.variant, self.device = ckpt, ckpt["variant"], device
        self.model = build(self.variant).to(device).eval()
        self.model.load_state_dict(ckpt["state_dict"])
        self.t = torch.tensor(ckpt["t"], dtype=torch.float32, device=device).reshape(-1, 1)
        self.norm = {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in ckpt["normalization"].items()}
        if VARIANTS[self.variant]["family"] == "deeponet":
            self.sensors = sensor_index(VARIANTS[self.variant]["n_sensors"], len(self.t)).to(device)

    def prepare(self, u):
        """Model input on the device: standardized [gdot, t] (FNO) or gdot at the sensors (DeepONet)."""
        u = torch.tensor(np.asarray(u, dtype=np.float32), device=self.device)
        if hasattr(self, "sensors"):
            return u[:, self.sensors, 0]
        x = torch.cat([u, self.t[None].expand(len(u), -1, -1)], -1)
        return (x - self.norm["x_mean"]) / self.norm["x_std"]

    def forward(self, x):
        with torch.no_grad():
            if hasattr(self, "sensors"):
                return self.model(x, self.t, paired=False)
            return self.model(x) * self.norm["y_std"] + self.norm["y_mean"]

    def __call__(self, u):
        return self.forward(self.prepare(u)).cpu().numpy()


def lr_steps(epochs, n_fit, batch, ref1_schedule):
    """Length of the cosine learning-rate schedule. Ref. 1 uses epochs * floor(n_fit / batch);
    the loop also steps on the last partial batch, so for n_fit = 225 the schedule passes its
    minimum after 92 % of training and the rate rises slightly again (kept for fno_ref1)."""
    per_epoch = n_fit // batch if ref1_schedule else math.ceil(n_fit / batch)
    return epochs * per_epoch
