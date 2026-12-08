"""RheOFormer encoders and decoders.

Rheometric flows (1D, input and output are time series)
    Encoder1D           : embeds [inputs(t), t] and applies Fourier-type self-attention
    PointWiseDecoder1D  : cross-attention from query times to the encoded inputs,
                          then a residual feed-forward propagator

Canonical flows (2D, irregular meshes, autoregressive in latent space)
    IrregSTEncoder2D    : collapses the input window [b, tw, n, 7] into one token per
                          node and applies Galerkin-type self-attention
    IrregSTDecoder2D    : cross-attention from mesh nodes to the latent field, then
                          the latent time-marching propagator z_{t+1} = z_t + N(z_t)
"""

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange
from torch.nn.init import orthogonal_

from .layers import (CrossFormer, GaussianFourierFeatureTransform, LinearAttention,
                     TransformerCatNoCls)


# ---------------------------------------------------------------------------
# Rheometric flows (1D)
# ---------------------------------------------------------------------------

class Encoder1D(nn.Module):
    def __init__(self, input_channels, in_emb_dim, out_seq_emb_dim, depth, res):
        super().__init__()
        # The last embedding channel is the time coordinate itself.
        self.to_embedding = nn.Sequential(nn.Linear(input_channels, in_emb_dim - 1, bias=False))
        self.transformer = TransformerCatNoCls(
            in_emb_dim, depth, heads=1, dim_head=in_emb_dim, mlp_dim=in_emb_dim,
            attn_type="fourier", use_ln=False,
            scale=[8.0] + [4.0] * 2 + [1.0] * (depth - 3),
            pos_dim=1, min_freq=1 / res)
        self.project_to_latent = nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False)

    def forward(self, x, input_pos):
        """x: [b, t, input_channels] (inputs and t), input_pos: [b, t, 1] -> [b, t, latent]."""
        x = self.to_embedding(x)
        x = torch.cat((x, input_pos), dim=-1)
        x = self.transformer(x, input_pos)
        return self.project_to_latent(x)


class PointWiseDecoder1D(nn.Module):
    def __init__(self, latent_channels, out_channels, decoding_depth, scale, res):
        super().__init__()
        c = latent_channels
        self.coordinate_projection = nn.Sequential(
            GaussianFourierFeatureTransform(1, c, scale=scale),
            nn.GELU(),
            nn.Linear(c * 2, c, bias=False),
        )
        self.decoding_transformer = CrossFormer(
            c, "fourier", heads=8, dim_head=c, mlp_dim=c,
            scale=1, pos_dim=1, min_freq=1 / res)
        self.propagator = nn.ModuleList([
            nn.Sequential(
                nn.Linear(c, c, bias=False), nn.GELU(),
                nn.Linear(c, c, bias=False), nn.GELU(),
                nn.Linear(c, c, bias=False))
            for _ in range(decoding_depth)])
        self._init_propagator()
        self.to_out = nn.Sequential(
            nn.Linear(c, c // 2, bias=False), nn.GELU(),
            nn.Linear(c // 2, out_channels, bias=True))

    def _init_propagator(self):
        for block in self.propagator:
            for layer in block:
                for param in layer.parameters():
                    if param.ndim > 1:
                        n = param.size(-1)
                        orthogonal_(param[:n], gain=1 / n)
                        param.data[:n] += 1 / n * torch.diag(torch.ones(n, dtype=torch.float32))

    def forward(self, z, query_pos, input_pos):
        """z: [b, t_in, latent], query_pos: [b, t_out, 1] -> [b, t_out, out_channels]."""
        x = self.coordinate_projection(query_pos)
        z = self.decoding_transformer(x, z, query_pos, input_pos)
        for layer in self.propagator:
            z = z + layer(z)
        return self.to_out(z)


# ---------------------------------------------------------------------------
# Canonical flows (2D)
# ---------------------------------------------------------------------------

class IrregSTEncoder2D(nn.Module):
    def __init__(self, input_channels, time_window, in_emb_dim, out_channels, heads, depth,
                 res, emb_dropout=0.0):
        super().__init__()
        self.to_embedding = nn.Sequential(
            Rearrange("b t n c -> b c t n"),
            nn.Conv2d(input_channels, in_emb_dim, kernel_size=(time_window, 1),
                      stride=(time_window, 1), bias=False),
            nn.GELU(),
            nn.Conv2d(in_emb_dim, in_emb_dim, kernel_size=(1, 1), bias=False),
            Rearrange("b c 1 n -> b n c"),
        )
        self.dropout = nn.Dropout(emb_dropout)
        scale = ([32, 16, 8, 8] + [1] * (depth - 4)) if depth > 4 else ([32] + [16] * (depth - 2) + [1])
        self.s_transformer = TransformerCatNoCls(
            in_emb_dim, depth, heads, in_emb_dim, in_emb_dim, "galerkin", use_ln=True,
            scale=scale, pos_dim=2, min_freq=1 / res)
        self.ln = nn.LayerNorm(in_emb_dim)
        self.to_out = nn.Sequential(
            nn.Linear(in_emb_dim, in_emb_dim, bias=False),
            nn.ReLU(),
            nn.Linear(in_emb_dim, out_channels, bias=False),
        )

    def forward(self, x, input_pos):
        """x: [b, tw, n, c_in], input_pos: [b, n, 2] -> latent [b, n, out_channels]."""
        x = self.to_embedding(x)
        x_skip = x
        x = self.s_transformer(self.dropout(x), input_pos)
        return self.to_out(self.ln(x + x_skip))


class IrregSTDecoder2D(nn.Module):
    def __init__(self, latent_channels, out_channels, res, scale, dropout):
        super().__init__()
        c = latent_channels
        self.coordinate_projection = nn.Sequential(
            GaussianFourierFeatureTransform(2, c // 2, scale=scale),
            nn.Linear(c, c, bias=False),
            nn.GELU(),
            nn.Linear(c, c, bias=False),
        )
        self.input_dropout = nn.Dropout(dropout)
        self.decoding_transformer = CrossFormer(
            c, "galerkin", heads=4, dim_head=c, mlp_dim=c,
            scale=32.0, pos_dim=2, min_freq=1 / res)
        self.mix_layer = LinearAttention(c, "galerkin", heads=1, dim_head=c,
                                         scale=32, pos_dim=2, min_freq=1 / res)
        self.expand_layer = nn.Linear(c, c * 2, bias=False)
        self.propagator = nn.ModuleList([
            nn.ModuleList([
                nn.LayerNorm(c * 2),
                nn.Sequential(
                    nn.Linear(c * 2 + 2, c * 2, bias=False), nn.GELU(),
                    nn.Linear(c * 2, c * 2, bias=False), nn.GELU(),
                    nn.Linear(c * 2, c * 2, bias=False), nn.GELU(),
                    nn.Linear(c * 2, c * 2, bias=False)),
            ])
        ])
        self.out_norm = nn.LayerNorm(c * 2)
        self.to_out = nn.Sequential(
            nn.Linear(c * 2, c * 2, bias=False), nn.ReLU(inplace=True),
            nn.Linear(c * 2, c, bias=False), nn.ReLU(inplace=True),
            nn.Linear(c, out_channels, bias=True))

    def forward(self, z, propagate_pos, forward_steps, input_pos):
        """Roll out forward_steps frames: returns [b, forward_steps, n, out_channels]."""
        x = self.coordinate_projection(propagate_pos)
        z = self.decoding_transformer(x, self.input_dropout(z), propagate_pos, input_pos)
        z = self.mix_layer(z, propagate_pos) + z
        z = self.expand_layer(z)
        history = []
        for _ in range(forward_steps):
            for norm_fn, ffn in self.propagator:
                z = ffn(torch.cat((norm_fn(z), propagate_pos), dim=-1)) + z
            history.append(self.to_out(self.out_norm(z)))
        return torch.stack(history, dim=1)


# ---------------------------------------------------------------------------
# Construction from a config dictionary (the `model:` section of configs/*.yaml)
# ---------------------------------------------------------------------------

def build_rheometric_model(model_cfg, res):
    encoder = Encoder1D(
        input_channels=model_cfg["input_channels"],
        in_emb_dim=model_cfg["in_emb_dim"],
        out_seq_emb_dim=model_cfg["out_seq_emb_dim"],
        depth=model_cfg["encoder_depth"],
        res=res)
    decoder = PointWiseDecoder1D(
        latent_channels=model_cfg["out_seq_emb_dim"],
        out_channels=model_cfg["out_channels"],
        decoding_depth=model_cfg["decoder_depth"],
        scale=model_cfg["decoder_scale"],
        res=res)
    return encoder, decoder


def build_flow2d_model(model_cfg, tw):
    encoder = IrregSTEncoder2D(
        input_channels=model_cfg["input_channels"],
        time_window=tw,
        in_emb_dim=model_cfg["emb_dim"],
        out_channels=model_cfg["emb_dim"],
        heads=model_cfg["heads"],
        depth=model_cfg["depth"],
        res=model_cfg["res"],
        emb_dropout=model_cfg["emb_dropout"])
    decoder = IrregSTDecoder2D(
        latent_channels=model_cfg["emb_dim"],
        out_channels=model_cfg["out_channels"],
        res=model_cfg["res"],
        scale=model_cfg["fourier_scale"],
        dropout=model_cfg["dropout"])
    return encoder, decoder


def count_parameters(*modules):
    return sum(p.numel() for m in modules for p in m.parameters() if p.requires_grad)
