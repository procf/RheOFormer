"""Building blocks of RheOFormer.

RheOFormer uses the OFormer architecture (Li, Meidani & Barati Farimani,
"Transformer for partial differential equations' operator learning", 2022):
softmax-free linear attention (Cao, "Choose a Transformer: Fourier or
Galerkin", 2021) with rotary position embeddings, a cross-attention decoder
and a latent time-marching propagator.

Only the variants used by the models in the paper are implemented here.
Module and parameter names follow the original OFormer code so that the
released checkpoints load without renaming.
"""

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange, repeat
from torch.nn.init import orthogonal_


class GeGELU(nn.Module):
    """Gated GELU: GELU(first half of channels) * second half."""

    def __init__(self):
        super().__init__()
        self.fn = nn.GELU()

    def forward(self, x):
        c = x.shape[-1]
        return self.fn(x[..., : c // 2]) * x[..., c // 2:]


class FeedForward(nn.Module):
    """Linear(dim -> 2*hidden) -> GeGELU -> Linear(hidden -> dim)."""

    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim * 2),
            GeGELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Rotary position embedding
# ---------------------------------------------------------------------------

class RotaryEmbedding(nn.Module):
    """Rotary position embedding for one coordinate axis."""

    def __init__(self, dim, min_freq=1 / 64, scale=1.0):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.min_freq = min_freq
        self.scale = scale
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, coordinates, device):
        t = coordinates.to(device).type_as(self.inv_freq)
        t = t * (self.scale / self.min_freq)
        freqs = torch.einsum("... i , j -> ... i j", t, self.inv_freq)
        return torch.cat((freqs, freqs), dim=-1)


def rotate_half(x):
    x = rearrange(x, "... (j d) -> ... j d", j=2)
    x1, x2 = x.unbind(dim=-2)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(t, freqs):
    return (t * freqs.cos()) + (rotate_half(t) * freqs.sin())


def apply_2d_rotary_pos_emb(t, freqs_x, freqs_y):
    """Rotate the first half of the features with x, the second half with y."""
    d = t.shape[-1]
    t_x, t_y = t[..., : d // 2], t[..., d // 2:]
    return torch.cat((apply_rotary_pos_emb(t_x, freqs_x),
                      apply_rotary_pos_emb(t_y, freqs_y)), dim=-1)


def _rotary_frequencies(emb_module, pos, device, heads, pos_dim):
    """Per-axis rotary frequencies, broadcast over heads: list of [b, h, n, d]."""
    return [repeat(emb_module(pos[..., i], device), "b n d -> b h n d", h=heads)
            for i in range(pos_dim)]


def _apply_rotary(t, freqs):
    if len(freqs) == 1:
        return apply_rotary_pos_emb(t, freqs[0])
    return apply_2d_rotary_pos_emb(t, freqs[0], freqs[1])


def _norm_wrt_domain(x, norm_fn):
    """Instance norm over the point dimension, separately for every head."""
    b = x.shape[0]
    return rearrange(norm_fn(rearrange(x, "b h n d -> (b h) n d")),
                     "(b h) n d -> b h n d", b=b)


def _init_block(param, rows, gain):
    """Orthogonal init of a [rows, in] block plus a scaled identity."""
    orthogonal_(param[rows], gain=gain)
    param.data[rows] += gain * torch.diag(torch.ones(param.size(-1), dtype=torch.float32))


# ---------------------------------------------------------------------------
# Linear (softmax-free) attention
# ---------------------------------------------------------------------------

class LinearAttention(nn.Module):
    """Self-attention z = Q (K^T V) / n with rotary position embedding.

    attn_type 'fourier'  : instance norm on Q and K (Eq. 1 of the paper)
    attn_type 'galerkin' : instance norm on K and V (Eq. 2 of the paper)
    pos_dim              : 1 (time, rheometric flows) or 2 (x, y, 2D flows)
    """

    def __init__(self, dim, attn_type, heads=8, dim_head=64, dropout=0.0,
                 scale=1.0, pos_dim=2, min_freq=1 / 64):
        super().__init__()
        assert attn_type in ("fourier", "galerkin")
        inner_dim = dim_head * heads
        self.attn_type = attn_type
        self.heads = heads
        self.dim_head = dim_head
        self.pos_dim = pos_dim

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        if attn_type == "galerkin":
            self.k_norm = nn.InstanceNorm1d(dim_head)
            self.v_norm = nn.InstanceNorm1d(dim_head)
        else:
            self.q_norm = nn.InstanceNorm1d(dim_head)
            self.k_norm = nn.InstanceNorm1d(dim_head)

        project_out = not (heads == 1 and dim_head == dim)
        self.to_out = (nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
                       if project_out else nn.Identity())

        self._init_params(gain=1.0 / dim_head)
        self.emb_module = RotaryEmbedding(dim_head // pos_dim, min_freq=min_freq, scale=scale)

    def _init_params(self, gain):
        # Fourier type initialises the V block, Galerkin type the Q block.
        weight = self.to_qkv.weight
        for h in range(self.heads):
            first = (self.heads * 2 + h) if self.attn_type == "fourier" else h
            _init_block(weight, slice(first * self.dim_head, (first + 1) * self.dim_head), gain)

    def forward(self, x, pos):
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads),
                      self.to_qkv(x).chunk(3, dim=-1))
        if self.attn_type == "galerkin":
            k = _norm_wrt_domain(k, self.k_norm)
            v = _norm_wrt_domain(v, self.v_norm)
        else:
            q = _norm_wrt_domain(q, self.q_norm)
            k = _norm_wrt_domain(k, self.k_norm)

        freqs = _rotary_frequencies(self.emb_module, pos, x.device, q.shape[1], self.pos_dim)
        q = _apply_rotary(q, freqs)
        k = _apply_rotary(k, freqs)

        out = torch.matmul(q, torch.matmul(k.transpose(-1, -2), v)) * (1.0 / q.shape[2])
        return self.to_out(rearrange(out, "b h n d -> b n (h d)"))


class CrossLinearAttention(nn.Module):
    """Cross-attention: queries from output points x, keys/values from latent z (Eq. 4)."""

    def __init__(self, dim, attn_type, heads=8, dim_head=64, dropout=0.0,
                 scale=1.0, pos_dim=2, min_freq=1 / 64):
        super().__init__()
        assert attn_type in ("fourier", "galerkin")
        inner_dim = dim_head * heads
        self.attn_type = attn_type
        self.heads = heads
        self.dim_head = dim_head
        self.pos_dim = pos_dim

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        if attn_type == "galerkin":
            self.k_norm = nn.InstanceNorm1d(dim_head)
            self.v_norm = nn.InstanceNorm1d(dim_head)
        else:
            self.q_norm = nn.InstanceNorm1d(dim_head)
            self.k_norm = nn.InstanceNorm1d(dim_head)

        project_out = not (heads == 1 and dim_head == dim)
        self.to_out = (nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
                       if project_out else nn.Identity())

        self._init_params(gain=1.0 / dim_head)
        self.emb_module = RotaryEmbedding(dim_head // pos_dim, min_freq=min_freq, scale=scale)

    def _init_params(self, gain):
        d = self.dim_head
        for h in range(self.heads):
            _init_block(self.to_kv.weight, slice(h * d, (h + 1) * d), gain)                              # K
            _init_block(self.to_kv.weight, slice((self.heads + h) * d, (self.heads + h + 1) * d), gain)  # V
        for h in range(self.heads):
            _init_block(self.to_q.weight, slice(h * d, (h + 1) * d), gain)                               # Q

    def forward(self, x, z, x_pos, z_pos):
        n2 = z.shape[1]
        q = rearrange(self.to_q(x), "b n (h d) -> b h n d", h=self.heads)
        k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads),
                   self.to_kv(z).chunk(2, dim=-1))
        if self.attn_type == "galerkin":
            k = _norm_wrt_domain(k, self.k_norm)
            v = _norm_wrt_domain(v, self.v_norm)
        else:
            q = _norm_wrt_domain(q, self.q_norm)
            k = _norm_wrt_domain(k, self.k_norm)

        q = _apply_rotary(q, _rotary_frequencies(self.emb_module, x_pos, x.device, q.shape[1], self.pos_dim))
        k = _apply_rotary(k, _rotary_frequencies(self.emb_module, z_pos, x.device, q.shape[1], self.pos_dim))

        out = torch.matmul(q, torch.matmul(k.transpose(-1, -2), v)) * (1.0 / n2)
        return self.to_out(rearrange(out, "b h n d -> b n (h d)"))


# ---------------------------------------------------------------------------
# Transformer blocks
# ---------------------------------------------------------------------------

class TransformerCatNoCls(nn.Module):
    """Stack of [linear attention + residual, feed-forward + residual] layers.

    With use_ln=True (2D encoder) x is layer-normalized before each sub-layer
    ("Add & Norm" in Fig. 1 of the paper).
    """

    def __init__(self, dim, depth, heads, dim_head, mlp_dim, attn_type, use_ln,
                 scale, pos_dim, min_freq):
        super().__init__()
        assert len(scale) == depth
        self.use_ln = use_ln
        self.layers = nn.ModuleList()
        for d in range(depth):
            attn = LinearAttention(dim, attn_type, heads=heads, dim_head=dim_head,
                                   scale=scale[d], pos_dim=pos_dim, min_freq=min_freq)
            ffn = FeedForward(dim, mlp_dim)
            if use_ln:
                self.layers.append(nn.ModuleList([nn.LayerNorm(dim), attn, nn.LayerNorm(dim), ffn]))
            else:
                self.layers.append(nn.ModuleList([attn, ffn]))

    def forward(self, x, pos):
        for layer in self.layers:
            if self.use_ln:
                # The normalized x is also the residual branch (as in the trained models).
                ln1, attn, ln2, ffn = layer
                x = ln1(x)
                x = attn(x, pos) + x
                x = ln2(x)
                x = ffn(x) + x
            else:
                attn, ffn = layer
                x = attn(x, pos) + x
                x = ffn(x) + x
        return x


class CrossFormer(nn.Module):
    """Cross-attention + residual, followed by feed-forward + residual."""

    def __init__(self, dim, attn_type, heads, dim_head, mlp_dim, scale, pos_dim, min_freq):
        super().__init__()
        self.cross_attn_module = CrossLinearAttention(
            dim, attn_type, heads=heads, dim_head=dim_head,
            scale=scale, pos_dim=pos_dim, min_freq=min_freq)
        self.ffn = FeedForward(dim, mlp_dim)

    def forward(self, x, z, x_pos, z_pos):
        x = self.cross_attn_module(x, z, x_pos, z_pos) + x
        return self.ffn(x) + x


class GaussianFourierFeatureTransform(nn.Module):
    """Random Fourier features gamma(Y) = [sin(2 pi Y B), cos(2 pi Y B)] (Eq. 3).

    B ~ N(0, scale^2) is fixed (not trained). Tancik et al., NeurIPS 2020.
    """

    def __init__(self, num_input_channels, mapping_size, scale):
        super().__init__()
        self._B = nn.Parameter(torch.randn((num_input_channels, mapping_size)) * scale,
                               requires_grad=False)

    def forward(self, x):
        b = x.shape[0]
        x = rearrange(x, "b n c -> (b n) c") @ self._B.to(x.device)
        x = 2 * np.pi * rearrange(x, "(b n) c -> b n c", b=b)
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
