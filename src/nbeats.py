"""Node embedding layer -- Eq.(4) of the paper.

    H^* = NodeEmb(X^*_{0:t}),   * in {R, M, E}

Section 4.1.3 transforms a time-domain series into **trend** and **seasonality**
components and, following the practice of N-Beats [30], uses low-order polynomials and
Fourier series as the basis functions.

The implementation keeps the doubly-residual stacking of N-Beats: every block predicts a
backcast that is subtracted from the running residual, so later blocks model what earlier
ones could not. Instead of a forecast, the basis coefficients (``theta``) of each block are
collected and projected into the node embedding, which is what Eq.(4) requires.
"""

import math

import torch
import torch.nn as nn


class _BasisBlock(nn.Module):
    """A single N-Beats block: FC stack -> theta -> basis expansion -> backcast."""

    def __init__(self, backcast_length, theta_dim, hidden_dim, num_layers=4, dropout=0.0):
        super().__init__()
        layers = []
        in_dim = backcast_length
        for _ in range(num_layers):
            layers += [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
            if dropout:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        self.stack = nn.Sequential(*layers)
        self.theta = nn.Linear(hidden_dim, theta_dim, bias=False)

    def forward(self, x):
        theta = self.theta(self.stack(x))
        backcast = theta @ self.basis
        return backcast, theta


class TrendBlock(_BasisBlock):
    """Low-order polynomial basis: ``t^0, t^1, ..., t^{p-1}``."""

    def __init__(self, backcast_length, degree=3, hidden_dim=64, **kwargs):
        super().__init__(backcast_length, degree, hidden_dim, **kwargs)
        t = torch.linspace(0.0, 1.0, backcast_length)
        basis = torch.stack([t ** i for i in range(degree)], dim=0)
        self.register_buffer('basis', basis, persistent=False)


class SeasonalityBlock(_BasisBlock):
    """Fourier basis: harmonics ``cos(2 pi i t)`` and ``sin(2 pi i t)``.

    Both cosine and sine harmonics are required for a complete Fourier series; using the
    cosine family twice would halve the expressiveness of the seasonal component.
    """

    def __init__(self, backcast_length, num_harmonics=8, hidden_dim=64, **kwargs):
        theta_dim = 2 * num_harmonics
        super().__init__(backcast_length, theta_dim, hidden_dim, **kwargs)
        t = torch.linspace(0.0, 1.0, backcast_length)
        i = torch.arange(num_harmonics, dtype=torch.float).unsqueeze(1)
        angle = 2.0 * math.pi * i * t.unsqueeze(0)
        basis = torch.cat([torch.cos(angle), torch.sin(angle)], dim=0)
        self.register_buffer('basis', basis, persistent=False)


class GenericBlock(_BasisBlock):
    """Learnable basis that absorbs whatever the interpretable blocks leave behind."""

    def __init__(self, backcast_length, theta_dim=16, hidden_dim=64, **kwargs):
        super().__init__(backcast_length, theta_dim, hidden_dim, **kwargs)
        self.basis = nn.Parameter(torch.randn(theta_dim, backcast_length) * 0.02)


class NodeEmbedding(nn.Module):
    """Eq.(4): turn the per-event time series into node embeddings.

    Args:
        backcast_length: length of the observed window ``t``.
        out_dim: dimension of the node embedding (Appendix C uses 64).
        degree / num_harmonics: order of the polynomial and Fourier bases.
    Shapes:
        input[B, N, T]  (or [N, T])
        output [B, N, out_dim]
    """

    def __init__(self, backcast_length, out_dim=64, hidden_dim=64, degree=3,
                 num_harmonics=8, generic_dim=16, dropout=0.0, use_generic=True):
        super().__init__()
        self.backcast_length = backcast_length
        self.out_dim = out_dim

        blocks = [
            TrendBlock(backcast_length, degree=degree, hidden_dim=hidden_dim, dropout=dropout),
            SeasonalityBlock(backcast_length, num_harmonics=num_harmonics,
                             hidden_dim=hidden_dim, dropout=dropout),
        ]
        if use_generic:
            blocks.append(GenericBlock(backcast_length, theta_dim=generic_dim,
                                       hidden_dim=hidden_dim, dropout=dropout))
        # A ModuleList registers the blocks as submodules, so state_dict() and .to() work.
        self.blocks = nn.ModuleList(blocks)

        theta_total = degree + 2 * num_harmonics + (generic_dim if use_generic else 0)
        self.project = nn.Sequential(
            nn.Linear(theta_total, out_dim), nn.LayerNorm(out_dim), nn.ReLU())

    def forward(self, x):
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(0)
        batch, nodes, length = x.shape
        if length != self.backcast_length:
            raise ValueError('Expected series of length {}, got {}'.format(
                self.backcast_length, length))

        residual = x.reshape(batch * nodes, length)
        thetas = []
        for block in self.blocks:
            backcast, theta = block(residual)
            residual = residual - backcast          # doubly-residual stacking
            thetas.append(theta)
        embedding = self.project(torch.cat(thetas, dim=-1))
        embedding = embedding.reshape(batch, nodes, self.out_dim)
        return embedding.squeeze(0) if squeeze else embedding
