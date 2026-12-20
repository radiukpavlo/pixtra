"""Bottlenecks and linear heads of the v4 cells (ADR-0004 decisions 3-4).

``GAPHead`` (cells ``*_gap``)
    A = global average of the last-stage map (ResNet-50: the post-ReLU ``layer4`` map, 2048 values; ConvNeXt-T:
    the global average followed by the pretrained ``classifier[0]`` LayerNorm2d, 768 values). The mean is taken
    with ``Tensor.mean`` over (H, W); its backward is deterministic on CUDA.

``GridBottleneckHead`` (cells ``*_grid``), exactly per decision 4
    map (C x 16 x 16) -> ``Conv2d(C, 32, 1, bias=False)`` -> ``BatchNorm2d(32)`` -> ``ReLU`` ->
    ``F.avg_pool2d(kernel_size=4, stride=4)`` (an exact, deterministic 4 x 4 grid; ``adaptive_avg_pool2d`` is never
    used) -> flatten in (channel, row, column) order -> A (512) -> ``Linear(512, H)``. Row 0 is the top of the
    512-pixel letterboxed canvas, column 0 its left edge (the image frame of the box-geometry targets).

Both heads map the trunk output to logits only through A and one ``Linear`` layer: no bypass, skip or second path.
For the grid head the logit of head h decomposes exactly into 16 per-cell contributions,
``logit_h = bias_h + sum_{r,c} contrib[h, r, c]`` with ``contrib[h, r, c] = sum_k W[h, k*16 + r*4 + c] * A[k, r, c]``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

GRID_CHANNELS = 32
GRID_SIZE = 4
GRID_MAP_SIZE = 16
GRID_POOL = GRID_MAP_SIZE // GRID_SIZE


class GAPHead(nn.Module):
    def __init__(self, in_channels: int, n_heads: int, norm: nn.Module | None = None) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.norm = norm
        self.linear = nn.Linear(in_channels, n_heads)

    @property
    def a_dim(self) -> int:
        return self.in_channels

    def latent(self, fmap: torch.Tensor) -> torch.Tensor:
        """A: (N, C) global average (then the pretrained LayerNorm2d for ConvNeXt)."""

        pooled = fmap.mean(dim=(2, 3), keepdim=True)
        if self.norm is not None:
            pooled = self.norm(pooled)
        return torch.flatten(pooled, 1)

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        return self.linear(self.latent(fmap))


class GridBottleneckHead(nn.Module):
    def __init__(self, in_channels: int, n_heads: int, channels: int = GRID_CHANNELS) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.conv = nn.Conv2d(in_channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=False)
        self.linear = nn.Linear(channels * GRID_SIZE * GRID_SIZE, n_heads)

    @property
    def a_dim(self) -> int:
        return self.channels * GRID_SIZE * GRID_SIZE

    def grid(self, fmap: torch.Tensor) -> torch.Tensor:
        """(N, 32, 4, 4): the exact 4 x 4 average of the post-ReLU 32-channel projection of a 16 x 16 map."""

        if fmap.dim() != 4 or tuple(fmap.shape[-2:]) != (GRID_MAP_SIZE, GRID_MAP_SIZE):
            raise ValueError(f"the grid bottleneck needs an (N, C, 16, 16) last-stage map (a 512-pixel canvas); "
                             f"got {tuple(fmap.shape)}")
        z = self.relu(self.bn(self.conv(fmap)))
        return F.avg_pool2d(z, kernel_size=GRID_POOL, stride=GRID_POOL)

    def latent(self, fmap: torch.Tensor) -> torch.Tensor:
        """A: (N, 512), flattened in (channel, row, column) order."""

        return torch.flatten(self.grid(fmap), 1)

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        return self.linear(self.latent(fmap))

    def contributions_from_latent(self, a: torch.Tensor) -> torch.Tensor:
        """Exact per-cell logit contributions (N, H, 4, 4); ``.sum((-2, -1)) + linear.bias`` equals the logits."""

        n = a.shape[0]
        grid_a = a.reshape(n, 1, self.channels, GRID_SIZE, GRID_SIZE)
        weight = self.linear.weight.reshape(1, -1, self.channels, GRID_SIZE, GRID_SIZE)
        return (weight * grid_a).sum(dim=2)

    def cell_contributions(self, fmap: torch.Tensor) -> torch.Tensor:
        return self.contributions_from_latent(self.latent(fmap))
