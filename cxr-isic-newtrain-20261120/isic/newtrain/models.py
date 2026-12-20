"""The six new cells of the ISIC new training (PI FINAL 20261120-1655 items 11, 25, 26).

``GridHeadG(g)`` (cells ``*_grid2``, ``*_grid8``)
    The frozen ``GridBottleneckHead`` of ``src/cxr_audit/models/heads.py`` with the grid size as a parameter: the
    16 x 16 last-stage map (512-pixel canvas) -> ``Conv2d(C, 32, 1, bias=False)`` -> ``BatchNorm2d(32)`` -> ReLU ->
    ``F.avg_pool2d(kernel_size=16 // g, stride=16 // g)`` (exact, deterministic; never adaptive) -> A = flatten in
    (channel, row, column) order (32 g^2 values) -> ``Linear(32 g^2, H)``. The modules are created in the same order
    as the frozen head, so with g = 4 and the same RNG state it is the frozen head exactly (tested). The logit of head
    h decomposes exactly over the g x g cells: ``logit_h = bias_h + sum_{r,c} contrib[h, r, c]`` with
    ``contrib[h, r, c] = sum_k W[h, k g^2 + r g + c] A[k, r, c]``.

``CBMHead`` (cells ``*_cbm``), joint concept-bottleneck model
    A = the main study's GAP latent (the global mean of the last-stage map; for ConvNeXt-T followed by the pretrained
    ``classifier[0]`` LayerNorm2d, exactly as the frozen ``GAPHead``) -> ``Linear(C, 4)`` = the 4 pattern-presence
    LOGITS c (pigment network, negative network, streaks, milia-like cysts) -> ``Linear(4, H)`` = the melanoma
    (head 0) and seborrheic keratosis logits. The task heads take the concept logits, so
    ``logit_h = bias_h + sum_c W[h, c] c_c`` exactly (per-concept contributions, tested).

The trunks are the frozen ``backbones.build_backbone`` with the factory's defaults (hash-verified ImageNet weights;
ResNet-50 in the factory's deterministic execution form). Nothing in ``src/`` or ``isic/isic2017`` is changed.
Exploratory, post hoc.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from cxr_audit.models import backbones as BB

GRID_CHANNELS = 32
MAP_SIZE = 16                       # the last-stage map of a 512-pixel canvas (both backbones)
GRID_SIZES = (2, 4, 8)              # 4 only for the faithfulness test against the frozen head
N_CONCEPTS = 4


@dataclass(frozen=True)
class NewCellSpec:
    cell_id: str
    backbone: str
    kind: str                       # "grid" or "cbm"
    grid: int | None                # g for a grid cell, None for the CBM


NEW_CELLS: dict[str, NewCellSpec] = {
    "cnxt_grid2": NewCellSpec("cnxt_grid2", "convnext_tiny", "grid", 2),
    "cnxt_grid8": NewCellSpec("cnxt_grid8", "convnext_tiny", "grid", 8),
    "rn50_grid2": NewCellSpec("rn50_grid2", "resnet50", "grid", 2),
    "rn50_grid8": NewCellSpec("rn50_grid8", "resnet50", "grid", 8),
    "cnxt_cbm": NewCellSpec("cnxt_cbm", "convnext_tiny", "cbm", None),
    "rn50_cbm": NewCellSpec("rn50_cbm", "resnet50", "cbm", None),
}
NEW_CELL_IDS = tuple(NEW_CELLS)
# The main study's cells each new cell is compared with (same backbone, same seed; read-only).
COMPARATORS: dict[str, dict[str, str]] = {"convnext_tiny": {"grid4": "cnxt_grid", "gap": "cnxt_gap"},
                                          "resnet50": {"grid4": "rn50_grid", "gap": "rn50_gap"}}


class GridHeadG(nn.Module):
    def __init__(self, in_channels: int, n_heads: int, g: int, channels: int = GRID_CHANNELS) -> None:
        super().__init__()
        if g not in GRID_SIZES:
            raise ValueError(f"grid size {g} is not one of {GRID_SIZES}")
        self.in_channels, self.channels, self.g = in_channels, channels, g
        self.conv = nn.Conv2d(in_channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=False)
        self.linear = nn.Linear(channels * g * g, n_heads)

    @property
    def a_dim(self) -> int:
        return self.channels * self.g * self.g

    def grid(self, fmap: torch.Tensor) -> torch.Tensor:
        """(N, 32, g, g): the exact g x g average of the post-ReLU 32-channel projection of a 16 x 16 map."""
        if fmap.dim() != 4 or tuple(fmap.shape[-2:]) != (MAP_SIZE, MAP_SIZE):
            raise ValueError(f"the grid head needs an (N, C, 16, 16) last-stage map; got {tuple(fmap.shape)}")
        z = self.relu(self.bn(self.conv(fmap)))
        k = MAP_SIZE // self.g
        return F.avg_pool2d(z, kernel_size=k, stride=k)

    def latent(self, fmap: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.grid(fmap), 1)

    def logits_from_latent(self, a: torch.Tensor) -> torch.Tensor:
        return self.linear(a)

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        return self.linear(self.latent(fmap))

    def contributions_from_latent(self, a: torch.Tensor) -> torch.Tensor:
        """Exact per-cell contributions (N, H, g, g); ``.sum((-2, -1)) + linear.bias`` equals the logits."""
        n, g = a.shape[0], self.g
        grid_a = a.reshape(n, 1, self.channels, g, g)
        weight = self.linear.weight.reshape(1, -1, self.channels, g, g)
        return (weight * grid_a).sum(dim=2)


class CBMHead(nn.Module):
    def __init__(self, in_channels: int, n_heads: int, n_concepts: int = N_CONCEPTS,
                 norm: nn.Module | None = None) -> None:
        super().__init__()
        self.in_channels, self.n_concepts = in_channels, n_concepts
        self.norm = norm
        self.concept = nn.Linear(in_channels, n_concepts)
        self.linear = nn.Linear(n_concepts, n_heads)

    @property
    def a_dim(self) -> int:
        return self.in_channels

    def latent(self, fmap: torch.Tensor) -> torch.Tensor:
        """A: (N, C), exactly the frozen GAPHead's latent."""
        pooled = fmap.mean(dim=(2, 3), keepdim=True)
        if self.norm is not None:
            pooled = self.norm(pooled)
        return torch.flatten(pooled, 1)

    def concepts(self, a: torch.Tensor) -> torch.Tensor:
        return self.concept(a)

    def logits_from_latent(self, a: torch.Tensor) -> torch.Tensor:
        return self.linear(self.concept(a))

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        return self.logits_from_latent(self.latent(fmap))

    def concept_contributions(self, a: torch.Tensor) -> torch.Tensor:
        """Exact per-concept contributions (N, H, 4); ``.sum(-1) + linear.bias`` equals the logits."""
        return self.linear.weight.unsqueeze(0) * self.concept(a).unsqueeze(1)


class NewCell(nn.Module):
    """Trunk -> head -> logits, with the interface the frozen ISIC helpers use (``train.predict``, ``reinit_``,
    ``last_stage``, ``attribution_maps``): ``forward`` returns (logits, A) and ``cell`` is the cell itself."""

    def __init__(self, spec: NewCellSpec, trunk: nn.Module, head: nn.Module, weights_sha256: str | None) -> None:
        super().__init__()
        self.spec, self.trunk, self.head, self.weights_sha256 = spec, trunk, head, weights_sha256

    @property
    def cell(self) -> NewCell:
        return self

    @property
    def cell_id(self) -> str:
        return self.spec.cell_id

    @property
    def a_dim(self) -> int:
        return self.head.a_dim

    @property
    def is_grid(self) -> bool:
        return self.spec.kind == "grid"

    @property
    def is_cbm(self) -> bool:
        return self.spec.kind == "cbm"

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)

    def logits_from_map(self, fmap: torch.Tensor) -> torch.Tensor:
        return self.head.logits_from_latent(self.head.latent(fmap))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.head.latent(self.trunk(x))
        return self.head.logits_from_latent(a), a

    def forward_all(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """(task logits, A, concept logits or None)."""
        a = self.head.latent(self.trunk(x))
        if self.is_cbm:
            c = self.head.concepts(a)
            return self.head.linear(c), a, c
        return self.head.logits_from_latent(a), a, None

    def contributions_from_map(self, fmap: torch.Tensor) -> torch.Tensor:
        if not self.is_grid:
            raise TypeError(f"{self.cell_id}: exact grid attribution needs a grid cell")
        return self.head.contributions_from_latent(self.head.latent(fmap))


def make_backbone(name: str, weights_path, weights_sha256: str, stochastic_depth_prob: float = 0.1) -> BB.Backbone:
    """The frozen trunk builder with the factory's defaults (tests replace this function by a tiny trunk)."""
    return BB.build_backbone(name, weights_path, weights_sha256, execution_form=BB.RESNET_SUBSAMPLE_FORM,
                             stochastic_depth_prob=stochastic_depth_prob)


def build_new_cell(cell_id: str, n_heads: int, weights_path: str | Path, weights_sha256: str,
                   stochastic_depth_prob: float = 0.1) -> NewCell:
    """ImageNet initialisation from the hash-pinned weight file (``build_backbone`` verifies its SHA-256), then the
    new head, created after the trunk as in the frozen factory."""
    if cell_id not in NEW_CELLS:
        raise KeyError(f"unknown new cell {cell_id!r}; expected one of {NEW_CELL_IDS}")
    if not weights_sha256:
        raise ValueError("an ImageNet weight file needs its pinned SHA-256")
    spec = NEW_CELLS[cell_id]
    bb = make_backbone(spec.backbone, weights_path, weights_sha256, stochastic_depth_prob)
    if spec.kind == "grid":
        head: nn.Module = GridHeadG(bb.out_channels, n_heads, spec.grid)
    else:
        head = CBMHead(bb.out_channels, n_heads, N_CONCEPTS, norm=bb.pre_head_norm)
    return NewCell(spec, bb.trunk, head, bb.weights_sha256)
