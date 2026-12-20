"""The four v4 cells: a 2 x 2 factorial of backbone {ResNet-50, ConvNeXt-Tiny} x bottleneck {GAP, grid}
(ADR-0004 decision 3; ``configs/v4/models.yaml``), plus the v3 reference cell ``rn50_gap_v3ref`` (decision 22), the
literal 3.0.0 encoder with ImageNet-only initialization, which stays outside the factorial.

``build_cell(cell_id, n_heads, weights_path=None)`` returns an :class:`AuditCell` whose ``forward`` gives logits
and whose ``latent`` gives the matrix-A row. Logits are computed only as ``head.linear(latent)``: there is no
path from the trunk to the logits that bypasses A. Each cell has its own A, T, thresholds and rulebook; latents
are never pooled across cells.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from torch import nn

from cxr_audit.models.backbones import RESNET_SUBSAMPLE_FORM, build_backbone
from cxr_audit.models.heads import GAPHead, GridBottleneckHead


@dataclass(frozen=True)
class CellSpec:
    cell_id: str
    backbone: str
    bottleneck: str
    a_dim: int
    role: str
    init: str = "chexpert_pretrained"


CELLS: dict[str, CellSpec] = {
    "cnxt_grid": CellSpec("cnxt_grid", "convnext_tiny", "grid", 512, "primary"),
    "cnxt_gap": CellSpec("cnxt_gap", "convnext_tiny", "gap", 768, "bottleneck_contrast"),
    "rn50_grid": CellSpec("rn50_grid", "resnet50", "grid", 512, "backbone_contrast"),
    "rn50_gap": CellSpec("rn50_gap", "resnet50", "gap", 2048, "v3_comparator"),
}
CELL_IDS = tuple(CELLS)
PRIMARY_CELL = "cnxt_grid"
# The literal 3.0.0 encoder (ADR-0004 decision 22): outside the factorial, the hypotheses and the audits.
REFERENCE_CELLS: dict[str, CellSpec] = {
    "rn50_gap_v3ref": CellSpec("rn50_gap_v3ref", "resnet50", "gap", 2048, "v3_reference", init="imagenet_only"),
}
ALL_CELLS: dict[str, CellSpec] = {**CELLS, **REFERENCE_CELLS}


class AuditCell(nn.Module):
    """Trunk -> bottleneck (A) -> ``Linear`` -> logits."""

    def __init__(self, spec: CellSpec, trunk: nn.Module, head: GAPHead | GridBottleneckHead,
                 weights_sha256: str | None = None) -> None:
        super().__init__()
        self.spec = spec
        self.trunk = trunk
        self.head = head
        self.weights_sha256 = weights_sha256
        if head.a_dim != spec.a_dim:
            raise ValueError(f"{spec.cell_id}: head gives A of dimension {head.a_dim}, expected {spec.a_dim}")

    @property
    def cell_id(self) -> str:
        return self.spec.cell_id

    @property
    def a_dim(self) -> int:
        return self.spec.a_dim

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """Last-stage map (the Grad-CAM layer)."""

        return self.trunk(x)

    def latent(self, x: torch.Tensor) -> torch.Tensor:
        return self.head.latent(self.trunk(x))

    def logits_from_latent(self, a: torch.Tensor) -> torch.Tensor:
        return self.head.linear(a)

    def logits_from_map(self, fmap: torch.Tensor) -> torch.Tensor:
        return self.head.linear(self.head.latent(fmap))

    def latent_and_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.latent(x)
        return a, self.head.linear(a)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.latent_and_logits(x)[1]

    def cell_contributions(self, x: torch.Tensor) -> torch.Tensor:
        """Exact per-cell logit contributions (N, H, 4, 4); grid cells only."""

        if not isinstance(self.head, GridBottleneckHead):
            raise TypeError(f"{self.cell_id} has a GAP bottleneck; exact grid attribution needs a grid cell")
        return self.head.contributions_from_latent(self.latent(x))


def expected_weights_sha256(backbone: str) -> str:
    """Pinned ImageNet weight hash of ``backbone`` from ``configs/v4/models.yaml``."""

    from cxr_audit.config import load_v4

    digest = load_v4("models")["backbones"][backbone]["sha256"]
    if not digest:
        raise ValueError(f"configs/v4/models.yaml backbones.{backbone}.sha256 is not set")
    return str(digest)


def build_cell(cell_id: str, n_heads: int, weights_path: str | os.PathLike[str] | None = None, *,
               weights_sha256: str | None = None, execution_form: str | None = RESNET_SUBSAMPLE_FORM,
               stochastic_depth_prob: float = 0.1) -> AuditCell:
    """Build one cell. ``weights_path`` (ImageNet initialisation) is verified against ``weights_sha256`` or, when
    that is omitted, the pinned hash in ``configs/v4/models.yaml``; ``None`` gives random initialisation."""

    if cell_id not in ALL_CELLS:
        raise KeyError(f"unknown cell {cell_id!r}; expected one of {tuple(ALL_CELLS)}")
    if n_heads < 1:
        raise ValueError("n_heads must be at least 1")
    spec = ALL_CELLS[cell_id]
    if weights_path is not None and weights_sha256 is None:
        weights_sha256 = expected_weights_sha256(spec.backbone)
    bb = build_backbone(spec.backbone, weights_path, weights_sha256, execution_form=execution_form,
                        stochastic_depth_prob=stochastic_depth_prob)
    if spec.bottleneck == "grid":
        head: GAPHead | GridBottleneckHead = GridBottleneckHead(bb.out_channels, n_heads)
    else:
        head = GAPHead(bb.out_channels, n_heads, norm=bb.pre_head_norm)
    return AuditCell(spec, bb.trunk, head, bb.weights_sha256)
