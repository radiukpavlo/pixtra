"""Backbone trunks of the v4 cells (ADR-0004 decisions 3-4; ``configs/v4/models.yaml``).

* ResNet-50 (``ResNet50_Weights.IMAGENET1K_V2``): conv1 ... ``layer4``; 2048 x 16 x 16 at a 512-pixel canvas.
  By default the three 1x1 stride-2 downsample convolutions use the deterministic execution form of
  ``scripts/stress/deterministic_ops.py`` (stride-2 subsample, then a 1x1 stride-1 convolution with the same
  weights): the same map, ported unchanged (SPECIFICATION.md §8.1).
* ConvNeXt-Tiny (``ConvNeXt_Tiny_Weights.IMAGENET1K_V1``): ``features``; 768 x 16 x 16 at 512. The pretrained
  ``classifier[0]`` LayerNorm2d is returned separately for the GAP bottleneck of ``cnxt_gap``.

Weights are loaded only from a local file whose SHA-256 matches the pinned value; nothing is downloaded at run
time (torchvision builders are always called with ``weights=None``). ``weights_path=None`` gives a randomly
initialised trunk for tests and synthetic qualification.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torchvision
from torch import nn

from cxr_audit.provenance.hashing import sha256_file

RESNET_SUBSAMPLE_FORM = "subsample_then_conv1x1_stride1"


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    out_channels: int
    last_stage: str
    weights_enum: str
    weights_file: str


BACKBONES: dict[str, BackboneSpec] = {
    "resnet50": BackboneSpec("resnet50", 2048, "layer4", "ResNet50_Weights.IMAGENET1K_V2", "resnet50-11ad3fa6.pth"),
    "convnext_tiny": BackboneSpec("convnext_tiny", 768, "features", "ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
                                  "convnext_tiny-983f1562.pth"),
}


class WeightsHashMismatch(RuntimeError):
    """The weight file on disk is not the pinned file."""


def load_verified_state_dict(path: str | os.PathLike[str], sha256: str) -> dict[str, torch.Tensor]:
    """``torch.load(weights_only=True)`` of a local file after its SHA-256 matched ``sha256``."""

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"{p}: weight file not found (weights are never downloaded at run time)")
    digest = sha256_file(p)
    if digest != str(sha256).lower():
        raise WeightsHashMismatch(f"{p}: SHA-256 {digest} differs from the pinned {sha256}")
    return torch.load(p, map_location="cpu", weights_only=True)


class Subsampled1x1(nn.Module):
    """``conv1x1(x[:, :, ::2, ::2])`` sharing the original parameters: the same map as a 1x1 stride-2 convolution."""

    def __init__(self, conv: nn.Conv2d) -> None:
        super().__init__()
        if conv.kernel_size != (1, 1) or conv.stride != (2, 2) or conv.padding != (0, 0):
            raise ValueError(f"expected a 1x1 stride-2 unpadded convolution, got {conv}")
        self.conv = nn.Conv2d(conv.in_channels, conv.out_channels, 1, stride=1, bias=conv.bias is not None)
        self.conv.weight = conv.weight
        if conv.bias is not None:
            self.conv.bias = conv.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x[:, :, ::2, ::2])


def subsample_strided_downsample(module: nn.Module) -> list[str]:
    """Apply the deterministic execution form to layer2-layer4 of a ResNet; returns the layers changed.

    Call after loading weights: parameters are shared, so state-dict keys gain a ``.conv`` level and
    checkpoints must be saved and loaded in the same form.
    """

    changed = []
    for name in ("layer2", "layer3", "layer4"):
        layer = getattr(module, name, None)
        if layer is None or layer[0].downsample is None:
            continue
        ds = layer[0].downsample
        if isinstance(ds[0], nn.Conv2d) and ds[0].stride == (2, 2):
            ds[0] = Subsampled1x1(ds[0])
            changed.append(f"{name}.0.downsample.0")
    return changed


class ResNetTrunk(nn.Module):
    """ResNet-50 up to ``layer4`` (post-ReLU last-stage map); no pooling, no classifier."""

    def __init__(self, net: torchvision.models.ResNet) -> None:
        super().__init__()
        self.conv1, self.bn1, self.relu, self.maxpool = net.conv1, net.bn1, net.relu, net.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


class ConvNeXtTrunk(nn.Module):
    """ConvNeXt-Tiny ``features`` (last-stage map, before the classifier's LayerNorm2d)."""

    def __init__(self, net: torchvision.models.ConvNeXt) -> None:
        super().__init__()
        self.features = net.features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


@dataclass
class Backbone:
    name: str
    trunk: nn.Module
    out_channels: int
    pre_head_norm: nn.Module | None     # ConvNeXt classifier[0] LayerNorm2d (pretrained), else None
    weights_sha256: str | None
    execution_form: str | None
    changed_layers: tuple[str, ...]


def build_backbone(name: str, weights_path: str | os.PathLike[str] | None = None, weights_sha256: str | None = None,
                   *, execution_form: str | None = RESNET_SUBSAMPLE_FORM, stochastic_depth_prob: float = 0.1) -> Backbone:
    """Build a trunk; ImageNet weights only from a hash-verified local file.

    ``execution_form`` applies to ResNet-50 only (``None`` keeps the stock strided 1x1 convolutions);
    ``stochastic_depth_prob`` applies to ConvNeXt-Tiny only (torchvision default 0.1; inactive in eval mode).
    """

    if name not in BACKBONES:
        raise KeyError(f"unknown backbone {name!r}; expected one of {sorted(BACKBONES)}")
    if weights_path is not None and not weights_sha256:
        raise ValueError("a weight file needs its pinned SHA-256 (configs/v4/models.yaml)")
    spec = BACKBONES[name]
    state = load_verified_state_dict(weights_path, weights_sha256) if weights_path is not None else None
    if name == "resnet50":
        net = torchvision.models.resnet50(weights=None)
        if state is not None:
            net.load_state_dict(state)
        changed: list[str] = []
        if execution_form == RESNET_SUBSAMPLE_FORM:
            changed = subsample_strided_downsample(net)
        elif execution_form is not None:
            raise ValueError(f"unknown ResNet execution form {execution_form!r}")
        return Backbone(name, ResNetTrunk(net), spec.out_channels, None, weights_sha256 if state else None,
                        execution_form, tuple(changed))
    net = torchvision.models.convnext_tiny(weights=None, stochastic_depth_prob=stochastic_depth_prob)
    if state is not None:
        net.load_state_dict(state)
    return Backbone(name, ConvNeXtTrunk(net), spec.out_channels, net.classifier[0], weights_sha256 if state else None,
                    None, ())
