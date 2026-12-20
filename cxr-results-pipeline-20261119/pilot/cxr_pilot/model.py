"""Multi-label ResNet-50 predictor (SPECIFICATION.md 8.1-8.3) with the deterministic execution form of 2026-09-26."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import torchvision
from torch import nn

from .common import sha256_file


def _deterministic_ops(path: str | Path):
    spec = importlib.util.spec_from_file_location("deterministic_ops", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class MultiHeadResNet(nn.Module):
    """ResNet-50 backbone -> avgpool 2048-d penultimate vector (matrix A) -> H sigmoid logits."""

    def __init__(self, n_heads: int, weights_path: str | Path, weights_sha256: str, det_ops_path: str | Path):
        super().__init__()
        if sha256_file(weights_path) != weights_sha256:
            raise RuntimeError("ImageNet V2 weight file hash mismatch")
        net = torchvision.models.resnet50(weights=None)
        net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.changed = _deterministic_ops(det_ops_path).subsample_strided_downsample(net)
        net.fc = nn.Identity()
        self.backbone = net
        self.head = nn.Linear(2048, n_heads)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.backbone(x)
        return self.head(a), a

    def layer4_forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (layer4 activation map, logits) for Grad-CAM."""
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        fmap = b.layer4(b.layer3(b.layer2(b.layer1(x))))
        a = torch.flatten(b.avgpool(fmap), 1)
        return fmap, self.head(a)


def set_determinism(seed: int) -> None:
    import random

    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def normalise(x: torch.Tensor, mean, std) -> torch.Tensor:
    """(N,1,H,W) canvas in [0,1] -> (N,3,H,W) ImageNet-normalised tensor."""
    x = x.expand(-1, 3, -1, -1)
    m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s
