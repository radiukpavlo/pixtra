#!/usr/bin/env python3
"""Reference deterministic execution forms for the GTX 1080 execution host (PI decisions 2 and 3, 2026-09-26).

Both are adopted by SPECIFICATION.md §8.1 and §8.4 and docs/EXECUTION_ENVIRONMENT_SPEC.md §10.1; the M5
implementation (src/cxr_audit) ports them unchanged.

1. `subsample_strided_downsample(module)`: each 1x1 stride-2 downsample convolution of a torchvision ResNet is
   computed as a stride-2 subsample followed by a 1x1 stride-1 convolution with the same weights. It is the same
   map (forward outputs were bitwise identical with the ImageNet weights), but its backward avoids cuDNN's slow
   deterministic dgrad for strided 1x1 convolutions: deterministic ResNet-50 training at 512 px rose from 8.1 to
   20.6 images/s at microbatch 8 (diagnostic X07; G07 attributed 589 of 641 ms per step to these three layers).
2. `install_deterministic_roi_align()`: torchvision's RoIAlign CUDA backward uses atomics and raises under
   torch.use_deterministic_algorithms(True). torchvision's own fallback needs torch.compile, which does not support
   compute capability 6.1, and its eager form disagreed with the native op. The replacement keeps the native
   forward and accumulates the backward with index_put_(accumulate=True), which PyTorch implements
   deterministically (sort, then segment-sum): gradient agreement 2.3e-6 relative, repeatable across containers,
   detector training 10.2 images/s at microbatch 8 together with form 1 (diagnostics X06, X08).

Self-check (synthetic data; about 20 s):
    docker compose run --rm cxr python scripts/stress/deterministic_ops.py --check
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torchvision
import torchvision.ops.poolers
from torch import nn
from torch.nn.modules.utils import _pair
from torchvision.ops._utils import check_roi_boxes_shape, convert_boxes_to_roi_format

V2_FILE = Path("/cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth")


# ---------------------------------------------------------------- form 1: strided 1x1 downsample

class Subsampled1x1(nn.Module):
    """y = conv1x1(x[:, :, ::2, ::2]) sharing the original parameters: the same map as a 1x1 stride-2 convolution."""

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
    """Apply form 1 to a torchvision ResNet or a detector backbone body (layer2-layer4); returns the layers changed.

    Call it after loading weights: parameters are shared, so state_dict keys gain a `.conv` level
    (for example layer2.0.downsample.0.conv.weight) and checkpoints must be saved from the same form.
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


# ---------------------------------------------------------------- form 2: deterministic RoIAlign backward

def _corners(y: torch.Tensor, x: torch.Tensor, height: int, width: int):
    """torchvision's bilinear_interpolate_gradient, vectorized: validity mask and four (row, col, weight) corners."""
    invalid = (y < -1.0) | (y > height) | (x < -1.0) | (x > width)
    y, x = y.clamp(min=0.0), x.clamp(min=0.0)
    y_low, x_low = y.floor().long(), x.floor().long()
    y_top, x_top = y_low >= height - 1, x_low >= width - 1
    y_low = torch.where(y_top, torch.full_like(y_low, height - 1), y_low)
    x_low = torch.where(x_top, torch.full_like(x_low, width - 1), x_low)
    y_high = torch.where(y_top, y_low, y_low + 1)
    x_high = torch.where(x_top, x_low, x_low + 1)
    y = torch.where(y_top, y_low.to(y.dtype), y)
    x = torch.where(x_top, x_low.to(x.dtype), x)
    ly, lx = y - y_low, x - x_low
    hy, hx = 1.0 - ly, 1.0 - lx
    return invalid, ((y_low, x_low, hy * hx), (y_low, x_high, hy * lx), (y_high, x_low, ly * hx), (y_high, x_high, ly * lx))


def roi_align_backward_sorted(grad: torch.Tensor, rois: torch.Tensor, shape: tuple, output_size: tuple,
                              scale: float, sampling_ratio: int, aligned: bool, chunk: int = 128) -> torch.Tensor:
    """Gradient of torchvision roi_align w.r.t. its input, accumulated deterministically in fixed RoI chunks."""
    n, c, height, width = shape
    ph_n, pw_n = output_size
    if sampling_ratio <= 0:
        raise NotImplementedError("adaptive sampling_ratio; torchvision's MultiScaleRoIAlign uses sampling_ratio=2")
    dev, dt, sr = grad.device, grad.dtype, sampling_ratio
    out = torch.zeros(n * height * width, c, device=dev, dtype=dt)
    off = 0.5 if aligned else 0.0
    ph = torch.arange(ph_n, device=dev, dtype=dt).view(1, ph_n, 1, 1, 1)
    pw = torch.arange(pw_n, device=dev, dtype=dt).view(1, 1, pw_n, 1, 1)
    iy = torch.arange(sr, device=dev, dtype=dt).view(1, 1, 1, sr, 1)
    ix = torch.arange(sr, device=dev, dtype=dt).view(1, 1, 1, 1, sr)
    count = float(sr * sr)
    for start in range(0, rois.shape[0], chunk):
        r, g = rois[start:start + chunk], grad[start:start + chunk]
        k = r.shape[0]
        b = r[:, 0].long().view(k, 1, 1, 1, 1)
        x1 = (r[:, 1] * scale - off).view(k, 1, 1, 1, 1)
        y1 = (r[:, 2] * scale - off).view(k, 1, 1, 1, 1)
        rw = (r[:, 3] * scale - off).view(k, 1, 1, 1, 1) - x1
        rh = (r[:, 4] * scale - off).view(k, 1, 1, 1, 1) - y1
        if not aligned:
            rw, rh = rw.clamp(min=1.0), rh.clamp(min=1.0)
        bw, bh = rw / pw_n, rh / ph_n
        y = (y1 + ph * bh) + ((iy + 0.5) * bh) / sr
        x = (x1 + pw * bw) + ((ix + 0.5) * bw) / sr
        y, x = torch.broadcast_tensors(y, x)
        invalid, corners = _corners(y, x, height, width)
        gb = g.permute(0, 2, 3, 1)[:, :, :, None, None, :]
        for yi, xi, w in corners:
            w = torch.where(invalid, torch.zeros_like(w), w) / count
            idx = ((b * height + yi) * width + xi).reshape(-1)
            out.index_put_((idx,), (w.unsqueeze(-1) * gb).reshape(-1, c), accumulate=True)
    return out.view(n, height, width, c).permute(0, 3, 1, 2).contiguous()


class _SortedRoIAlign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, rois, output_size, scale, sampling_ratio, aligned):
        ctx.save_for_backward(rois)
        ctx.cfg = (tuple(inp.shape), output_size, scale, sampling_ratio, aligned)
        return torch.ops.torchvision.roi_align(inp, rois, scale, output_size[0], output_size[1], sampling_ratio, aligned)

    @staticmethod
    def backward(ctx, grad):
        (rois,) = ctx.saved_tensors
        shape, osz, scale, sampling_ratio, aligned = ctx.cfg
        g = roi_align_backward_sorted(grad.contiguous(), rois, shape, osz, scale, sampling_ratio, aligned)
        return g, None, None, None, None, None


def sorted_roi_align(inp, boxes, output_size, spatial_scale=1.0, sampling_ratio=-1, aligned=False):
    """Drop-in for torchvision.ops.roi_align: native forward, deterministic backward."""
    check_roi_boxes_shape(boxes)
    rois = boxes if isinstance(boxes, torch.Tensor) else convert_boxes_to_roi_format(boxes)
    return _SortedRoIAlign.apply(inp, rois, _pair(output_size), float(spatial_scale), int(sampling_ratio),
                                 bool(aligned))


def install_deterministic_roi_align() -> None:
    """Route torchvision's MultiScaleRoIAlign (Faster R-CNN box pooling) through sorted_roi_align."""
    torchvision.ops.poolers.roi_align = sorted_roi_align


# ---------------------------------------------------------------- self-check

def check() -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import protocol_mode  # sets CUBLAS_WORKSPACE_CONFIG before CUDA starts
    report: dict = {}
    gen = torch.Generator().manual_seed(3)
    feat = torch.randn(2, 64, 48, 48, generator=gen).cuda()
    k = 120
    xy = torch.rand(k, 2, generator=gen) * 360
    wh = torch.rand(k, 2, generator=gen) * 150 + 4
    rois = torch.cat([torch.randint(0, 2, (k, 1), generator=gen).float(), xy, xy + wh], 1).cuda()
    rois[:5, 1:] = torch.tensor([-20.0, -20.0, 420.0, 420.0]).cuda()   # boxes crossing the border
    g_out = torch.randn(k, 64, 7, 7, generator=gen).cuda()
    protocol_mode(False)   # the native backward (atomics) as the reference
    x = feat.clone().requires_grad_(True)
    ref_y = torch.ops.torchvision.roi_align(x, rois, 0.125, 7, 7, 2, False)
    ref_y.backward(g_out)
    ref_g = x.grad.detach()
    protocol_mode(True)
    grads = []
    for _ in range(3):
        x = feat.clone().requires_grad_(True)
        y = sorted_roi_align(x, rois, 7, spatial_scale=0.125, sampling_ratio=2)
        y.backward(g_out)
        grads.append(x.grad.detach().clone())
    rel = float(torch.linalg.norm(grads[0] - ref_g) / torch.linalg.norm(ref_g))
    report["roi_align"] = {"forward_bitwise_equal_native": bool(torch.equal(y.detach(), ref_y.detach())),
                           "grad_rel_frobenius_vs_native": rel,
                           "repeatable": all(torch.equal(grads[0], gi) for gi in grads[1:])}
    torch.manual_seed(17)
    base = torchvision.models.resnet50(weights=None)
    if V2_FILE.exists():
        base.load_state_dict(torch.load(V2_FILE, map_location="cpu", weights_only=True))
    new = torchvision.models.resnet50(weights=None)
    new.load_state_dict(base.state_dict())
    changed = subsample_strided_downsample(new)
    base, new = base.cuda().eval(), new.cuda().eval()
    xb = torch.rand(2, 3, 256, 256, generator=torch.Generator().manual_seed(9)).cuda()
    with torch.no_grad():
        a, b = base(xb), new(xb)
    report["downsample"] = {"changed": changed, "forward_bitwise_equal": bool(torch.equal(a, b)),
                            "forward_max_abs_diff": float((a - b).abs().max()),
                            "weights": "ImageNet V2" if V2_FILE.exists() else "random init"}
    # Same map, so the forward must match bit for bit (X07); any difference means the rewrite is wrong.
    report["passed"] = (report["roi_align"]["forward_bitwise_equal_native"] and rel <= 1e-5
                        and report["roi_align"]["repeatable"] and len(changed) == 3
                        and report["downsample"]["forward_bitwise_equal"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="run the synthetic self-check and print JSON")
    if parser.parse_args().check:
        result = check()
        print(json.dumps(result, indent=1))
        raise SystemExit(0 if result["passed"] else 1)
