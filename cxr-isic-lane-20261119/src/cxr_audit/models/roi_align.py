"""Deterministic RoIAlign for the S09 detector (SPECIFICATION.md §8.4 "Deterministic execution forms"; PI decision 3
of 26 September 2026; ``configs/base_model/detector.yaml`` ``execution_form.roi_align_backward``).

Form 2 of ``scripts/stress/deterministic_ops.py``, ported unchanged (the self-check stays in the stress script):
torchvision's RoIAlign CUDA backward uses atomics and raises under ``torch.use_deterministic_algorithms(True)``, and
torchvision's own fallback needs ``torch.compile``, which does not support compute capability 6.1. The replacement keeps
the native forward and accumulates the backward with ``index_put_(accumulate=True)``, which PyTorch implements
deterministically (sort, then segment-sum): gradient agreement 2.3e-6 relative to the native op, repeatable across
containers, detector training 10.2 images/s at microbatch 8 together with the subsampled 1x1 downsample (diagnostics
X06, X08). The same form is used on the Modal L40S.
"""

from __future__ import annotations

import torch
import torchvision
import torchvision.ops.poolers
from torch.nn.modules.utils import _pair
from torchvision.ops._utils import check_roi_boxes_shape, convert_boxes_to_roi_format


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


def deterministic_roi_align_installed() -> bool:
    return torchvision.ops.poolers.roi_align is sorted_roi_align
