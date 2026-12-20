"""Attribution maps (ADR-0004 decision 9, "Exact grid attribution"; SPECIFICATION.md §8.5).

* exact per-cell logit contributions of the grid cells (E25), computed in Float64 from the stored A and the head
  weights: no gradient, no baseline image, no smoothing; ``sum_{r,q} C_h[r,q] = l_h - b_h``;
* Grad-CAM of a head's logit on the last-stage 16 x 16 map for all four cells (``AuditCell.feature_map`` /
  ``logits_from_map``), ReLU-clipped and normalised to its maximum, upsampled bilinearly to the canvas when needed.

Both are scored against the radiologist boxes on the 512-pixel canvas by ``cxr_audit.audits.grid_attribution``.
A heatmap is not a reference mask.
"""

from __future__ import annotations

import numpy as np

GRID = 4
CANVAS = 512


def exact_grid_maps_from_latent(A: np.ndarray, weight: np.ndarray, head: int, channels: int = 32) -> np.ndarray:
    """(N, 4, 4) Float64 contributions ``C_h[r,q] = sum_c W_{h,c,r,q} A_{c,r,q}`` from stored A (channel, row, col)."""

    A = np.asarray(A, dtype=np.float64)
    W = np.asarray(weight, dtype=np.float64)
    if A.shape[1] != channels * GRID * GRID or W.shape[1] != A.shape[1]:
        raise ValueError("A and the head weight must have 32 x 4 x 4 grid columns")
    grid = A.reshape(A.shape[0], channels, GRID, GRID)
    return np.einsum("crq,ncrq->nrq", W[head].reshape(channels, GRID, GRID), grid)


def exact_grid_maps(model, x, head: int) -> np.ndarray:
    """(N, 4, 4) exact logit contributions of head ``head`` for a grid cell."""

    import torch

    if not hasattr(model.head, "contributions_from_latent"):
        raise TypeError(f"{model.cell_id} has a GAP bottleneck; exact grid attribution needs a grid cell")
    with torch.no_grad():
        a = model.latent(x).detach().double().cpu().numpy()
    weight = model.head.linear.weight.detach().double().cpu().numpy()
    return exact_grid_maps_from_latent(a, weight, head, model.head.channels)


def grad_cam(model, x, head: int) -> np.ndarray:
    """(N, 16, 16) Grad-CAM of head ``head`` on the last-stage map, ReLU-clipped and normalised to its maximum.

    An image whose ReLU-clipped map is zero everywhere returns zeros (its maximum is undefined); the scorer reports
    such a map as not estimable rather than inventing a location.
    """

    import torch

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            fmap = model.feature_map(x)
        fmap = fmap.detach().requires_grad_(True)
        logits = model.logits_from_map(fmap)
        grads = torch.autograd.grad(logits[:, head].sum(), fmap)[0]
    finally:
        model.train(was_training)
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * fmap).sum(dim=1)).detach().double().cpu().numpy()
    peak = cam.reshape(cam.shape[0], -1).max(axis=1)
    out = np.zeros_like(cam)
    pos = peak > 0
    out[pos] = cam[pos] / peak[pos, None, None]
    return out


def to_canvas(maps: np.ndarray, size: int = CANVAS) -> np.ndarray:
    """Bilinear upsampling of (N, h, w) maps to the (N, size, size) canvas (``align_corners=False``)."""

    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.asarray(maps, dtype=np.float64))[:, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[:, 0].numpy()
