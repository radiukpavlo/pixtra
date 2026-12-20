"""Exact native-frame geometry, ported from the frozen pilot without importing it.

SPEC 6.4/7.4/7.5. Masks use pixel-centre rasterization of pixel-edge rectangles.
Quality and orientation gates belong to the caller; these are arithmetic kernels.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MaskPolicy:
    quality_threshold: float
    zone_threshold: float
    side_threshold: float

    def __post_init__(self):
        values = (self.quality_threshold, self.zone_threshold, self.side_threshold)
        if any(isinstance(v, bool) or not np.isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError("Mask thresholds must be finite fractions")


def load_mask_policy() -> MaskPolicy:
    from cxr_audit.config import load_yaml, repo_root

    cfg = load_yaml(repo_root() / "configs/cohorts.yaml")["chexmask"]
    return MaskPolicy(**{key: cfg[key] for key in ("quality_threshold", "zone_threshold", "side_threshold")})


def _rectangles(boxes: Sequence[Sequence[float]], width: int, height: int) -> np.ndarray:
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v <= 0 for v in (width, height)):
        raise ValueError("Image dimensions must be positive integers")
    rects = np.asarray(boxes, dtype=np.float64)
    if rects.size == 0:
        return np.empty((0, 4), dtype=np.float64)
    if rects.ndim != 2 or rects.shape[1] != 4 or not np.isfinite(rects).all():
        raise ValueError("Expected finite xyxy rectangles")
    if (np.any(rects[:, 2:] <= rects[:, :2]) or np.any(rects < 0)
            or np.any(rects[:, (0, 2)] > width) or np.any(rects[:, (1, 3)] > height)):
        raise ValueError("Degenerate or out-of-frame rectangle; clipping is forbidden")
    return np.unique(rects, axis=0)


def union_moments(rectangles: Sequence[Sequence[float]]) -> tuple[float, float, float]:
    """Sweep distinct x edges and merge y intervals; return area and first moments."""
    r = np.asarray(rectangles, dtype=np.float64)
    if r.size == 0:
        return 0.0, 0.0, 0.0
    if r.ndim != 2 or r.shape[1] != 4 or not np.isfinite(r).all() or np.any(r[:, 2:] <= r[:, :2]):
        raise ValueError("Expected finite nondegenerate xyxy rectangles")
    xs = np.unique(r[:, (0, 2)])
    area = mx = my = 0.0
    for x0, x1 in pairwise(xs):
        spans = sorted((row[1], row[3]) for row in r if row[0] < x1 and row[2] > x0)
        merged: list[list[float]] = []
        for y0, y1 in spans:
            if merged and y0 <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], y1)
            else:
                merged.append([y0, y1])
        for y0, y1 in merged:
            a = (x1 - x0) * (y1 - y0)
            area += a
            mx += a * (x0 + x1) / 2
            my += a * (y0 + y1) / 2
    return float(area), float(mx), float(my)


def geometry(boxes: Sequence[Sequence[float]], width: int, height: int) -> dict[str, Any]:
    r = _rectangles(boxes, width, height)
    area, mx, my = union_moments(r)
    bands = []
    for j in range(3):
        lo, hi = height * j / 3, height * (j + 1) / 3
        clipped = [[x0, max(y0, lo), x1, min(y1, hi)] for x0, y0, x1, y1 in r
                   if max(y0, lo) < min(y1, hi)]
        bands.append(union_moments(clipped)[0] / (width * height))
    fraction = area / (width * height)
    if abs(sum(bands) - fraction) > 1e-10:
        raise ArithmeticError("Band identity violated")
    return {"box_n": len(r), "box_union_fraction": fraction,
            "box_centroid_x": mx / area / width if area else None,
            "box_centroid_y": my / area / height if area else None,
            "box_span_width": float(r[:, 2].max() - r[:, 0].min()) / width if len(r) else 0.0,
            "box_span_height": float(r[:, 3].max() - r[:, 1].min()) / height if len(r) else 0.0,
            "box_band_top_fraction": bands[0], "box_band_middle_fraction": bands[1],
            "box_band_bottom_fraction": bands[2], "box_band_count": sum(b > 1e-10 for b in bands)}


def _masks(*masks: Any) -> tuple[np.ndarray, ...]:
    arrays = tuple(np.asarray(m) for m in masks)
    if not arrays or any(a.dtype != np.bool_ or a.ndim != 2 or a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Masks must be boolean arrays with identical two-dimensional shapes")
    if any(not a.any() for a in arrays):
        raise ValueError("Empty anatomical mask")
    return arrays


def rasterize(boxes: Sequence[Sequence[float]], width: int, height: int) -> np.ndarray:
    out = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in _rectangles(boxes, width, height):
        c0, c1 = int(np.ceil(x0 - 0.5)), int(np.ceil(x1 - 0.5))
        r0, r1 = int(np.ceil(y0 - 0.5)), int(np.ceil(y1 - 0.5))
        out[r0:r1, c0:c1] = True
    return out


def mask_geometry(boxes: Sequence[Sequence[float]], *, left_lung: Any, right_lung: Any,
                  width: int, height: int, policy: MaskPolicy | None = None) -> dict[str, Any]:
    policy = policy or load_mask_policy()
    left, right = _masks(left_lung, right_lung)
    if left.shape != (height, width):
        raise ValueError("Mask dimensions do not match the native image")
    u = rasterize(boxes, width, height)
    lung = left | right
    def fraction(mask: np.ndarray) -> float:
        if not mask.any():
            raise ValueError("Empty mask zone")
        return float(np.count_nonzero(u & mask) / np.count_nonzero(mask))
    fl, fr = fraction(left), fraction(right)
    out = {"mask_lung_area_fraction": float(lung.mean()),
           "mask_opacity_lung_fraction": fraction(lung),
           "mask_opacity_lung_fraction_left": fl, "mask_opacity_lung_fraction_right": fr,
           "mask_box_side_left": fl >= policy.side_threshold, "mask_box_side_right": fr >= policy.side_threshold,
           "mask_box_bilateral": fl >= policy.side_threshold and fr >= policy.side_threshold}
    count = 0
    yy = np.arange(height)[:, None] + 0.5
    for side, mask in (("r", right), ("l", left)):
        rows = np.flatnonzero(mask.any(axis=1))
        top, bottom = rows[0], rows[-1] + 1
        for j, name in enumerate(("u", "m", "l")):
            lo, hi = top + (bottom - top) * j / 3, top + (bottom - top) * (j + 1) / 3
            value = fraction(mask & (yy >= lo) & (yy < hi))
            out[f"mask_zone_frac_{side}{name}"] = value
            count += value >= policy.zone_threshold
    out["mask_zone_count"] = count
    return out


def orientation_check(*, left_lung: Any, right_lung: Any, heart: Any) -> str:
    try:
        left, right, cardiac = _masks(left_lung, right_lung, heart)
    except ValueError:
        return "failed"
    def centroid(mask: np.ndarray) -> float:
        return float(np.nonzero(mask)[1].mean())
    xl, xr, xh = centroid(left), centroid(right), centroid(cardiac)
    return "passed" if xl > xr and xh > (xl + xr) / 2 else "failed"


def mask_shape_qc(left_lung: Any, right_lung: Any, width: int, height: int) -> dict[str, Any]:
    """SPEC 12.4 bounds; asymmetry reading for A7: abs(AL-AR)/(AL+AR).

    Boundaries are inclusive (0.05 <= union fraction <= 0.70; asymmetry <= 0.60).
    The explicit denominator is a pending A7 interpretation, never a fitted choice.
    """
    try:
        left, right = _masks(left_lung, right_lung)
    except ValueError:
        return {"passed": False, "reasons": ["MASK_EMPTY_OR_INVALID"]}
    if left.shape != (height, width):
        return {"passed": False, "reasons": ["MASK_DIMENSION_MISMATCH"]}
    area = float((left | right).mean())
    al, ar = int(left.sum()), int(right.sum())
    asymmetry = abs(al - ar) / (al + ar)
    reasons = []
    if not 0.05 <= area <= 0.70:
        reasons.append("MASK_LUNG_AREA_OUT_OF_RANGE")
    if asymmetry > 0.60:
        reasons.append("MASK_LR_ASYMMETRY")
    return {"passed": not reasons, "reasons": reasons, "lung_area_fraction": area,
            "lr_asymmetry": asymmetry, "asymmetry_definition": "abs(AL-AR)/(AL+AR)",
            "definition_status": "PENDING_A7"}
