"""S02 ``canvas-cache``: letterboxed float32 canvases (SPECIFICATION.md §8.2 "Preprocessing and projection policy").

512 x 512 for PadChest-GR (all partitions; sealed rows stay on the workstation) and 384 x 384 for CheXpert
pretraining: pinned decoder, per-image 0.5/99.5 percentile scaling to [0, 1], aspect-preserving resize (long side =
canvas), centred zero-pad letterbox, geometry record for box mapping. Port of ``pilot/cxr_pilot/imaging.py``.

8-bit images (CheXpert JPEGs) take an exact fast path: the order statistics come from a 256-bin histogram and the
scaling from a 256-entry table, which gives the same float32 canvas as the float64 path, bit for bit
(``tests/test_canvas.py``).
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image

CANVAS_FINETUNE = 512
CANVAS_PRETRAIN = 384
PERCENTILES = (0.5, 99.5)


class CanvasQCError(ValueError):
    """An explicit input-QC rejection, distinct from an unexplained implementation failure."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def _lerp(a: np.float64, b: np.float64, t: np.float64) -> np.float64:
    """NumPy's linear interpolation of ``np.percentile`` (method ``linear``), including its ``t >= 0.5`` branch."""

    diff = b - a
    if t >= 0.5:
        return b - diff * (1 - t)
    return a + diff * t


def uint8_percentiles(arr: np.ndarray, pct: tuple[float, ...] = PERCENTILES) -> tuple[float, ...]:
    """``np.percentile(arr.astype(float64), pct)`` for a uint8 array, computed from its histogram."""

    if arr.dtype != np.uint8:
        raise TypeError("uint8_percentiles needs a uint8 array")
    n = arr.size
    if n == 0:
        raise ValueError("empty image")
    counts = Image.fromarray(np.ascontiguousarray(arr)).histogram() if arr.ndim == 2 else np.bincount(arr.ravel(),
                                                                                                      minlength=256)
    cum = np.cumsum(np.asarray(counts, dtype=np.int64))
    out = []
    for q in pct:
        virtual = np.float64(n - 1) * np.true_divide(np.float64(q), 100)
        below = np.floor(virtual)
        gamma = virtual - below
        i0 = int(below)
        i1 = min(i0 + 1, n - 1)
        a = np.float64(np.searchsorted(cum, i0, side="right"))
        b = np.float64(np.searchsorted(cum, i1, side="right"))
        out.append(float(_lerp(a, b, gamma)))
    return tuple(out)


def decode_gray8(data: bytes) -> np.ndarray:
    """Decode an 8-bit grayscale image (CheXpert JPEG) with the pinned Pillow decoder; anything else is an error."""

    with Image.open(io.BytesIO(data)) as im:
        if getattr(im, "n_frames", 1) != 1:
            raise CanvasQCError("multiframe")
        if im.mode != "L":
            raise CanvasQCError("non_grayscale_8bit")
        arr = np.asarray(im, dtype=np.uint8)
    if arr.ndim != 2:
        raise CanvasQCError("non_single_channel")
    return arr


def to_canvas(arr: np.ndarray, size: int = CANVAS_FINETUNE,
              pct: tuple[float, float] = PERCENTILES) -> tuple[np.ndarray, dict[str, Any]]:
    """(canvas, geometry) for one decoded image: percentile scaling to [0, 1], long side = ``size``, centred letterbox."""

    if arr.dtype == np.uint8:
        qc = {"qc_finite": True}
        lo, hi = uint8_percentiles(arr, pct)
    else:
        arr = np.asarray(arr, dtype=np.float64)
        qc = {"qc_finite": bool(np.isfinite(arr).all())}
        lo, hi = (float(v) for v in np.percentile(arr, pct))
    qc["qc_nonconstant"] = bool(hi > lo)
    if not qc["qc_finite"]:
        raise CanvasQCError("nonfinite_intensity")
    if not qc["qc_nonconstant"]:
        raise CanvasQCError("zero_percentile_span")
    if arr.dtype == np.uint8:
        lut = np.clip((np.arange(256, dtype=np.float64) - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
        x = np.take(lut, arr)
    else:
        x = np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    h, w = x.shape
    scale = size / float(max(h, w))
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    im = Image.fromarray(x)
    if im.mode != "F":
        raise ValueError(f"expected a 32-bit float image, got mode {im.mode}")
    small = np.asarray(im.resize((nw, nh), resample=Image.BILINEAR, reducing_gap=None), dtype=np.float32).clip(0.0, 1.0)
    canvas = np.zeros((size, size), dtype=np.float32)
    oy, ox = (size - nh) // 2, (size - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small
    geom = {"scale_x": nw / float(w), "scale_y": nh / float(h), "pad_x": ox, "pad_y": oy,
            "canvas_w": nw, "canvas_h": nh, "p_lo": float(lo), "p_hi": float(hi),
            "pad_fraction": 1.0 - (nw * nh) / float(size * size), "image_w": w, "image_h": h}
    return canvas, {**qc, **geom}


def canvas_cache(*, dataset: str | None = None, **options: Any) -> Any:
    """S02: build the canvas cache and its manifest (row keys, hashes, geometry, QC)."""

    if dataset == "chexpert":
        from cxr_audit.data.chexpert_cache import chexpert_canvas_cache

        return chexpert_canvas_cache(**options)
    from cxr_audit._stub import stub

    stub("S02", "§8.2 Preprocessing and projection policy", what="canvas_cache(dataset='padchest_gr')")
