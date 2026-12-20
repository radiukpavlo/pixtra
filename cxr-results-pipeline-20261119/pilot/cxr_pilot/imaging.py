"""Image decoding and the 512-pixel letterboxed float32 canvas cache (SPECIFICATION.md 8.2; env spec 10.3)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def png_header(path: str | Path) -> dict:
    with Image.open(path) as im:
        return {"image_width": im.width, "image_height": im.height, "png_mode": im.mode}


def decode(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        if im.mode not in ("I;16", "I;16B", "I", "L"):
            raise ValueError(f"unexpected PNG mode {im.mode}")
        arr = np.asarray(im, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("expected a single-channel image")
    return arr


def to_canvas(arr: np.ndarray, size: int = 512, pct=(0.5, 99.5)) -> tuple[np.ndarray, dict]:
    """Per-image percentile scaling to [0, 1], aspect-preserving resize (long side = size), centred letterbox."""
    qc = {"qc_finite": bool(np.isfinite(arr).all())}
    lo, hi = np.percentile(arr, pct)
    qc["qc_nonconstant"] = bool(hi > lo)
    if not (qc["qc_finite"] and qc["qc_nonconstant"]):
        raise ValueError("non-finite or constant image")
    x = np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    H, W = x.shape
    scale = size / float(max(H, W))
    nh, nw = max(1, round(H * scale)), max(1, round(W * scale))
    im = Image.fromarray(x, mode="F").resize((nw, nh), resample=Image.BILINEAR, reducing_gap=None)
    small = np.asarray(im, dtype=np.float32).clip(0.0, 1.0)
    canvas = np.zeros((size, size), dtype=np.float32)
    oy, ox = (size - nh) // 2, (size - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small
    geom = {"scale_x": nw / float(W), "scale_y": nh / float(H), "pad_x": ox, "pad_y": oy,
            "canvas_w": nw, "canvas_h": nh, "p_lo": float(lo), "p_hi": float(hi),
            "pad_fraction": 1.0 - (nw * nh) / float(size * size)}
    return canvas, {**qc, **geom}


def _worker(args):
    idx, path, size, pct = args
    try:
        canvas, info = to_canvas(decode(path), size, pct)
        return idx, canvas, {**info, "qc_decode_ok": True, "error": None}
    except Exception as exc:  # recorded as a critical QC failure, never silently dropped
        return idx, None, {"qc_decode_ok": False, "error": repr(exc)}


def build_cache(paths: list[str], out_npy: str | Path, size: int = 512, pct=(0.5, 99.5), workers: int = 8,
                log=None) -> list[dict]:
    from multiprocessing import Pool
    out_npy = Path(out_npy)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npy.with_suffix(".partial.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(paths), size, size))
    infos: list[dict] = [dict() for _ in paths]
    with Pool(workers) as pool:
        for k, (idx, canvas, info) in enumerate(pool.imap_unordered(
                _worker, [(i, p, size, pct) for i, p in enumerate(paths)], chunksize=4)):
            if canvas is not None:
                mm[idx] = canvas
            infos[idx] = info
            if log and (k + 1) % 500 == 0:
                log.info("canvas cache: %d/%d", k + 1, len(paths))
    mm.flush()
    del mm
    tmp.replace(out_npy)
    return infos


def box_to_canvas(rect_norm: np.ndarray, W: int, H: int, info: dict) -> np.ndarray:
    """Map normalised [x0, y0, x1, y1] boxes into canvas pixel coordinates (for saliency comparisons)."""
    r = np.asarray(rect_norm, dtype=np.float64).reshape(-1, 4)
    out = np.empty_like(r)
    out[:, [0, 2]] = r[:, [0, 2]] * info["canvas_w"] + info["pad_x"]
    out[:, [1, 3]] = r[:, [1, 3]] * info["canvas_h"] + info["pad_y"]
    return out
