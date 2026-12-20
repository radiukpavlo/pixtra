"""Exact rectangle-union geometry (SPECIFICATION.md 7.4 `union_moments`, block C) and mask geometry (7.5, block D)."""
from __future__ import annotations

import numpy as np

BAND_EDGES = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)


def _validate(rects: np.ndarray) -> np.ndarray:
    r = np.asarray(rects, dtype=np.float64).reshape(-1, 4)
    if r.size and (np.any(r[:, 2] <= r[:, 0]) or np.any(r[:, 3] <= r[:, 1])):
        raise ValueError("degenerate rectangle")
    if r.size and (np.any(r < -1e-12) or np.any(r > 1 + 1e-12)):
        raise ValueError("rectangle outside the unit image frame")
    return r


def union_cells(rects: np.ndarray):
    """Coordinate-compressed grid of the union: yields (x0, x1, y0, y1) of covered cells (exact, overlaps once)."""
    r = _validate(rects)
    if r.size == 0:
        return []
    xs = np.unique(np.concatenate([r[:, 0], r[:, 2]]))
    ys = np.unique(np.concatenate([r[:, 1], r[:, 3]]))
    cells = []
    for i in range(len(xs) - 1):
        xm = 0.5 * (xs[i] + xs[i + 1])
        inx = (r[:, 0] <= xm) & (xm < r[:, 2])
        if not inx.any():
            continue
        for j in range(len(ys) - 1):
            ym = 0.5 * (ys[j] + ys[j + 1])
            if np.any(inx & (r[:, 1] <= ym) & (ym < r[:, 3])):
                cells.append((xs[i], xs[i + 1], ys[j], ys[j + 1]))
    return cells


def box_geometry(rects: np.ndarray) -> dict[str, float]:
    """Block-C features for rectangles in normalised [x0, y0, x1, y1] image coordinates (W = H = 1).

    Fractions of W*H equal the normalised areas, so native pixel dimensions cancel exactly.
    """
    r = _validate(rects)
    uniq = np.unique(np.round(r, 12), axis=0) if r.size else r
    cells = union_cells(uniq)
    area = mx = my = 0.0
    bands = [0.0, 0.0, 0.0]
    for x0, x1, y0, y1 in cells:
        a = (x1 - x0) * (y1 - y0)
        area += a
        mx += a * 0.5 * (x0 + x1)
        my += a * 0.5 * (y0 + y1)
        for b in range(3):
            lo, hi = max(y0, BAND_EDGES[b]), min(y1, BAND_EDGES[b + 1])
            if hi > lo:
                bands[b] += (x1 - x0) * (hi - lo)
    if abs(sum(bands) - area) > 1e-10:
        raise AssertionError("band identity violated")
    out = {
        "box_n": float(len(uniq)),
        "box_union_fraction": area,
        "box_centroid_x": mx / area if area > 0 else np.nan,
        "box_centroid_y": my / area if area > 0 else np.nan,
        "box_span_width": float(uniq[:, 2].max() - uniq[:, 0].min()) if len(uniq) else 0.0,
        "box_span_height": float(uniq[:, 3].max() - uniq[:, 1].min()) if len(uniq) else 0.0,
        "box_band_top_fraction": bands[0],
        "box_band_middle_fraction": bands[1],
        "box_band_bottom_fraction": bands[2],
        "box_band_count": float(sum(b > 1e-10 for b in bands)),
    }
    return out


def rasterize(rects: np.ndarray, height: int, width: int) -> np.ndarray:
    """Pixel-centre rasterisation of normalised rectangles on the native grid (pixel-edge convention)."""
    m = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in _validate(rects):
        c0 = int(np.ceil(x0 * width - 0.5)); c1 = int(np.ceil(x1 * width - 0.5))
        r0 = int(np.ceil(y0 * height - 0.5)); r1 = int(np.ceil(y1 * height - 0.5))
        m[max(r0, 0):min(r1, height), max(c0, 0):min(c1, width)] = True
    return m


def rle_decode(rle: str, height: int, width: int) -> np.ndarray:
    """CheXmask run-length decoding (1-based starts, row-major), as in DataPostprocessing/utils.py."""
    runs = np.asarray(rle.split(), dtype=np.int64)
    starts, lengths = runs[0::2] - 1, runs[1::2]
    flat = np.zeros(height * width + 1, dtype=np.int32)
    np.add.at(flat, starts, 1)
    np.add.at(flat, starts + lengths, -1)
    return (np.cumsum(flat[:-1]) > 0).reshape(height, width)


def mask_geometry(u: np.ndarray, left: np.ndarray, right: np.ndarray, heart: np.ndarray,
                  zone_threshold: float = 0.10, side_threshold: float = 0.01) -> dict[str, float]:
    """Block-D features from the box raster `u` and patient-left/right lung masks (SPECIFICATION.md 7.5)."""
    H, W = u.shape
    lung = left | right
    area_l, area_left, area_right = lung.sum(), left.sum(), right.sum()
    out = {
        "mask_lung_area_fraction": area_l / float(H * W),
        "mask_opacity_lung_fraction": (u & lung).sum() / area_l if area_l else np.nan,
        "mask_opacity_lung_fraction_left": (u & left).sum() / area_left if area_left else np.nan,
        "mask_opacity_lung_fraction_right": (u & right).sum() / area_right if area_right else np.nan,
    }
    count = 0
    for side, m in (("r", right), ("l", left)):
        rows = np.flatnonzero(m.any(axis=1))
        top, bottom = rows.min(), rows.max() + 1
        edges = [top + (bottom - top) * k / 3.0 for k in range(4)]
        yy = np.arange(H)[:, None] + 0.5
        for name, b in zip(("u", "m", "l"), range(3)):
            band = (yy >= edges[b]) & (yy < edges[b + 1])
            z = m & band
            frac = (u & z).sum() / z.sum() if z.sum() else np.nan
            out[f"mask_zone_frac_{side}{name}"] = frac
            count += int(np.isfinite(frac) and frac >= zone_threshold)
    out["mask_zone_count"] = float(count)
    sl = (u & left).sum() / area_left if area_left else 0.0
    sr = (u & right).sum() / area_right if area_right else 0.0
    out["mask_box_side_left"] = float(sl >= side_threshold)
    out["mask_box_side_right"] = float(sr >= side_threshold)
    out["mask_box_bilateral"] = float(out["mask_box_side_left"] and out["mask_box_side_right"])
    return out


def orientation_check(left: np.ndarray, right: np.ndarray, heart: np.ndarray) -> dict:
    """Patient-left lung must lie at larger image x (standard frontal display) and the heart on its side."""
    def cx(m):
        c = np.flatnonzero(m.any(axis=0))
        if c.size == 0:
            return np.nan
        cols = np.arange(m.shape[1])
        w = m.sum(axis=0)
        return float((cols * w).sum() / w.sum())
    xl, xr, xh = cx(left), cx(right), cx(heart)
    mid = 0.5 * (xl + xr)
    ok = bool(np.isfinite([xl, xr, xh]).all() and xl > xr and (xh - mid) * (xl - mid) > 0)
    return {"left_cx": xl, "right_cx": xr, "heart_cx": xh, "verified": ok}


def ctr_proxy(lung: np.ndarray, heart: np.ndarray) -> float:
    """Maximum heart-mask width / maximum lung-union width (metadata; not a cardiothoracic ratio)."""
    def width(m):
        c = np.flatnonzero(m.any(axis=0))
        return float(c.max() - c.min() + 1) if c.size else np.nan
    return width(heart) / width(lung)
