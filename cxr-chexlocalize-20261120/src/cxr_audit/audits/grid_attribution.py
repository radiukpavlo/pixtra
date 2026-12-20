"""Exact grid attribution versus Grad-CAM against the radiologist boxes (ADR-0004 decision 9; SPECIFICATION.md
§13.5.4, E33; ``configs/v4/audits.yaml`` ``attribution``).

On the 4 x 4 grid, ``beta[r, q]`` is the fraction of canvas block ``(r, q)`` (128 x 128 pixels) covered by the box
union, computed exactly from the rectangles. For a map ``M`` with positive part ``M+``:

    E(M) = sum M+ beta / sum M+,        Hit(M) = 1{beta[argmax M] > 0}                         (E33)

Grad-CAM is also scored at full canvas resolution (energy inside the box union; pointing by the maximum pixel), with a
pixel counted inside when its centre lies inside a box. Nulls: the uniform map (E equals the mean of beta) and the
centre map (equal mass on the four central blocks; at full resolution an isotropic Gaussian at the canvas centre with
SD 64 pixels [PRESPEC]). Implementation readings: ties of the maximum go to the first cell in row-major order; a map
with no positive mass gives an undefined energy (``NaN``, reported as ``NE``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

CANVAS = 512
GRID = 4
CENTRE_SD_PX = 64.0


def _boxes(boxes: Sequence[Sequence[float]], canvas: int) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if b.size and ((b[:, 2] <= b[:, 0]) | (b[:, 3] <= b[:, 1])).any():
        raise ValueError("every box needs x1 > x0 and y1 > y0")
    if b.size and ((b < 0) | (b > canvas)).any():
        raise ValueError("boxes must lie inside the canvas; out-of-frame boxes are rejected, never clipped")
    return b


def union_area(rects: np.ndarray) -> float:
    """Exact area of a union of axis-aligned rectangles (coordinate compression)."""

    rects = np.asarray(rects, dtype=np.float64).reshape(-1, 4)
    rects = rects[(rects[:, 2] > rects[:, 0]) & (rects[:, 3] > rects[:, 1])]
    if rects.size == 0:
        return 0.0
    xs = np.unique(rects[:, [0, 2]])
    ys = np.unique(rects[:, [1, 3]])
    cover = np.zeros((xs.size - 1, ys.size - 1), dtype=bool)
    for x0, y0, x1, y1 in rects:
        i0, i1 = np.searchsorted(xs, x0), np.searchsorted(xs, x1)
        j0, j1 = np.searchsorted(ys, y0), np.searchsorted(ys, y1)
        cover[i0:i1, j0:j1] = True
    return float((np.diff(xs)[:, None] * np.diff(ys)[None, :] * cover).sum())


def block_coverage(boxes: Sequence[Sequence[float]], canvas: int = CANVAS, grid: int = GRID) -> np.ndarray:
    """``beta[r, q]``: share of each canvas block (row r, column q) covered by the box union."""

    b = _boxes(boxes, canvas)
    step = canvas / grid
    beta = np.zeros((grid, grid))
    for r in range(grid):
        for q in range(grid):
            x0, y0, x1, y1 = q * step, r * step, (q + 1) * step, (r + 1) * step
            clipped = np.column_stack([np.maximum(b[:, 0], x0), np.maximum(b[:, 1], y0),
                                       np.minimum(b[:, 2], x1), np.minimum(b[:, 3], y1)]) if b.size else b
            beta[r, q] = union_area(clipped) / (step * step)
    return beta


def pixel_mask(boxes: Sequence[Sequence[float]], canvas: int = CANVAS) -> np.ndarray:
    """Boolean canvas mask of the box union (a pixel is inside when its centre is inside a box)."""

    b = _boxes(boxes, canvas)
    c = np.arange(canvas) + 0.5
    mask = np.zeros((canvas, canvas), dtype=bool)
    for x0, y0, x1, y1 in b:
        mask[np.ix_((c >= y0) & (c < y1), (c >= x0) & (c < x1))] = True
    return mask


def block_sum(saliency: np.ndarray, grid: int = GRID) -> np.ndarray:
    """Sum a square map over each of the 4 x 4 blocks (16 x 16 Grad-CAM or a full canvas map)."""

    s = np.asarray(saliency, dtype=np.float64)
    h = s.shape[0]
    if s.shape[0] != s.shape[1] or h % grid:
        raise ValueError(f"a square map divisible into {grid} x {grid} blocks is needed, got {s.shape}")
    k = h // grid
    return s.reshape(grid, k, grid, k).sum(axis=(1, 3))


def _is_grid(saliency: np.ndarray) -> bool:
    return np.asarray(saliency).shape == (GRID, GRID)


def energy_inside(saliency: np.ndarray, boxes: Sequence[Sequence[float]]) -> float:
    """E(M) of E33 on the 4 x 4 grid, or the energy inside the box union at full canvas resolution."""

    s = np.maximum(np.asarray(saliency, dtype=np.float64), 0.0)
    if s.sum() <= 0:
        return float("nan")
    if _is_grid(s):
        return float((s * block_coverage(boxes)).sum() / s.sum())
    if s.shape != (CANVAS, CANVAS):
        raise ValueError("score a 4 x 4 block map or a full 512 x 512 canvas map")
    return float(s[pixel_mask(boxes)].sum() / s.sum())


def pointing_hit(saliency: np.ndarray, boxes: Sequence[Sequence[float]]) -> bool:
    """Hit(M) of E33 on the grid (beta of the arg-max block > 0) or the maximum pixel inside the box union."""

    s = np.asarray(saliency, dtype=np.float64)
    idx = np.unravel_index(int(np.argmax(s)), s.shape)
    if _is_grid(s):
        return bool(block_coverage(boxes)[idx] > 0)
    if s.shape != (CANVAS, CANVAS):
        raise ValueError("score a 4 x 4 block map or a full 512 x 512 canvas map")
    return bool(pixel_mask(boxes)[idx])


def null_maps(kind: str, shape: tuple[int, int]) -> np.ndarray:
    """Centre and uniform null saliency maps on the grid (4 x 4) or the canvas (512 x 512)."""

    if kind == "uniform":
        return np.full(shape, 1.0 / (shape[0] * shape[1]))
    if kind != "centre":
        raise ValueError(f"unknown null map {kind!r}; expected 'centre' or 'uniform'")
    if tuple(shape) == (GRID, GRID):
        m = np.zeros(shape)
        m[1:3, 1:3] = 0.25
        return m
    if tuple(shape) == (CANVAS, CANVAS):
        c = np.arange(CANVAS) + 0.5 - CANVAS / 2
        g = np.exp(-0.5 * (c / CENTRE_SD_PX) ** 2)
        m = np.outer(g, g)
        return m / m.sum()
    raise ValueError("null maps exist for the 4 x 4 grid and the 512 x 512 canvas only")
