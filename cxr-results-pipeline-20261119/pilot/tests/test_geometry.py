"""Synthetic controls for the exact rectangle-union and mask geometry (never cohort results)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxr_pilot import geometry as G  # noqa: E402


def test_union_counts_overlap_once_and_bands_sum():
    r = np.array([[0.1, 0.1, 0.5, 0.5], [0.3, 0.3, 0.7, 0.9]])
    g = G.box_geometry(r)
    assert g["box_union_fraction"] == pytest.approx(0.16 + 0.24 - 0.04)
    assert sum(g[f"box_band_{b}_fraction"] for b in ("top", "middle", "bottom")) == pytest.approx(g["box_union_fraction"], abs=1e-12)
    assert g["box_n"] == 2 and g["box_band_count"] == 3
    assert g["box_span_width"] == pytest.approx(0.6) and g["box_span_height"] == pytest.approx(0.8)


def test_centroid_of_single_box_and_duplicates():
    g = G.box_geometry(np.array([[0.2, 0.4, 0.6, 0.8], [0.2, 0.4, 0.6, 0.8]]))
    assert g["box_n"] == 1
    assert g["box_centroid_x"] == pytest.approx(0.4) and g["box_centroid_y"] == pytest.approx(0.6)


def test_empty_inventory_zeros_and_undefined_centroid():
    g = G.box_geometry(np.zeros((0, 4)))
    assert g["box_union_fraction"] == 0 and np.isnan(g["box_centroid_x"]) and g["box_band_count"] == 0


def test_degenerate_rejected():
    with pytest.raises(ValueError):
        G.box_geometry(np.array([[0.5, 0.1, 0.5, 0.2]]))


def test_rle_roundtrip_and_mask_geometry():
    H, W = 60, 80
    left = np.zeros((H, W), bool); left[10:50, 45:70] = True      # patient-left lung at image right
    right = np.zeros((H, W), bool); right[10:50, 10:35] = True
    heart = np.zeros((H, W), bool); heart[30:48, 38:60] = True
    flat = np.concatenate([[0], left.ravel().astype(int), [0]])
    runs = np.where(flat[1:] != flat[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    assert (G.rle_decode(" ".join(map(str, runs)), H, W) == left).all()
    assert G.orientation_check(left, right, heart)["verified"]
    assert not G.orientation_check(right, left, heart)["verified"]
    u = G.rasterize(np.array([[10 / W, 10 / H, 35 / W, 50 / H]]), H, W)       # exactly the right lung
    g = G.mask_geometry(u, left, right, heart)
    assert g["mask_opacity_lung_fraction_right"] == pytest.approx(1.0)
    assert g["mask_opacity_lung_fraction_left"] == 0.0
    assert g["mask_box_side_right"] == 1 and g["mask_box_side_left"] == 0 and g["mask_box_bilateral"] == 0
    assert g["mask_zone_count"] == 3
    assert g["mask_opacity_lung_fraction"] == pytest.approx(0.5)
