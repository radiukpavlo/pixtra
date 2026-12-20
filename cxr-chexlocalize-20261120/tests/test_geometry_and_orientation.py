"""Rectangle geometry, mask zones and orientation (Section 15.2 items 4-5; Sections 6.4, 7.5)."""
from __future__ import annotations

import math

import pytest
from conftest import require_module


@pytest.fixture
def geom():
    return require_module("cxr_audit.semantics.geometry")


def test_union_area_counts_overlap_once(geom):
    g = geom.geometry([[0, 0, 60, 60], [40, 0, 100, 60]], width=100, height=100)
    assert math.isclose(g["box_union_fraction"], 0.6)
    assert math.isclose(g["box_centroid_x"], 0.5)
    assert g["box_n"] == 2


def test_band_identity_and_count(geom):
    g = geom.geometry([[0, 0, 100, 50]], width=100, height=99)
    total = g["box_band_top_fraction"] + g["box_band_middle_fraction"] + g["box_band_bottom_fraction"]
    assert math.isclose(total, g["box_union_fraction"], abs_tol=1e-10)
    assert g["box_band_count"] == 2


def test_empty_inventory_gives_zero_extent_and_undefined_centroid(geom):
    g = geom.geometry([], width=100, height=100)
    assert g["box_union_fraction"] == 0.0 and g["box_centroid_x"] is None and g["box_span_width"] == 0.0


def test_out_of_image_box_is_rejected_not_clipped(geom):
    with pytest.raises(ValueError):
        geom.geometry([[0, 0, 101, 100]], width=100, height=100)


def test_mask_zone_fractions_and_side_flags(geom):
    import numpy as np

    left = np.zeros((90, 100), dtype=bool)
    right = np.zeros((90, 100), dtype=bool)
    right[:, 10:45] = True  # patient-right lung occupies image-left
    left[:, 55:90] = True
    # a box covering exactly the right lung
    m = geom.mask_geometry([[10, 0, 45, 90]], left_lung=left, right_lung=right, width=100, height=90)
    assert m["mask_box_side_right"] is True and m["mask_box_side_left"] is False
    assert math.isclose(m["mask_opacity_lung_fraction_right"], 1.0)
    assert math.isclose(m["mask_opacity_lung_fraction"], 0.5)
    for zone in ("ru", "rm", "rl"):
        assert math.isclose(m[f"mask_zone_frac_{zone}"], 1.0)
    for zone in ("lu", "lm", "ll"):
        assert m[f"mask_zone_frac_{zone}"] == 0.0
    assert m["mask_zone_count"] == 3


def test_orientation_check_detects_mirrored_masks(geom):
    import numpy as np

    left = np.zeros((90, 100), dtype=bool)
    right = np.zeros((90, 100), dtype=bool)
    heart = np.zeros((90, 100), dtype=bool)
    right[:, 10:45] = True
    left[:, 55:90] = True
    heart[40:80, 45:70] = True  # heart centroid toward patient-left
    assert geom.orientation_check(left_lung=left, right_lung=right, heart=heart) == "passed"
    assert geom.orientation_check(left_lung=right, right_lung=left, heart=heart) == "failed"
