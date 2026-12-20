"""Additional adversarial geometry controls: no image data."""
import math

import numpy as np
import pytest

from cxr_audit.semantics.geometry import (
    geometry,
    mask_geometry,
    rasterize,
    union_moments,
)


@pytest.mark.parametrize("box", [[0, 0, math.nan, 1], [0, 0, math.inf, 1], [0, 0, 0, 1], [-0.01, 0, 1, 1]])
def test_invalid_rectangles_are_refused(box):
    with pytest.raises(ValueError):
        geometry([box], 10, 10)


def test_duplicate_and_nested_boxes_do_not_double_count():
    boxes = [[0, 0, 10, 10], [0, 0, 10, 10], [2, 2, 3, 3]]
    assert geometry(boxes, 10, 10)["box_n"] == 2
    assert union_moments(boxes) == (100.0, 500.0, 500.0)


def test_fractional_pixel_edges_use_centres():
    result = rasterize([[0.5, 0.5, 1.5, 1.5]], 2, 2)
    assert result.tolist() == [[True, False], [False, False]]


def test_empty_mask_refused_before_division():
    empty = np.zeros((9, 9), dtype=bool)
    with pytest.raises(ValueError, match="Empty"):
        mask_geometry([], left_lung=empty, right_lung=~empty, width=9, height=9)
