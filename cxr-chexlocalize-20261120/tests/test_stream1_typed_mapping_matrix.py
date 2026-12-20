"""The agreed v2 core-geometry truth table; no real inputs or admission."""
from itertools import product

import numpy as np
import pytest

from cxr_audit.cloud import typed_transport as tt
from cxr_audit.cloud.allowlist import CloudPolicyError

BOX = [[1.0, 1.0, 5.0, 6.0]]
REFUSE = {
    "negative_not_localizable_null": (0, 1, "NOT_LOCALIZABLE", None),
    "negative_observed_with_box": (0, 1, "OBSERVED", BOX),
    "negative_observed_null": (0, 1, "OBSERVED", None),
    "masked_core_observed_empty": (0, 0, "OBSERVED", []),
    "masked_core_observed_box": (0, 0, "OBSERVED", BOX),
    "masked_core_uncertain_empty_list": (0, 0, "UNCERTAIN", []),
    "masked_core_qc_blocked_box": (0, 0, "QC_BLOCKED", BOX),
    "masked_core_not_localizable_null": (0, 0, "NOT_LOCALIZABLE", None),
    "positive_not_localizable_empty_list": (1, 1, "NOT_LOCALIZABLE", []),
    "positive_not_localizable_box": (1, 1, "NOT_LOCALIZABLE", BOX),
    "positive_uncertain_null": (1, 1, "UNCERTAIN", None),
    "positive_qc_blocked_null": (1, 1, "QC_BLOCKED", None),
    "unknown_state_conflict": (0, 0, "CONFLICT", None),
    "unknown_state_not_applicable": (0, 1, "NOT_APPLICABLE", []),
    "box_beyond_canvas": (1, 1, "OBSERVED", [[1.0, 1.0, 512.5, 6.0]]),
    "box_negative_coordinate": (1, 1, "OBSERVED", [[-0.5, 1.0, 5.0, 6.0]]),
    "box_zero_height": (1, 1, "OBSERVED", [[1.0, 6.0, 5.0, 6.0]]),
    "box_inf": (1, 1, "OBSERVED", [[1.0, 1.0, float("inf"), 6.0]]),
    "label_bool": (True, 1, "OBSERVED", BOX),
}
ACCEPT = {
    "positive_observed_box": (1, 1, "OBSERVED", BOX),
    "positive_observed_edge_512": (1, 1, "OBSERVED", [[0.0, -0.0, 512.0, 512.0]]),
    "negative_observed_empty": (0, 1, "OBSERVED", []),
    "positive_not_localizable_null": (1, 1, "NOT_LOCALIZABLE", None),
    "masked_core_uncertain_null": (0, 0, "UNCERTAIN", None),
    "masked_core_qc_blocked_null": (0, 0, "QC_BLOCKED", None),
}


def row(case):
    label, mask, state, boxes = case
    return {"labels": [label, 0], "label_mask": [mask, 0], "box_state": state, "boxes": boxes}


@pytest.mark.parametrize("case", list(REFUSE.values()), ids=list(REFUSE))
def test_off_mapping_core_geometry_refuses(case):
    with pytest.raises(CloudPolicyError):
        tt.geometry(row(case), 2)


@pytest.mark.parametrize("case", list(ACCEPT.values()), ids=list(ACCEPT))
def test_agreed_core_geometry_preserves_null_empty_and_float64_bits(case):
    result = tt.geometry(row(case), 2)
    if case[3] is None:
        assert result is None
    else:
        expected = np.asarray(case[3], dtype=np.float64).reshape(-1, 4)
        assert result.dtype == np.dtype("float64")
        assert result.shape == expected.shape and result.tobytes() == expected.tobytes()


# Independent contract truth table, not branches copied from the producer.
STATES = ("OBSERVED", "NOT_LOCALIZABLE", "UNCERTAIN", "QC_BLOCKED")
BOX_FORMS = {"null": None, "empty": [], "box": BOX}
AGREED_GRID_CELLS = {
    (0, 0, "UNCERTAIN", "null"),
    (0, 0, "QC_BLOCKED", "null"),
    (1, 1, "OBSERVED", "box"),
    (1, 1, "NOT_LOCALIZABLE", "null"),
    (0, 1, "OBSERVED", "empty"),
}
GRID = [
    pytest.param(label, mask, state, form, id=f"{name}-{state}-{form}")
    for (name, label, mask), state, form in product(
        (("masked", 0, 0), ("negative", 0, 1), ("positive", 1, 1)), STATES, BOX_FORMS
    )
]


@pytest.mark.parametrize("label,mask,state,form", GRID)
def test_complete_core_state_box_truth_table(label, mask, state, form):
    case = (label, mask, state, BOX_FORMS[form])
    if (label, mask, state, form) not in AGREED_GRID_CELLS:
        with pytest.raises(CloudPolicyError):
            tt.geometry(row(case), 2)
    else:
        result = tt.geometry(row(case), 2)
        if case[3] is None:
            assert result is None
        else:
            expected = np.asarray(case[3], dtype=np.float64).reshape(-1, 4)
            assert result.dtype == np.dtype("float64")
            assert result.shape == expected.shape and result.tobytes() == expected.tobytes()


@pytest.mark.parametrize("state", STATES)
def test_masked_label_requires_zero_placeholder_in_every_state(state):
    with pytest.raises(CloudPolicyError):
        tt.geometry(row((1, 0, state, None)), 2)
