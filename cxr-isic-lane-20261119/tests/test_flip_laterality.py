"""Laterality flip agreement of the S17 diagnostic (``stageio.audit``; Codex review of c37f994, finding 7): unresolved
side states have no category, eligibility needs a category before and after flipping, and no comparison is NE."""

from __future__ import annotations

import pytest

from cxr_audit.stageio.audit import _category, laterality_summary


def test_resolved_side_states_give_the_four_categories_and_unresolved_ones_none():
    left = ["present", "absent", "present", "absent", "uncertain", None, "present"]
    right = ["absent", "present", "present", "absent", "absent", "absent", "uncertain"]
    assert _category(left, right) == ["left", "right", "bilateral", "none", None, None, None]


def test_valid_mirror_cases_agree_and_a_non_mirrored_flip_does_not():
    plain = ["left", "right", "bilateral", "none"]
    flipped = ["right", "left", "bilateral", "none"]
    rec = laterality_summary(plain, flipped)
    assert rec["status"] == "OK" and rec["agreement"] == 1.0 and rec["n_eligible"] == 4 and rec["n_undefined"] == 0
    assert laterality_summary(["left", "none"], ["left", "none"])["agreement"] == pytest.approx(0.5)


def test_mixed_resolved_and_unresolved_images_count_only_defined_comparisons():
    plain = _category(["present", "uncertain", "absent", "present"], ["absent", "absent", "absent", "absent"])
    flipped = _category(["absent", "absent", None, "present"], ["present", "absent", "absent", "absent"])
    rec = laterality_summary(plain, flipped)        # image 2 unresolved before, image 3 after: two comparisons
    assert (rec["n_total"], rec["n_eligible"], rec["n_undefined"]) == (4, 2, 2)
    assert (rec["n_unresolved_plain"], rec["n_unresolved_flipped"]) == (1, 1)
    assert rec["agreement"] == pytest.approx(0.5)  # left -> right agrees; left -> left does not


def test_all_unresolved_images_are_ne_never_perfect_agreement():
    plain = _category(["uncertain"] * 3, ["uncertain", None, "absent"])
    rec = laterality_summary(plain, plain)
    assert rec["status"] == "NE" and rec["agreement"] is None and rec["n_eligible"] == 0 and rec["n_undefined"] == 3
