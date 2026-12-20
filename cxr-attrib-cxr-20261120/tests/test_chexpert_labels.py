"""CheXpert label coding for S05 (ADR-0004 decision 34; D52): -1 masked, blank counts as negative."""
from __future__ import annotations

import pytest
from conftest import REPO, require_module

np = pytest.importorskip("numpy")
yaml = pytest.importorskip("yaml")
chexpert = require_module("cxr_audit.data.chexpert")


def test_blank_counts_as_negative_and_uncertain_is_masked():
    targets, mask = chexpert.uignore_targets([[1.0, 0.0, -1.0, float("nan")]])
    assert targets.tolist() == [[1.0, 0.0, 0.0, 0.0]] and mask.tolist() == [[True, True, False, True]]
    assert targets.dtype == np.float32


def test_unknown_codes_are_refused():
    with pytest.raises(ValueError):
        chexpert.uignore_targets([2.0])


def test_observations_and_blank_coding_match_the_config():
    p = yaml.safe_load((REPO / "configs" / "v4" / "pretraining.yaml").read_text(encoding="utf-8"))
    assert chexpert.OBSERVATIONS == tuple(p["data"]["observations"]) and p["data"]["blank"] == "negative_zero"
