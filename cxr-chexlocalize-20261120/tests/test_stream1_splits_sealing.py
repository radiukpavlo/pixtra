"""Synthetic controls for S01 grouping and pre-freeze outcome sealing."""
import hashlib

import pandas as pd
import pytest

from cxr_audit.data.splits import (
    LeakageError,
    assign_validation_subroles,
    outer_folds,
    patient_stratum,
    select_anchors,
)
from cxr_audit.provenance.gating import MarkerInvalid, MarkerMissing
from cxr_audit.provenance.sealing import (
    load_outcomes,
    seal_partition,
    substitute_sentinels,
)


def test_validation_exact_hash_rule_and_permutation():
    strata = {f"padchest_gr/p{i}": "positive" for i in range(7)} | {"padchest_gr/single": "negative"}
    result = assign_validation_subroles(strata)
    order = sorted((p for p in strata if p != "padchest_gr/single"),
                   key=lambda p: (hashlib.sha256(("validation-v3|" + p).encode()).hexdigest(), p))
    assert [result[p] for p in order] == ["validation_select", "validation_gate"] * 3 + ["validation_select"]
    assert result["padchest_gr/single"] == "validation_select"
    assert result == assign_validation_subroles(dict(reversed(list(strata.items()))))


def test_outer_folds_are_patient_grouped_and_balanced():
    patients = {f"pcgr:{i}": i % 2 for i in range(31)}
    folds = outer_folds(patients)
    assert folds == outer_folds(dict(reversed(list(patients.items()))))
    for label in (0, 1):
        sizes = [sum(patients[p] == label and fold == k for p, fold in folds.items()) for k in range(5)]
        assert max(sizes) - min(sizes) <= 1
    with pytest.raises(ValueError):
        outer_folds({"p": "unknown"})


def test_patient_stratum_does_not_turn_missing_into_negative():
    assert patient_stratum([0, None]) == "indeterminate"
    assert patient_stratum([None, 1]) == "positive"
    assert patient_stratum([0, 0]) == "negative"
    with pytest.raises(ValueError):
        patient_stratum([-1])


def test_anchor_order_and_duplicate_patient_link():
    assert select_anchors({"p": ["a", "b"]}) == select_anchors({"p": ["b", "a"]})
    with pytest.raises(LeakageError):
        select_anchors({"p": ["a"], "q": ["a"]})


def test_sentinels_remove_all_selected_values_without_mutating_input(tmp_path):
    original = pd.DataFrame({"key": ["synthetic"], "value": [1.0], "state": ["OBSERVED"]})
    sealed, flag = seal_partition(original, ["value", "state"], partition="validation_select", run_root=tmp_path)
    assert flag and sealed[["value", "state"]].isna().all().all()
    assert original.value.iloc[0] == 1.0 and sealed.key.equals(original.key)
    with pytest.raises(ValueError):
        substitute_sentinels(original, ["absent"])


def test_gate_checks_before_outcome_file_access(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Sealed file was opened")
    monkeypatch.setattr(pd, "read_parquet", forbidden)
    with pytest.raises(MarkerMissing):
        load_outcomes(tmp_path / "nonexistent.parquet", partition="test", run_root=tmp_path)
    with pytest.raises(PermissionError):
        load_outcomes(tmp_path / "nonexistent.parquet", partition="test", run_root=tmp_path, purpose="latents")
    (tmp_path / "PROTOCOL_TAG.json").write_text("{}")
    with pytest.raises(MarkerInvalid):
        seal_partition(pd.DataFrame({"v": [1]}), ["v"], partition="validation_select", run_root=tmp_path)


def test_validation_namespace_is_required():
    with pytest.raises(ValueError, match="namespaced"):
        assign_validation_subroles({"unprefixed": "positive"})
