"""Synthetic S01 configuration snapshots: fail before output on policy drift."""
import json

import pytest
import test_stream1_padchest_adapter as adapter

from cxr_audit.data import padchest_tables
from cxr_audit.data.padchest_gr import BindingError, load_release
from cxr_audit.provenance.hashing import sha256_json
from cxr_audit.semantics import build_b
from cxr_audit.semantics.geometry import MaskPolicy, load_mask_policy


@pytest.mark.parametrize("threshold", [True, False, 0, -1, 1.5, "100", None])
def test_invalid_head_threshold_refuses_before_image_access(tmp_path, monkeypatch, threshold):
    root, binding, _ = adapter.release_fixture.__wrapped__(tmp_path)
    release = load_release(binding, root=root)
    monkeypatch.setattr(padchest_tables, "load_yaml", lambda _: {"heads": {"min_positive_train_studies": threshold}})

    def forbidden(*args, **kwargs):
        pytest.fail("S01 opened an image before validating the head-selection threshold")

    monkeypatch.setattr(padchest_tables, "inspect_image", forbidden)
    out = tmp_path / "built"
    with pytest.raises(BindingError, match="head-selection threshold"):
        padchest_tables.build_training_tables(release, out)
    assert not out.exists() and not out.with_name(out.name + ".pending").exists()


@pytest.mark.parametrize("changed", ["head_threshold", "mask_policy"])
def test_config_change_during_construction_refuses_before_output(tmp_path, monkeypatch, changed):
    root, binding, _ = adapter.release_fixture.__wrapped__(tmp_path)
    release = load_release(binding, root=root)
    state = {"threshold": 100, "mask": load_mask_policy()}
    monkeypatch.setattr(padchest_tables, "load_yaml", lambda _: {"heads": {"min_positive_train_studies": state["threshold"]}})
    monkeypatch.setattr(padchest_tables, "load_mask_policy", lambda: state["mask"])

    def change(*args, **kwargs):
        result = build_b.extract(*args, **kwargs)
        if changed == "head_threshold":
            state["threshold"] = 1
        else:
            state["mask"] = MaskPolicy(.95, .75, .75)
        return result

    monkeypatch.setattr(padchest_tables, "extract", change)
    out = tmp_path / "built"
    with pytest.raises(BindingError, match="changed during S01 construction"):
        padchest_tables.build_training_tables(release, out)
    assert not out.exists() and not out.with_name(out.name + ".pending").exists()


@pytest.mark.parametrize("threshold,expected_heads", [(100, ["Y_pcgr_core"]),
                                                     (1, ["Y_pcgr_core", "Y_aux_consolidation"])])
def test_consumed_head_policy_and_hash_are_bound_to_both_receipts(tmp_path, monkeypatch,
                                                               threshold, expected_heads):
    root, binding, _ = adapter.release_fixture.__wrapped__(tmp_path)
    release = load_release(binding, root=root)
    calls = []

    def load(path):
        calls.append(path.as_posix())
        return {"heads": {"min_positive_train_studies": threshold}}

    monkeypatch.setattr(padchest_tables, "load_yaml", load)
    out = tmp_path / "built"
    report = padchest_tables.build_training_tables(release, out)
    config = json.loads((out / "B_padchest_gr.config.json").read_text())
    saved = json.loads((out / "B_padchest_gr.manifest.json").read_text())
    policy = {"min_positive_train_studies": threshold}
    for receipt in (report, saved, config):
        assert receipt["head_selection_policy"] == policy
        assert receipt["head_selection_policy_sha256"] == sha256_json(policy)
    assert report["head_order"] == expected_heads
    assert len(calls) == 2 and all(p.endswith("configs/base_model/classifier.yaml") for p in calls)
    assert report["heads_status"] == "CANDIDATE_NOT_FROZEN"
    assert report["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
