"""The S01/S02 stage-entry gate must precede all restricted input access."""
from pathlib import Path

import pytest
from test_stream1_padchest_adapter import release_fixture

from cxr_audit import cli
from cxr_audit.data import (
    fold_verification,
    padchest_canvas,
    padchest_gr,
)
from cxr_audit.provenance import stage_start


@pytest.mark.parametrize("mode", ["S01", "S01-folds", "S01-schemas", "S02"])
@pytest.mark.parametrize("state", [
    {"commit": "a" * 40, "dirty": True},
    {"commit": "a" * 40, "dirty": "unknown"},
    {"commit": "unknown", "dirty": False},
    {"commit": "a" * 40, "dirty": 0},
])
def test_unclean_or_unverified_code_refuses_before_any_input(tmp_path, monkeypatch, capsys, mode, state):
    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {**state, "branch": "PRIVATE_SYNTHETIC_BRANCH"})
    def forbidden(*args, **kwargs):
        raise AssertionError("restricted input reached before clean-code gate")
    monkeypatch.setattr(padchest_gr, "load_release", forbidden)
    monkeypatch.setattr(fold_verification, "compare_saved_folds", forbidden)
    monkeypatch.setattr(padchest_canvas, "build_padchest_cache", forbidden)
    if mode == "S02":
        args = ["S02", "--dataset", "padchest_gr", "--source-manifest", "absent.json", "--out", str(tmp_path / "cache")]
    else:
        args = ["S01", "--run-id", "synthetic-code-gate", "--out", str(tmp_path / "candidate")]
        if mode == "S01-schemas":
            args += ["--schema-only"]
        if mode == "S01-folds":
            args += ["--verify-folds", "--candidate-manifest", "absent.json",
                     "--saved-folds-receipt", "absent-saved.json", "--data-root", "absent-root"]
    assert cli.main(args) == cli.EXIT_REFUSED
    output = capsys.readouterr()
    assert "SOP-05" in output.err
    assert "PRIVATE_SYNTHETIC_BRANCH" not in output.err and not output.out
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["S01", "S01-folds", "S01-schemas", "S02"])
def test_clean_detached_commit_reaches_authorized_kernel(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "b" * 40, "dirty": False, "branch": "HEAD"})
    expected = {"synthetic_kernel_reached": True}
    if mode == "S02":
        monkeypatch.setattr(padchest_canvas, "build_padchest_cache", lambda **kw: expected)
        result = padchest_canvas.canvas_cache(dataset="padchest_gr", run_id="synthetic-s02", source_manifest="fixture.json", out="fixture-out")
    elif mode == "S01-schemas":
        result = padchest_gr.cohort_build(run_id="synthetic-code-gate", schema_only=True, out=tmp_path / "schemas")
        expected = {"stage": "S01", "status": "BLOCKED_DATA_ACCESS", "produced": "schemas_only"}
    elif mode == "S01-folds":
        monkeypatch.setattr(fold_verification, "compare_saved_folds", lambda **kw: expected)
        result = padchest_gr.cohort_build(run_id="synthetic-code-gate", verify_folds=True,
                                         candidate_manifest="fixture.json", saved_folds_receipt="saved.json",
                                         data_root="fixture-root", out="fixture-out")
    else:
        root, binding, _ = release_fixture.__wrapped__(tmp_path)
        out = tmp_path / "candidate"
        result = padchest_gr.cohort_build(run_id="synthetic-code-gate", binding=binding, data_root=root, out=out)
        assert result["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
        assert result["code_execution"]["code_commit"] == "b" * 40 and result["code_execution"]["dirty"] is False
        assert (out / "train/B_padchest_gr.parquet").is_file()
        return
    assert result == expected


def test_chexpert_delegate_does_not_use_the_new_padchest_gate(monkeypatch):
    def forbidden():
        raise AssertionError("new PadChest preflight reached the frozen CheXpert path")
    monkeypatch.setattr(padchest_canvas, "require_clean_checkout", forbidden)
    monkeypatch.setattr(padchest_canvas.canvas, "canvas_cache", lambda **kw: {"synthetic_delegate": kw})
    assert padchest_canvas.canvas_cache(dataset="chexpert", workers=2) == {
        "synthetic_delegate": {"dataset": "chexpert", "workers": 2}}


def test_config_override_cannot_bless_uncommitted_executing_code(tmp_path, monkeypatch):
    unrelated_clean_clone = tmp_path / "other-clone"
    monkeypatch.setenv("CXR_AUDIT_REPO", str(unrelated_clean_clone))
    seen = []
    def inspect(repo=None):
        seen.append(repo)
        return {"commit": "c" * 40, "dirty": repo != unrelated_clean_clone}
    monkeypatch.setattr(stage_start, "git_state", inspect)
    with pytest.raises(PermissionError, match="SOP-05"):
        stage_start.require_clean_checkout()
    assert seen == [Path(stage_start.__file__).resolve().parents[3]]
