"""S01 code identity is recorded and must remain clean through candidate publication."""
import json
from datetime import datetime

import pytest
from test_stream1_padchest_adapter import release_fixture as source_release

from cxr_audit.data import padchest_gr, padchest_tables
from cxr_audit.data.padchest_gr import BindingError, load_release
from cxr_audit.provenance import stage_start
from cxr_audit.provenance.hashing import sha256_file

release_fixture = source_release


def test_stage_candidate_records_checked_code_identity(release_fixture, tmp_path, monkeypatch):
    root, config, _ = release_fixture
    seen = []

    def clean(*args):
        seen.append(args)
        return {"commit": "a" * 40, "dirty": False, "branch": "PRIVATE_SYNTHETIC_BRANCH"}

    monkeypatch.setattr(stage_start, "git_state", clean)
    out = tmp_path / "candidate"
    report = padchest_gr.cohort_build(run_id="synthetic-execution", binding=config, data_root=root, out=out)
    saved = json.loads((out / "code_execution.json").read_text())
    assert saved == report["code_execution"]
    assert saved["schema"] == "cxr_audit.code_execution/1"
    assert saved["stage"] == "S01" and saved["run_id"] == "synthetic-execution"
    assert saved["code_commit"] == "a" * 40 and saved["dirty"] is False
    assert saved["scope"] == "code_identity_only"
    assert datetime.fromisoformat(saved["started_utc"]).tzinfo is not None
    assert datetime.fromisoformat(saved["recorded_utc"]).tzinfo is not None
    assert "branch" not in saved and "PRIVATE_SYNTHETIC_BRANCH" not in json.dumps(report)
    assert report["files"]["code_execution.json"] == sha256_file(out / "code_execution.json")
    assert len(seen) >= 2
    assert report["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
    assert "full_stage_provenance" in report["pending_checks"]


@pytest.mark.parametrize("moment", ["construction", "publication"])
@pytest.mark.parametrize("change", ["commit", "dirty", "unknown"])
def test_code_change_prevents_final_candidate(release_fixture, tmp_path, monkeypatch, moment, change):
    root, config, _ = release_fixture
    state = {"commit": "a" * 40, "dirty": False, "branch": "PRIVATE_SYNTHETIC_BRANCH"}
    monkeypatch.setattr(stage_start, "git_state", lambda *args: dict(state))
    out = tmp_path / "candidate"
    pending = tmp_path / "candidate.pending"

    def mutate():
        state.update({"commit": "b" * 40} if change == "commit" else
                     {"dirty": True} if change == "dirty" else {"commit": "unknown"})

    if moment == "construction":
        original = padchest_tables.inspect_image

        def alter(*args, **kwargs):
            result = original(*args, **kwargs)
            mutate()
            return result

        monkeypatch.setattr(padchest_tables, "inspect_image", alter)
    else:
        original = padchest_tables.write_json_atomic

        def alter(path, record):
            result = original(path, record)
            if path.name == "B_padchest_gr.manifest.json":
                mutate()
            return result

        monkeypatch.setattr(padchest_tables, "write_json_atomic", alter)
    with pytest.raises(BindingError, match="S01 source validation/build failed") as error:
        padchest_gr.cohort_build(run_id="synthetic-execution", binding=config, data_root=root, out=out)
    assert "PRIVATE_SYNTHETIC_BRANCH" not in str(error.value)
    assert not out.exists() and pending.is_dir()
    assert list(pending.rglob("*.parquet"))


def test_direct_kernel_does_not_invent_stage_provenance(release_fixture, tmp_path):
    root, config, _ = release_fixture
    out = tmp_path / "kernel"
    report = padchest_tables.build_training_tables(load_release(config, root=root), out)
    assert report["code_execution"] is None
    assert "code_execution.json" not in report["files"]
    assert not (out / "code_execution.json").exists()
    assert "full_stage_provenance" in report["pending_checks"]
