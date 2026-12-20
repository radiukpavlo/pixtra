"""Synthetic S01 input-drift controls: preserve source and refuse publication."""
import json

import pytest
import test_stream1_padchest_adapter as adapter
from test_stream1_mask_diagnostics import mask_row

from cxr_audit.data import padchest_gr, padchest_tables
from cxr_audit.data.chexmask import DECODER_COMMIT, DECODER_FORMAT
from cxr_audit.data.padchest_gr import BindingError, load_release
from cxr_audit.provenance.hashing import sha256_file


def fixture(tmp_path):
    root, config, binding = adapter.release_fixture.__wrapped__(tmp_path)
    mask = root / "masks.csv"
    mask.write_text(adapter.csv_text([mask_row()]))
    binding["runtime"].update(mask_source=adapter.receipt(mask, root),
                             mask_decoder={"commit": DECODER_COMMIT, "format": DECODER_FORMAT, "verified": True})
    config.write_text(json.dumps(binding))
    paths = {"binding": config, "annotations": root / "reports.json", "master": root / "master.zip",
             "projection": root / "projection.csv", "index": root / "split_index.csv",
             "frame": root / "images.json", "landmark": root / "synthetic-landmark-0.json",
             "mask": mask, "image": root / "synthetic0.png"}
    return root, config, paths


def change_file(path, mutation):
    if mutation == "replace":
        data = path.read_bytes() + b" \n"
        path.write_bytes(data)
        return data
    path.unlink()
    return None


@pytest.mark.parametrize("target", ["binding", "annotations", "master", "projection", "index"])
@pytest.mark.parametrize("mutation", ["replace", "delete"])
def test_release_refuses_inputs_changed_while_loading(tmp_path, monkeypatch, target, mutation):
    root, config, paths = fixture(tmp_path)
    original = padchest_gr._csv
    altered = []

    def read_then_change(path, *args, **kwargs):
        result = original(path, *args, **kwargs)
        if path.name == "projection.csv":
            altered.append(change_file(paths[target], mutation))
        return result

    monkeypatch.setattr(padchest_gr, "_csv", read_then_change)
    with pytest.raises(BindingError, match="S01 source changed") as error:
        load_release(config, root=root)
    assert len(altered) == 1
    assert str(paths[target]) not in str(error.value)
    assert paths[target].read_bytes() == altered[0] if mutation == "replace" else not paths[target].exists()


@pytest.mark.parametrize("target", ["binding", "annotations", "master", "projection", "index", "frame", "landmark", "mask", "image"])
@pytest.mark.parametrize("moment", ["construction", "publication"])
@pytest.mark.parametrize("mutation", ["replace", "delete"])
def test_changed_source_cannot_publish_s01_candidate(tmp_path, monkeypatch, target, moment, mutation):
    root, config, paths = fixture(tmp_path)
    release = load_release(config, root=root)
    out = tmp_path / "candidate"
    pending = tmp_path / "candidate.pending"
    changed = []

    def mutate_once():
        if not changed:
            changed.append(change_file(paths[target], mutation))

    if moment == "construction":
        original = padchest_tables.inspect_image

        def inspect_then_change(*args, **kwargs):
            result = original(*args, **kwargs)
            mutate_once()
            return result

        monkeypatch.setattr(padchest_tables, "inspect_image", inspect_then_change)
    else:
        original = padchest_tables.write_json_atomic

        def write_then_change(path, record):
            result = original(path, record)
            if path.name == "B_padchest_gr.manifest.json":
                mutate_once()
            return result

        monkeypatch.setattr(padchest_tables, "write_json_atomic", write_then_change)
    with pytest.raises(BindingError, match="S01 source changed") as error:
        padchest_tables.build_training_tables(release, out)
    assert len(changed) == 1 and not out.exists()
    assert str(paths[target]) not in str(error.value)
    assert paths[target].read_bytes() == changed[0] if mutation == "replace" else not paths[target].exists()
    if moment == "publication":
        assert pending.is_dir() and list(pending.rglob("*.parquet"))
        assert (pending / "B_padchest_gr.manifest.json").is_file()
    else:
        assert not pending.exists()


def test_changed_loaded_binding_refuses_before_frame_read(tmp_path, monkeypatch):
    root, config, _ = fixture(tmp_path)
    release = load_release(config, root=root)
    release.binding["runtime"]["dataset_version"] = "unbound synthetic version"
    monkeypatch.setattr(padchest_tables, "verify_source", lambda *args: pytest.fail("Frame source accessed with altered binding"))
    with pytest.raises(BindingError, match="S01 source changed"):
        padchest_tables.build_training_tables(release, tmp_path / "candidate")
    assert not (tmp_path / "candidate.pending").exists()


def test_sources_unchanged_produces_original_binding_hash_and_checked_candidate(tmp_path):
    root, config, _ = fixture(tmp_path)
    release = load_release(config, root=root)
    assert release.binding_sha256 == sha256_file(config)
    report = padchest_tables.build_training_tables(release, tmp_path / "candidate")
    assert "source_snapshot_before_publication" in report["checks_passed"]
    assert report["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
    assert "full_S01_acceptance" in report["pending_checks"]
