"""Synthetic S01 study-cache cuts, integrity refusals and unchanged scientific outputs."""
import json

import pytest
from test_stream1_publication import inventory
from test_stream1_source_stability import fixture as masked_fixture

from cxr_audit.cli import build_parser
from cxr_audit.data import cohort_units, padchest_gr, padchest_tables
from cxr_audit.data.padchest_gr import BindingError, load_release
from cxr_audit.provenance import stage_start


@pytest.fixture
def options(tmp_path, monkeypatch):
    root, config, _ = masked_fixture(tmp_path)
    state = {"commit": "a" * 40, "dirty": False}
    monkeypatch.setattr(stage_start, "git_state", lambda *args: dict(state))
    return {"run_id": "synthetic-unit-recovery", "binding": config, "data_root": root,
            "out": tmp_path / "candidate", "unit_cache": tmp_path / "units", "unit_size": 1}, state


@pytest.fixture
def interrupted(options, monkeypatch):
    config, state = options
    original = padchest_tables.inspect_image

    def cut(root, source, receipt):
        if receipt["image_id"] == "synthetic1.png":
            raise OSError("PRIVATE_SYNTHETIC_CUT")
        return original(root, source, receipt)

    monkeypatch.setattr(padchest_tables, "inspect_image", cut)
    with pytest.raises(BindingError, match="S01 source validation/build failed") as error:
        padchest_gr.cohort_build(**config)
    assert "PRIVATE" not in str(error.value)
    monkeypatch.setattr(padchest_tables, "inspect_image", original)
    assert (config["unit_cache"] / "unit-000000/receipt.json").is_file()
    assert len(list(config["unit_cache"].glob("*.partial"))) == 1
    assert not config["out"].exists() and not config["out"].with_suffix(".pending").exists()
    return config, state


def test_resume_skips_verified_study_and_matches_uninterrupted_outputs(interrupted, monkeypatch, tmp_path):
    options, _ = interrupted
    cache = options["unit_cache"]
    first = inventory(cache / "unit-000000")
    partial, = cache.glob("*.partial")
    original = padchest_tables.inspect_image
    decoded = []

    def inspect(root, source, receipt):
        decoded.append(receipt["image_id"])
        return original(root, source, receipt)

    monkeypatch.setattr(padchest_tables, "inspect_image", inspect)
    resumed = padchest_gr.cohort_build(**options)
    assert decoded == ["synthetic1.png", "synthetic2.png"]
    assert inventory(cache / "unit-000000") == first and partial.is_dir()
    use = json.loads((options["out"] / "study_cache_use.json").read_text())
    assert (use["units_computed"], use["units_reused"]) == (2, 1)
    assert sum(unit["source_count"] for unit in use["units"]) == 3
    assert use["full_resume_acceptance"] is False and use["lost_work_seconds"] is None
    assert "resume_acceptance" in resumed["pending_checks"]
    plain = {k: v for k, v in options.items() if k not in {"unit_cache", "unit_size", "out"}}
    baseline = padchest_gr.cohort_build(**plain, out=tmp_path / "baseline")
    # Every scientific payload, including geometry, mask/QC and labels, remains byte-identical.
    for path, digest in baseline["files"].items():
        if path != "code_execution.json":
            assert resumed["files"][path] == digest, path
    assert resumed["included"] == baseline["included"] == 3
    assert resumed["partition_files"] == baseline["partition_files"]
    assert resumed["pending_checks"] == baseline["pending_checks"]


@pytest.mark.parametrize("size", [1, 2, 32])
def test_batch_size_is_operational_and_all_reuse_avoids_decode(options, monkeypatch, tmp_path, size):
    config, _ = options
    config["unit_size"] = size
    first = padchest_gr.cohort_build(**config)
    before = inventory(config["unit_cache"])
    monkeypatch.setattr(padchest_tables, "inspect_image", lambda *args: pytest.fail("Decoded reused study"))
    second = padchest_gr.cohort_build(**{**config, "out": tmp_path / "second"})
    assert inventory(config["unit_cache"]) == before
    assert first["partition_files"] == second["partition_files"]
    use = json.loads((tmp_path / "second/study_cache_use.json").read_text())
    assert use["units_computed"] == 0 and use["units_reused"] == (3 + size - 1) // size


@pytest.mark.parametrize("mutation", ["payload", "receipt", "missing", "extra", "linked_payload", "linked_unit",
                                      "identity", "identity_missing", "run", "commit", "dirty", "unit_size", "render", "source"])
def test_changed_evidence_refuses_without_overwrite(interrupted, mutation, tmp_path):
    config, state = interrupted
    config = dict(config)
    cache = config["unit_cache"]
    unit = cache / "unit-000000"
    if mutation in {"payload", "receipt"}:
        (unit / (mutation + ".json")).write_text('{}')
    elif mutation == "missing":
        (unit / "payload.json").unlink()
    elif mutation == "extra":
        (unit / "extra.tmp").write_text("preserved")
    elif mutation == "linked_payload":
        dest = tmp_path / "external.json"
        (unit / "payload.json").rename(dest)
        (unit / "payload.json").symlink_to(dest)
    elif mutation == "linked_unit":
        dest = tmp_path / "external-unit"
        unit.rename(dest)
        unit.symlink_to(dest, target_is_directory=True)
    elif mutation == "identity":
        (cache / "identity.json").write_text('{}')
    elif mutation == "identity_missing":
        (cache / "identity.json").unlink()
    elif mutation == "run":
        config["run_id"] = "different-run"
    elif mutation == "commit":
        state["commit"] = "b" * 40
    elif mutation == "dirty":
        state["dirty"] = True
    elif mutation == "unit_size":
        config["unit_size"] = 2
    elif mutation == "render":
        config["render_qc"] = True
    else:
        (config["data_root"] / "synthetic0.png").write_bytes(b"PRIVATE_SYNTHETIC_SOURCE_DRIFT")
    before = inventory(cache)
    with pytest.raises((BindingError, PermissionError)) as error:
        padchest_gr.cohort_build(**config)
    assert "PRIVATE" not in str(error.value)
    assert inventory(cache) == before and not config["out"].exists()


@pytest.mark.parametrize("field,value", [("stage", "S02"), ("dirty", 0), ("code_commit", "b" * 40),
                                        ("started_utc", "2999-01-01T00:00:00Z"), ("recorded_utc", "naive")])
def test_invalid_execution_record_is_not_reused(interrupted, field, value):
    config, _ = interrupted
    path = config["unit_cache"] / "unit-000000/receipt.json"
    receipt = json.loads(path.read_text())
    receipt["code_execution"][field] = value
    path.write_text(json.dumps(receipt))
    before = inventory(config["unit_cache"])
    with pytest.raises(BindingError, match="execution"):
        padchest_gr.cohort_build(**config)
    assert inventory(config["unit_cache"]) == before


def test_partial_write_is_preserved_and_recomputed(options, monkeypatch):
    config, _ = options
    original = cohort_units.write_json_atomic

    def cut(path, data):
        if path.name == "receipt.json":
            raise OSError("synthetic receipt cut")
        return original(path, data)

    monkeypatch.setattr(cohort_units, "write_json_atomic", cut)
    with pytest.raises(BindingError):
        padchest_gr.cohort_build(**config)
    partial, = config["unit_cache"].glob("*.partial")
    before = inventory(partial)
    assert set(before) == {"payload.json"}
    monkeypatch.setattr(cohort_units, "write_json_atomic", original)
    padchest_gr.cohort_build(**config)
    assert inventory(partial) == before
    assert len(list(config["unit_cache"].glob("unit-??????"))) == 3


@pytest.mark.parametrize("mutation", ["payload", "extra"])
def test_late_cache_drift_refuses_candidate_publication(options, monkeypatch, mutation):
    config, _ = options
    original = padchest_tables.write_json_atomic

    def mutate(path, data):
        result = original(path, data)
        if path.name == "B_padchest_gr.manifest.json":
            (config["unit_cache"] / "unit-000000" / ("payload.json" if mutation == "payload" else "extra.tmp")).write_text('{}')
        return result

    monkeypatch.setattr(padchest_tables, "write_json_atomic", mutate)
    with pytest.raises(BindingError, match="evidence changed|inventory differs"):
        padchest_gr.cohort_build(**config)
    assert not config["out"].exists() and config["out"].with_suffix(".pending").exists()


@pytest.mark.parametrize("location", ["source", "output", "pending", "ancestor", "linked"])
def test_cache_paths_cannot_overlap_evidence(options, tmp_path, location):
    config, _ = options
    choices = {"source": config["data_root"] / "units", "output": config["out"] / "units",
               "pending": config["out"].with_suffix(".pending") / "units", "ancestor": tmp_path}
    if location == "linked":
        real = tmp_path / "actual-cache"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real, target_is_directory=True)
        choices[location] = link / "units"
    with pytest.raises(BindingError, match="overlaps|linked"):
        padchest_gr.cohort_build(**{**config, "unit_cache": choices[location]})
    assert not config["out"].exists()


@pytest.mark.parametrize("mode", ["schema_only", "verify_folds", "recover_publication"])
def test_incompatible_modes_refuse_before_sources(options, monkeypatch, mode):
    config, _ = options
    monkeypatch.setattr(padchest_gr, "load_release", lambda *args, **kwargs: pytest.fail("Source opened"))
    with pytest.raises(BindingError, match="incompatible"):
        padchest_gr.cohort_build(**config, **{mode: True})


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_size_refuses_before_sources(options, monkeypatch, size):
    config, _ = options
    monkeypatch.setattr(padchest_gr, "load_release", lambda *args, **kwargs: pytest.fail("Source opened"))
    with pytest.raises(BindingError, match="positive integer"):
        padchest_gr.cohort_build(**{**config, "unit_size": size})


def test_kernel_cannot_adopt_stage_cache(options):
    config, _ = options
    release = load_release(config["binding"], root=config["data_root"])
    with pytest.raises(BindingError, match="verified stage execution"):
        padchest_tables.build_training_tables(release, config["out"], unit_cache=config["unit_cache"])
    assert not config["unit_cache"].exists()


def test_cli_unit_defaults():
    args = build_parser().parse_args(["S01", "--run-id", "synthetic", "--unit-cache", "/tmp/units"])
    assert args.unit_cache == "/tmp/units" and args.unit_size == 32


def test_decode_and_technical_exclusions_survive_reuse(options, tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image
    from test_stream1_padchest_adapter import receipt

    config, _ = options
    root = config["data_root"]
    Image.fromarray(np.zeros((10, 10), dtype=np.uint16)).save(root / "synthetic1.png")
    (root / "synthetic2.png").write_bytes(b"synthetic corrupt image")
    frames = json.loads((root / "images.json").read_text())
    for frame in frames:
        frame["source"] = receipt(root / frame["image_id"], root)
    (root / "images.json").write_text(json.dumps(frames))
    binding = json.loads(config["binding"].read_text())
    binding["runtime"]["image_manifest"] = receipt(root / "images.json", root)
    config["binding"].write_text(json.dumps(binding))
    first = padchest_gr.cohort_build(**config)
    assert first["included"] == 2 and first["excluded"] == 1
    monkeypatch.setattr(padchest_tables, "inspect_image", lambda *args: pytest.fail("Decoded cached exclusion"))
    second = padchest_gr.cohort_build(**{**config, "out": tmp_path / "reused"})
    for path, digest in first["files"].items():
        if path not in {"code_execution.json", "study_cache_use.json"}:
            assert second["files"][path] == digest, path


def test_code_drift_during_batch_preserves_partial_without_completed_unit(options, monkeypatch):
    config, state = options
    original = padchest_tables.inspect_image

    def change_code(*args):
        result = original(*args)
        state["commit"] = "b" * 40
        return result

    monkeypatch.setattr(padchest_tables, "inspect_image", change_code)
    with pytest.raises(BindingError, match=r"build failed \(PermissionError\)"):
        padchest_gr.cohort_build(**config)
    assert not list(config["unit_cache"].glob("unit-??????"))
    assert len(list(config["unit_cache"].glob("*.partial"))) == 1
    assert not config["out"].exists()


def test_mutated_loaded_inputs_cannot_publish_completed_unit(options, monkeypatch):
    config, _ = options
    release = load_release(config["binding"], root=config["data_root"])
    monkeypatch.setattr(padchest_gr, "load_release", lambda *args, **kwargs: release)
    original = padchest_tables.inspect_image

    def mutate(*args):
        result = original(*args)
        release.studies[0]["synthetic_mutation"] = True
        return result

    monkeypatch.setattr(padchest_tables, "inspect_image", mutate)
    with pytest.raises(BindingError, match="inputs changed"):
        padchest_gr.cohort_build(**config)
    assert not list(config["unit_cache"].glob("unit-??????"))
    assert len(list(config["unit_cache"].glob("*.partial"))) == 1
