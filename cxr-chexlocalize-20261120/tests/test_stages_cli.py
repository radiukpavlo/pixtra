"""Stage graph S00-S20 and the single CLI (ADR-0004 annex "Stage graph"; decisions 14 and 18)."""
from __future__ import annotations

import json
import sys

import pytest
from conftest import require_module

stages = require_module("cxr_audit.stages")
cli = require_module("cxr_audit.cli")

ADR_NAMES = ["env-verify", "cohort-build", "canvas-cache", "cloud-stage", "qualify", "pretrain-chexpert", "lr-select",
             "finetune-full", "finetune-crossfit", "detector-train", "checkpoint-pull", "extract-latents",
             "transition-fit", "semantic-gate", "rule-discovery", "etm", "rule-certify", "evaluate", "mimic",
             "results-freeze", "manuscript-bundle"]


def test_graph_has_s00_to_s20_with_the_adr_names():
    assert [s.id for s in stages.STAGES] == [f"S{i:02d}" for i in range(21)]
    assert [s.name for s in stages.STAGES] == ADR_NAMES
    assert all(set(s.where) <= set(stages.WHERE) and s.where for s in stages.STAGES)


def test_predecessors_are_known_and_the_graph_is_acyclic():
    known = {s.id for s in stages.STAGES} | {f.id for f in stages.FREEZES}
    for s in stages.STAGES:
        assert set(s.after) <= known and (s.freeze is None or s.freeze in known)
    order = stages.topological_order()
    assert len(order) == len(known)
    position = {node: i for i, node in enumerate(order)}
    for a, b in stages.graph_edges():
        assert position[a] < position[b]


def test_freezes_and_gates_follow_the_adr():
    markers = {f.id: f.marker for f in stages.FREEZES}
    assert markers == {"L5": "S05_RECIPE_LOCK.json", "F1": "PROTOCOL_TAG.json", "F2": "FROZEN_ENCODERS.json",
                       "FR": "FROZEN_RULES.json",
                       "F3": "FROZEN.json"}
    get = stages.get_stage
    assert get("S05").freeze == "L5" and get("S06").freeze == "F1" and get("S09").freeze == "F1"
    assert get("S11").freeze == "F2"
    assert get("S16").freeze == "FR" and get("S17").freeze == "F3" and get("S18").freeze == "F3"
    assert get("S14").writes_marker == "FROZEN_RULES.json" and get("S10").writes_marker == "FROZEN_ENCODERS.json"
    assert stages.required_freezes("S17") == ("L5", "F1", "F2", "FR", "F3")
    assert stages.required_freezes("S05") == ("L5",)              # decision 36: S05 may precede Freeze 1
    assert stages.required_freezes("S06") == ("L5", "F1")          # validation_select still waits for Freeze 1
    assert stages.required_freezes("S04") == ()
    assert "S16" in stages.ancestors("F3") and "S15" in stages.ancestors("F3")
    assert get("finetune-full") is get("S07")
    with pytest.raises(KeyError):
        get("S21")


def test_cli_lists_the_graph_without_modal(capsys):
    assert cli.main(["stages"]) == 0
    out = capsys.readouterr().out
    for s in stages.STAGES:
        assert s.id in out and s.name in out
    assert "FROZEN_RULES.json" in out
    assert cli.main(["stages", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["stages"]) == 21 and len(data["freezes"]) == 5
    assert "modal" not in sys.modules


@pytest.mark.parametrize("key", ["S01", "cohort-build"])
def test_cli_release_literal_census_is_explicit_and_preserves_hash_bound_options(tmp_path, key):
    parser = cli.build_parser()
    assert parser.parse_args([key]).inspect_release_structure is None
    receipt, binding = tmp_path / "generated_receipt.json", tmp_path / "generated_binding.json"
    root, out = tmp_path / "generated_source", tmp_path / "aggregate_report"
    args = parser.parse_args([
        key, "--inspect-release-structure", "literal-census", "--run-id", "generated-literal-cli",
        "--source-receipt", str(receipt), "--source-receipt-sha256", "a" * 64,
        "--structure-binding", str(binding), "--structure-binding-sha256", "b" * 64,
        "--data-root", str(root), "--out", str(out),
    ])
    assert args.stage_id == "S01" and args.inspect_release_structure == "literal-census"
    assert args.source_receipt == str(receipt) and args.source_receipt_sha256 == "a" * 64
    assert args.structure_binding == str(binding) and args.structure_binding_sha256 == "b" * 64
    assert args.data_root == str(root) and args.out == str(out)
    for legacy_mode in ("header", "census"):
        assert parser.parse_args([key, "--inspect-release-structure", legacy_mode]).inspect_release_structure == legacy_mode
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key", ["S10", "checkpoint-pull"])
def test_cli_checkpoint_pull_refuses_without_a_run_root(key, capsys):
    assert stages.get_stage(key).entrypoint == "cxr_audit.stageio.checkpoints:checkpoint_pull"
    assert "HG-10" in stages.get_stage(key).human_gate
    import ast
    import importlib.util
    from pathlib import Path

    # The recorder sees only imports not already cached in sys.modules, so it guards the CLI dispatch path alone (and
    # nothing once another test imported the module); the AST scan of the module's source below is the real guard.
    class Recorder:
        def __init__(self):
            self.names: list[str] = []

        def find_spec(self, name, path=None, target=None):
            self.names.append(name)

    recorder = Recorder()
    sys.meta_path.insert(0, recorder)
    try:
        assert cli.main([key]) == 4                                     # refused, never a stub exit
    finally:
        sys.meta_path.remove(recorder)
    err = capsys.readouterr().err
    assert "S10" in err and "--run-root" in err
    assert not [n for n in recorder.names if n.split(".")[0] == "modal"]
    source = importlib.util.find_spec("cxr_audit.stageio.checkpoints").origin   # no Modal transport, by its source
    tree = ast.parse(Path(source).read_text(encoding="utf-8"))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} \
        | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert "cxr_audit.stageio.selection" in imported
    assert not [m for m in imported if m.split(".")[0] == "modal" or m.startswith("cxr_audit.cloud")]


@pytest.mark.parametrize("key", ["S09", "detector-train"])
def test_cli_detector_refuses_without_a_planned_wave(key, capsys):
    assert cli.main([key]) == 4                                         # the fit runs only in the Modal app
    assert "--plan" in capsys.readouterr().err


@pytest.mark.parametrize("key", ["S07", "finetune-full"])
def test_cli_fit_stage_refuses_without_a_planned_wave(key, capsys):
    assert cli.main([key, "--cell", "cnxt_grid", "--seed", "17"]) == 4      # fits run only in the Modal app
    assert "--plan" in capsys.readouterr().err


def test_cli_status_writes_the_blocked_record(tmp_path, capsys):
    rc = cli.main(["status", "--blocked", "BLOCKED_DATA_ACCESS", "--run-root", str(tmp_path), "--resource", "mimic",
                   "--marker", "B/B_mimic.parquet"])
    assert rc == 0
    record = json.loads((tmp_path / "artifact_status.json").read_text(encoding="utf-8"))
    assert record["status"] == "BLOCKED_DATA_ACCESS" and record["blocked_resources"] == ["mimic"]
    assert (tmp_path / "B" / "B_mimic.parquet.BLOCKED").exists()
    assert not (tmp_path / "B" / "B_mimic.parquet").exists()


def test_cli_qualify_refuses_gpu_without_isolation_check(capsys):
    pytest.importorskip("torch")
    assert cli.main(["qualify", "--device", "cuda"]) == 4
    assert "gpu_isolation_check" in capsys.readouterr().err
