"""S18 ``mimic``: the prerequisites P1-P8, the holds and the stage record ``cxr_audit.mimic_stage/1``, on synthetic
fixtures only.

Every file here is a fixture written under ``tmp_path`` (or, for the decoys a synthetic run must never read, under a
sibling ``tmp_path_factory`` directory): the configuration, the amendments rows standing in for the 20 October
reactivation row, the sample freezes (their field names mirror ``protocol/mimic_sample_freeze.json``; their values are
made up), the manifest bytes, the checkpoints, the freeze markers, the inputs and the scope document. No test reads a
MIMIC file or any path outside ``tmp_path``; :func:`guard` fails a test that opens or hashes one. A real run stays held
at every hold of ``m.HOLD_ORDER``. The seed-17 full-train encoders are the selected S06 runs, resolved through the
synthetic S06 selection and the Freeze 2 inventory (``stageio.selection``); ``train.fit_spec.check_selection`` takes
its cell ids from ``models.factory``, which imports torch, so without torch :func:`factory_cells` replaces that
module by a stand-in holding the fixture's cells (with torch the real factory is imported before any guard).
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import hashlib
import inspect
import io
import json
import os
import re
import shutil
import sys
import types
from importlib.util import find_spec
from pathlib import Path

import pytest
from conftest import require_module

m = require_module("cxr_audit.stageio.mimic")
gating = require_module("cxr_audit.provenance.gating")
hashing = require_module("cxr_audit.provenance.hashing")
inputs = require_module("cxr_audit.stageio.inputs")
synthetic_run = require_module("cxr_audit.stageio.synthetic")
freeze = require_module("cxr_audit.stageio.freeze")
rr = require_module("cxr_audit.eval.results_record")
selection = require_module("cxr_audit.stageio.selection")
mimic_crosswalk = require_module("cxr_audit.stageio.mimic_crosswalk")
require_module("cxr_audit.config")                 # imported lazily by the stage: import it before any guard
require_module("cxr_audit.provenance.status")
yaml = pytest.importorskip("yaml")

SEEDS = [17, 23, 42, 101, 202]
REFERENCE = "rn50_gap_v3ref"
BACKBONES = {"cnxt_grid": "convnext_tiny", "cnxt_gap": "convnext_tiny", "rn50_grid": "resnet50",
             "rn50_gap": "resnet50"}
COMMITTED = "2026-01-02T09:00:00+00:00"           # fixture times, never the acquisition record's
FIRST_LABEL = "2026-01-02T10:00:00+00:00"
FREEZE_COMMIT = "1" * 40
LR = synthetic_run.FIXTURE_SELECTED_LR                     # declared fixture rates, never a selection result
SELECTED = {c: f"S06-{c}-s17-lr{LR[c]:.0e}" for c in rr.FACTORIAL}   # the selected S06 runs: seed-17 encoders
NON_SELECTED = "S06-cnxt_grid-s17-lr3e-04"                 # a grid run S06 did not select
PLANNED = sorted([f"S07-{c}-s{s}" for c in rr.FACTORIAL for s in SEEDS if s != 17] + list(SELECTED.values()))
FINETUNE = {"lr_selection": {"grid": [3.0e-5, 1.0e-4, 3.0e-4], "seed": 17}}   # the fixture's finetune.yaml
PRETRAINING = {"runs": [{"backbone": "resnet50", "seed": 17, "role": "primary"},          # the fixture's
                        {"backbone": "convnext_tiny", "seed": 17, "role": "primary"},     # pretraining.yaml
                        {"backbone": "convnext_tiny", "seed": 23, "role": "pretraining_variance_sensitivity"},
                        {"backbone": "convnext_tiny", "seed": 42, "role": "pretraining_variance_sensitivity"}]}
DETECTOR_CFG = {"training": {"seed_primary": 17}}             # the fixture's configs/base_model/detector.yaml
OUTPUT_IDS = ["synthetic_output_a", "synthetic_output_b"]
MANIFEST = "mimic/sample/synthetic_manifest.csv"  # a synthetic manifest lives inside the run root
DETECTOR = "S09-frcnn_r50_fpn-s17"                # train/detector.py make_fit_id("S09", DETECTOR_KEY, 17)
REACTIVATION = (f"| 2026-10-20 | protocol-v4.0.0 (pending at Freeze 1) | synthetic | {m.REACTIVATION_ROW[1]}: "
                "synthetic fixture row | synthetic reason | synthetic: none opened | no |")
SHORT_ROW = f"| 2026-10-20 | protocol-v4.0.0 | synthetic | {m.REACTIVATION_ROW[1]}: synthetic | synthetic | no |"
LATER_ROW = ("| 2026-10-21 | protocol-v4.0.0 (pending) | synthetic | Record the synthetic MIMIC sample after the "
             "reactivation | synthetic | synthetic: none | no |")      # names the reactivation, supersedes nothing
K02_ROW = ("| 2026-10-22 | protocol-v4.0.0 (pending at Freeze 1) | A7-SCI-20261022-K02 (draft, synthetic); "
           "synthetic | Accepts the synthetic readings as drafted and as actually superseded; supersedes D53; the "
           "dated MIMIC reactivation and fallback: accepted | synthetic | synthetic: none | no |")   # K02-style words
SUPERSEDING_ROW = ("| 2026-10-25 | protocol-v4.0.1 | A7-SCI-20261025-X01; synthetic | Supersede the 20 October MIMIC "
                   "reactivation: synthetic | synthetic | synthetic: none | no |")
K46_ROW = ("| 2026-10-23 | protocol-v4.0.0 (pending at Freeze 1) | A7-SCI-20261023-K46; synthetic | Synthetic stand-in "
           "for the crosswalk row | synthetic | synthetic: none | no |")   # the id the crosswalk snapshot names
CROSSWALK_CONFIG = Path(m.__file__).resolve().parents[3] / mimic_crosswalk.CONFIG   # copied into each fixture repo


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def put(path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha(data)


def put_json(path, obj) -> str:
    return put(path, json.dumps(obj).encode())


def amendments(rows: int = 1, row: str = REACTIVATION, later=(LATER_ROW, K02_ROW)) -> bytes:
    lines = ["# Protocol amendments log (synthetic fixture)", "",
             "| Date | Tag | Section or file | Change | Reason | Unblinded partitions at the time | Post hoc |",
             "|---|---|---|---|---|---|---|",
             "| 2026-10-18 | protocol-v4.0.0 (pending) | synthetic | Synthetic earlier row | synthetic | none | no |"]
    lines += [row] * rows + list(later) + [K46_ROW]
    return ("\n".join(lines) + "\n").encode()


def gates(cutoff: str = "2026-11-06", where: str = "workstation_only") -> bytes:
    return yaml.safe_dump({"mimic": {"access_cutoff": cutoff, "where": where}}).encode()


def study() -> bytes:
    return yaml.safe_dump({"cells": [{"id": c, "backbone": BACKBONES[c]} for c in rr.FACTORIAL],
                           "seeds": {"finetune": SEEDS, "primary_bundle": 17,
                                     "pretraining_variance_sensitivity": {"convnext_tiny": [23, 42]}},
                           "reference_cells": [{"id": REFERENCE, "backbone": "resnet50", "seeds": [17],
                                                "fits": ["full", "fold0"]}]}).encode()


def finetune() -> bytes:
    return yaml.safe_dump(FINETUNE).encode()


def pretraining() -> bytes:
    return yaml.safe_dump(PRETRAINING).encode()


def detector(seed: int = 17) -> bytes:
    return yaml.safe_dump({"training": {**DETECTOR_CFG["training"], "seed_primary": seed}}).encode()


@pytest.fixture(autouse=True)
def factory_cells(monkeypatch):
    """With torch, ``models.factory`` imported before any guard; without it, a stand-in holding the fixture's cells
    (module docstring)."""

    if find_spec("torch") is not None:
        require_module("cxr_audit.models.factory")
        return
    stub = types.ModuleType("cxr_audit.models.factory")
    stub.CELLS = {c: types.SimpleNamespace(backbone=b) for c, b in BACKBONES.items()}
    stub.CELL_IDS = tuple(stub.CELLS)
    stub.ALL_CELLS = {**stub.CELLS, REFERENCE: types.SimpleNamespace(backbone="resnet50")}
    monkeypatch.setitem(sys.modules, "cxr_audit.models.factory", stub)


def scope_doc(synthetic: bool = True, outputs=None):
    return {"schema": m.SCOPE_SCHEMA, "synthetic": synthetic, "outputs": OUTPUT_IDS if outputs is None else outputs}


def freeze_doc(manifest_path: str, manifest_sha: str, *, synthetic: bool) -> dict:
    doc = {"created_utc": "2026-01-02T08:00:00+00:00", "rule": "SPECIFICATION.md 3.0.0 Section 4.3",
           "hash_salt": "synthetic-salt|", "n_patients": 2, "id_format": "mimic:{subject_id}",
           "age_restriction": "synthetic", "label_files_absent_at_run": True,
           "inputs": {"metadata": {"path": "synthetic/metadata.csv", "sha256": sha(b"metadata")}},
           "counts": {"selected_patients": 2, "selected_studies": 2, "selected_images": 2, "views": {"AP": 1, "PA": 1}},
           "manifest": {"path": manifest_path, "sha256": manifest_sha}}
    return {**doc, "synthetic": True} if synthetic else doc


def parse(fid: str) -> tuple[str, int, float | None]:
    match = re.fullmatch(r"S0[67]-(?P<cell>.+)-s(?P<seed>[0-9]+)(?:-lr(?P<lr>.+))?", fid)
    return match["cell"], int(match["seed"]), float(match["lr"]) if match["lr"] else None


def checkpoint(run, fid: str, *, synthetic: bool = True, weights: bytes | None = None) -> str:
    """A completed S07 fit folder, or an S06 learning-rate run's (stage ``S06``, role ``lr_select``, its rate in
    record and spec), in stream 2's three-file form with the full fit record of ``stageio.synthetic.write_fit`` (not
    loadable weights: S18 only hashes them). An S07 spec binds the S06 selection already delivered in ``run``
    (``lr_selection_sha256``, as ``bind_selection`` plans it; ``None`` before delivery and for an S06 run) and carries
    the rate selected for its cell in record and spec (``selected_learning_rates``); every spec starts from the
    primary trunk (``spec.pretrain_seed``, ``selection.primary_pretrain_seed`` of the backbone; ``None`` for a
    reference cell), as ``train/finetune.py`` and ``train/lr_select.py`` plan it."""

    cell, seed, rate = parse(fid)
    stage, role = ("S06", "lr_select") if rate is not None else ("S07", "full")
    lr = rate if rate is not None else LR.get(cell)          # an S07 encoder: the rate the selection selected
    weights = f"synthetic weights {fid}".encode() if weights is None else weights
    folder = run / "checkpoints" / fid
    digest = put(folder / inputs.BEST_WEIGHTS, weights)
    put(folder / f"{inputs.BEST_WEIGHTS}.sha256", f"{digest}  {inputs.BEST_WEIGHTS}\n".encode())
    state = sha(f"synthetic state {fid}".encode())
    delivered = run / selection.SELECTION_PATH
    planned = json.loads(delivered.read_bytes())["selection_sha256"] if rate is None and delivered.is_file() else None
    spec = {"fit_id": fid, "run_id": "synthetic-wave", "stage": stage, "role": role, "cell": cell,
            "backbone": BACKBONES.get(cell), "seed": seed, "fold": None, "heads": ["synthetic_head"],
            "lr_selection_sha256": planned, **({"learning_rate": lr} if lr is not None else {}),
            "pretrain_seed": (selection.primary_pretrain_seed(BACKBONES[cell], pretraining=PRETRAINING)
                              if cell in rr.FACTORIAL else None)}
    record = {"schema": inputs.FIT_RECORD_SCHEMA, "fit_id": fid, "stage": stage, "role": role,
              "backend": "workstation", "seed": seed, "cell_id": cell, "backbone": BACKBONES.get(cell), "fold": None,
              "learning_rate": lr, "status": "completed", "created_utc": "2026-01-01T00:00:00Z",
              "finished_utc": "2026-01-01T00:00:00Z", "inputs": {"spec": hashing.sha256_json(spec)},
              "outputs": {"selected_weights": digest, "selected_state": state},
              "metrics": {"best": {"epoch": 1, "sha256": digest, "state_sha256": state},
                          "selected_weights_file": inputs.BEST_WEIGHTS},
              "numeric_environment": {"precision": "fp32", "autocast": False}, "run_id": "synthetic-wave",
              "spec": spec}
    if synthetic:
        record[inputs.SYNTHETIC_FIT] = {"arch": synthetic_run.SYNTHETIC_ARCH}
    put_json(folder / inputs.FIT_RECORD, record)
    return digest


def deliver_selection(run, checkpoints) -> None:
    """The synthetic S06 selection naming the selected runs by their written records and weights
    (``stageio.synthetic.selection_document``) at ``S06/lr_selection.json``."""

    records = {c: run / "checkpoints" / SELECTED[c] / inputs.FIT_RECORD for c in rr.FACTORIAL}
    put_json(run / selection.SELECTION_PATH, synthetic_run.selection_document({c: {
        "learning_rate": LR[c], "record_sha256": hashing.sha256_json(json.loads(records[c].read_bytes())),
        "selected_epoch": 1, "selected_weights_sha256": checkpoints[SELECTED[c]]} for c in rr.FACTORIAL}))


def selection_files(run, checkpoints, slots_change=None) -> str:
    """The Freeze 2 inventory holding the completed block of the delivered selection (:func:`deliver_selection`;
    ``slots_change`` edits the block first); returns the inventory's SHA-256."""

    configs = {"finetune": FINETUNE, "study": yaml.safe_load(study())}
    records = {c: run / "checkpoints" / SELECTED[c] / inputs.FIT_RECORD for c in rr.FACTORIAL}
    block = selection.inventory_block(selection.selection_block(run, **configs), {SELECTED[c]: {
        "fit_record_sha256": sha(records[c].read_bytes()), "checkpoint_sha256": checkpoints[SELECTED[c]]}
        for c in rr.FACTORIAL}, **configs)
    if slots_change is not None:
        slots_change(block)
    return put_json(run / selection.INVENTORY, {"marker": gating.FROZEN_ENCODERS, selection.INVENTORY_FIELD: block})


def s18_roots(tmp_path, *, synthetic: bool = True, drop: str | None = None, extra: str | None = None,
              bind_crosswalk: bool = True, freeze2=(), slots_change=None):
    """A repository root (gates, study, finetune, pretraining and detector configuration, amendments, a copy of the
    crosswalk configuration
    and a decoy repository sample freeze that a synthetic run must never read) and a run root (the freeze chain with
    its inventories, the 20 planned checkpoints (the seed-17 ones the selected S06 runs), the S06 selection and the
    Freeze 2 inventory (:func:`selection_files`), the extra Freeze 2 entries ``freeze2``, ``SYNTHETIC_RUN.json``, the
    synthetic sample freeze and manifest and the synthetic crosswalk snapshot (``mimic_crosswalk.write_snapshot``)
    when synthetic, the inputs and scope documents), every value a fixture draw."""

    repo, run, data = tmp_path / "repo", tmp_path / "run", tmp_path / "data"
    put(repo / mimic_crosswalk.CONFIG, CROSSWALK_CONFIG.read_bytes())
    put(repo / m.GATES, gates())
    put(repo / m.STUDY, study())
    put(repo / m.FINETUNE, finetune())
    put(repo / m.PRETRAINING, pretraining())
    put(repo / m.DETECTOR_CONFIG, detector())
    put(repo / m.AMENDMENTS, amendments())
    decoy = data / "repository_manifest.csv"
    freeze_sha = put(repo / m.SAMPLE_FREEZE, json.dumps(freeze_doc(
        str(decoy), put(decoy, b"repository manifest decoy\n"), synthetic=False), indent=2).encode())
    run.mkdir()
    if synthetic:
        freeze_sha = put(run / m.SYNTHETIC_SAMPLE_FREEZE, json.dumps(freeze_doc(
            MANIFEST, put(run / MANIFEST, b"sample_id\nsynthetic-0001\nsynthetic-0002\n"), synthetic=True),
            indent=2).encode())
    gating.write_marker(run, gating.ProtocolTagMarker(tag=gating.PROTOCOL_TAG_NAME, tag_commit="0" * 40,
                                                      osf_registration_id="synthetic-test"))
    selected = {fid: checkpoint(run, fid, synthetic=synthetic) for fid in SELECTED.values()}
    deliver_selection(run, selected)                     # S06 precedes S07: each S07 spec binds its digest
    written = {**selected, **{fid: checkpoint(run, fid, synthetic=synthetic) for fid in PLANNED if fid not in selected}}
    checkpoints = {fid: written[fid] for fid in PLANNED}
    checkpoints[selection.INVENTORY] = selection_files(run, checkpoints, slots_change)
    if drop:
        checkpoints.pop(drop)
        shutil.rmtree(run / "checkpoints" / drop)
    if extra:
        checkpoints[extra] = checkpoint(run, extra, synthetic=synthetic)
    checkpoints[f"S07-{REFERENCE}-s17"] = sha(b"reference cell: frozen, never an S18 encoder")
    checkpoints["S08-cnxt_grid-s17-f0"] = sha(b"cross-fitted: not a full-train encoder")
    checkpoints[f"S08-{REFERENCE}-s17-f0"] = sha(b"reference cross-fit")
    checkpoints.update({fid: sha(fid.encode()) for fid in freeze2})
    gating.write_marker(run, gating.FrozenEncodersMarker(checkpoints=checkpoints))
    mode = {}
    if synthetic:
        mode[synthetic_run.MARKER] = put_json(run / synthetic_run.MARKER, {
            "schema": synthetic_run.MARKER_SCHEMA, "synthetic": True, "cells": list(rr.FACTORIAL), "seeds": SEEDS})
    gating.write_marker(run, gating.FrozenRulesMarker(
        transitions={"synthetic/transition.json": put(run / "synthetic/transition.json", b'{"t": 1}')},
        cut_points={"synthetic/cut_points.json": put(run / "synthetic/cut_points.json", b'{"c": 1}')},
        rulebooks={freeze.RULES_INVENTORY: put_json(run / freeze.RULES_INVENTORY, {"synthetic": synthetic}), **mode},
        tier_criteria_sha256=sha(b"tiers")))
    other = {freeze.BUNDLE_INVENTORY: put_json(run / freeze.BUNDLE_INVENTORY, {"synthetic": synthetic}), **mode}
    if bind_crosswalk and synthetic:                  # the producer's own bytes, from the fixture repository's config
        mimic_crosswalk.write_snapshot(run, repo_root=repo)
        other[m.SYNTHETIC_CROSSWALK[1]] = sha((run / m.SYNTHETIC_CROSSWALK[1]).read_bytes())
    gating.write_marker(run, gating.FrozenBundleMarker(
        thresholds={"synthetic/thresholds.json": put(run / "synthetic/thresholds.json", b'{"th": 1}')},
        certification={"synthetic/certification.json": put(run / "synthetic/certification.json", b'{"ce": 1}')},
        other=other))
    put_json(run / m.INPUTS_PATH, {"schema": m.INPUTS_SCHEMA, "synthetic": synthetic,
                                   "sample_freeze_sha256": freeze_sha, "sample_freeze_commit": FREEZE_COMMIT,
                                   "sample_freeze_committed_utc": COMMITTED, "first_label_download_utc": FIRST_LABEL})
    put_json(run / m.SCOPE_PATH, scope_doc(synthetic))
    return repo, run


def run_stage(repo, run, **kwargs):
    return m.write_mimic_stage(run, repo_root=repo, **{"environ": {}, **kwargs})


def refused(repo, run, **kwargs):
    with pytest.raises(m.MimicStageError) as err:
        run_stage(repo, run, **kwargs)
    results = run / "results"
    assert not results.exists() or list(results.iterdir()) == []         # no record and no partial
    return err.value


def guard(monkeypatch, tmp_path, allowed=None) -> list[Path]:
    """Spy on every file opened (``open``/``io.open``, so ``Path.read_bytes`` too) or hashed (``sha256_file``) from
    here on; returns the paths in order. Opening or hashing a path outside ``tmp_path``, the repository's sample freeze
    or, with ``allowed``, any path not in it fails the test with an ``AssertionError`` (never a ``MimicStageError``)."""

    base, seen = tmp_path.resolve(), []
    permitted = None if allowed is None else {Path(p).resolve() for p in allowed}
    real_open, real_sha = builtins.open, m.sha256_file

    def check(file):
        if isinstance(file, int):
            return
        path = Path(os.fsdecode(file)).resolve()
        seen.append(path)
        if not path.is_relative_to(base):
            raise AssertionError(f"S18 opened or hashed {path}, outside tmp_path")
        if path.parts[-2:] == tuple(m.SAMPLE_FREEZE.split("/")):
            raise AssertionError(f"S18 opened the repository's sample freeze {path}")
        if permitted is not None and path not in permitted:
            raise AssertionError(f"S18 opened {path}, which it must not read here")

    def spy_open(file, *args, **kwargs):
        check(file)
        return real_open(file, *args, **kwargs)

    def spy_sha(path):
        check(path)
        return real_sha(path)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(io, "open", spy_open)
    monkeypatch.setattr(m, "sha256_file", spy_sha)
    return seen


def rewrite_freeze(run, doc) -> None:
    """Replace the synthetic sample freeze and declare its new hash in the inputs document."""

    _edit_json(run / m.INPUTS_PATH, sample_freeze_sha256=put(run / m.SYNTHETIC_SAMPLE_FREEZE, json.dumps(doc).encode()))


def _edit_json(path, **changes):
    path.write_bytes(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **changes}).encode())


def _link(link: Path, target: Path) -> None:
    link.unlink()
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("this platform cannot create a symbolic link without privileges")


# --- the synthetic stage -------------------------------------------------------------------------------------------

def test_a_synthetic_run_checks_every_prerequisite_and_publishes_the_record_once(tmp_path, monkeypatch):
    repo, run = s18_roots(tmp_path)
    seen = guard(monkeypatch, tmp_path)           # nothing outside tmp_path, never the repository's sample freeze
    summary = run_stage(repo, run)
    path = run / m.RECORD_PATH
    assert summary["publication"] == "published" and summary["sha256"] == sha(path.read_bytes())
    assert summary["synthetic"] is True and summary["encoders"] == 20 and summary["outputs"] == 2
    assert (run / MANIFEST).resolve() in seen
    doc = m.read_mimic_stage(path)
    assert doc["encoders"] == {fid: sha(f"synthetic weights {fid}".encode()) for fid in PLANNED}
    assert doc["freeze_markers"] == {name: sha((run / name).read_bytes())
                                     for name in (gating.FROZEN_ENCODERS, gating.FROZEN)}
    assert doc["crosswalk"] == {"group": "other", "path": m.SYNTHETIC_CROSSWALK[1],
                                "sha256": sha((run / m.SYNTHETIC_CROSSWALK[1]).read_bytes())}
    assert doc["protocol"]["marker"] == {"root": "run", "path": gating.PROTOCOL_TAG, "tag": gating.PROTOCOL_TAG_NAME,
                                         "tag_commit": "0" * 40,
                                         "sha256": sha((run / gating.PROTOCOL_TAG).read_bytes())}
    assert doc["protocol"]["amendments"]["sha256"] == sha((repo / m.AMENDMENTS).read_bytes())
    assert doc["protocol"]["reactivation_row"] == {"date": "2026-10-20", "sha256": sha(REACTIVATION.encode())}
    assert doc["config"]["gates"]["sha256"] == sha((repo / m.GATES).read_bytes())
    assert doc["config"]["finetune"] == {"root": "repo", "path": m.FINETUNE,
                                         "sha256": sha((repo / m.FINETUNE).read_bytes())}
    assert doc["config"]["pretraining"] == {"root": "repo", "path": m.PRETRAINING,
                                            "sha256": sha((repo / m.PRETRAINING).read_bytes())}
    assert doc["config"]["detector"] == {"root": "repo", "path": "configs/base_model/detector.yaml",
                                         "sha256": sha((repo / m.DETECTOR_CONFIG).read_bytes())}
    assert all(SELECTED[c] in doc["encoders"] and f"S07-{c}-s17" not in doc["encoders"] for c in rr.FACTORIAL)
    assert doc["sample"] == {"freeze": {"root": "run", "path": m.SYNTHETIC_SAMPLE_FREEZE,
                                        "sha256": sha((run / m.SYNTHETIC_SAMPLE_FREEZE).read_bytes())},
                             "manifest_sha256": sha((run / MANIFEST).read_bytes()),
                             "rule": "SPECIFICATION.md 4.0.0 §4.3",
                             "freeze_rule_text": "SPECIFICATION.md 3.0.0 Section 4.3"}
    assert doc["access"] == {"cutoff": "2026-11-06", "results_freeze": "absent"}
    assert doc["label_blind"] == {"sample_freeze_commit": FREEZE_COMMIT, "sample_freeze_committed_utc": COMMITTED,
                                  "first_label_download_utc": FIRST_LABEL}
    assert doc["unblinded"] == {"at_reactivation": "synthetic: none opened"}
    assert doc["outputs"] == [{"id": i, "status": "NE", "reason": "s18_step_not_built"} for i in OUTPUT_IDS]
    assert doc["place"] == "workstation" and doc["row_alignment"] is None and doc["verify_on_mount"] is None
    assert [s["step"] for s in doc["not_built"]] == ["reference_tables", "extract_latents", "apply_frozen_bundle",
                                                     "estimands", "aggregates"]
    assert run_stage(repo, run)["publication"] == "reused"
    assert sorted(p.name for p in (run / "results").iterdir()) == ["MIMIC_STAGE.json"]


def test_the_planned_encoders_come_from_the_frozen_configuration(tmp_path):
    repo, _ = s18_roots(tmp_path)
    plan = m.planned_encoders(yaml.safe_load((repo / m.STUDY).read_text(encoding="utf-8")),
                              yaml.safe_load((repo / m.FINETUNE).read_text(encoding="utf-8")),
                              pretraining=yaml.safe_load((repo / m.PRETRAINING).read_text(encoding="utf-8")),
                              detector=yaml.safe_load((repo / m.DETECTOR_CONFIG).read_text(encoding="utf-8")))
    s07 = [fid for fid in PLANNED if fid.startswith("S07-")]
    assert sorted(plan.encoders) == s07 and len(s07) == len(rr.FACTORIAL) * (len(SEEDS) - 1) == 16
    assert plan.selection_slots == {f"{c}/s17/full": (c, 17, BACKBONES[c]) for c in rr.FACTORIAL}   # the S06 runs
    assert plan.encoders["S07-cnxt_gap-s23"] == ("cnxt_gap", 23, "convnext_tiny")
    assert plan.reference == {f"S07-{REFERENCE}-s17"}
    assert plan.sensitivity == {f"S07-{c}-pt{p}-s17" for c in ("cnxt_grid", "cnxt_gap") for p in (23, 42)}
    assert {"S08-cnxt_grid-s17-f0", "S08-rn50_gap-s202-f4", f"S08-{REFERENCE}-s17-f0"} <= plan.crossfit
    assert f"S08-{REFERENCE}-s17-f1" not in plan.crossfit                # the reference cell plans fold0 only here
    assert plan.detector == {DETECTOR}
    kinds = {fid: plan.kind(fid) for fid in ("S07-cnxt_grid-s17", f"S07-{REFERENCE}-s17", "S07-cnxt_gap-pt42-s17",
                                             "S08-cnxt_gap-s23-f3", "S06-rn50_grid-s17-lr3e-05",
                                             "S07-rn50_grid-pt23-s17", "S06-rn50_grid-s99-lr3e-05", "S09-x-s17",
                                             "S07-cnxt_gap-pt42-s23",
                                             DETECTOR, "S09-frcnn_r50_fpn-s23", SELECTED["cnxt_grid"],
                                             selection.INVENTORY)}
    assert kinds == {"S07-cnxt_grid-s17": None, f"S07-{REFERENCE}-s17": "reference",       # no S07-<cell>-s17 encoder
                     "S07-cnxt_gap-pt42-s17": "sensitivity", "S08-cnxt_gap-s23-f3": "crossfit",
                     "S06-rn50_grid-s17-lr3e-05": "lr_select", "S07-rn50_grid-pt23-s17": None,
                     "S06-rn50_grid-s99-lr3e-05": None, "S09-x-s17": None, DETECTOR: "detector",
                     "S09-frcnn_r50_fpn-s23": None, SELECTED["cnxt_grid"]: "lr_select",
                     "S07-cnxt_gap-pt42-s23": None,                     # finetune.py plans W2b at seed 17 only
                     selection.INVENTORY: "inventory"}


SRC = Path(m.__file__).resolve().parents[1]                     # src/cxr_audit
REPO = SRC.parents[1]


def test_the_detector_key_mirrors_the_s09_trainer():
    """``train/detector.py`` imports torch, so its source is parsed (never imported) for the ``DETECTOR_KEY``
    literal."""

    tree = ast.parse((SRC / "train" / "detector.py").read_text(encoding="utf-8"))
    keys = [node.value.value for node in tree.body
            if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["DETECTOR_KEY"]
            and isinstance(node.value, ast.Constant)]
    assert keys == [m.DETECTOR_KEY] == ["frcnn_r50_fpn"]


def test_the_detector_seed_comes_from_the_trainers_source_and_is_cross_checked():
    """a332837 secondary review, S18: the S09 detector seed is the trainer's own frozen source
    (``configs/base_model/detector.yaml`` ``training.seed_primary``, which ``train/detector.py`` reads), cross-checked
    equal to ``study_v4.yaml`` ``seeds.primary_bundle``; a drift is refused, never resolved by picking either value,
    and without the trainer's configuration no detector entry is recognized."""

    study = yaml.safe_load((REPO / m.STUDY).read_text(encoding="utf-8"))
    finetune_cfg = yaml.safe_load((REPO / m.FINETUNE).read_text(encoding="utf-8"))
    trainer = yaml.safe_load((REPO / m.DETECTOR_CONFIG).read_text(encoding="utf-8"))
    pretraining = yaml.safe_load((REPO / m.PRETRAINING).read_text(encoding="utf-8"))
    assert m.DETECTOR_CONFIG == "configs/base_model/detector.yaml"
    assert 'training.get("seed_primary")' in (SRC / "train" / "detector.py").read_text(encoding="utf-8")
    assert study["seeds"]["primary_bundle"] == trainer["training"]["seed_primary"]          # the frozen values agree
    plan = m.planned_encoders(study, finetune_cfg, pretraining=pretraining, detector=trainer)
    assert plan.detector == {f"S09-{m.DETECTOR_KEY}-s{trainer['training']['seed_primary']}"}
    assert m.planned_encoders(study, finetune_cfg, pretraining=pretraining).detector == frozenset()
    drifted = {**trainer, "training": {**trainer["training"], "seed_primary": 23}}
    with pytest.raises(m.MimicStageError, match=("configs/base_model/detector.yaml training.seed_primary 23 differs "
                                                 "from configs/v4/study_v4.yaml seeds.primary_bundle 17")):
        m.planned_encoders(study, finetune_cfg, pretraining=pretraining, detector=drifted)
    for bad in ({}, {"training": {"seed_primary": "17"}}, {"training": {"seed_primary": 0}}):
        with pytest.raises(m.MimicStageError, match="training.seed_primary must be a positive integer"):
            m.planned_encoders(study, finetune_cfg, pretraining=pretraining, detector=bad)


def test_the_pretraining_configuration_is_required_and_needs_a_primary_trunk_per_backbone(tmp_path):
    """No silent fallback to this checkout's ``pretraining.yaml`` (review L3), and a repository ``pretraining.yaml``
    without a primary run for a factorial backbone refuses the stage at P2 (review m2)."""

    study = yaml.safe_load((REPO / m.STUDY).read_text(encoding="utf-8"))
    with pytest.raises(TypeError, match="pretraining"):
        m.planned_encoders(study, FINETUNE)
    with pytest.raises(m.MimicStageError, match="P2 Freeze 2: configs/v4/pretraining.yaml: .*'resnet50'"):
        m.planned_encoders(study, FINETUNE,
                           pretraining={"runs": [r for r in PRETRAINING["runs"] if r["backbone"] != "resnet50"]})
    repo, run = s18_roots(tmp_path)
    put(repo / m.PRETRAINING, yaml.safe_dump(
        {"runs": [r for r in PRETRAINING["runs"] if r["backbone"] != "resnet50"]}).encode())
    message = str(refused(repo, run))
    assert message.startswith("P2 Freeze 2: configs/v4/pretraining.yaml: ") and "'resnet50'" in message


def test_the_finetune_configuration_is_bound_and_never_this_checkouts(tmp_path, monkeypatch):
    """Seed-17 review of 871cce8, LOW 3, and a332837 secondary review, S18 ("bind finetune.yaml for the selected-S06
    identity reader"): :func:`planned_encoders` and :class:`Freeze2Plan` require the bound ``finetune.yaml`` and study
    (no fallback to this checkout's), and a synthetic stage, the selection readers included, never loads this
    checkout's configuration."""

    from cxr_audit import config

    cfg = yaml.safe_load(study())
    with pytest.raises(TypeError, match="finetune"):
        m.planned_encoders(cfg, pretraining=PRETRAINING)
    with pytest.raises(m.MimicStageError, match="P2 Freeze 2: configs/v4/finetune.yaml is required"):
        m.planned_encoders(cfg, None, pretraining=PRETRAINING)
    plan = m.planned_encoders(cfg, FINETUNE, pretraining=PRETRAINING)
    assert (plan.finetune, plan.study) == (FINETUNE, cfg)
    for name in ("finetune", "study", "pretraining"):
        with pytest.raises(m.MimicStageError, match=f"the plan needs the bound configuration \\['{name}'\\]"):
            dataclasses.replace(plan, **{name: None})
    repo, run = s18_roots(tmp_path)

    def unbound(*args, **kwargs):
        raise AssertionError(f"S18 loaded this checkout's configuration {args}")

    monkeypatch.setattr(config, "load_v4", unbound)
    assert run_stage(repo, run)["publication"] == "published"


def test_p2_checks_the_run_root_chain_before_reading_the_marker(tmp_path, monkeypatch):
    """SIMULATED reparse point (nothing is created): ``selection._reparse`` reports the run root as one, and P2
    refuses with the chain's reason before ``FROZEN_ENCODERS.json`` is read (review m3)."""

    repo, run = s18_roots(tmp_path)
    real_reparse, real_read, reads = selection._reparse, gating.read_marker, []
    monkeypatch.setattr(selection, "_reparse", lambda path: Path(path) == run or real_reparse(path))
    monkeypatch.setattr(gating, "read_marker", lambda root, name: reads.append(name) or real_read(root, name))
    message = str(refused(repo, run))
    assert message.startswith("P2 Freeze 2: ") and "is a symbolic link, junction or reparse point" in message
    assert gating.FROZEN_ENCODERS not in reads


def test_a_real_run_stops_at_exactly_the_holds_and_reads_nothing_else(tmp_path, monkeypatch):
    repo, run = s18_roots(tmp_path, synthetic=False)
    for gone in (run / m.INPUTS_PATH, run / m.SCOPE_PATH, repo / m.SAMPLE_FREEZE,
                 tmp_path / "data" / "repository_manifest.csv"):
        gone.unlink()
    seen = guard(monkeypatch, tmp_path, allowed=[repo / m.GATES, run / synthetic_run.MARKER])
    err = refused(repo, run)
    assert isinstance(err, m.MimicHold)
    assert err.holds == m.HOLD_ORDER == (
        "PENDING_TAGGED_AMENDMENTS", "PENDING_SEED17_FIT_MAPPING", "PENDING_MIMIC_CROSSWALK",
        "PENDING_LABEL_BLIND_EVIDENCE", "PENDING_SAMPLE_FREEZE_RECORD", "PENDING_MIMIC_SCOPE", "PENDING_S18_STEPS")
    assert "requests/20261022_S3_seed17_selected_S06_identity_disposition.md approves resolving" in str(err)
    assert "no root of the real sample manifest is declared" in str(err)
    assert seen == [(repo / m.GATES).resolve()]                         # the configuration only: no marker exists
    assert not (run / "results").exists()
    for producer in (m.build_mimic_stage, m.write_mimic_stage):           # no caller flag can make a run synthetic
        assert "synthetic" not in inspect.signature(producer).parameters


# --- each prerequisite refuses ---------------------------------------------------------------------------------------

def _weights(run, fid=SELECTED["cnxt_grid"]):
    return run / "checkpoints" / fid / inputs.BEST_WEIGHTS


DAMAGE = {
    "tag_missing": ({}, lambda repo, run: (run / gating.PROTOCOL_TAG).unlink(), "P1 protocol: no valid protocol tag"),
    "reactivation_row_missing": ({}, lambda repo, run: (repo / m.AMENDMENTS).write_bytes(amendments(0)),
                                 "P1 protocol: protocol/amendments.md holds 0 rows"),
    "reactivation_row_repeated": ({}, lambda repo, run: (repo / m.AMENDMENTS).write_bytes(amendments(2)),
                                  "P1 protocol: protocol/amendments.md holds 2 rows"),
    "reactivation_row_without_seven_cells": ({}, lambda repo, run: (repo / m.AMENDMENTS).write_bytes(
                                                 amendments(row=SHORT_ROW)),
                                             "P1 protocol: the reactivation row has 6 cells, not 7"),
    "encoder_missing": ({"drop": "S07-rn50_gap-s202"}, None, "missing ['S07-rn50_gap-s202'], extra []"),
    "encoder_extra": ({"extra": "S07-cnxt_grid-s99"}, None, "missing [], extra ['S07-cnxt_grid-s99']"),
    "sensitivity_form_of_a_resnet_cell": ({"freeze2": ["S07-rn50_grid-pt23-s17"]}, None,
                                          "missing [], extra ['S07-rn50_grid-pt23-s17']"),
    "sensitivity_form_at_another_seed": ({"freeze2": ["S07-cnxt_grid-pt23-s23"]}, None,      # never planned (W2b: s17)
                                         "missing [], extra ['S07-cnxt_grid-pt23-s23']"),
    "detector_seed_drift": ({}, lambda repo, run: put(repo / m.DETECTOR_CONFIG, detector(23)),
                            ("P2 Freeze 2: configs/base_model/detector.yaml training.seed_primary 23 differs from "
                             "configs/v4/study_v4.yaml seeds.primary_bundle 17")),
    "detector_config_missing": ({}, lambda repo, run: (repo / m.DETECTOR_CONFIG).unlink(),
                                "P2 Freeze 2: repo:configs/base_model/detector.yaml is missing"),
    "detector_entry_with_a_cell_for_its_key": ({"freeze2": ["S09-cnxt_grid-s17"]}, None,
                                               "missing [], extra ['S09-cnxt_grid-s17']"),
    "detector_entry_with_another_seed": ({"freeze2": [DETECTOR, "S09-frcnn_r50_fpn-s23"]}, None,
                                         "missing [], extra ['S09-frcnn_r50_fpn-s23']"),
    "detector_entry_with_another_key": ({"freeze2": ["S09-frcnn_r50_fpn_v2-s17"]}, None,
                                        "missing [], extra ['S09-frcnn_r50_fpn_v2-s17']"),
    "unrecognized_freeze2_entry": ({"freeze2": ["S10-cnxt_grid-s17"]}, None, "missing [], extra ['S10-cnxt_grid-s17']"),
    "weights_differ_from_sidecar": ({}, lambda repo, run: _weights(run).write_bytes(b"changed"),
                                    "its bytes do not match the SHA-256 sidecar"),
    "weights_differ_from_freeze_2": ({}, lambda repo, run: checkpoint(run, "S07-cnxt_grid-s23", weights=b"other"),
                                     "differs from the frozen"),
    "selected_s06_weights_differ_from_freeze_2": ({}, lambda repo, run: checkpoint(run, SELECTED["cnxt_grid"],
                                                                                   weights=b"other"),
                                                  "differs from the frozen"),
    # P2's selection-seed slots: a non-selected S06 run, a missing slot, an S07-<cell>-s17 alias (no S07 fit from
    # the seed-17 trunk at the selection seed)
    "non_selected_s06_run_in_freeze_2": ({"freeze2": [NON_SELECTED]}, None,
                                         ("P2 Freeze 2: FROZEN_ENCODERS.json freezes S06 fits the selection did not "
                                          "select: ['S06-cnxt_grid-s17-lr3e-04']")),
    "slot_mapped_to_a_non_selected_s06_run": ({"slots_change": lambda b: b["slots"]["cnxt_grid/s17/full"].update(
                                                  fit_id=NON_SELECTED, learning_rate=3.0e-4)}, None,
                                              "but the S06 selection selected S06-cnxt_grid-s17-lr1e-04"),
    "selection_slot_missing": ({"slots_change": lambda b: b["slots"].pop("rn50_gap/s17/full")}, None,
                               "P2 Freeze 2: the selection-seed slots must be exactly"),
    "s07_seed17_alias_in_freeze_2": ({"freeze2": ["S07-cnxt_grid-s17"]}, None, "no alias stands in"),
    "inventory_changed_after_freeze_2": ({}, lambda repo, run: (run / selection.INVENTORY).write_bytes(
                                             (run / selection.INVENTORY).read_bytes() + b" "),
                                         "the inventory-to-marker binding is altered"),
    "bound_freeze_file_changed": ({}, lambda repo, run: (run / "synthetic/thresholds.json").write_bytes(b"{}"),
                                  "P3 Freeze 3: synthetic/thresholds.json changed after FROZEN.json"),
    "crosswalk_unbound": ({"bind_crosswalk": False}, None, "PENDING_MIMIC_CROSSWALK: FROZEN.json binds no MIMIC"),
    "access_after_cutoff": ({}, lambda repo, run: (repo / m.GATES).write_bytes(gates(cutoff="2026-10-19")),
                            "P4 access date: access was recorded on 2026-10-20, after the cut-off 2026-10-19"),
    "results_freeze_written": ({}, lambda repo, run: put_json(run / "RESULTS_FREEZE.json", {"synthetic": True}),
                               "P4 access date: a results freeze (RESULTS_FREEZE.json) has already been written"),
    "commit_after_first_label": ({}, lambda repo, run: _edit_json(run / m.INPUTS_PATH,
                                                                  sample_freeze_committed_utc=FIRST_LABEL,
                                                                  first_label_download_utc=COMMITTED),
                                 "P5 label-blind evidence: the sample freeze was committed at"),
    "commit_at_first_label": ({}, lambda repo, run: _edit_json(run / m.INPUTS_PATH,
                                                               sample_freeze_committed_utc=FIRST_LABEL),
                              "not before the earliest label download"),
    "manifest_changed": ({}, lambda repo, run: (run / MANIFEST).write_bytes(b"other\n"),
                         "P6 manifest identity: the sample manifest hashes to"),
    "freeze_not_committed": ({}, lambda repo, run: (run / m.SYNTHETIC_SAMPLE_FREEZE).write_bytes(
                                 (run / m.SYNTHETIC_SAMPLE_FREEZE).read_bytes() + b"\n"),
                             "P6 manifest identity: mimic/SYNTHETIC_SAMPLE_FREEZE.json hashes to"),
    "scope_missing": ({}, lambda repo, run: (run / m.SCOPE_PATH).unlink(), "PENDING_MIMIC_SCOPE: no MIMIC scope"),
    "scope_not_synthetic": ({}, lambda repo, run: put_json(run / m.SCOPE_PATH, scope_doc(synthetic=False)),
                            "P8 scope: mimic/MIMIC_SCOPE.json needs schema"),
    "scope_with_statuses": ({}, lambda repo, run: put_json(run / m.SCOPE_PATH, scope_doc(outputs=[
                                {"id": "synthetic_output_a", "status": "OK", "reason": None}])),
                            "needs a non-empty list of planned output ids (names only, no status)"),
    "inputs_not_synthetic": ({}, lambda repo, run: _edit_json(run / m.INPUTS_PATH, synthetic=False),
                             "mimic/S18_INPUTS.json: needs schema"),
}


@pytest.mark.parametrize("damage", sorted(DAMAGE))
def test_each_prerequisite_refuses_with_its_named_reason_and_writes_nothing(tmp_path, damage):
    build, change, message = DAMAGE[damage]
    repo, run = s18_roots(tmp_path, **build)
    if change is not None:
        change(repo, run)
    assert message in str(refused(repo, run))


def _rebind(rec):
    rec["inputs"]["spec"] = hashing.sha256_json(rec["spec"])


FIT_DAMAGE = {
    "cell_id": (lambda rec: rec.update(cell_id="cnxt_gap"), "{'cell_id': 'cnxt_gap'} differ from the planned"),
    "backbone": (lambda rec: rec.update(backbone="resnet50"), "{'backbone': 'resnet50'} differ from the planned"),
    "seed": (lambda rec: rec.update(seed=23), "{'seed': 23} differ from the planned"),
    "fold": (lambda rec: rec.update(fold=0), "{'fold': 0} differ from the planned"),
    "stage": (lambda rec: rec.update(stage="S06", role="lr_select"), "differ from the planned full-train fit"),
    "finished_utc": (lambda rec: rec.pop("finished_utc"), "a completed fit needs finished_utc and its run_id"),
    "run_id": (lambda rec: rec.update(run_id=""), "a completed fit needs finished_utc and its run_id"),
    "spec_unbound": (lambda rec: rec["spec"].update(heads=["other_head"]), "not the one inputs.spec binds"),
    "spec_for_another_fit": (lambda rec: (rec["spec"].update(seed=23), _rebind(rec)),
                             "the spec is planned for another fit"),
    "autocast": (lambda rec: rec["numeric_environment"].update(autocast=True), "strict fp32 without autocast"),
    "best_sha256": (lambda rec: rec["metrics"]["best"].update(sha256=sha(b"other")),
                    "the weights digest differs between the file, outputs.selected_weights and metrics.best"),
    "weights_file": (lambda rec: rec["metrics"].update(selected_weights_file="other.pt"),
                     "the weights digest differs between the file"),
    "selected_state": (lambda rec: rec["outputs"].update(selected_state=sha(b"other")),
                       "outputs.selected_state and metrics.best.state_sha256 disagree"),
    "synthetic_arch": (lambda rec: rec.update({inputs.SYNTHETIC_FIT: {"arch": "unknown"}}),
                       "unknown synthetic architecture"),
    "real_fit_in_synthetic_root": (lambda rec: rec.pop(inputs.SYNTHETIC_FIT),
                                   "a synthetic encoder is read only in a synthetic run root"),
    # planned from the bound selection (BoundSelection.check_planned_fit, as stageio.inputs.load_checkpoint)
    "another_runs_fit": (lambda rec: (rec.update(run_id="another-wave"), rec["spec"].update(run_id="another-wave"),
                                      _rebind(rec)),
                         "belongs to run 'another-wave' (spec 'another-wave'), not to the S06 selection's run"),
    "another_runs_spec": (lambda rec: (rec["spec"].update(run_id="another-wave"), _rebind(rec)),
                          "(spec 'another-wave'), not to the S06 selection's run 'synthetic-wave'"),
    "changed_digest": (lambda rec: (rec["spec"].update(lr_selection_sha256=sha(b"another selection")), _rebind(rec)),
                       f"its spec binds the S06 selection '{sha(b'another selection')}', not the one Freeze 2 binds"),
    "no_digest": (lambda rec: (rec["spec"].update(lr_selection_sha256=None), _rebind(rec)),
                  "its spec binds the S06 selection None"),
    "w2b_trunk": (lambda rec: (rec["spec"].update(pretrain_seed=23), _rebind(rec)),
                  "its spec starts from pretraining seed 23, not from the primary convnext_tiny trunk (seed 17)"),
    "right_digest_wrong_rate": (lambda rec: (rec.update(learning_rate=3.0e-4), rec["spec"].update(learning_rate=3.0e-4),
                                             _rebind(rec)),
                                "is not the rate the S06 selection selected for cnxt_grid"),
}


@pytest.mark.parametrize("damage", sorted(FIT_DAMAGE))
def test_each_torch_free_checkpoint_identity_check_of_load_checkpoint_refuses(tmp_path, damage):
    change, message = FIT_DAMAGE[damage]
    repo, run = s18_roots(tmp_path)
    path = run / "checkpoints" / "S07-cnxt_grid-s42" / inputs.FIT_RECORD
    rec = json.loads(path.read_text(encoding="utf-8"))
    change(rec)
    path.write_bytes(json.dumps(rec).encode())
    err = str(refused(repo, run))
    assert "P2 Freeze 2: checkpoints/S07-cnxt_grid-s42" in err and message in err


SELECTED_FIT_DAMAGE = {
    "stage": (lambda rec: rec.update(stage="S07", role="full"), "differ from the planned full-train fit"),
    "learning_rate": (lambda rec: rec.update(learning_rate=3.0e-4), "{'learning_rate': 0.0003} differ"),
    "spec_rate": (lambda rec: (rec["spec"].update(learning_rate=3.0e-4), _rebind(rec)),
                  "the spec is planned for another fit"),
    "run": (lambda rec: rec.update(run_id="another-wave"), "not to the S06 selection's run 'synthetic-wave'"),
    "record_not_consumed": (lambda rec: rec.update(created_utc="2026-01-01T00:00:01Z"),
                            "fit_record.json is not the record the S06 selection consumed"),
}


@pytest.mark.parametrize("damage", sorted(SELECTED_FIT_DAMAGE))
def test_the_selected_s06_run_must_be_the_one_the_bound_selection_names(tmp_path, damage):
    change, message = SELECTED_FIT_DAMAGE[damage]
    repo, run = s18_roots(tmp_path)
    path = run / "checkpoints" / SELECTED["cnxt_grid"] / inputs.FIT_RECORD
    rec = json.loads(path.read_text(encoding="utf-8"))
    change(rec)
    path.write_bytes(json.dumps(rec).encode())
    err = str(refused(repo, run))
    assert "P2 Freeze 2: checkpoints/S06-cnxt_grid-s17-lr1e-04" in err and message in err


def test_w2b_sensitivity_fits_and_the_s09_detector_in_freeze_2_are_excluded_not_extra(tmp_path):
    repo, run = s18_roots(tmp_path, freeze2=["S07-cnxt_grid-pt23-s17", "S07-cnxt_gap-pt42-s17", DETECTOR])
    summary = run_stage(repo, run)
    assert summary["encoders"] == 20
    assert sorted(m.read_mimic_stage(run / m.RECORD_PATH)["encoders"]) == PLANNED


def test_a_non_selected_s06_run_in_freeze_2_is_refused_before_any_checkpoint(tmp_path, monkeypatch):
    """Request 2217 and the disposition: the selected S06 run is the seed-17 full-train encoder (SPEC L931) and fills
    the slot in a synthetic run; a non-selected grid run in Freeze 2 is refused (never held, never accepted) before
    any checkpoint or the manifest is touched."""

    repo, run = s18_roots(tmp_path, freeze2=[NON_SELECTED, "S07-cnxt_grid-pt23-s17"])
    seen = guard(monkeypatch, tmp_path)
    err = refused(repo, run)
    assert not isinstance(err, m.MimicHold)
    assert "did not select: ['S06-cnxt_grid-s17-lr3e-04']" in str(err) and "pt23" not in str(err)
    assert not any("checkpoints" in p.parts or p.name == "synthetic_manifest.csv" for p in seen)


@pytest.mark.parametrize("row", [K02_ROW, SUPERSEDING_ROW])
def test_free_text_never_supersedes_the_reactivation_only_the_reviewed_table_does(tmp_path, row):
    """X1: neither the K02-style wording ("superseded", "MIMIC reactivation") nor an explicit "Supersede the 20
    October MIMIC reactivation" refuses while :data:`SUPERSEDING_ROWS` is empty: P1 reads no free text."""

    repo, run = s18_roots(tmp_path)
    (repo / m.AMENDMENTS).write_bytes(amendments(later=(LATER_ROW, row)))
    assert m.SUPERSEDING_ROWS == {}
    assert run_stage(repo, run)["publication"] == "published"


@pytest.mark.parametrize(("listed", "message"), [
    ("A7-SCI-20261025-X01", "P1 protocol: the amendment rows ['A7-SCI-20261025-X01'] supersede the reactivation row"),
    ("A7-SCI-20261025-X0", ("P1 protocol: SUPERSEDING_ROWS lists ['A7-SCI-20261025-X0'], which no row of "
                            "protocol/amendments.md carries")),                 # ids match exactly, never by prefix
    ("A7-SCI-20261022-K02", "P1 protocol: the amendment rows ['A7-SCI-20261022-K02'] supersede"),
])
def test_a_listed_superseding_row_id_refuses_exactly(tmp_path, monkeypatch, listed, message):
    repo, run = s18_roots(tmp_path)
    (repo / m.AMENDMENTS).write_bytes(amendments(later=(LATER_ROW, K02_ROW, SUPERSEDING_ROW)))
    monkeypatch.setattr(m, "SUPERSEDING_ROWS", {listed: "synthetic reviewed record"})
    assert message in str(refused(repo, run))
    assert m.row_id(K02_ROW) == "A7-SCI-20261022-K02" and m.row_id(REACTIVATION) is None
    assert m.row_id("| 2026-10-18 | x | **A7-EC-20261018**; SPEC D2 | c | r | u | p |") == "A7-EC-20261018"


def test_an_output_is_never_ne_for_a_blocked_reason_even_once_the_steps_are_built(monkeypatch):
    monkeypatch.setattr(m, "NOT_BUILT", ())                          # the X3 rule does not depend on the steps
    for reason in ("BLOCKED_DATA_ACCESS", "moved to the follow-up paper (D55)",
                   "MIMIC moved to the follow-up paper (D55)",
                   "S18 cannot finish before S19 and every MIMIC output is BLOCKED_DATA_ACCESS/NE (SPEC §4.6)",
                   "D46_ACCESS_AFTER_CUTOFF", "D46_S18_NOT_FINISHED_BEFORE_S19", "blocked-data-access (D-55)"):
        with pytest.raises(m.MimicStageError, match="no output is NE for a blocked reason"):
            m._outputs([{"id": "synthetic_output_a", "status": "NE", "reason": reason}], "synthetic")
    assert m._outputs([{"id": "synthetic_output_a", "status": "NE", "reason": "empty_denominator"},
                       {"id": "synthetic_output_b", "status": "OK", "reason": None}], "synthetic")


def test_a_real_manifest_must_be_contained_in_the_declared_root(tmp_path, monkeypatch):
    """X6, on explicit synthetic values: the real-run resolution of the manifest path (a real run reaches it only
    after every hold is lifted)."""

    root, run = tmp_path / "declared", tmp_path / "run"
    put(root / "sample" / "manifest.csv", b"synthetic\n")
    put(tmp_path / "outside.csv", b"synthetic\n")
    run.mkdir()

    def freeze_at(path):
        return {"manifest": {"path": path, "sha256": sha(b"synthetic\n")}}

    with pytest.raises(m.MimicHold, match="PENDING_SAMPLE_FREEZE_RECORD: no root of the real sample manifest"):
        m.manifest_path(run, freeze_at("sample/manifest.csv"), synthetic=False)
    monkeypatch.setattr(m, "MANIFEST_ROOT", "declared")                # relative: would follow the working directory
    with pytest.raises(m.MimicStageError, match="the declared manifest root 'declared' is not an absolute path"):
        m.manifest_path(run, freeze_at("sample/manifest.csv"), synthetic=False)
    monkeypatch.setattr(m, "MANIFEST_ROOT", str(tmp_path / "no_such_root"))
    with pytest.raises(m.MimicStageError, match="no_such_root is missing") as err:
        m.manifest_path(run, freeze_at("sample/manifest.csv"), synthetic=False)
    assert "lies inside the declared root" not in str(err.value)       # never reported as a containment failure
    monkeypatch.setattr(m, "MANIFEST_ROOT", str(root))
    inside = (root / "sample" / "manifest.csv").resolve()
    assert m.manifest_path(run, freeze_at("sample/manifest.csv"), synthetic=False).resolve() == inside
    assert m.manifest_path(run, freeze_at(str(root / "sample" / "manifest.csv")), synthetic=False).resolve() == inside
    for outside in (str(tmp_path / "outside.csv"), "../outside.csv", "sample/../../outside.csv"):
        with pytest.raises(m.MimicStageError, match="the real sample manifest lies inside the declared root"):
            m.manifest_path(run, freeze_at(outside), synthetic=False)


def test_the_declared_manifest_root_is_reached_through_an_unlinked_chain(tmp_path, monkeypatch):
    """a332837 secondary review, S18 ("unlinked root identity"), SIMULATED (nothing is created):
    ``selection._reparse`` reports an ancestor of the declared root as a reparse point, and the real-run resolution
    refuses before any manifest path is resolved; :data:`MANIFEST_ROOT` itself stays unset (a reviewed S1 receipt fills
    it)."""

    assert m.MANIFEST_ROOT is None
    root, run = tmp_path / "workstation" / "declared", tmp_path / "run"
    put(root / "sample" / "manifest.csv", b"synthetic\n")
    run.mkdir()
    freeze_doc_ = {"manifest": {"path": "sample/manifest.csv", "sha256": sha(b"synthetic\n")}}
    monkeypatch.setattr(m, "MANIFEST_ROOT", str(root))
    real_reparse = selection._reparse
    monkeypatch.setattr(selection, "_reparse", lambda path: Path(path) == root.parent or real_reparse(path))
    with pytest.raises(m.MimicStageError, match="is not an unlinked local directory") as err:
        m.manifest_path(run, freeze_doc_, synthetic=False)
    assert "is a symbolic link, junction or reparse point" in str(err.value)
    monkeypatch.setattr(selection, "_reparse", real_reparse)
    assert m.manifest_path(run, freeze_doc_, synthetic=False).resolve() == (root / "sample" / "manifest.csv").resolve()


def _dir_link(link: Path, target: Path) -> None:
    """A directory symbolic link, or on Windows without the privilege a junction (``contained`` refuses both)."""

    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        try:
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
        except (ImportError, OSError, AttributeError):
            pytest.skip("this platform can create neither a directory link nor a junction")


def test_reverify_rechecks_the_manifest_containment_before_publication(tmp_path, tmp_path_factory, monkeypatch):
    """X7: after verification the manifest's directory is swapped for a link to an outside copy with the same bytes;
    the hash alone would still match, but ``reverify`` resolves the path again through ``contained`` and refuses before
    it hashes anything outside ``tmp_path``."""

    repo, run = s18_roots(tmp_path)
    doc, cap, reverify = m.build_mimic_stage(run, repo_root=repo, environ={})
    outside = tmp_path_factory.mktemp("outside_sample")
    put(outside / Path(MANIFEST).name, (run / MANIFEST).read_bytes())
    (run / MANIFEST).unlink()
    (run / MANIFEST).parent.rmdir()
    _dir_link((run / MANIFEST).parent, outside)
    guard(monkeypatch, tmp_path)
    with pytest.raises(m.MimicStageError, match="a synthetic sample manifest is a relative path inside the run root"):
        m.publish_mimic_stage(run, doc, cap, reverify)
    assert list((run / "results").iterdir()) == []


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"place": "modal"}, "P7 place: S18 never runs on 'modal'"),
    ({"place": "colab"}, "P7 place: S18 never runs on 'colab'"),
    ({"place": "elsewhere"}, "P7 place: 'elsewhere' is not a place of the stage graph"),
    ({"environ": {"MODAL_TASK_ID": "ta-synthetic"}}, "P7 place: this process runs in a Modal container"),
    ({"environ": {"COLAB_RELEASE_TAG": "release-colab-synthetic"}},
     "P7 place: this process runs in a Colab runtime (['COLAB_RELEASE_TAG'])"),
    ({"environ": {"COLAB_GPU": "1"}}, "P7 place: this process runs in a Colab runtime (['COLAB_GPU'])"),
    ({"environ": {"GOOGLE_COLAB_ENV": "synthetic"}},                       # Gemini review of a332837, finding 2
     "P7 place: this process runs in a Colab runtime (['GOOGLE_COLAB_ENV'])"),
])
def test_s18_runs_on_the_workstation_only_and_checks_that_first(tmp_path, kwargs, message):
    repo, run = tmp_path / "repo", tmp_path / "run"                  # nothing but the configuration exists
    put(repo / m.GATES, gates())
    run.mkdir()
    assert message in str(refused(repo, run, **kwargs))
    assert "P7" not in str(refused(repo, run))                       # on the workstation the next check refuses


def test_s18_refuses_where_google_colab_is_importable_without_importing_it(tmp_path, monkeypatch):
    repo, run = s18_roots(tmp_path)
    assert m.colab_runtime({}) == []                                  # this test process is no Colab runtime
    looked = []

    def find_spec(name):
        looked.append(name)
        return object() if name == "google.colab" else None

    monkeypatch.setattr(m, "find_spec", find_spec)
    assert "P7 place: this process runs in a Colab runtime (['google.colab'])" in str(refused(repo, run))
    assert looked == ["google.colab"]


def test_the_frozen_configuration_must_say_workstation_only(tmp_path):
    repo, run = s18_roots(tmp_path)
    (repo / m.GATES).write_bytes(gates(where="anywhere"))
    assert "P7 place: configs/v4/gates.yaml mimic.where is 'anywhere'" in str(refused(repo, run))


def test_the_date_and_evidence_rules_on_explicit_values(monkeypatch):
    assert m.check_access_date("2026-11-06", cutoff="2026-11-06", results_freeze_present=False) \
        == {"cutoff": "2026-11-06", "results_freeze": "absent"}       # "by the cut-off" includes the day
    access_rule = r"after the cut-off 2026-11-06 \(D46_ACCESS_AFTER_CUTOFF, an access condition\)"
    with pytest.raises(m.MimicBlocked, match=access_rule) as access:
        m.check_access_date("2026-11-07", cutoff="2026-11-06", results_freeze_present=False)
    late_rule = r"\(D46_S18_NOT_FINISHED_BEFORE_S19, an applicability condition\)"
    with pytest.raises(m.MimicBlocked, match=late_rule) as late:
        m.check_access_date("2026-11-06", cutoff="2026-11-06", results_freeze_present=True)
    assert (access.value.condition, access.value.kind) == ("D46_ACCESS_AFTER_CUTOFF", "access")
    assert (late.value.condition, late.value.kind) == ("D46_S18_NOT_FINISHED_BEFORE_S19", "applicability")
    for blocked in (access.value, late.value):                    # typed, never a hold and never an estimability NE
        assert isinstance(blocked, m.MimicStageError) and not isinstance(blocked, m.MimicHold)
        assert "never an estimability NE" in str(blocked) and rr.is_blocked_reason(str(blocked))
    with pytest.raises(ValueError, match="is not a D46 condition"):
        m.MimicBlocked("D46_OTHER", "synthetic")
    with pytest.raises(m.MimicStageError, match="not a YYYY-MM-DD date"):
        m.check_access_date("6 November 2026", cutoff="2026-11-06", results_freeze_present=False)
    with pytest.raises(m.MimicStageError, match="UTC offset"):
        m.check_label_blind(FREEZE_COMMIT, "2026-01-02T09:00:00", FIRST_LABEL)
    with pytest.raises(m.MimicStageError, match="40-hex commit"):
        m.check_label_blind("e6ddb55", COMMITTED, FIRST_LABEL)
    # P5 compares instants: 12:00+03:00 is 09:00Z, before 09:30Z although later on the wall clock ...
    assert m.check_label_blind(FREEZE_COMMIT, "2026-01-02T12:00:00+03:00", "2026-01-02T09:30:00+00:00")
    # ... and 11:00+03:00 is 08:00Z, after a 09:00Z commit although later on the wall clock
    with pytest.raises(m.MimicStageError, match="not before the earliest label download"):
        m.check_label_blind(FREEZE_COMMIT, "2026-01-02T09:00:00+00:00", "2026-01-02T11:00:00+03:00")
    with pytest.raises(m.MimicStageError, match="not a committed sample freeze"):
        m.check_sample_freeze(b"{}", "unused", committed=set(), synthetic=True)
    with pytest.raises(m.MimicHold, match=m.PENDING_SAMPLE_FREEZE_RECORD):
        m.check_freeze_commit(sha(b"freeze"), FREEZE_COMMIT)            # SAMPLE_FREEZES is empty
    monkeypatch.setattr(m, "SAMPLE_FREEZES", {sha(b"freeze"): ("A7-REC-synthetic", FREEZE_COMMIT)})
    m.check_freeze_commit(sha(b"freeze"), FREEZE_COMMIT)                # the reviewed row's commit
    with pytest.raises(m.MimicHold, match="in no reviewed record row"):
        m.check_freeze_commit(sha(b"freeze"), "2" * 40)


# --- P6 stays inside the run root, and the manifest is touched last ---------------------------------------------------

def _outside(tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    manifest = outside / "decoy_manifest.csv"
    manifest_sha = put(manifest, b"decoy outside the run root\n")
    freeze_file = outside / "decoy_freeze.json"
    put(freeze_file, json.dumps(freeze_doc(str(manifest), manifest_sha, synthetic=True)).encode())
    return outside, manifest, manifest_sha, freeze_file


def _p6_case(case, repo, run, outside, manifest, manifest_sha, freeze_file):
    doc = json.loads((run / m.SYNTHETIC_SAMPLE_FREEZE).read_text(encoding="utf-8"))
    if case == "freeze_only_in_the_repository":
        (run / m.SYNTHETIC_SAMPLE_FREEZE).unlink()
        _edit_json(repo / m.SAMPLE_FREEZE, manifest={"path": str(manifest), "sha256": manifest_sha})
        _edit_json(run / m.INPUTS_PATH, sample_freeze_sha256=sha((repo / m.SAMPLE_FREEZE).read_bytes()))
    elif case == "manifest_absolute":
        rewrite_freeze(run, {**doc, "manifest": {"path": str(manifest), "sha256": manifest_sha}})
    elif case == "manifest_parent_escape":
        rel = Path(os.path.relpath(manifest, run)).as_posix()
        assert rel.startswith("../")
        rewrite_freeze(run, {**doc, "manifest": {"path": rel, "sha256": manifest_sha}})
    elif case == "repository_copy":
        rewrite_freeze(run, {k: v for k, v in doc.items() if k != "synthetic"})
    elif case == "freeze_link":
        _link(run / m.SYNTHETIC_SAMPLE_FREEZE, freeze_file)
    else:                                                               # manifest_link
        _link(run / MANIFEST, manifest)


P6_OUTSIDE = {
    "freeze_only_in_the_repository": "P6 manifest identity: run:mimic/SYNTHETIC_SAMPLE_FREEZE.json is missing",
    "manifest_absolute": "P6 manifest identity: a synthetic sample manifest is a relative path inside the run root",
    "manifest_parent_escape": "P6 manifest identity: a synthetic sample manifest is a relative path inside the run",
    "repository_copy": "mimic/SYNTHETIC_SAMPLE_FREEZE.json is not a synthetic sample freeze (synthetic: true)",
    "freeze_link": "P6 manifest identity: mimic/SYNTHETIC_SAMPLE_FREEZE.json: a symbolic link or junction",
    "manifest_link": "a symbolic link or junction on the path is never followed",
}


@pytest.mark.parametrize("case", sorted(P6_OUTSIDE))
def test_a_synthetic_run_reads_its_sample_freeze_and_manifest_only_inside_the_run_root(tmp_path, tmp_path_factory,
                                                                                       monkeypatch, case):
    """A synthetic run pointed at a freeze or manifest outside the run root refuses, and it never opens or hashes the
    decoys outside ``tmp_path`` or the repository's sample freeze (:func:`guard` turns any such read into an
    ``AssertionError``, which ``refused`` would not catch)."""

    repo, run = s18_roots(tmp_path)
    _p6_case(case, repo, run, *_outside(tmp_path_factory))
    seen = guard(monkeypatch, tmp_path)
    assert P6_OUTSIDE[case] in str(refused(repo, run))
    assert all(p.is_relative_to(tmp_path.resolve()) for p in seen)


@pytest.mark.parametrize(("build", "change", "message"), [
    ({"bind_crosswalk": False}, None, "PENDING_MIMIC_CROSSWALK: FROZEN.json binds no MIMIC crosswalk"),
    ({"freeze2": ["S06-cnxt_gap-s17-lr3e-04"]}, None, "did not select: ['S06-cnxt_gap-s17-lr3e-04']"),   # P2
    ({}, lambda run: (run / m.SCOPE_PATH).unlink(), "PENDING_MIMIC_SCOPE: no MIMIC scope document"),
    ({}, lambda run: put_json(run / m.SCOPE_PATH, scope_doc(outputs=["Not A Name"])), "P8 scope"),
])
def test_every_hold_and_p8_run_before_the_manifest_is_touched(tmp_path, monkeypatch, build, change, message):
    repo, run = s18_roots(tmp_path, **build)
    if change is not None:
        change(run)
    (run / MANIFEST).unlink()                                         # P6 would refuse if it ran first
    seen = guard(monkeypatch, tmp_path)
    err = str(refused(repo, run))
    assert message in err and "P6" not in err
    assert not any(p.name in ("synthetic_manifest.csv", "SYNTHETIC_SAMPLE_FREEZE.json") for p in seen)


def test_the_manifest_is_the_last_file_s18_touches_before_publication(tmp_path, monkeypatch):
    repo, run = s18_roots(tmp_path)
    seen = guard(monkeypatch, tmp_path)
    m.build_mimic_stage(run, repo_root=repo, environ={})
    manifest = (run / MANIFEST).resolve()
    first = seen.index(manifest)
    assert seen[first:] == [manifest] * (len(seen) - first)           # nothing is opened or hashed after it
    assert seen[first - 1] == (run / m.SYNTHETIC_SAMPLE_FREEZE).resolve()


# --- publication ---------------------------------------------------------------------------------------------------

def test_a_different_second_record_never_replaces_the_first(tmp_path):
    repo, run = s18_roots(tmp_path)
    run_stage(repo, run)
    path = run / m.RECORD_PATH
    first = path.read_bytes()
    put_json(run / m.SCOPE_PATH, scope_doc(outputs=[*OUTPUT_IDS, "synthetic_output_c"]))
    with pytest.raises(m.MimicStageError, match="already holds a different S18 record; it is preserved"):
        run_stage(repo, run)
    assert path.read_bytes() == first
    assert sorted(p.name for p in (run / "results").iterdir()) == ["MIMIC_STAGE.json"]


def test_a_record_created_during_publication_is_preserved_with_the_partial_as_evidence(tmp_path, monkeypatch):
    repo, run = s18_roots(tmp_path)
    doc, cap, reverify = m.build_mimic_stage(run, repo_root=repo, environ={})
    link = m.os.link

    def racing_link(src, dst):
        put(run / m.RECORD_PATH, b"another writer\n")
        link(src, dst)

    monkeypatch.setattr(m.os, "link", racing_link)
    with pytest.raises(m.MimicStageError, match="created by another writer during publication"):
        m.publish_mimic_stage(run, doc, cap, reverify)
    names = sorted(p.name for p in (run / "results").iterdir())
    assert (run / m.RECORD_PATH).read_bytes() == b"another writer\n"
    assert len(names) == 2 and names[0].startswith(".MIMIC_STAGE.json.partial-") and names[1] == "MIMIC_STAGE.json"


def test_a_failed_publication_leaves_no_record_and_no_partial(tmp_path, monkeypatch):
    repo, run = s18_roots(tmp_path)

    def broken_link(src, dst):
        raise OSError("synthetic: the link failed")

    monkeypatch.setattr(m.os, "link", broken_link)
    with pytest.raises(OSError, match="the link failed"):
        run_stage(repo, run)
    assert list((run / "results").iterdir()) == []


PUBLICATION_CHANGE = {
    "captured_input": "inputs changed after they were read, so nothing is published: ['repo:protocol/amendments.md']",
    "checkpoint": f"P2 Freeze 2: checkpoints/{SELECTED['cnxt_grid']}/{inputs.BEST_WEIGHTS}: its bytes do not match",
    "manifest": "the sample manifest changed after it was verified, so nothing is published",
}


@pytest.mark.parametrize("change", sorted(PUBLICATION_CHANGE))
def test_an_input_changed_before_publication_publishes_nothing(tmp_path, change):
    repo, run = s18_roots(tmp_path)
    doc, cap, reverify = m.build_mimic_stage(run, repo_root=repo, environ={})
    if change == "captured_input":
        (repo / m.AMENDMENTS).write_bytes(amendments() + b"\n")
    elif change == "checkpoint":
        _weights(run).write_bytes(b"changed after verification")
    else:
        (run / MANIFEST).write_bytes(b"changed after verification\n")
    with pytest.raises(m.MimicStageError, match=re.escape(PUBLICATION_CHANGE[change])):
        m.publish_mimic_stage(run, doc, cap, reverify)
    results = run / "results"
    assert not results.exists() or list(results.iterdir()) == []


# --- the strict reader ---------------------------------------------------------------------------------------------

READER_DAMAGE = {
    "unknown_top_field": (lambda raw, doc: m.record_bytes({**doc, "extra": 1}), "the fields"),
    "unknown_nested_field": (lambda raw, doc: m.record_bytes({**doc, "sample": {**doc["sample"], "extra": 1}}),
                             "sample: the fields must be exactly"),
    "missing_field": (lambda raw, doc: m.record_bytes({k: v for k, v in doc.items() if k != "not_built"}),
                      "the fields"),
    "pretty_printed": (lambda raw, doc: (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False)
                                         + "\n").encode(), "canonical encoding"),
    "crlf": (lambda raw, doc: raw[:-1] + b"\r\n", "canonical encoding"),
    "no_final_lf": (lambda raw, doc: raw[:-1], "canonical encoding"),
    "bom": (lambda raw, doc: b"\xef\xbb\xbf" + raw, "not strict UTF-8 JSON"),
    "not_utf8": (lambda raw, doc: raw[:-2] + b"\xff}\n", "not strict UTF-8 JSON"),
    "repeated_key": (lambda raw, doc: b'{"schema":"' + m.RECORD_SCHEMA.encode() + b'",' + raw[1:], "schema"),
    "nan": (lambda raw, doc: raw.replace(b'"row_alignment":null', b'"row_alignment":NaN'), "results/MIMIC_STAGE"),
    "blocked_output": (lambda raw, doc: m.record_bytes({**doc, "outputs": [
        {"id": "synthetic_output_a", "status": rr.BLOCKED, "reason": "synthetic"}]}), "no output is BLOCKED"),
    "ok_output_without_its_step": (lambda raw, doc: m.record_bytes({**doc, "outputs": [
        {"id": "synthetic_output_a", "status": "OK", "reason": None}, doc["outputs"][1]]}),
        "so it is NE with reason 's18_step_not_built', never a planned value"),
    "ne_output_with_a_blocked_reason": (lambda raw, doc: m.record_bytes({**doc, "outputs": [
        {"id": "synthetic_output_a", "status": "NE", "reason": "MIMIC moved to the follow-up paper (D55)"}]}),
        "no output is NE for a blocked reason"),
    "ne_output_with_a_planned_reason": (lambda raw, doc: m.record_bytes({**doc, "outputs": [
        {"id": "synthetic_output_a", "status": "NE", "reason": "synthetic: empty denominator"}]}),
        "never a planned value"),
    "row_alignment_without_its_step": (lambda raw, doc: m.record_bytes({**doc, "row_alignment": {"rows": 1}}),
                                       "row_alignment and verify_on_mount stay null"),
    "commit_after_first_label": (lambda raw, doc: m.record_bytes({**doc, "label_blind": {
        **doc["label_blind"], "sample_freeze_committed_utc": FIRST_LABEL, "first_label_download_utc": COMMITTED}}),
        "not before the earliest label download"),
    "crosswalk_mismatch": (lambda raw, doc: m.record_bytes({**doc, "crosswalk": {
        **doc["crosswalk"], "path": "mimic/OTHER_CROSSWALK.json"}}),
        "a synthetic record binds the synthetic crosswalk"),
    "repository_sample_freeze": (lambda raw, doc: m.record_bytes({**doc, "sample": {
        **doc["sample"], "freeze": {**doc["sample"]["freeze"], "root": "repo", "path": m.SAMPLE_FREEZE}}}),
        "sample/freeze: needs root 'run', path 'mimic/SYNTHETIC_SAMPLE_FREEZE.json'"),
    "access_date_copy": (lambda raw, doc: m.record_bytes({**doc, "access": {**doc["access"],
                                                                            "recorded_on": "2026-10-20"}}),
                         "access: the fields must be exactly"),
    "gate_state_at_start": (lambda raw, doc: m.record_bytes({**doc, "unblinded": {
        **doc["unblinded"], "outcome_gates_open_at_start": list(gating.PARTITIONS)}}),
        "unblinded: the fields must be exactly"),
    "no_pretraining_config": (lambda raw, doc: m.record_bytes({**doc, "config": {
        k: v for k, v in doc["config"].items() if k != "pretraining"}}), "config: the fields must be exactly"),
    "malformed_pretraining_hash": (lambda raw, doc: m.record_bytes({**doc, "config": {
        **doc["config"], "pretraining": {**doc["config"]["pretraining"], "sha256": "0" * 63}}}),
        "config/pretraining: needs root 'repo', path 'configs/v4/pretraining.yaml' and a SHA-256"),
    "pretraining_config_elsewhere": (lambda raw, doc: m.record_bytes({**doc, "config": {
        **doc["config"], "pretraining": {**doc["config"]["pretraining"], "path": "configs/v4/finetune.yaml"}}}),
        "config/pretraining: needs root 'repo', path 'configs/v4/pretraining.yaml' and a SHA-256"),
    "no_detector_config": (lambda raw, doc: m.record_bytes({**doc, "config": {
        k: v for k, v in doc["config"].items() if k != "detector"}}), "config: the fields must be exactly"),
    "detector_config_elsewhere": (lambda raw, doc: m.record_bytes({**doc, "config": {
        **doc["config"], "detector": {**doc["config"]["detector"], "path": "configs/v4/finetune.yaml"}}}),
        "config/detector: needs root 'repo', path 'configs/base_model/detector.yaml' and a SHA-256"),
    "real_without_authority": (lambda raw, doc: m.record_bytes({**doc, "synthetic": False, "sample": {
        **doc["sample"], "freeze": {**doc["sample"]["freeze"], "root": "repo", "path": m.SAMPLE_FREEZE}},
        "crosswalk": {**doc["crosswalk"], "path": mimic_crosswalk.REAL_BINDING[1]}}),
        "PENDING_TAGGED_AMENDMENTS"),
    "real_with_synthetic_crosswalk": (lambda raw, doc: m.record_bytes({**doc, "synthetic": False, "sample": {
        **doc["sample"], "freeze": {**doc["sample"]["freeze"], "root": "repo", "path": m.SAMPLE_FREEZE}}}),
        ("1 S18 record problem(s): results/MIMIC_STAGE.json: a real record binds the reserved real crosswalk "
         "('other', 'mimic/MIMIC_CROSSWALK.json')")),
}


@pytest.mark.parametrize("damage", sorted(READER_DAMAGE))
def test_the_reader_refuses_unknown_fields_bad_values_and_any_other_encoding(tmp_path, damage):
    repo, run = s18_roots(tmp_path)
    run_stage(repo, run)
    path = run / m.RECORD_PATH
    raw = path.read_bytes()
    change, message = READER_DAMAGE[damage]
    damaged = change(raw, json.loads(raw))
    assert damaged != raw
    path.write_bytes(damaged)
    with pytest.raises(m.MimicStageError) as err:
        m.read_mimic_stage(path)
    assert message in str(err.value)
    if damage == "real_without_authority":                             # a real record is held by every open hold
        assert isinstance(err.value, m.MimicHold) and err.value.holds == m.HOLD_ORDER


# --- P3: the bound crosswalk snapshot (kit K46; integrator Q-XW-14) ------------------------------------------------

def _refreeze(run, other) -> None:
    """Rewrite ``FROZEN.json`` with the ``other`` map ``other(marker.other)`` (a fixture re-freeze)."""

    marker = gating.read_marker(run, gating.FROZEN)
    (run / gating.FROZEN).unlink()
    gating.write_marker(run, dataclasses.replace(marker, other=other(dict(marker.other))))


def rebind(run, rel: str, data: bytes) -> None:
    """Replace the bytes at ``rel`` and bind them in ``FROZEN.json``, so the marker hash matches and only the content
    check can refuse."""

    digest = put(run / rel, data)
    _refreeze(run, lambda other: {**other, rel: digest})


def _swap_digest(repo, run) -> None:
    """Give the crosswalk entry of ``FROZEN.json`` another file's digest; the bound bytes are untouched."""

    digest = put(run / "synthetic/unrelated.json", b"{}")
    _refreeze(run, lambda other: {**other, "synthetic/unrelated.json": digest, m.SYNTHETIC_CROSSWALK[1]: digest})


def _snapshot(run) -> dict:
    return json.loads((run / m.SYNTHETIC_CROSSWALK[1]).read_bytes())


def _rebound(change):
    def apply(repo, run):
        doc = _snapshot(run)
        change(doc)
        rebind(run, m.SYNTHETIC_CROSSWALK[1], mimic_crosswalk.encode(doc))
    return apply


def _edit_config(repo, run) -> None:
    put(repo / mimic_crosswalk.CONFIG, CROSSWALK_CONFIG.read_bytes() + b"# synthetic edit\n")


# bound_bytes_changed and marker_digest_changed are refused first by the generic ``frozen`` loop over every FROZEN.json
# entry (same wording); verify_bound's own digest check is proved with that loop disabled, in the test after this one.
CROSSWALK_DAMAGE = {
    "bound_bytes_changed": (lambda repo, run: (run / m.SYNTHETIC_CROSSWALK[1]).write_bytes(
        (run / m.SYNTHETIC_CROSSWALK[1]).read_bytes().replace(b'"amendment"', b'"amendment" ')),
        "mimic/SYNTHETIC_CROSSWALK.json changed after FROZEN.json"),
    "marker_digest_changed": (_swap_digest, "mimic/SYNTHETIC_CROSSWALK.json changed after FROZEN.json"),
    "source_config_changed": (_edit_config, "is stale: it binds"),
    "source_config_digest": (_rebound(lambda d: d["source_config"].update(sha256="0" * 64)), "is stale: it binds"),
    "mapping_changed": (_rebound(lambda d: d["crosswalk"]["rows"][0].update(status="PROVISIONAL", why="synthetic")),
                        "its crosswalk mapping differs from what configs/v4/mimic_crosswalk.yaml yields"),
    "sensitivity_dropped": (_rebound(lambda d: d["crosswalk"]["sensitivities"].clear()),
                            "its crosswalk mapping differs"),
    "amendment_id": (_rebound(lambda d: d.update(amendment="A7-SCI-20261023-K46X")),
                     "the amendment 'A7-SCI-20261023-K46X' is not A7-SCI-20261023-K46"),
    "amendment_row_missing": (lambda repo, run: put(repo / m.AMENDMENTS, amendments().replace(
        K46_ROW.encode() + b"\n", b"")), "holds 0 dated rows with the id A7-SCI-20261023-K46"),
    "pi_record": (_rebound(lambda d: d["pi_record"].update(sha256="1" * 64)), "the PI record is not"),
    "extra_field": (_rebound(lambda d: d.update(note="synthetic")), "are not exactly"),
    "not_marked_synthetic": (_rebound(lambda d: d.update(synthetic=False)), "a real snapshot in a synthetic run"),
    "pretty_printed": (lambda repo, run: rebind(run, m.SYNTHETIC_CROSSWALK[1], json.dumps(
        _snapshot(run), indent=1, sort_keys=True).encode() + b"\n"), "is not in its canonical encoding"),
}


@pytest.mark.parametrize("damage", sorted(CROSSWALK_DAMAGE))
def test_p3_verifies_the_bound_crosswalk_snapshot_on_every_use(tmp_path, damage):
    change, message = CROSSWALK_DAMAGE[damage]
    repo, run = s18_roots(tmp_path)
    change(repo, run)
    err = refused(repo, run)
    assert not isinstance(err, m.MimicHold) and str(err).startswith("P3 Freeze 3: ") and message in str(err)


def test_verify_bound_itself_refuses_a_marker_digest_the_bound_bytes_do_not_have(tmp_path, monkeypatch):
    """With the generic ``frozen`` loop disabled, only verify_bound's own digest check stands between a valid snapshot
    and a marker entry it does not hash to; this fails if that check is removed."""

    repo, run = s18_roots(tmp_path)
    _swap_digest(repo, run)                                         # the bytes are a valid, unchanged snapshot
    monkeypatch.setattr(m, "frozen", lambda *args, **kwargs: None)
    with pytest.raises(m.MimicStageError, match=re.escape("P3 Freeze 3: mimic/SYNTHETIC_CROSSWALK.json changed after "
                                                          "FROZEN.json: it hashes to ")):
        m.check_crosswalk(run, synthetic=True, repo_root=repo)


def test_a_crosswalk_changed_after_the_build_publishes_nothing(tmp_path):
    repo, run = s18_roots(tmp_path)
    doc, cap, reverify = m.build_mimic_stage(run, repo_root=repo, environ={})
    _edit_config(repo, run)
    with pytest.raises(m.MimicStageError, match="is stale: it binds"):
        m.publish_mimic_stage(run, doc, cap, reverify)
    assert list((run / "results").iterdir()) == []


DECOY_OUTCOMES = ("mimic/labels/mimic-cxr-2.0.0-chexpert.csv", "mimic/labels/mimic-cxr-2.1.0-test-set-labeled.csv",
                  "mimic/ms_cxr/boxes.csv")                  # synthetic decoys standing in for outcome payloads


@pytest.mark.parametrize("stale", [False, True])
def test_no_outcome_payload_is_read_before_the_crosswalk_gate(tmp_path, monkeypatch, stale):
    """The crosswalk snapshot and its configuration are verified (P3) before S18 opens any later input (the scope
    document, the sample freeze, the manifest); no outcome payload is ever opened (no step that reads one is built);
    a failed crosswalk gate stops S18 before every later input."""

    repo, run = s18_roots(tmp_path)
    for rel in DECOY_OUTCOMES:
        put(run / rel, b"synthetic decoy: never read\n")
    if stale:
        _edit_config(repo, run)
    seen = guard(monkeypatch, tmp_path)
    later = [(run / p).resolve() for p in (m.SCOPE_PATH, m.SYNTHETIC_SAMPLE_FREEZE, MANIFEST)]
    snapshot, config = (run / m.SYNTHETIC_CROSSWALK[1]).resolve(), (repo / mimic_crosswalk.CONFIG).resolve()
    if stale:
        assert "is stale" in str(refused(repo, run))
        assert not any(p in seen for p in later)
    else:
        m.build_mimic_stage(run, repo_root=repo, environ={})
        assert max(seen.index(snapshot), seen.index(config)) < min(seen.index(p) for p in later)
    decoys = {(run / rel).resolve() for rel in DECOY_OUTCOMES}
    assert snapshot in seen and config in seen and not decoys & set(seen)


def _real_root_with(tmp_path, monkeypatch, snapshot_of):
    """A real run root whose ``FROZEN.json`` binds ``snapshot_of(repo)`` at the reserved real location, with the
    fixture repository's configuration approved and the binding activated, both by monkeypatch (production: empty)."""

    repo, run = s18_roots(tmp_path, synthetic=False)
    monkeypatch.setattr(m, "APPROVED_CROSSWALK_CONFIGS", {
        sha((repo / mimic_crosswalk.CONFIG).read_bytes()): mimic_crosswalk.AMENDMENT})
    monkeypatch.setattr(m, "CROSSWALK_BINDING", mimic_crosswalk.REAL_BINDING)
    rebind(run, mimic_crosswalk.REAL_BINDING[1], snapshot_of(repo))
    return repo, run


def test_p3_accepts_an_activated_real_snapshot_only_while_the_binding_is_activated(tmp_path, monkeypatch):
    repo, run = _real_root_with(tmp_path, monkeypatch, lambda repo: mimic_crosswalk.snapshot_bytes(
        synthetic=False, repo_root=repo))
    assert m.check_crosswalk(run, synthetic=False, repo_root=repo) == {
        "group": "other", "path": "mimic/MIMIC_CROSSWALK.json",
        "sha256": sha((run / "mimic/MIMIC_CROSSWALK.json").read_bytes())}
    monkeypatch.setattr(m, "CROSSWALK_BINDING", None)                   # production: never activated
    with pytest.raises(m.MimicHold, match="PENDING_MIMIC_CROSSWALK"):
        m.check_crosswalk(run, synthetic=False, repo_root=repo)


def test_p3_refuses_a_real_snapshot_of_an_edited_configuration_although_the_binding_is_set(tmp_path, monkeypatch):
    """Content, not location (review m1): the approved SHA-256 is the original file's; a configuration edited after
    approval (here one class changed) yields a consistent, freshly built and bound snapshot that is still refused."""

    def edited(repo):
        cfg = yaml.safe_load((repo / mimic_crosswalk.CONFIG).read_text(encoding="utf-8"))
        next(r for r in cfg["rows"] if r["id"] == "XW-R-CM-10")["harmonization"] = "HARMONIZABLE_WEAK"
        put(repo / mimic_crosswalk.CONFIG, yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False).encode())
        return mimic_crosswalk.encode(mimic_crosswalk.snapshot(*mimic_crosswalk.read_config(repo), synthetic=False))

    repo, run = _real_root_with(tmp_path, monkeypatch, edited)
    with pytest.raises(m.MimicStageError, match="P3 Freeze 3: PENDING_MIMIC_CROSSWALK: no reviewed amendment approves "
                                                "configs/v4/mimic_crosswalk.yaml SHA-256"):
        m.check_crosswalk(run, synthetic=False, repo_root=repo)


def test_a_synthetic_snapshot_offered_for_real_never_satisfies_real_membership(tmp_path, monkeypatch):
    def offered(repo):
        doc = json.loads(mimic_crosswalk.snapshot_bytes(synthetic=True, repo_root=repo))
        doc["binding"]["path"] = mimic_crosswalk.REAL_BINDING[1]       # moved to the real location, still synthetic
        return mimic_crosswalk.encode(doc)

    repo, run = _real_root_with(tmp_path, monkeypatch, offered)
    with pytest.raises(m.MimicStageError, match=re.escape("mimic/MIMIC_CROSSWALK.json: a synthetic snapshot in a real "
                                                          "run; a synthetic snapshot never satisfies real membership")):
        m.check_crosswalk(run, synthetic=False, repo_root=repo)


def test_p3_refuses_a_real_binding_other_than_the_reserved_location(tmp_path, monkeypatch):
    repo, run = _real_root_with(tmp_path, monkeypatch, lambda repo: mimic_crosswalk.snapshot_bytes(
        synthetic=False, repo_root=repo))
    monkeypatch.setattr(m, "CROSSWALK_BINDING", ("other", "mimic/LATEST_CROSSWALK.json"))
    rebind(run, "mimic/LATEST_CROSSWALK.json", (run / mimic_crosswalk.REAL_BINDING[1]).read_bytes())
    with pytest.raises(m.MimicStageError, match=re.escape("not the reserved location ('other', "
                                                          "'mimic/MIMIC_CROSSWALK.json')")):
        m.check_crosswalk(run, synthetic=False, repo_root=repo)


MALFORMED_BINDINGS = {"number": 5, "string": "other:mimic/MIMIC_CROSSWALK.json", "short": ("other",),
                      "list": list(mimic_crosswalk.REAL_BINDING), "elsewhere": ("other", "mimic/LATEST_CROSSWALK.json")}


@pytest.mark.parametrize("synthetic", [False, True], ids=["real", "synthetic"])
@pytest.mark.parametrize("name", sorted(MALFORMED_BINDINGS))
def test_p3_refuses_every_malformed_binding_typed_before_the_marker_is_read(tmp_path, monkeypatch, name, synthetic):
    """K46 review m1: any ``CROSSWALK_BINDING`` but ``None`` and the reserved tuple (a number, a string, a short tuple,
    a list, another location) refuses P3 as a :class:`MimicStageError` naming the value, never a raw ``TypeError`` or
    ``ValueError`` from unpacking it, and before ``FROZEN.json`` is read, in either mode."""

    if synthetic:
        repo, run = s18_roots(tmp_path)
    else:
        repo, run = _real_root_with(tmp_path, monkeypatch, lambda repo: mimic_crosswalk.snapshot_bytes(
            synthetic=False, repo_root=repo))
    monkeypatch.setattr(m, "CROSSWALK_BINDING", MALFORMED_BINDINGS[name])
    reads, real_read = [], gating.read_marker
    monkeypatch.setattr(gating, "read_marker", lambda *args, **kwargs: reads.append(args) or real_read(*args,
                                                                                                         **kwargs))
    with pytest.raises(m.MimicStageError, match=re.escape(
            f"P3 Freeze 3: stageio.mimic.CROSSWALK_BINDING is {MALFORMED_BINDINGS[name]!r}, not the reserved "
            "location")):
        m.check_crosswalk(run, synthetic=synthetic, repo_root=repo)
    assert reads == []


@pytest.mark.parametrize("table", ["list", "mixed"])
def test_p3_refuses_a_malformed_approval_table_typed(tmp_path, monkeypatch, table):
    """K46 re-review LOW 1: with the binding activated and a valid real snapshot bound, an approval table that is a
    list, or that mixes the approved entry with a malformed one, refuses P3 as a :class:`MimicStageError` (every
    reader validates the whole table, ``mimic_crosswalk.approvals``), never a raw ``AttributeError`` and never an
    acceptance through the well-formed entry."""

    repo, run = _real_root_with(tmp_path, monkeypatch, lambda repo: mimic_crosswalk.snapshot_bytes(
        synthetic=False, repo_root=repo))
    digest = sha((repo / mimic_crosswalk.CONFIG).read_bytes())
    bad = [digest] if table == "list" else {digest: mimic_crosswalk.AMENDMENT, "x": "y"}
    monkeypatch.setattr(m, "APPROVED_CROSSWALK_CONFIGS", bad)
    with pytest.raises(m.MimicStageError, match=re.escape(
            f"P3 Freeze 3: stageio.mimic.APPROVED_CROSSWALK_CONFIGS is {bad!r}, not a mapping of configuration "
            "SHA-256s to A7-SCI-20261023-K46")):
        m.check_crosswalk(run, synthetic=False, repo_root=repo)
