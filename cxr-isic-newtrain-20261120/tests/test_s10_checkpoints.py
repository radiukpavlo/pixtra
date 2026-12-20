"""S10 ``checkpoint-pull``: local checkpoint verification, the cross-hardware comparison and the complete Freeze 2
writer (SPECIFICATION.md §0 item 2, §8.3 L972, §14.2, §15 S10 row; SOP-01 §6; integrator answers PI2140; seed-17
disposition). Synthetic fakes only: a torch-free pre-S10 fixture under ``tmp_path`` (the S01 contract exactly as
``synthetic.build_synthetic_run`` writes it, small fake checkpoint files and fit records, the delivered S06 selection
and a ``freeze2: deferred`` ``SYNTHETIC_RUN.json`` from ``synthetic.write_marker``); the tolerances below are test
settings, never study values; no Modal, no GPU, no data.

``build_synthetic_run(freeze2=False)`` itself is not used: it needs torch. The fake records here are planned as
stream 2 plans them (the selected or reference rate, ``spec.lr_selection_sha256``, and ``spec.pretrain_seed``: the
primary trunk's from ``configs/v4/pretraining.yaml`` for a factorial cell, ``None`` for the reference cell). After a
deliberate tamper of a fixture-bound file, :func:`_remark` re-binds the fixture, so the S10 check itself is exercised
rather than ``synthetic.verify_marker``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest
from conftest import require_module

from cxr_audit.config import load_v4
from cxr_audit.provenance import gating
from cxr_audit.provenance.hashing import sha256_bytes, sha256_file, sha256_json
from cxr_audit.stageio import selection, synthetic
from cxr_audit.stageio.layout import FOLDS, Layout, fit_id

ck = require_module("cxr_audit.stageio.checkpoints")

HEADS = [h["id"] for h in synthetic.HEAD_DEFINITIONS]
FACTORIAL = selection.factorial_cells()
RUN = synthetic.FIXTURE_WAVE
N_ROWS = 40
SETTINGS = {"ap_abs_max": 1e-3, "logit_abs_max": 1e-3, "rank_statistic": "spearman_rho", "rank_min": 0.999}
MODAL_AP = 0.7
FIXTURE_SEED = 7
CELLS, SEEDS, N_FITS = ["cnxt_grid", "cnxt_gap"], [17, 23], 26                 # 4 selected S06 + 2 S07 + 20 S08
REF_CELLS, REF_SEEDS, N_REF_FITS = ["cnxt_grid", "rn50_gap_v3ref"], [17], 15     # 4 S06 + 5 S08; 6 reference fits


def _modal_logits(fid: str) -> np.ndarray:
    rng = np.random.default_rng(int(hashlib.sha256(fid.encode()).hexdigest()[:8], 16))
    return rng.normal(size=N_ROWS).astype(np.float32)


def _dump(path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _write_fit(root, fid, *, stage, role, cell, backbone, seed, fold, lr, bound, weights=None) -> dict:
    """One fake completed fit folder in stream 2's format: exactly the three files, one weights digest everywhere."""

    folder = root / "checkpoints" / fid
    folder.mkdir(parents=True)
    data = weights if weights is not None else f"fake weights of {fid}".encode()
    digest = sha256_bytes(data)
    (folder / "best_weights.pt").write_bytes(data)
    (folder / "best_weights.pt.sha256").write_bytes(f"{digest}  best_weights.pt\n".encode())
    state = sha256_bytes(f"fake state of {fid}".encode())
    spec = {"fit_id": fid, "run_id": RUN, "stage": stage, "role": role, "cell": cell, "backbone": backbone,
            "seed": seed, "fold": fold, "learning_rate": lr, "heads": list(HEADS), "lr_selection_sha256": bound,
            "pretrain_seed": selection.primary_pretrain_seed(backbone) if cell in FACTORIAL else None}
    rec = {"schema": "cxr_audit.fit_record/1", "fit_id": fid, "stage": stage, "role": role, "backend": "workstation",
           "seed": seed, "cell_id": cell, "backbone": backbone, "fold": fold, "learning_rate": lr,
           "status": "completed", "created_utc": "2026-10-19T00:00:00Z", "finished_utc": "2026-10-19T00:00:00Z",
           "config_hashes": {}, "inputs": {"spec": sha256_json(spec)},
           "outputs": {"selected_weights": digest, "selected_state": state}, "selected_epoch": 1, "epochs_run": 1,
           "metrics": {"best": {"epoch": 1, "sha256": digest, "state_sha256": state,
                                "validation_select_core_ap": MODAL_AP,
                                "core_logits_sha256": sha256_bytes(_modal_logits(fid).tobytes())},
                       "selected_weights_file": "best_weights.pt"},
           "numeric_environment": {"precision": "fp32", "autocast": False}, "git": {}, "resume": {"attempts": 1},
           "timings": {}, "run_id": RUN, "spec": spec, "backend_facts": {},
           "synthetic_fixture": {"arch": synthetic.SYNTHETIC_ARCH}}
    _dump(folder / "fit_record.json", rec)
    return rec


def _write_contract(root) -> None:
    """The fixture's S01 contract, written exactly as ``synthetic.build_synthetic_run`` writes it (no canvases)."""

    from cxr_audit.data.splits import anchor_rows
    from cxr_audit.stageio.contract import load_registry, write_fixture

    rows = synthetic._studies(np.random.default_rng(FIXTURE_SEED))
    ids, pats = [r["sample_id"] for r in rows], [r["patient_id"] for r in rows]
    splits = [r["split"] for r in rows]
    train = sorted({p for p, s in zip(pats, splits, strict=True) if s == "train"},
                   key=lambda p: hashlib.sha256(f"fold|{p}".encode()).hexdigest())
    fold_of = {p: k % len(FOLDS) for k, p in enumerate(train)}
    geometry = [synthetic._box_features(r["box"], r["size"]) for r in rows]
    feats = {}
    for name in geometry[0]:
        states = [g[name][1] for g in geometry]
        feats[name] = ([g[name][0] for g in geometry], states,
                       [synthetic.BOX_EVIDENCE if s == "OBSERVED" else None for s in states])
    labels = {"Y_pcgr_core": ([int(r["box"] is not None) for r in rows], ["OBSERVED"] * len(rows)),
              "Y_aux_effusion": ([int(r["effusion"]) for r in rows], ["OBSERVED"] * len(rows))}
    write_fixture(Layout(root), "padchest_gr", sample_ids=ids, patient_ids=pats, splits=splits, features=feats,
                  labels=labels, anchor=anchor_rows(pats, ids).tolist(),
                  outer_fold=[fold_of[p] if s == "train" else None for p, s in zip(pats, splits, strict=True)],
                  boxes=[[list(r["box"])] if r["box"] else [] for r in rows], sizes=[r["size"] for r in rows],
                  registry=load_registry())


def _build(root, configs, cells, seeds) -> None:
    """A pre-S10 synthetic run root: the contract, Freeze 1, the selected S06 fit of every factorial cell, the
    delivered selection, every S07/S08 fit of ``cells`` x ``seeds`` planned with it (a reference cell at its own rate,
    bound to no selection), then the deferred-Freeze-2 marker that binds them all."""

    study, *_ = configs
    root.mkdir(parents=True)
    _write_contract(root)
    gating.write_marker(root, gating.ProtocolTagMarker(tag=gating.PROTOCOL_TAG_NAME, tag_commit="a" * 40,
                                                       osf_registration_id="synthetic-osf"))
    refs = {c["id"]: c for c in study["reference_cells"]}
    backbone = {c["id"]: c["backbone"] for c in [*study["cells"], *study["reference_cells"]]}
    seed0, selected = selection.selection_seed(), {}
    for cell in FACTORIAL:
        lr = synthetic.FIXTURE_SELECTED_LR[cell]
        rec = _write_fit(root, selection.s06_fit_id(cell, seed0, lr), stage="S06", role="lr_select", cell=cell,
                         backbone=backbone[cell], seed=seed0, fold=None, lr=lr, bound=None)
        selected[cell] = {"learning_rate": lr, "record_sha256": sha256_json(rec), "selected_epoch": 1,
                          "selected_weights_sha256": rec["outputs"]["selected_weights"]}
    doc = synthetic.selection_document(selected, run_id=RUN)
    _dump(root / selection.SELECTION_PATH, doc)
    for cell in cells:
        ref = refs.get(cell)
        common = {"cell": cell, "backbone": backbone[cell],
                  "lr": ref["learning_rate"] if ref else synthetic.FIXTURE_SELECTED_LR[cell],
                  "bound": None if ref else doc["selection_sha256"]}
        for seed in seeds:
            if ref or seed != seed0:
                _write_fit(root, fit_id(cell, seed, "full"), stage="S07", role="full", seed=seed, fold=None, **common)
            for k in FOLDS:
                _write_fit(root, fit_id(cell, seed, f"fold{k}"), stage="S08", role="crossfit", seed=seed, fold=k,
                           **common)
    synthetic.write_marker(Layout(root), seed=FIXTURE_SEED, cells=cells, seeds=seeds,
                           freeze2=synthetic.FREEZE2_DEFERRED)


@pytest.fixture(scope="module")
def configs():
    return load_v4("study_v4"), load_v4("finetune"), load_v4("pretraining")


@pytest.fixture(scope="module")
def full_plan(configs):
    return ck.plan_from_config(*configs)


@pytest.fixture(scope="module")
def template(tmp_path_factory, configs):
    root = tmp_path_factory.mktemp("s10") / "run"
    _build(root, configs, CELLS, SEEDS)
    return root


@pytest.fixture(scope="module")
def ref_template(tmp_path_factory, configs):
    root = tmp_path_factory.mktemp("s10ref") / "run"
    _build(root, configs, REF_CELLS, REF_SEEDS)
    return root


@pytest.fixture()
def run(template, tmp_path, monkeypatch):
    monkeypatch.setenv(synthetic.ENV, "1")
    shutil.copytree(template, tmp_path / "run")
    return tmp_path / "run"


@pytest.fixture()
def ref_run(ref_template, tmp_path, monkeypatch):
    monkeypatch.setenv(synthetic.ENV, "1")
    shutil.copytree(ref_template, tmp_path / "ref")
    return tmp_path / "ref"


@pytest.fixture()
def real_root(template, tmp_path, monkeypatch):
    """A run root with neither the synthetic marker nor the switch (every other file kept): real, to S10."""

    monkeypatch.delenv(synthetic.ENV, raising=False)
    shutil.copytree(template, tmp_path / "real")
    (tmp_path / "real" / synthetic.MARKER).unlink()
    return tmp_path / "real"


@pytest.fixture()
def needs_selection():
    """``selection_block`` validates with stream 2's ``train.fit_spec.check_selection``, which reads
    ``models.factory`` (torch): these tests run in the container suite."""

    try:
        import cxr_audit.models.factory  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"train.fit_spec.check_selection needs cxr_audit.models.factory ({exc})")


def _remark(root) -> None:
    """Re-bind the fixture after a deliberate tamper (tmp fixture only), so the S10 check itself is what refuses."""

    data = json.loads((root / synthetic.MARKER).read_text(encoding="utf-8"))
    synthetic.write_marker(Layout(root), seed=data["seed"], cells=data["cells"], seeds=data["seeds"],
                           freeze2=data["freeze2"])


def _snapshot(root) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(Path(root).rglob("*")) if p.is_file()}


def _tolerances(**override):
    return ck.resolve_tolerances(synthetic=True, settings={**SETTINGS, **override}, overlay={})


def _evidence(root, *, shift: dict | None = None) -> dict:
    fits = {}
    for folder in sorted((root / "checkpoints").iterdir()):
        modal = _modal_logits(folder.name)
        ws = modal + np.float32(1e-5) * np.arange(N_ROWS, dtype=np.float32) / N_ROWS
        ws += np.float32((shift or {}).get(folder.name, 0.0))
        fits[folder.name] = {"workstation_core_ap": MODAL_AP + 1e-5, "workstation_core_logits": ws.tolist(),
                             "modal_core_logits": modal.tolist()}
    return fits


def _freeze(root, *, shift=None) -> dict:
    tol, evidence = _tolerances(), _evidence(root, shift=shift)
    ck.cross_hardware(root, evidence, tol, synthetic=True)
    return _freeze_step(root, tol, evidence)


def _freeze_step(root, tol, evidence=None) -> dict:
    """The freeze step with its mandatory evidence (by default the passing evidence of :func:`_evidence`)."""

    return ck.freeze_encoders(root, tolerances=tol, synthetic=True,
                              evidence=_evidence(root) if evidence is None else evidence)


def _verify2(root, evidence=None) -> dict:
    return ck.verify_freeze2(root, synthetic=True, evidence=_evidence(root) if evidence is None else evidence,
                             tolerances=_tolerances())


def _patch_record(root, fid, change, *, rebind_spec: bool = True) -> None:
    path = root / "checkpoints" / fid / "fit_record.json"
    rec = json.loads(path.read_text(encoding="utf-8"))
    change(rec)
    if rebind_spec:
        rec["inputs"]["spec"] = sha256_json(rec["spec"])
    _dump(path, rec)
    _remark(root)


def _retarget_weights(root, fid, data: bytes) -> None:
    """New weight bytes with a self-consistent sidecar and record digests (an S07/S08 fit only)."""

    folder = root / "checkpoints" / fid
    digest = sha256_bytes(data)
    (folder / "best_weights.pt").write_bytes(data)
    (folder / "best_weights.pt.sha256").write_bytes(f"{digest}  best_weights.pt\n".encode())

    def change(rec):
        rec["outputs"]["selected_weights"] = rec["metrics"]["best"]["sha256"] = digest

    _patch_record(root, fid, change)


def _slot_fit(cell="cnxt_grid") -> str:
    return selection.s06_fit_id(cell, 17, synthetic.FIXTURE_SELECTED_LR[cell])


def _unit_file(root, fid) -> Path:
    return root / ck.XHW_DIR / f"{fid}.json"


def _load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --- configuration and the synthetic scope --------------------------------------------------------------------------

def test_plan_derives_the_primary_20_plus_100_from_the_configuration(configs, full_plan):
    study, finetune, pretraining = configs
    counts = study["counts"]
    got = full_plan.counts()
    assert got["primary_full"] == counts["cells"] * counts["seeds"]
    assert got["primary_fold"] == counts["cells"] * counts["seeds"] * (counts["fits_per_cell_and_seed"] - 1)
    assert got["primary_full"] + got["primary_fold"] == counts["finetunes"]
    assert (got["primary_full"], got["primary_fold"]) == (20, 100)            # the integrator's primary 20+100
    assert got["reference"] == counts["v3_reference_finetunes"]
    assert len(full_plan.sensitivity) == counts["pretraining_sensitivity_finetunes"]
    bad = json.loads(json.dumps(study))
    bad["counts"]["finetunes"] += 1
    with pytest.raises(ck.S10Error, match="counts disagree"):
        ck.plan_from_config(bad, finetune, pretraining)
    assert full_plan.primary_trunks == {"convnext_tiny": 17, "resnet50": 17}           # pretraining.yaml primary runs
    no_primary = {"runs": [r for r in pretraining["runs"] if r.get("backbone") != "resnet50"]}
    with pytest.raises(ck.S10Error, match="configs/v4/pretraining.yaml: .*'resnet50'"):
        ck.plan_from_config(study, finetune, no_primary)


def test_two_slots_sharing_a_fit_or_an_unsafe_fit_id_refuse(full_plan):
    fid = _slot_fit()
    slots = {f"{c}/s17/full": {"fit_id": _slot_fit(c), "stage": "S06", "role": "lr_select"}
             for c in full_plan.slot_cells}
    assert len(full_plan.expected({"slots": slots})) == sum(full_plan.counts().values())
    shared = {**slots, "cnxt_gap/s17/full": {"fit_id": fid, "stage": "S06", "role": "lr_select"}}
    with pytest.raises(ck.S10Error, match="duplicate fit ids"):
        full_plan.expected({"slots": shared})
    unsafe = {**slots, "cnxt_grid/s17/full": {"fit_id": "../" + fid, "stage": "S06", "role": "lr_select"}}
    with pytest.raises(ck.S10Error, match="not a selected S06"):
        full_plan.expected({"slots": unsafe})
    alias = {**slots, "cnxt_grid/s17/full": {"fit_id": "S07-cnxt_grid-s17", "stage": "S07", "role": "full"}}
    with pytest.raises(ck.S10Error, match="not a selected S06"):
        full_plan.expected({"slots": alias})


def test_a_synthetic_plan_is_the_fixture_scope_inside_the_configuration(run, ref_run, configs):
    plan = ck.run_plan(run, True, *configs)
    assert plan.scope_source == synthetic.MARKER and plan.slot_cells == FACTORIAL
    assert plan.counts() == {"primary_full": 6, "primary_fold": 20, "reference": 0}
    assert ck.run_plan(ref_run, True, *configs).counts() == {"primary_full": 4, "primary_fold": 5, "reference": 6}
    assert ck.run_plan(run, False, *configs).counts() == ck.plan_from_config(*configs).counts()
    data = _load(run / synthetic.MARKER)
    for bad in ({"cells": ["cnxt_grid", "vit_grid"]}, {"seeds": [17, 99]}, {"seeds": [17, 17]}):
        _dump(run / synthetic.MARKER, {**data, **bad})
        with pytest.raises(ck.S10Error, match="cells and seeds|distinct"):
            ck.run_plan(run, True, *configs)
    _dump(ref_run / synthetic.MARKER, {**_load(ref_run / synthetic.MARKER), "seeds": [17, 23]})
    with pytest.raises(ck.S10Error, match="reference cell"):
        ck.run_plan(ref_run, True, *configs)


def test_the_frozen_head_order_is_read_from_the_run_root(run):
    assert ck._frozen_heads(Layout(run), True) == HEADS                   # stageio.fitting, never a caller's list
    data = _load(run / synthetic.MARKER)
    data[synthetic.HEADS_KEY]["head_order"] = list(reversed(HEADS))
    _dump(run / synthetic.MARKER, data)
    with pytest.raises(ck.S10Error, match="frozen head order"):
        ck._frozen_heads(Layout(run), True)


# --- happy path and the marker ---------------------------------------------------------------------------------------

def test_freeze2_writes_the_inventory_then_the_marker_that_binds_it(run, needs_selection):
    from cxr_audit.extract.latents import CheckpointNotFrozen, require_frozen_checkpoint

    with pytest.raises(ck.S10Error, match="missing"):
        _freeze_step(run, _tolerances())   # the units come first
    assert not (run / ck.INVENTORY).exists()
    summary = _freeze(run)
    marker = gating.read_marker(run, gating.FROZEN_ENCODERS)
    folders = {p.name for p in (run / "checkpoints").iterdir()}
    assert set(marker.checkpoints) == folders | {ck.INVENTORY} and len(folders) == N_FITS
    assert marker.checkpoints[ck.INVENTORY] == sha256_file(run / ck.INVENTORY)
    assert marker.parent_sha256 == sha256_file(run / gating.PROTOCOL_TAG)
    inventory = _load(run / ck.INVENTORY)
    assert inventory["schema"] == ck.INVENTORY_SCHEMA and inventory["synthetic"] is True
    assert inventory["scope"]["scope_source"] == synthetic.MARKER
    assert summary["groups"] == {"primary": N_FITS, "reference": 0} and summary["fits"] == N_FITS
    assert all(marker.checkpoints[f["fit_id"]] == f["checkpoint_sha256"] for f in inventory["fits"])
    slots = inventory["selection"]["slots"]
    assert {e["fit_id"] for e in slots.values()} == {_slot_fit(c) for c in FACTORIAL}
    assert all(not k.startswith(f"S07-{c}-s17") for k in marker.checkpoints for c in FACTORIAL)
    assert inventory["supplementary"]["W2b"]["in_this_inventory"] == []
    assert not set(inventory["supplementary"]["W2b"]["planned"]) & set(marker.checkpoints)
    unit = _load(_unit_file(run, _slot_fit()))
    assert unit["verdict"] == "PASS" and "workstation_core_logits" not in json.dumps(unit)   # aggregates only
    assert synthetic.allow_synthetic(Layout(run)) is True                # the full fixture check binds the marker
    # the readers: S11's hash check and the seed-17 slot resolution through the marker-bound inventory
    require_frozen_checkpoint(run, _slot_fit(), marker.checkpoints[_slot_fit()])
    with pytest.raises(CheckpointNotFrozen):
        require_frozen_checkpoint(run, selection.s06_fit_id("cnxt_grid", 17, 3.0e-5), "0" * 64)
    with pytest.raises(CheckpointNotFrozen):
        require_frozen_checkpoint(run, ck.INVENTORY, marker.checkpoints[ck.INVENTORY])
    assert selection.resolve_fit_id("cnxt_grid", 17, "full", slots=selection.bound_slots(run)) == _slot_fit()
    assert _verify2(run)["fits"] == N_FITS
    with pytest.raises(ck.S10Error, match="immutable"):
        _freeze(run)


def test_the_reference_cell_freezes_as_its_own_group(ref_run, configs, needs_selection):
    ref_fit = "S07-rn50_gap_v3ref-s17"
    bound = _load(ref_run / selection.SELECTION_PATH)["selection_sha256"]
    _patch_record(ref_run, ref_fit, lambda r: r["spec"].update(lr_selection_sha256=bound))
    with pytest.raises(ck.S10Error, match="lr_selection_sha256"):
        ck.verify_checkpoints(ref_run, synthetic=True)
    _patch_record(ref_run, ref_fit, lambda r: r["spec"].update(lr_selection_sha256=None))
    summary = _freeze(ref_run)
    assert summary["groups"] == {"primary": 9, "reference": 6} and summary["fits"] == N_REF_FITS
    ref = [f for f in _load(ref_run / ck.INVENTORY)["fits"] if f["slot"]["group"] == "reference"]
    rate = configs[0]["reference_cells"][0]["learning_rate"]
    assert {f["slot"]["cell"] for f in ref} == {"rn50_gap_v3ref"} and {f["learning_rate"] for f in ref} == {rate}


def test_a_reference_fit_naming_a_pretraining_seed_refuses_with_its_reason(ref_run, needs_selection):
    """Review F1: the ImageNet-only reference cell has no CheXpert pretraining seed (``train.fit_spec``)."""

    ref_fit = "S07-rn50_gap_v3ref-s17"
    _patch_record(ref_run, ref_fit, lambda r: r["spec"].update(pretrain_seed=17))
    with pytest.raises(ck.S10Error, match=f"checkpoints/{ref_fit}: its spec names pretraining seed 17, but a reference "
                                          "cell starts from ImageNet weights") as refused:
        ck.verify_checkpoints(ref_run, synthetic=True)
    assert "extra" not in str(refused.value) and "missing" not in str(refused.value)


def test_an_altered_inventory_to_marker_binding_refuses(run, needs_selection):
    _freeze(run)
    path = run / ck.INVENTORY
    original = path.read_bytes()
    path.write_bytes(original.replace(b'"synthetic": true', b'"synthetic": true ', 1))
    with pytest.raises(ck.S10Error, match="does not bind the unchanged"):
        _verify2(run)
    path.write_bytes(original)
    marker = gating.read_marker(run, gating.FROZEN_ENCODERS)
    for checkpoints in ({**marker.checkpoints, ck.INVENTORY: "f" * 64},
                        {k: v for k, v in marker.checkpoints.items() if k != ck.INVENTORY},
                        {**marker.checkpoints, "S07-cnxt_grid-s42": "e" * 64}):
        (run / gating.FROZEN_ENCODERS).unlink()                          # tmp fixture only: a forged marker
        gating.write_marker(run, gating.FrozenEncodersMarker(checkpoints=checkpoints))
        with pytest.raises(ck.S10Error):
            _verify2(run)
    (run / gating.FROZEN_ENCODERS).unlink()
    gating.write_marker(run, gating.FrozenEncodersMarker(checkpoints=dict(marker.checkpoints)))
    _verify2(run)
    weights = run / "checkpoints" / "S08-cnxt_gap-s23-f3" / "best_weights.pt"
    weights.write_bytes(weights.read_bytes() + b"x")
    with pytest.raises(ck.S10Error, match="changed after the inventory bound it"):
        _verify2(run)


def test_a_selection_changed_after_the_inventory_refuses(run, needs_selection, monkeypatch):
    calls = {"n": 0}
    real = ck.selection_block

    def changing(root, *, finetune=None):
        calls["n"] += 1
        block = real(root, finetune=finetune)
        return block if calls["n"] < 2 else {**block, "sha256": "d" * 64}     # changes once the inventory is written

    tol = _tolerances()
    ck.cross_hardware(run, _evidence(run), tol, synthetic=True)
    monkeypatch.setattr(ck, "selection_block", changing)
    with pytest.raises(ck.S10Error, match="selection changed after"):
        _freeze_step(run, tol)
    assert (run / ck.INVENTORY).is_file() and not (run / gating.FROZEN_ENCODERS).exists()
    monkeypatch.setattr(ck, "selection_block", real)
    assert _freeze_step(run, tol)["resumed"] is True   # the leftover is identical
    doc = _load(run / selection.SELECTION_PATH)
    doc["selected_utc"] = "2026-10-20T00:00:00Z"                         # a valid selection, but another one
    doc["selection_sha256"] = ck_digest(doc)
    _dump(run / selection.SELECTION_PATH, doc)
    _remark(run)
    with pytest.raises(ck.S10Error, match="selection changed after"):
        _verify2(run)
    with pytest.raises(selection.SelectionError):
        selection.read_bound_selection(run)


def ck_digest(doc):
    from cxr_audit.train.fit_spec import selection_digest

    return selection_digest(doc)


# --- inventory refusals ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("fid", "pretrain_seed"), [("S07-cnxt_grid-s23", 23), ("S08-cnxt_gap-s23-f1", 42)])
def test_a_w2b_style_spec_at_another_pretraining_seed_refuses_with_its_reason(run, needs_selection, fid, pretrain_seed):
    """Stream 2 adapter review H2 (follow-up finding 2): an expected W2 or S08 fit whose spec starts from a W2b trunk
    is refused by its trunk, never counted as a missing or extra fit, so S10 freezes nothing S11 would refuse."""

    _patch_record(run, fid, lambda r: r["spec"].update(pretrain_seed=pretrain_seed))
    with pytest.raises(ck.S10Error, match=f"checkpoints/{fid}: its spec starts from pretraining seed {pretrain_seed}, "
                                          "not from the primary convnext_tiny trunk") as refused:
        ck.verify_checkpoints(run, synthetic=True)
    assert "extra" not in str(refused.value) and "missing" not in str(refused.value)


@pytest.mark.parametrize("kind", ["missing", "extra", "not_used", "partial", "stray_file", "duplicate_weights"])
def test_missing_extra_and_duplicate_fits_refuse(run, needs_selection, kind):
    ckpt = run / "checkpoints"
    if kind == "missing":
        shutil.rmtree(ckpt / "S08-cnxt_gap-s23-f2")
    elif kind == "extra":
        shutil.copytree(ckpt / "S07-cnxt_grid-s23", ckpt / "S07-cnxt_grid-s999")
    elif kind == "not_used":
        shutil.copytree(ckpt / _slot_fit(), ckpt / selection.s06_fit_id("cnxt_grid", 17, 3.0e-5))
    elif kind == "partial":
        (ckpt / ".partial").mkdir()
    elif kind == "stray_file":
        (ckpt / "notes.txt").write_text("x", encoding="utf-8")
    else:
        _retarget_weights(run, "S07-cnxt_grid-s23", (ckpt / "S07-cnxt_gap-s23" / "best_weights.pt").read_bytes())
    _remark(run)
    match = {"missing": "missing \\['S08-cnxt_gap-s23-f2'\\]", "extra": "extra \\['S07-cnxt_grid-s999'\\]",
             "not_used": "R9", "partial": "extra \\['.partial'\\]", "stray_file": "not a promoted fit folder",
             "duplicate_weights": "byte-identical"}[kind]
    with pytest.raises(ck.S10Error, match=match):
        ck.verify_checkpoints(run, synthetic=True)


HASH_KINDS = {
    "bytes": "do not match the SHA-256 sidecar",
    "record_digest": "weights digest differs",
    "spec_unbound": "not the one inputs.spec binds",
    "state": "selected_state",
    "selected_record": "S06 selection binding",
    "heads": "frozen head order",
    "fp16": "strict fp32",
    "stage": "differ from the expected",
    "learning_rate": "is not the cell's rate",
    "selection_unbound": "lr_selection_sha256",
    "real_fit": "not a synthetic fit record",
}


@pytest.mark.parametrize("kind", sorted(HASH_KINDS))
def test_hash_and_identity_mismatches_refuse(run, needs_selection, kind):
    fid = "S08-cnxt_grid-s23-f1"
    if kind == "bytes":
        path = run / "checkpoints" / fid / "best_weights.pt"
        path.write_bytes(b"Y" + path.read_bytes()[1:])
    elif kind == "record_digest":
        _patch_record(run, fid, lambda r: r["outputs"].update(selected_weights="c" * 64))
    elif kind == "spec_unbound":
        _patch_record(run, fid, lambda r: r["spec"].update(seed=42), rebind_spec=False)
    elif kind == "state":
        _patch_record(run, fid, lambda r: r["outputs"].update(selected_state="c" * 64))
    elif kind == "selected_record":
        _patch_record(run, _slot_fit(), lambda r: r.update(created_utc="2026-10-20T00:00:00Z"))
    elif kind == "heads":
        _patch_record(run, fid, lambda r: r["spec"].update(heads=list(reversed(HEADS))))
    elif kind == "fp16":
        _patch_record(run, fid, lambda r: r["numeric_environment"].update(precision="fp16"))
    elif kind == "stage":
        _patch_record(run, fid, lambda r: r.update(stage="S07"))
    elif kind == "learning_rate":
        def other_rate(r):
            r["learning_rate"] = r["spec"]["learning_rate"] = 3.0e-4
        _patch_record(run, fid, other_rate)
    elif kind == "selection_unbound":
        _patch_record(run, fid, lambda r: r["spec"].update(lr_selection_sha256="b" * 64))
    else:
        _patch_record(run, fid, lambda r: r.pop("synthetic_fixture"))
    with pytest.raises(ck.S10Error, match=HASH_KINDS[kind]):
        ck.verify_checkpoints(run, synthetic=True)


def _symlink(target, link, *, directory):
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symbolic links are not available here ({exc})")


def test_symbolic_links_and_escapes_refuse(run, needs_selection, tmp_path):
    fid = "S07-cnxt_gap-s23"
    with pytest.raises(ck.S10Error, match="containment"):
        ck._within(run, "../outside")
    with pytest.raises(ck.S10Error, match="safe fit ids"):
        ck.confirm_local_pull(run, ["../" + fid], synthetic=True)
    outside = tmp_path / "outside" / fid
    outside.parent.mkdir()
    shutil.move(str(run / "checkpoints" / fid), str(outside))
    _symlink(outside, run / "checkpoints" / fid, directory=True)
    with pytest.raises(ck.S10Error, match="symbolic link|lacks some"):   # S10, or the fixture check before it
        ck.verify_checkpoints(run, synthetic=True)
    (run / "checkpoints" / fid).unlink()
    shutil.move(str(outside), str(run / "checkpoints" / fid))
    record = run / "checkpoints" / fid / "fit_record.json"
    kept = tmp_path / "kept_record.json"
    shutil.move(str(record), str(kept))
    _symlink(kept, record, directory=False)
    with pytest.raises(ck.S10Error, match="exactly the files|differs from the file"):
        ck.verify_checkpoints(run, synthetic=True)


def _junction(target, link):
    winapi = pytest.importorskip("_winapi")                              # Windows only; no privilege needed
    if not hasattr(winapi, "CreateJunction"):
        pytest.skip("directory junctions are not available here")
    winapi.CreateJunction(str(target), str(link))


def test_junctions_refuse_like_symbolic_links(run, needs_selection, tmp_path):
    fid = "S07-cnxt_gap-s23"
    outside = tmp_path / "outside" / fid
    outside.parent.mkdir()
    shutil.move(str(run / "checkpoints" / fid), str(outside))
    _junction(outside, run / "checkpoints" / fid)
    with pytest.raises(ck.S10Error, match="junction"):                  # a fit folder
        ck.verify_checkpoints(run, synthetic=True)
    with pytest.raises(ck.S10Error, match="junction"):
        ck.confirm_local_pull(run, [fid], synthetic=True)
    os.rmdir(run / "checkpoints" / fid)                                  # removes the junction, not its target
    shutil.move(str(outside), str(run / "checkpoints" / fid))
    assert len(ck.verify_checkpoints(run, synthetic=True).fits) == N_FITS
    whole = tmp_path / "outside_checkpoints"
    shutil.move(str(run / "checkpoints"), str(whole))
    _junction(whole, run / "checkpoints")
    with pytest.raises(ck.S10Error, match="junction"):                  # the checkpoints folder itself
        ck.verify_checkpoints(run, synthetic=True)
    os.rmdir(run / "checkpoints")
    shutil.move(str(whole), str(run / "checkpoints"))
    _junction(run, tmp_path / "root_link")
    with pytest.raises(ck.S10Error, match="junction"):                  # the run root
        ck.verify_checkpoints(tmp_path / "root_link", synthetic=True)


def _unread(*_args, **_kwargs):
    raise AssertionError("read before the run root chain was checked")


def test_verify_freeze2_refuses_a_simulated_reparse_ancestor_with_the_chain_reason_reading_nothing(
        run, needs_selection, monkeypatch, configs):
    """SIMULATED Windows reparse point (nothing is created): ``selection._reparse`` reports the run root's parent as a
    reparse point. ``verify_freeze2`` refuses with the chain's own reason before reading the configuration or the
    marker (review m1), and ``_recheck`` re-raises the chain refusal instead of folding it into another reason."""

    _freeze(run)
    evidence, inventory = _evidence(run), _load(run / ck.INVENTORY)
    _, finetune, pretraining = configs
    plan = ck.run_plan(run, True, *configs)
    assert ck._recheck(run, inventory, plan, finetune, pretraining) is None           # the regular chain passes
    real_reparse = selection._reparse
    monkeypatch.setattr(selection, "_reparse", lambda path: Path(path) == run.parent or real_reparse(path))
    with pytest.raises(ck.S10Error, match="run root chain: .*is a symbolic link, junction or reparse point"):
        ck._recheck(run, inventory, plan, finetune, pretraining)
    monkeypatch.setattr(ck, "_configs", _unread)
    monkeypatch.setattr(gating, "read_marker", _unread)
    with pytest.raises(ck.S10Error, match="run root chain: .*is a symbolic link, junction or reparse point"):
        ck.verify_freeze2(run, synthetic=True, evidence=evidence, tolerances=_tolerances())


def test_verify_freeze2_refuses_a_run_root_under_a_real_junction(run, needs_selection, tmp_path):
    """A real Windows directory junction as an ancestor (no privilege needed); skipped where junctions do not
    exist."""

    _freeze(run)
    evidence = _evidence(run)
    (tmp_path / "real").mkdir()
    shutil.move(str(run), str(tmp_path / "real" / "run"))
    _junction(tmp_path / "real", tmp_path / "via")
    try:
        with pytest.raises(ck.S10Error, match="run root chain: .*via.*is a symbolic link, junction or reparse point"):
            ck.verify_freeze2(tmp_path / "via" / "run", synthetic=True, evidence=evidence, tolerances=_tolerances())
        assert ck.verify_freeze2(tmp_path / "real" / "run", synthetic=True, evidence=evidence,
                                 tolerances=_tolerances())["fits"] == N_FITS
    finally:
        os.rmdir(tmp_path / "via")                                           # removes the junction, not its target


def test_a_changed_primary_pretraining_seed_after_freeze2_is_refused(run, needs_selection, monkeypatch, configs):
    """The inventory's scope binds the primary pretraining seed each factorial S07/S08 fit was verified against
    (review L1); a later ``pretraining.yaml`` naming another primary trunk refuses the read-back."""

    _freeze(run)
    inventory, evidence = _load(run / ck.INVENTORY), _evidence(run)
    assert inventory["scope"]["pretraining"] == ck.PRETRAINING
    assert inventory["scope"]["primary_pretrain_seeds"] == {"convnext_tiny": 17, "resnet50": 17}
    study, finetune, cloud, pretraining = ck._configs()
    assert ck.verify_freeze2(run, synthetic=True, evidence=evidence, tolerances=_tolerances())["fits"] == N_FITS
    changed = copy.deepcopy(pretraining)
    for entry in changed["runs"]:
        if entry.get("backbone") == "convnext_tiny" and entry.get("role") == "primary":
            entry["seed"] = 23
    monkeypatch.setattr(ck, "_configs", lambda: (study, finetune, cloud, changed))
    with pytest.raises(ck.S10Error, match="primary pretraining seeds .*23.* are not the ones the Freeze 2 inventory"):
        ck.verify_freeze2(run, synthetic=True, evidence=evidence, tolerances=_tolerances())


def test_the_bound_trunk_scope_is_compared_with_the_plans_factorial_backbones(run, needs_selection, configs):
    """Seed-17 871cce8 LOW 1: ``_recheck`` takes the backbones from the plan derived from the configuration, never
    from the inventory itself, and checks ``scope["pretraining"]``; a bound inventory that drops, adds or renames a
    backbone key (which needs the inventory and the marker rewritten together) refuses, here on the parsed copy."""

    _freeze(run)
    inventory = _load(run / ck.INVENTORY)
    _, finetune, pretraining = configs
    plan = ck.run_plan(run, True, *configs)
    assert sorted({plan.backbone[c] for c in plan.slot_cells}) == ["convnext_tiny", "resnet50"]
    assert ck._recheck(run, inventory, plan, finetune, pretraining) is None
    trunks = inventory["scope"]["primary_pretrain_seeds"]
    for scope in ({"primary_pretrain_seeds": {"convnext_tiny": 17}},                       # a dropped backbone key
                  {"primary_pretrain_seeds": {**trunks, "vit_b16": 17}},                   # an added one
                  {"primary_pretrain_seeds": {}},
                  {"primary_pretrain_seeds": None},
                  {"pretraining": "configs/v4/other_pretraining.yaml"},
                  {"pretraining": None}):
        changed = copy.deepcopy(inventory)
        changed["scope"].update(scope)
        with pytest.raises(ck.S10Error, match="scope must name configs/v4/pretraining.yaml and bind a primary "
                                              "pretraining seed for exactly the plan's factorial backbones"):
            ck._recheck(run, changed, plan, finetune, pretraining)
    assert _verify2(run)["fits"] == N_FITS                                    # the bound files themselves unchanged


# --- the run mode: real roots hold before any write, declarations must agree ----------------------------------------

def _pull(step):
    return lambda root, tol: ck.checkpoint_pull(run_root=str(root), step=step)


WRITERS = {
    "cross_hardware": lambda root, tol: ck.cross_hardware(root, {}, tol, synthetic=True),
    "cross_hardware_declared_real": lambda root, tol: ck.cross_hardware(root, {}, tol, synthetic=False),
    "freeze_encoders": lambda root, tol: ck.freeze_encoders(root, tolerances=tol, synthetic=True),
    "freeze_encoders_declared_real": lambda root, tol: ck.freeze_encoders(root, tolerances=tol, synthetic=False),
    "freeze_encoders_without_tolerances": lambda root, tol: ck.freeze_encoders(root, tolerances=None,
                                                                                  synthetic=False),
    "checkpoint_pull_verify": _pull("verify"),
    "checkpoint_pull_xhw": _pull("xhw"),
    "checkpoint_pull_freeze": _pull("freeze"),
}


@pytest.mark.parametrize("writer", sorted(WRITERS))
def test_every_writer_holds_on_a_real_root_before_any_write(real_root, writer):
    before = _snapshot(real_root)
    with pytest.raises(ck.S10Hold) as caught:
        WRITERS[writer](real_root, _tolerances())
    assert caught.value.codes == ck.HOLD_ORDER and caught.value.codes[0] == ck.PENDING_XHW_TOLERANCE
    assert _snapshot(real_root) == before                                 # fail-closed: nothing written or changed
    assert not (real_root / ck.XHW_DIR).exists() and not (real_root / ck.INVENTORY).exists()


def test_verify_freeze2_holds_on_a_real_root_before_any_write(run, needs_selection, monkeypatch):
    _freeze(run)                                                         # a frozen root, then made real
    (run / synthetic.MARKER).unlink()
    monkeypatch.delenv(synthetic.ENV)
    block = {"status": "FROZEN", **SETTINGS, "source_qualification_sha256": "a" * 64,
             "amendment_row": "2026-11-01 synthetic test row"}
    tol = ck.resolve_tolerances(synthetic=False, settings=None, overlay={"cross_hardware_tolerance": block})
    before = _snapshot(run)
    for evidence in (_evidence(run), _evidence(run, shift={"S08-cnxt_gap-s23-f1": 0.5}), None):
        with pytest.raises(ck.S10Hold) as caught:
            ck.verify_freeze2(run, synthetic=False, evidence=evidence, tolerances=tol)
        assert caught.value.codes == ck.HOLD_ORDER
    assert _snapshot(run) == before and not (run / ck.XHW_FAILURES).exists()


def test_a_real_root_refuses_synthetic_readers_options_and_markers(real_root, tmp_path, monkeypatch):
    before = _snapshot(real_root)
    with pytest.raises(ck.S10Hold):                                      # the read-back holds too: it may write
        ck.verify_freeze2(real_root, synthetic=False, evidence={}, tolerances=None)
    for call in (lambda: ck.verify_checkpoints(real_root, synthetic=True),
                 lambda: ck.verify_freeze2(real_root, synthetic=True),
                 lambda: ck.confirm_local_pull(real_root, ["S07-cnxt_gap-s23"], synthetic=True)):
        with pytest.raises(ck.S10Error, match="declared synthetic=True, but the run root is real"):
            call()
    with pytest.raises(ck.S10Error, match="synthetic-run options"):
        ck.checkpoint_pull(run_root=str(real_root), step="freeze", xhw_settings=str(tmp_path / "s.json"))
    monkeypatch.setenv(synthetic.ENV, "1")                               # the switch without a marker
    with pytest.raises(ck.S10Error, match="synthetic truth"):
        ck.freeze_encoders(real_root, tolerances=_tolerances(), synthetic=True)
    monkeypatch.delenv(synthetic.ENV)
    (real_root / synthetic.MARKER).write_text("{}", encoding="utf-8")   # a marker without the switch
    with pytest.raises(ck.S10Error, match="never holds a synthetic marker"):
        ck.checkpoint_pull(run_root=str(real_root), step="verify")
    (real_root / synthetic.MARKER).unlink()
    assert _snapshot(real_root) == before


def test_a_declared_mode_or_tolerance_source_other_than_the_run_roots_refuses(run):
    tol = _tolerances()
    block = {"status": "FROZEN", **SETTINGS, "source_qualification_sha256": "a" * 64,
             "amendment_row": "2026-11-01 synthetic test row"}
    frozen = ck.resolve_tolerances(synthetic=False, settings=None, overlay={"cross_hardware_tolerance": block})
    before = _snapshot(run)
    for call in (lambda: ck.cross_hardware(run, {}, tol, synthetic=False),
                 lambda: ck.freeze_encoders(run, tolerances=tol, synthetic=None),
                 lambda: ck.verify_checkpoints(run, synthetic=False),
                 lambda: ck.verify_freeze2(run, synthetic=1),
                 lambda: ck.confirm_local_pull(run, [_slot_fit()], synthetic="true")):
        with pytest.raises(ck.S10Error, match="declared synthetic="):
            call()
    for bad in (frozen, dict(SETTINGS), None):
        with pytest.raises(ck.S10Error, match="needs the Tolerances"):
            ck.cross_hardware(run, {}, bad, synthetic=True)
        with pytest.raises(ck.S10Error, match="needs the Tolerances"):
            _freeze_step(run, bad)
    assert _snapshot(run) == before


def test_tolerances_cannot_be_constructed_changed_or_copied():
    for extra in ({}, {"_token": object()}):
        with pytest.raises(ck.S10Error, match="direct construction"):
            ck.Tolerances(SETTINGS, ck.SYNTHETIC_TOLERANCE_SOURCE, **extra)
    tol = _tolerances()
    with pytest.raises(AttributeError):
        tol.ap_abs_max = 1.0
    with pytest.raises(AttributeError):
        tol._source = ck.TOLERANCE_SOURCE
    with pytest.raises(TypeError):
        tol._raw["ap_abs_max"] = 1.0
    for clone in (copy.copy, copy.deepcopy, pickle.dumps):
        with pytest.raises(TypeError):
            clone(tol)
    assert tol.synthetic is True and tol.to_dict()["sha256"] == sha256_json(SETTINGS)


RULE = {"status": "RULE_FROZEN_VALUES_PENDING", "rule": "floor_or_multiple_with_cap", "multiplier_k": 10,
        "ap_abs": {"floor": 0.001, "cap": 0.005}, "logit_abs": {"floor": 1.0e-3, "cap": 1.0e-2},
        "rank_statistic": "spearman_rho", "rank_gap": {"floor": 1.0e-4, "cap": 1.0e-3},
        "backbones": ["convnext_tiny", "resnet50"], "amendment_row": "A7-REC-20261117-XHW-TOLERANCE-RULE"}


def test_the_frozen_overlay_block_is_the_pi_1938_rule_exactly():
    """Row A7-REC-20261117-XHW-TOLERANCE-RULE (PI FINAL 20261117-1938 items 1-2): the constants as decided, read as
    numbers (a bare ``1e-3`` would load as a string under PyYAML)."""

    block = ck.load_tolerance_overlay()["cross_hardware_tolerance"]
    assert block == RULE and list(ck.load_tolerance_overlay()) == [ck.TOLERANCE_KEY]
    for name in ck.RULE_BOUNDS:
        assert all(type(block[name][side]) is float for side in ("floor", "cap"))
    assert tuple(block) == ck.RULE_KEYS


def test_the_rule_form_is_validated_strictly_and_then_holds():
    with pytest.raises(ck.S10Hold) as caught:
        ck.resolve_tolerances(synthetic=False, settings=None, overlay={"cross_hardware_tolerance": RULE})
    assert caught.value.codes == (ck.PENDING_XHW_TOLERANCE,)
    bad = [{"extra": 1}, {"rule": "cap_as_fallback"}, {"multiplier_k": 0}, {"multiplier_k": True},
           {"multiplier_k": float("nan")}, {"ap_abs": {"floor": 0.005, "cap": 0.001}},
           {"ap_abs": {"floor": 0, "cap": 0.005}}, {"logit_abs": {"floor": "1e-3", "cap": 1.0e-2}},
           {"logit_abs": {"floor": 1.0e-3}}, {"logit_abs": {"floor": 1.0e-3, "cap": 1.0e-2, "default": 1.0e-2}},
           {"rank_gap": {"floor": 1.0e-4, "cap": 1.0}}, {"rank_gap": [1.0e-4, 1.0e-3]},
           {"rank_statistic": "pearson_r"}, {"backbones": ["convnext_tiny"]},
           {"backbones": ["resnet50", "convnext_tiny"]}, {"backbones": "convnext_tiny,resnet50"},
           {"amendment_row": " "}, {"amendment_row": None}]
    with pytest.raises(ck.S10Error, match="holding only"):                    # nothing else in the overlay file
        ck.resolve_tolerances(synthetic=False, settings=None, overlay={"cross_hardware_tolerance": RULE, "default": 1})
    for change in bad:
        with pytest.raises(ck.S10Error):
            ck.resolve_tolerances(synthetic=False, settings=None,
                                  overlay={"cross_hardware_tolerance": {**RULE, **change}})
    for key in ck.RULE_KEYS[1:]:
        with pytest.raises(ck.S10Error, match="holds exactly"):
            ck.resolve_tolerances(synthetic=False, settings=None, overlay={"cross_hardware_tolerance": {
                k: v for k, v in RULE.items() if k != key}})
    holds = ck.real_run_holds({"cross_hardware_tolerance": RULE})     # the hold order is unchanged
    assert holds[0][0] == ck.PENDING_XHW_TOLERANCE and "freezes the derivation rule" in holds[0][1]


def test_tolerances_come_only_from_the_frozen_block_or_explicit_synthetic_settings(tmp_path):
    overlay = ck.load_tolerance_overlay()
    assert overlay[ck.TOLERANCE_KEY]["status"] == ck.RULE_STATUS                    # Freeze 1: the rule, no values
    assert ck.TOLERANCE_KEY not in load_v4("cloud")["modal"]                        # never in cloud.yaml (Q-H = B)
    with pytest.raises(ck.S10Hold, match="freezes the derivation rule") as caught:
        ck.resolve_tolerances(synthetic=False, settings=None, overlay=overlay)
    assert caught.value.codes == (ck.PENDING_XHW_TOLERANCE,)
    assert ck.load_tolerance_overlay(tmp_path) == {}                                 # an absent file: no block
    bad = tmp_path / ck.TOLERANCE_FILE
    bad.parent.mkdir(parents=True)
    for text in ("cross_hardware_tolerance: [unterminated\n", "- a list\n", "", "\t: tab\n"):
        bad.write_bytes(text.encode("utf-8"))                                       # unparsable or not a mapping
        with pytest.raises(ck.S10Error, match="cannot be read as a YAML mapping"):
            ck.load_tolerance_overlay(tmp_path)
    bad.write_bytes(b"\xff\xfe")
    with pytest.raises(ck.S10Error, match="cannot be read as a YAML mapping"):
        ck.load_tolerance_overlay(tmp_path)
    with pytest.raises(ck.S10Hold, match="does not exist") as caught:
        ck.resolve_tolerances(synthetic=False, settings=None, overlay={})
    assert caught.value.codes == (ck.PENDING_XHW_TOLERANCE,)
    block = {"status": "PENDING_XHW_TOLERANCE", **SETTINGS, "source_qualification_sha256": "a" * 64,
             "amendment_row": "2026-11-01 synthetic test row"}
    with pytest.raises(ck.S10Hold, match="not frozen"):
        ck.resolve_tolerances(synthetic=False, settings=None, overlay={"cross_hardware_tolerance": block})
    frozen = ck.resolve_tolerances(synthetic=False, settings=None,
                                   overlay={"cross_hardware_tolerance": {**block, "status": "FROZEN"}})
    assert frozen.source == ck.TOLERANCE_SOURCE and frozen.rank_statistic == "spearman_rho" and not frozen.synthetic
    with pytest.raises(ck.S10Error, match="only from"):
        ck.resolve_tolerances(synthetic=False, settings=SETTINGS, overlay=overlay)
    with pytest.raises(ck.S10Hold) as caught:
        ck.resolve_tolerances(synthetic=True, settings=None, overlay=overlay)
    assert caught.value.codes == (ck.PENDING_XHW_TOLERANCE,)
    with pytest.raises(ck.S10Hold, match="lack"):
        ck.resolve_tolerances(synthetic=True, settings={k: v for k, v in SETTINGS.items() if k != "rank_min"},
                              overlay={})
    with pytest.raises(ck.S10Error, match="exactly"):
        ck.resolve_tolerances(synthetic=True, settings={**SETTINGS, "default": 1}, overlay={})
    for bad in ({"ap_abs_max": -1.0}, {"rank_min": 2.0}, {"rank_statistic": "pearson"}, {"logit_abs_max": True}):
        with pytest.raises(ck.S10Error, match="invalid"):
            ck.resolve_tolerances(synthetic=True, settings={**SETTINGS, **bad}, overlay={})
    path = tmp_path / "xhw_settings.json"
    path.write_text(json.dumps(SETTINGS), encoding="utf-8")
    assert ck.resolve_tolerances(synthetic=True, settings=str(path), overlay={}).sha256 == sha256_json(SETTINGS)


def test_w2b_sensitivity_and_detector_folders_hold(run, full_plan, needs_selection):
    w2b = "S07-cnxt_grid-pt23-s17"                                        # train/finetune.py build_sensitivity_wave
    assert w2b in full_plan.sensitivity
    shutil.copytree(run / "checkpoints" / "S07-cnxt_grid-s23", run / "checkpoints" / w2b)
    _remark(run)
    with pytest.raises(ck.S10Hold) as caught:
        ck.verify_checkpoints(run, synthetic=True)
    assert caught.value.codes == (ck.PENDING_W2B_SUPPLEMENTARY_MARKER,)
    assert "R04W2B" in str(caught.value) and "never an omission" in str(caught.value)
    shutil.rmtree(run / "checkpoints" / w2b)
    shutil.copytree(run / "checkpoints" / "S07-cnxt_grid-s23", run / "checkpoints" / "S09-frcnn_r50_fpn-s17")
    _remark(run)
    with pytest.raises(ck.S10Hold) as caught:
        ck.verify_checkpoints(run, synthetic=True)
    assert caught.value.codes == (ck.PENDING_S10_DETECTOR,)
    with pytest.raises(ck.S10Hold) as caught:
        ck.supplementary_marker(run, [w2b])
    assert caught.value.codes == (ck.PENDING_W2B_SUPPLEMENTARY_MARKER,)


def test_the_w2b_hold_states_the_settled_rule_as_a_technical_hold():
    """Integrator 93b9dc9 finding 4: W2b applicability is confirmed (SPEC §15; K45, K16; R04W2B, automatic date-only
    deferral). No hold, docstring or message calls it an undecided PI/A7 reading; the unbuilt branches stay a typed
    technical hold."""

    with pytest.raises(ck.S10Hold) as caught:
        ck.supplementary_marker()
    texts = {"module": ck.__doc__, "supplementary_marker": str(caught.value),
             "real_run_holds": dict(ck.real_run_holds({}))[ck.PENDING_W2B_SUPPLEMENTARY_MARKER]}
    stale = ("PI/A7", "awaits the PI", "applicability await")
    for where, text in texts.items():
        flat = " ".join(text.split())
        assert not [s for s in stale if s in flat], where
    assert "K16" in texts["supplementary_marker"] and "R04W2B" in texts["supplementary_marker"]
    assert "K45" in texts["real_run_holds"] and "technical hold" in texts["real_run_holds"]


# --- the cross-hardware comparison ----------------------------------------------------------------------------------

def test_cross_hardware_comparison_semantics():
    tol = _tolerances()
    modal = _modal_logits("unit")
    sha = sha256_bytes(modal.tobytes())

    def compare(ws, ws_ap=MODAL_AP, md=modal, digest=sha, t=tol):
        return ck.compare_core_outputs(workstation_ap=ws_ap, workstation_logits=ws, modal_ap=MODAL_AP,
                                       modal_logits=md, modal_logits_sha256=digest, tolerances=t)

    same = compare(modal)
    assert same["verdict"] == "PASS" and same["metrics"]["bitwise_equal"] is True
    assert compare(modal, ws_ap=MODAL_AP + tol.ap_abs_max / 2)["verdict"] == "PASS"
    assert compare(modal, ws_ap=MODAL_AP + 2e-3)["failed"] == ["ap_abs_diff"]
    near = modal + np.float32(5e-4)
    assert compare(near)["verdict"] == "PASS" and compare(near)["metrics"]["bitwise_equal"] is False
    assert compare(modal + np.float32(5e-3))["failed"] == ["logit_max_abs_diff"]
    swapped = modal.copy()
    order = np.argsort(modal)
    swapped[order[:20]] = modal[order[:20]][::-1]                          # rank damage at an equal maximum shift
    assert compare(swapped, t=_tolerances(logit_abs_max=100.0))["failed"] == ["rank_value"]
    broken = modal.astype(np.float64)
    broken[3] = np.nan
    assert "non_finite_logits" in compare(broken)["failed"]
    with pytest.raises(ck.S10Error, match="do not hash"):
        compare(modal, md=modal + np.float32(1.0))
    with pytest.raises(ck.S10Hold) as caught:
        compare(modal, md=None)
    assert caught.value.codes == (ck.PENDING_MODAL_ROW_LOGITS,)
    with pytest.raises(ck.S10Error, match="same rows"):
        compare(modal[:-1])
    with pytest.raises(ck.S10Error, match="malformed"):                  # a ValueError is a refusal (exit 4)
        compare(["x"] * N_ROWS)
    with pytest.raises(ck.S10Error, match="finite numbers"):
        compare(modal, ws_ap="0.7")


def test_rank_statistics_match_their_definitions():
    a = np.array([0.1, 0.4, 0.4, 0.9, 1.3, 2.0])
    assert ck.spearman_rho(a, a) == pytest.approx(1.0) and ck.kendall_tau_b(a, -a) == pytest.approx(-1.0)
    assert np.isnan(ck.spearman_rho(a, np.ones_like(a)))
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(5)
    x = np.round(rng.normal(size=60), 1)
    y = np.round(x + rng.normal(scale=0.5, size=60), 1)
    assert ck.spearman_rho(x, y) == pytest.approx(stats.spearmanr(x, y)[0], abs=1e-12)
    assert ck.kendall_tau_b(x, y) == pytest.approx(stats.kendalltau(x, y)[0], abs=1e-12)


def test_a_cross_hardware_failure_is_durable_and_a_stored_verdict_is_recomputed(run, needs_selection):
    tol, bad = _tolerances(), "S08-cnxt_grid-s23-f4"
    with pytest.raises(ck.CrossHardwareFailure) as caught:
        ck.cross_hardware(run, _evidence(run, shift={bad: 0.5}), tol, synthetic=True)
    assert list(caught.value.failed) == [bad]
    unit = _load(_unit_file(run, bad))
    assert unit["verdict"] == "FAIL" and unit["failed"] == ["logit_max_abs_diff"]
    failure = _load(run / ck.XHW_FAILURES / f"{bad}.json")
    assert failure["schema"] == ck.FAILURE_SCHEMA and failure["checkpoint_sha256"] == unit["checkpoint_sha256"]
    with pytest.raises(ck.CrossHardwareFailure):                         # passing evidence never overwrites a FAIL
        ck.cross_hardware(run, _evidence(run), tol, synthetic=True)
    assert _load(_unit_file(run, bad)) == unit
    with pytest.raises(ck.CrossHardwareFailure):
        _freeze_step(run, tol)
    _dump(_unit_file(run, bad), {**unit, "verdict": "PASS", "failed": []})       # a FAIL edited into a PASS
    with pytest.raises(ck.CrossHardwareFailure):                         # the failure record still stops S10
        _freeze_step(run, tol)
    shutil.rmtree(run / ck.XHW_FAILURES)                                 # tmp fixture only: the record removed
    with pytest.raises(ck.S10Error, match="stored verdict"):             # the recomputed verdict refuses the edit
        _freeze_step(run, tol)
    with pytest.raises(ck.CrossHardwareFailure) as caught:               # a re-measurement disagreeing with it
        ck.cross_hardware(run, _evidence(run), tol, synthetic=True)
    assert caught.value.failed == {bad: (ck.STORED_UNIT_DIFFERS,)}
    shutil.rmtree(run / ck.XHW_FAILURES)                                 # tmp fixture only: the record removed
    _dump(_unit_file(run, bad), unit)
    with pytest.raises(ck.CrossHardwareFailure) as caught:               # recomputed from the metrics: FAIL
        _freeze_step(run, tol)
    assert caught.value.failed == {bad: ("logit_max_abs_diff",)}
    good = _slot_fit()
    passing = _load(_unit_file(run, good))
    for metrics in ({**passing["metrics"], "ap_abs_diff": "0.0"}, {**passing["metrics"], "rank_value": None}):
        _dump(_unit_file(run, good), {**passing, "metrics": metrics})   # a non-finite value never passes
        with pytest.raises(ck.S10Error, match="stored verdict"):
            _freeze_step(run, tol)
    _dump(_unit_file(run, good), {**passing, "verdict": "FAIL"})
    with pytest.raises(ck.S10Error, match="stored verdict"):
        _freeze_step(run, tol)
    _dump(_unit_file(run, good), passing)
    _unit_file(run, bad).unlink()
    with pytest.raises(ck.S10Error, match="missing"):
        _freeze_step(run, tol)
    with pytest.raises(ck.S10Error, match="not the unit"):
        _freeze_step(run, _tolerances(rank_min=0.99))
    assert not (run / gating.FROZEN_ENCODERS).exists() and not (run / ck.INVENTORY).exists()


@pytest.mark.parametrize("kind", ["checkpoint", "unit", "inventory"])
def test_a_change_between_the_inventory_and_the_marker_refuses(run, needs_selection, monkeypatch, kind):
    tol, fid = _tolerances(), "S08-cnxt_gap-s23-f3"
    ck.cross_hardware(run, _evidence(run), tol, synthetic=True)
    real = ck.write_json

    def tampering(path, obj):
        out = real(path, obj)
        if Path(path).name == Path(ck.INVENTORY).name:                   # right after the inventory is written
            if kind == "inventory":
                doc = _load(path)
                doc["fits"][0]["checkpoint_sha256"] = "0" * 64
                _dump(Path(path), doc)
            else:
                target = run / "checkpoints" / fid / "best_weights.pt" if kind == "checkpoint" else _unit_file(run, fid)
                target.write_bytes(target.read_bytes() + b" ")
        return out

    monkeypatch.setattr(ck, "write_json", tampering)
    match = "not the inventory just built" if kind == "inventory" else "changed after the inventory bound it"
    with pytest.raises(ck.S10Error, match=match):
        _freeze_step(run, tol)
    assert not (run / gating.FROZEN_ENCODERS).exists()


class PowerCut(BaseException):
    """A simulated power cut: not an ``Exception``, so nothing in S10 maps or catches it."""


def _cut(*_, **__):
    raise PowerCut


def test_a_pre_freeze2_run_root_allows_only_a_leftover_inventory(run):
    from cxr_audit.stageio.contract import ContractError

    layout, inventory, marker = Layout(run), run / ck.INVENTORY, run / gating.FROZEN_ENCODERS
    inventory.parent.mkdir(parents=True)
    inventory.write_text("{}\n", encoding="utf-8")                       # what an interrupted freeze may leave
    assert synthetic.allow_synthetic(layout, before_freeze2=True) is True
    marker.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ContractError, match="already exist"):            # never with the marker
        synthetic.allow_synthetic(layout, before_freeze2=True)
    inventory.unlink()
    with pytest.raises(ContractError, match="already exist"):
        synthetic.allow_synthetic(layout, before_freeze2=True)
    marker.unlink()
    inventory.mkdir()                                                    # a regular file only
    with pytest.raises(ContractError, match="already exist"):
        synthetic.allow_synthetic(layout, before_freeze2=True)


def test_an_interrupted_freeze_resumes_only_from_a_byte_identical_inventory(run, needs_selection, monkeypatch):
    from cxr_audit.stageio.contract import ContractError

    tol, path = _tolerances(), run / ck.INVENTORY
    ck.cross_hardware(run, _evidence(run), tol, synthetic=True)
    real = gating.write_marker
    monkeypatch.setattr(gating, "write_marker", _cut)                    # the power fails before the marker
    with pytest.raises(PowerCut):
        _freeze_step(run, tol)
    monkeypatch.setattr(gating, "write_marker", real)
    left = path.read_bytes()
    assert not (run / gating.FROZEN_ENCODERS).exists() and ck.run_mode(run) is True
    doc = json.loads(left)
    doc["fits"][0]["checkpoint_sha256"] = "0" * 64
    for other in (left + b" ", json.dumps(json.loads(left), indent=1).encode(), json.dumps(doc).encode()):
        path.write_bytes(other)                                          # parse-equal or not: bytes decide
        with pytest.raises(ck.S10Error, match="not, byte for byte, the inventory recomputed now"):
            _freeze_step(run, tol)
        assert path.read_bytes() == other and not (run / gating.FROZEN_ENCODERS).exists()   # never overwritten
    path.write_bytes(left)
    stamp = path.stat().st_mtime_ns
    done = _freeze_step(run, tol)
    assert done["resumed"] is True and done["fits"] == N_FITS
    assert path.read_bytes() == left and path.stat().st_mtime_ns == stamp          # bound as left, not rewritten
    assert gating.read_marker(run, gating.FROZEN_ENCODERS).checkpoints[ck.INVENTORY] == sha256_bytes(left)
    with pytest.raises(ck.S10Error, match="immutable"):                  # a marker present: never resumed
        _freeze_step(run, tol)
    with pytest.raises(ContractError, match="already exist"):
        synthetic.allow_synthetic(Layout(run), before_freeze2=True)


def test_an_interrupted_cross_hardware_step_resumes_from_identical_units(run, needs_selection, monkeypatch):
    tol, evidence, real, writes = _tolerances(), _evidence(run), ck.write_json, {"n": 0}

    def cut_after_five(path, obj):
        if writes["n"] == 5:
            raise PowerCut
        writes["n"] += 1
        return real(path, obj)

    monkeypatch.setattr(ck, "write_json", cut_after_five)
    with pytest.raises(PowerCut):
        ck.cross_hardware(run, evidence, tol, synthetic=True)
    monkeypatch.setattr(ck, "write_json", real)
    kept = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in (run / ck.XHW_DIR).iterdir()}
    assert len(kept) == 5
    assert len(ck.cross_hardware(run, evidence, tol, synthetic=True)) == N_FITS   # resumed
    assert len(list((run / ck.XHW_DIR).iterdir())) == N_FITS
    assert all(((run / ck.XHW_DIR / n).read_bytes(), (run / ck.XHW_DIR / n).stat().st_mtime_ns) == v
               for n, v in kept.items())                                  # identical units kept, never rewritten
    victim = run / ck.XHW_DIR / min(kept)
    victim.write_bytes(victim.read_bytes() + b" ")
    with pytest.raises(ck.CrossHardwareFailure) as caught:
        ck.cross_hardware(run, evidence, tol, synthetic=True)
    assert caught.value.failed == {victim.stem: (ck.STORED_UNIT_DIFFERS,)}
    assert victim.read_bytes().endswith(b" ")                            # never overwritten, and recorded
    assert (run / ck.XHW_FAILURES / f"{victim.stem}.{ck.STORED_UNIT_DIFFERS}.json").is_file()


def test_a_failing_re_measurement_is_recorded_and_blocks_the_freeze(run, needs_selection):
    tol, bad = _tolerances(), "S08-cnxt_grid-s23-f4"
    ck.cross_hardware(run, _evidence(run), tol, synthetic=True)          # every unit PASS
    with pytest.raises(ck.CrossHardwareFailure) as caught:               # then a re-measurement fails one fit
        ck.cross_hardware(run, _evidence(run, shift={bad: 0.5}), tol, synthetic=True)
    assert caught.value.failed == {bad: ("logit_max_abs_diff", ck.STORED_UNIT_DIFFERS)}
    fail = _load(run / ck.XHW_FAILURES / f"{bad}.json")
    differs = _load(run / ck.XHW_FAILURES / f"{bad}.{ck.STORED_UNIT_DIFFERS}.json")
    assert fail["kind"] == "fail" and fail["verdict"] == "FAIL"
    assert differs["stored_unit_sha256"] == sha256_file(_unit_file(run, bad)) != differs["recomputed_unit_sha256"]
    for again in (lambda: _freeze_step(run, tol),   # the stored PASS units are
                  lambda: ck.cross_hardware(run, _evidence(run), tol, synthetic=True)):   # no way back
        with pytest.raises(ck.CrossHardwareFailure):
            again()
    assert not (run / ck.INVENTORY).exists() and not (run / gating.FROZEN_ENCODERS).exists()


def test_a_partial_run_whose_written_unit_differs_on_resume_is_recorded_and_blocks(run, needs_selection,
                                                                                  monkeypatch):
    tol, evidence, real, writes = _tolerances(), _evidence(run), ck.write_json, {"n": 0}

    def cut_after_five(path, obj):
        if writes["n"] == 5:
            raise PowerCut
        writes["n"] += 1
        return real(path, obj)

    monkeypatch.setattr(ck, "write_json", cut_after_five)
    with pytest.raises(PowerCut):
        ck.cross_hardware(run, evidence, tol, synthetic=True)
    monkeypatch.setattr(ck, "write_json", real)
    first = min(p.stem for p in (run / ck.XHW_DIR).iterdir())
    moved = {**evidence, first: {**evidence[first], "workstation_core_ap": MODAL_AP + 2e-5}}   # still a PASS
    with pytest.raises(ck.CrossHardwareFailure) as caught:
        ck.cross_hardware(run, moved, tol, synthetic=True)
    assert caught.value.failed == {first: (ck.STORED_UNIT_DIFFERS,)}
    assert len(list((run / ck.XHW_DIR).iterdir())) == 5                  # nothing more written
    with pytest.raises(ck.CrossHardwareFailure):
        ck.cross_hardware(run, evidence, tol, synthetic=True)
    with pytest.raises(ck.CrossHardwareFailure):
        _freeze_step(run, tol)


def test_a_unit_is_bound_to_its_evidence_and_the_freeze_requires_it(run, needs_selection):
    tol, fid, evidence = _tolerances(), "S08-cnxt_gap-s23-f1", _evidence(run)
    ck.cross_hardware(run, evidence, tol, synthetic=True)
    path = _unit_file(run, fid)
    original, unit = path.read_bytes(), _load(path)
    assert unit["evidence_sha256"] == sha256_json(evidence[fid])
    for call in (lambda: ck.freeze_encoders(run, tolerances=tol, synthetic=True),
                 lambda: ck.verify_freeze2(run, synthetic=True, tolerances=tol)):
        with pytest.raises(ck.S10Error, match="need(s)? the xhw evidence"):  # mandatory: no bypass without it
            call()
    _dump(path, {**unit, "metrics": {**unit["metrics"], "ap_abs_diff": unit["metrics"]["ap_abs_diff"] / 2}})
    with pytest.raises(ck.S10Error, match="not internally consistent"):
        _freeze_step(run, tol)
    path.write_bytes(original)
    assert not (run / ck.XHW_FAILURES).exists() and not (run / ck.INVENTORY).exists()
    assert _freeze_step(run, tol, evidence)["fits"] == N_FITS
    with pytest.raises(ck.S10Error, match="needs the Tolerances"):
        ck.verify_freeze2(run, synthetic=True, evidence=evidence)
    with pytest.raises(ck.S10Error, match="not the ones"):
        ck.verify_freeze2(run, synthetic=True, evidence=evidence, tolerances=_tolerances(rank_min=0.99))
    other = {**evidence, fid: {**evidence[fid], "workstation_core_ap": MODAL_AP + 2e-5}}
    with pytest.raises(ck.CrossHardwareFailure) as caught:              # after Freeze 2 too: recorded, blocking
        _verify2(run, other)
    assert caught.value.failed == {fid: (ck.STORED_UNIT_DIFFERS,)}
    with pytest.raises(ck.CrossHardwareFailure):
        _verify2(run, evidence)


@pytest.mark.parametrize("kind", ["failing", "differing", "edited_logit", "edited_rank"])
def test_a_freeze_whose_evidence_disagrees_records_and_blocks(run, needs_selection, kind):
    tol, fid, evidence = _tolerances(), "S08-cnxt_gap-s23-f1", _evidence(run)
    ck.cross_hardware(run, evidence, tol, synthetic=True)
    path, given = _unit_file(run, fid), evidence
    unit = _load(path)
    if kind == "failing":
        given = _evidence(run, shift={fid: 0.5})
    elif kind == "differing":
        given = {**evidence, fid: {**evidence[fid], "workstation_core_ap": MODAL_AP + 2e-5}}
    elif kind == "edited_logit":                                         # hand-edited aggregates, still a PASS
        _dump(path, {**unit, "metrics": {**unit["metrics"], "logit_max_abs_diff": 0.0}})
    else:
        assert unit["metrics"]["rank_value"] != 0.99951
        _dump(path, {**unit, "metrics": {**unit["metrics"], "rank_value": 0.99951}})
    with pytest.raises(ck.CrossHardwareFailure) as caught:
        _freeze_step(run, tol, given)
    assert caught.value.failed == {fid: ("logit_max_abs_diff", ck.STORED_UNIT_DIFFERS) if kind == "failing"
                                   else (ck.STORED_UNIT_DIFFERS,)}
    assert (run / ck.XHW_FAILURES / f"{fid}.{ck.STORED_UNIT_DIFFERS}.json").is_file()
    assert (run / ck.XHW_FAILURES / f"{fid}.json").is_file() is (kind == "failing")
    assert not (run / ck.INVENTORY).exists() and not (run / gating.FROZEN_ENCODERS).exists()
    for again in (lambda: _freeze_step(run, tol, evidence),              # no retry around it, with any evidence
                  lambda: ck.cross_hardware(run, evidence, tol, synthetic=True)):
        with pytest.raises(ck.CrossHardwareFailure):
            again()


def test_a_fail_beside_a_malformed_evidence_entry_is_still_recorded(run, needs_selection):
    tol, bad, broken = _tolerances(), "S08-cnxt_grid-s23-f4", _slot_fit()  # the malformed entry sorts first
    evidence = _evidence(run, shift={bad: 0.5})
    evidence[broken] = {**evidence[broken], "workstation_core_logits": ["x"] * N_ROWS}
    with pytest.raises(ck.S10Error, match="malformed or unusable xhw evidence") as caught:
        ck.cross_hardware(run, evidence, tol, synthetic=True)
    assert not isinstance(caught.value, ck.CrossHardwareFailure)
    assert sorted(p.name for p in (run / ck.XHW_FAILURES).iterdir()) == [f"{bad}.json"]
    assert not (run / ck.XHW_DIR).exists()                               # and no unit is written
    with pytest.raises(ck.CrossHardwareFailure):
        ck.cross_hardware(run, _evidence(run), tol, synthetic=True)


def test_an_interrupted_failing_cross_hardware_step_never_touches_its_failure_record(run, needs_selection,
                                                                                    monkeypatch):
    tol, bad = _tolerances(), "S08-cnxt_grid-s23-f4"
    evidence, real = _evidence(run, shift={bad: 0.5}), ck.write_json

    def cut_at_bad(path, obj):
        if Path(path).name == f"{bad}.json":
            raise PowerCut
        return real(path, obj)

    monkeypatch.setattr(ck, "write_json", cut_at_bad)
    with pytest.raises(PowerCut):
        ck.cross_hardware(run, evidence, tol, synthetic=True)
    monkeypatch.setattr(ck, "write_json", real)
    record = run / ck.XHW_FAILURES / f"{bad}.json"
    assert record.is_file() and not _unit_file(run, bad).exists()       # recorded before its unit
    kept = (record.read_bytes(), record.stat().st_mtime_ns)
    for again in (evidence, _evidence(run)):
        with pytest.raises(ck.CrossHardwareFailure):
            ck.cross_hardware(run, again, tol, synthetic=True)
    assert (record.read_bytes(), record.stat().st_mtime_ns) == kept and not _unit_file(run, bad).exists()


def test_mimic_p2_accepts_the_freeze2_this_writer_wrote(tmp_path, configs, monkeypatch, needs_selection):
    from cxr_audit.stageio import mimic

    study, finetune, pretraining = configs
    root, seeds = tmp_path / "full", list(study["seeds"]["finetune"])
    _build(root, configs, list(FACTORIAL), seeds)                        # the full primary scope mimic plans
    monkeypatch.setenv(synthetic.ENV, "1")
    assert _freeze(root)["fits"] == len(FACTORIAL) * len(seeds) * (1 + len(FOLDS))
    verified = mimic.check_encoders(root, mimic.planned_encoders(study, finetune, pretraining=pretraining),
                                    synthetic=True)
    marker = gating.read_marker(root, gating.FROZEN_ENCODERS)
    expected = {_slot_fit(c) for c in FACTORIAL} | {fit_id(c, s, "full") for c in FACTORIAL for s in seeds if s != 17}
    assert set(verified) == expected and all(verified[f] == marker.checkpoints[f] for f in expected)


def test_mimic_p2_recognises_the_reference_cell_this_writer_froze(tmp_path, configs, monkeypatch, needs_selection):
    """The v3ref cell has seed 17 only and the synthetic scope is rectangular (``synthetic.verify_marker``,
    ``stageio.freeze.planned_scope``), so it is frozen with the four factorial cells at seed 17 (30 fits) and checked
    with mimic's own plan at that seed; a 126-fit synthetic marker cannot be expressed."""

    from cxr_audit.stageio import mimic

    study, finetune, pretraining = configs
    root = tmp_path / "ref17"
    _build(root, configs, [*FACTORIAL, "rn50_gap_v3ref"], [17])
    monkeypatch.setenv(synthetic.ENV, "1")
    assert _freeze(root)["groups"] == {"primary": len(FACTORIAL) * (1 + len(FOLDS)), "reference": 1 + len(FOLDS)}
    plan = mimic.planned_encoders({**study, "seeds": {**study["seeds"], "finetune": [17]}}, finetune,
                                  pretraining=pretraining)
    marker = gating.read_marker(root, gating.FROZEN_ENCODERS)
    assert {f for f in marker.checkpoints if plan.kind(f) == "reference"} == {"S07-rn50_gap_v3ref-s17"}
    assert {plan.kind(f) for f in marker.checkpoints if f.startswith("S08-rn50_gap_v3ref")} == {"crossfit"}
    verified = mimic.check_encoders(root, plan, synthetic=True)
    assert set(verified) == {_slot_fit(c) for c in FACTORIAL}


def test_a_malformed_bound_inventory_is_a_refusal_not_a_traceback(run, needs_selection):
    _freeze(run)
    path = run / ck.INVENTORY
    doc = _load(path)
    doc.pop("fits")
    _dump(path, doc)
    marker = gating.read_marker(run, gating.FROZEN_ENCODERS)
    (run / gating.FROZEN_ENCODERS).unlink()                              # tmp fixture only: a forged marker
    gating.write_marker(run, gating.FrozenEncodersMarker(
        checkpoints={**marker.checkpoints, ck.INVENTORY: sha256_file(path)}))
    with pytest.raises(ck.S10Error, match="malformed"):                  # a KeyError becomes a refusal (exit 4)
        _verify2(run)


# --- pre-deletion interfaces (no deletion) --------------------------------------------------------------------------

def test_deletion_preconditions_need_a_verified_pull_and_a_hash_verified_backup(run, tmp_path):
    wave = ["S07-cnxt_grid-s23", "S08-cnxt_grid-s23-f0"]
    backup = tmp_path / "f_backup"
    for fid in wave:
        shutil.copytree(run / "checkpoints" / fid, backup / fid)
    result = ck.deletion_preconditions(run, wave, backup_root=backup, synthetic=True)
    assert result["fit_ids"] == sorted(wave) and result["deletes"] == "nothing"
    assert all(f["sha256"] == sha256_file(backup / wave[0] / f["name"])
               for f in result["backup"]["fits"][wave[0]])
    # stream 2's Q6 contract as adopted: the mode stays nested, and the result labels its limited scope (finding 3)
    assert result["local_pull"]["synthetic"] is True and "synthetic" not in result
    assert result["eligible_for_deletion_owner"] is True
    assert ck.PENDING_BACKUP_VOLUME_IDENTITY in result["eligibility_scope"]
    assert result["independence"] == result["backup"]["independence"]
    assert result["independence"]["physical_volume"] == ck.PENDING_BACKUP_VOLUME_IDENTITY
    assert sorted(result["independence"]["proves"]) == sorted(ck.BACKUP_PROVES)
    assert ck.PENDING_BACKUP_VOLUME_IDENTITY not in ck.HOLD_ORDER                       # the owner's check, not S10's
    target = backup / wave[1] / "best_weights.pt"
    target.write_bytes(target.read_bytes()[:-1] + b"#")
    with pytest.raises(ck.S10Error, match="differs from the verified local file"):
        ck.deletion_preconditions(run, wave, backup_root=backup, synthetic=True)
    shutil.copy2(run / "checkpoints" / wave[1] / "best_weights.pt", target)
    (backup / wave[0] / "extra.bin").write_bytes(b"x")
    with pytest.raises(ck.S10Error, match="not exactly"):
        ck.deletion_preconditions(run, wave, backup_root=backup, synthetic=True)
    (backup / wave[0] / "extra.bin").unlink()
    with pytest.raises(ck.S10Error, match="not an independent copy"):
        ck.deletion_preconditions(run, wave, backup_root=run / "checkpoints", synthetic=True)
    with pytest.raises(ck.S10Error, match="not pulled"):
        ck.deletion_preconditions(run, [*wave, "S08-cnxt_grid-s23-f9"], backup_root=backup, synthetic=True)
    with pytest.raises(ck.S10Error, match="declared synthetic=False"):
        ck.confirm_local_pull(run, wave, synthetic=False)
    with pytest.raises(ck.S10Error, match="distinct"):
        ck.confirm_local_pull(run, [wave[0], wave[0]], synthetic=True)
    _patch_record(run, wave[0], lambda rec: rec.pop("run_id"), rebind_spec=False)
    with pytest.raises(ck.S10Error, match="with its run_id"):                    # the receipt's run identity
        ck.confirm_local_pull(run, wave, synthetic=True)


WAVE = ["S07-cnxt_grid-s23", "S08-cnxt_grid-s23-f0"]


def _backup(run, tmp_path, wave=WAVE) -> Path:
    """A copy of ``wave`` under ``tmp_path/vol/f_backup`` (a sibling of the run root, never inside it)."""

    backup = tmp_path / "vol" / "f_backup"
    for fid in wave:
        shutil.copytree(run / "checkpoints" / fid, backup / fid)
    return backup


RECEIPT_SHAPES = {                                   # (receipt, the first fit's entry, its files) -> a malformed shape
    "extra_receipt_key": lambda r, e, fs: r.update(note="x"),
    "string_mode": lambda r, e, fs: r.update(synthetic="true"),
    "no_fits": lambda r, e, fs: r.update(fits={}),
    "unsafe_fit_id": lambda r, e, fs: r["fits"].update({"../escape": e}),
    "missing_run_id": lambda r, e, fs: e.pop("run_id"),
    "empty_run_id": lambda r, e, fs: e.update(run_id=""),
    "short_weights_digest": lambda r, e, fs: e.update(checkpoint_sha256="ab"),
    "other_weights_digest": lambda r, e, fs: e.update(checkpoint_sha256="0" * 64),
    "separator_name": lambda r, e, fs: fs[0].update(name="../fit_record.json"),
    "duplicate_name": lambda r, e, fs: fs.__setitem__(1, dict(fs[0])),
    "extra_file": lambda r, e, fs: fs.append({"name": "extra.bin", "bytes": 1, "sha256": "0" * 64}),
    "reordered_files": lambda r, e, fs: fs.reverse(),
    "bool_bytes": lambda r, e, fs: fs[0].update(bytes=True),
    "float_bytes": lambda r, e, fs: fs[0].update(bytes=float(fs[0]["bytes"])),
    "negative_bytes": lambda r, e, fs: fs[0].update(bytes=-1),
    "upper_case_digest": lambda r, e, fs: fs[0].update(sha256=fs[0]["sha256"].upper()),
    "extra_file_key": lambda r, e, fs: fs[0].update(mode=420),
}


def test_verify_backup_never_trusts_a_supplied_receipt(run, tmp_path, monkeypatch):
    """Integrator 93b9dc9 finding 2 (Q6 condition 2): a receipt must have exactly ``confirm_local_pull``'s shape,
    checked before anything is read (exactly ``FIT_FILES``, distinct, typed non-negative byte counts, valid digests),
    and be the local pull recomputed now (mode, run id, files). A matching subset, which passed before, and a
    well-formed receipt describing other bytes or another run both refuse; ``run_root`` is required."""

    backup = _backup(run, tmp_path)
    receipt = ck.confirm_local_pull(run, WAVE, synthetic=True)
    listing = ck.verify_backup(receipt, backup, run_root=run)
    assert sorted(listing["fits"]) == sorted(WAVE)
    assert listing["independence"]["physical_volume"] == ck.PENDING_BACKUP_VOLUME_IDENTITY
    fid, sidecar = WAVE[0], "best_weights.pt.sha256"
    subset = copy.deepcopy(receipt)                       # the receipt and the backup folder both lack the sidecar
    subset["fits"][fid]["files"] = [f for f in subset["fits"][fid]["files"] if f["name"] != sidecar]
    held = tmp_path / "held_sidecar"
    shutil.move(str(backup / fid / sidecar), str(held))
    with pytest.raises(ck.S10Error, match="the files must be exactly"):
        ck.verify_backup(subset, backup, run_root=run)
    shutil.move(str(held), str(backup / fid / sidecar))
    with monkeypatch.context() as m:
        m.setattr(ck, "_roots", _unread)                  # a malformed shape refuses before any root or file is read
        for change in RECEIPT_SHAPES.values():
            bad = copy.deepcopy(receipt)
            change(bad, bad["fits"][fid], bad["fits"][fid]["files"])
            with pytest.raises(ck.S10Error, match="receipt|not a safe fit id"):
                ck.verify_backup(bad, backup, run_root=run)
    other = b"other weights"                             # well-formed, the backup agrees, but not the local bytes
    forged = copy.deepcopy(receipt)
    forged["fits"][fid]["checkpoint_sha256"] = sha256_bytes(other)
    for f in forged["fits"][fid]["files"]:
        if f["name"] == "best_weights.pt":
            f.update(bytes=len(other), sha256=sha256_bytes(other))
    (backup / fid / "best_weights.pt").write_bytes(other)
    with pytest.raises(ck.S10Error, match="not the local pull recomputed now"):
        ck.verify_backup(forged, backup, run_root=run)
    shutil.copy2(run / "checkpoints" / fid / "best_weights.pt", backup / fid / "best_weights.pt")
    another_run = copy.deepcopy(receipt)
    another_run["fits"][fid]["run_id"] = "another-run"
    with pytest.raises(ck.S10Error, match="not the local pull recomputed now"):
        ck.verify_backup(another_run, backup, run_root=run)
    with pytest.raises(ck.S10Error, match="declared synthetic=False"):
        ck.verify_backup({**receipt, "synthetic": False}, backup, run_root=run)
    with pytest.raises(ck.S10Error, match="run_root"):                    # no call skips the containment check
        ck.verify_backup(receipt, backup)
    with pytest.raises(ck.S10Error, match="malformed"):
        ck.verify_backup(receipt, backup, run_root=None)
    assert ck.verify_backup(receipt, backup, run_root=run)["fits"] == listing["fits"]


def test_both_root_chains_are_checked_before_anything_is_read(run, tmp_path, monkeypatch):
    """Integrator 93b9dc9 finding 1 (Q6 condition 1): SIMULATED reparse ancestors (nothing is created;
    ``selection._reparse`` reports them) and a ``..`` alias refuse with the chain's own reason before the run mode or
    any file digest is read, for the backup root (its parent) and for the run root (its parent, which is also an
    ancestor of the backup root: the run root is checked first)."""

    backup = _backup(run, tmp_path)
    receipt = ck.confirm_local_pull(run, WAVE, synthetic=True)
    calls = (lambda root: ck.verify_backup(receipt, root, run_root=run),
             lambda root: ck.deletion_preconditions(run, WAVE, backup_root=root, synthetic=True))
    real_reparse = selection._reparse
    with monkeypatch.context() as m:
        m.setattr(ck, "run_mode", _unread)
        m.setattr(ck, "sha256_file", _unread)
        m.setattr(selection, "_reparse", lambda path: Path(path) == backup.parent or real_reparse(path))
        for call in calls:
            with pytest.raises(ck.S10Error, match="backup root chain: .*is a symbolic link, junction or reparse point"):
                call(backup)
        m.setattr(selection, "_reparse", lambda path: Path(path) == run.parent or real_reparse(path))
        for call in calls:
            with pytest.raises(ck.S10Error, match="run root chain: .*is a symbolic link, junction or reparse point"):
                call(backup)
        m.setattr(selection, "_reparse", real_reparse)
        for call in calls:
            with pytest.raises(ck.S10Error, match=r"backup root chain: .*alias \('\.\.' in its path\)"):
                call(tmp_path / "vol" / ".." / "vol" / "f_backup")
    assert [call(backup)["schema"] for call in calls] == [ck.BACKUP_SCHEMA, ck.PRECONDITIONS_SCHEMA]


def test_a_backup_root_under_or_at_a_real_junction_refuses(run, tmp_path):
    """A real Windows directory junction as the backup root's ancestor and as the backup root itself (no privilege
    needed); skipped where junctions do not exist."""

    backup = _backup(run, tmp_path)
    _junction(tmp_path / "vol", tmp_path / "via")
    _junction(backup, tmp_path / "leaf")
    try:
        for root, name in ((tmp_path / "via" / "f_backup", "via"), (tmp_path / "leaf", "leaf")):
            with pytest.raises(ck.S10Error, match=f"backup root chain: .*{name}.*is a symbolic link, junction or "
                                                  "reparse point"):
                ck.deletion_preconditions(run, WAVE, backup_root=root, synthetic=True)
        assert ck.deletion_preconditions(run, WAVE, backup_root=backup, synthetic=True)["fit_ids"] == sorted(WAVE)
    finally:
        os.rmdir(tmp_path / "via")                                       # removes the junctions, not their targets
        os.rmdir(tmp_path / "leaf")


def test_a_backup_root_under_a_symbolic_link_refuses(run, tmp_path):
    backup = _backup(run, tmp_path)
    _symlink(tmp_path / "vol", tmp_path / "via_symlink", directory=True)
    with pytest.raises(ck.S10Error, match="backup root chain: .*via_symlink.*is a symbolic link, junction or reparse"):
        ck.deletion_preconditions(run, WAVE, backup_root=tmp_path / "via_symlink" / "f_backup", synthetic=True)
    assert ck.deletion_preconditions(run, WAVE, backup_root=backup, synthetic=True)["fit_ids"] == sorted(WAVE)


def test_a_hard_linked_backup_file_is_not_a_second_copy(run, tmp_path):
    backup = _backup(run, tmp_path)
    target = backup / WAVE[1] / "best_weights.pt"
    target.unlink()
    try:
        os.link(run / "checkpoints" / WAVE[1] / "best_weights.pt", target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"hard links are not available here ({exc})")
    with pytest.raises(ck.S10Error, match="not a separate regular file"):
        ck.deletion_preconditions(run, WAVE, backup_root=backup, synthetic=True)
    target.unlink()
    shutil.copy2(run / "checkpoints" / WAVE[1] / "best_weights.pt", target)
    assert ck.deletion_preconditions(run, WAVE, backup_root=backup, synthetic=True)["fit_ids"] == sorted(WAVE)


def test_a_symbolic_link_backup_file_is_not_a_second_copy(run, tmp_path):
    backup = _backup(run, tmp_path)
    target = backup / WAVE[1] / "fit_record.json"
    kept = tmp_path / "kept_record.json"
    shutil.move(str(target), str(kept))
    _symlink(kept, target, directory=False)
    with pytest.raises(ck.S10Error, match="not a separate regular file"):
        ck.deletion_preconditions(run, WAVE, backup_root=backup, synthetic=True)


def test_the_local_pull_is_rechecked_after_the_backup_listing(run, tmp_path, monkeypatch):
    """Q6 condition 1: the immutable content bindings are rechecked around the result. A local fit changed (self-
    consistently, fixture re-bound) while the backup was listed refuses; the result is an observation at check time."""

    backup = _backup(run, tmp_path)
    listing = ck._backup_listing

    def then_change(root, base, receipt):
        result = listing(root, base, receipt)
        _retarget_weights(run, WAVE[0], b"weights changed during the backup check")
        return result

    monkeypatch.setattr(ck, "_backup_listing", then_change)
    with pytest.raises(ck.S10Error, match="local pull changed while the backup was verified"):
        ck.deletion_preconditions(run, WAVE, backup_root=backup, synthetic=True)


def test_both_root_chains_are_rechecked_after_the_backup_listing(run, tmp_path, monkeypatch):
    """The chain check is repeated after the listing: a backup ancestor that stops passing the chain check while the
    backup was listed (simulated by the chain check refusing on its second call) refuses; nothing is eligible."""

    backup = _backup(run, tmp_path)
    roots, calls = ck._roots, []

    def second_refuses(run_root, backup_root):
        calls.append(backup_root)
        if len(calls) > 1:
            raise ck.S10Error("backup root chain: an ancestor became a link")
        return roots(run_root, backup_root)

    monkeypatch.setattr(ck, "_roots", second_refuses)
    with pytest.raises(ck.S10Error, match="an ancestor became a link"):
        ck.deletion_preconditions(run, WAVE, backup_root=backup, synthetic=True)
    assert len(calls) == 2


# --- the stage entry ------------------------------------------------------------------------------------------------

def test_the_stage_entry_runs_verify_xhw_and_freeze_in_a_synthetic_run(run, needs_selection, tmp_path, capsys):
    from cxr_audit import cli

    settings, evidence, broken = (tmp_path / f"{n}.json" for n in ("xhw_settings", "xhw_evidence", "broken"))
    settings.write_text(json.dumps(SETTINGS), encoding="utf-8")
    fits = _evidence(run)
    evidence.write_text(json.dumps({"schema": ck.EVIDENCE_SCHEMA, "synthetic": True, "fits": fits}), encoding="utf-8")
    bad = {**fits, _slot_fit(): {**fits[_slot_fit()], "workstation_core_logits": ["x"] * N_ROWS}}
    broken.write_text(json.dumps({"schema": ck.EVIDENCE_SCHEMA, "synthetic": True, "fits": bad}), encoding="utf-8")
    assert cli.main(["S10", "--run-root", str(run), "--step", "verify"]) == 0      # the real _frozen_heads path
    assert json.loads(capsys.readouterr().out)["fits"] == N_FITS
    assert cli.main(["S10", "--run-root", str(run), "--step", "xhw", "--xhw-settings", str(settings),
                     "--xhw-evidence", str(broken)]) == 4                # string logits: refused, no traceback
    assert "malformed" in capsys.readouterr().err and not (run / ck.XHW_DIR).exists()
    with pytest.raises(ck.S10Error, match="--xhw-evidence"):
        ck.checkpoint_pull(run_root=str(run), step="xhw", xhw_settings=str(settings))
    with pytest.raises(ck.S10Error, match="--xhw-evidence is required for --step freeze"):
        ck.checkpoint_pull(run_root=str(run), step="freeze", xhw_settings=str(settings))
    with pytest.raises(ck.S10Hold) as caught:
        ck.checkpoint_pull(run_root=str(run), step="freeze")
    assert caught.value.codes == (ck.PENDING_XHW_TOLERANCE,)
    xhw = ck.checkpoint_pull(run_root=str(run), step="xhw", xhw_settings=str(settings), xhw_evidence=str(evidence))
    assert xhw["units"] == N_FITS
    done = ck.checkpoint_pull(run_root=str(run), step="freeze", xhw_settings=str(settings), xhw_evidence=str(evidence))
    assert done["marker"] == gating.FROZEN_ENCODERS and done["fits"] == N_FITS
    assert synthetic.allow_synthetic(Layout(run)) is True and ck.run_mode(run) is True
