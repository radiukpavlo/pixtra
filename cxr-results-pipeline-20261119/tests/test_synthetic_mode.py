"""Explicit synthetic mode (stream-2 review of 435d1c6, finding 1; Codex review of 435d1c6, finding 4): the switch
and a verified fixture marker together, never one alone; a synthetic context reads fixture inputs only; and every
freeze records its mode, so a synthetic freeze is never usable from a real context. Synthetic files only."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from cxr_audit.provenance import gating
from cxr_audit.stageio import contract, freeze, inputs, synthetic
from cxr_audit.stageio.common import context
from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.layout import Layout, read_json, write_json

HEADS = list(synthetic.HEADS)


def fixture_root(root, *, cells=("cnxt_grid",), seeds=(17,)):
    """A small run root holding only what the synthetic builder writes, with its marker last."""

    layout = Layout(root)
    write_json(layout.contract("padchest_gr", "manifest"), {"stage": "S01", "status": contract.SYNTHETIC_STATUS})
    write_json(layout.contract("padchest_gr", "allocations_manifest"), {"status": contract.SYNTHETIC_FOLDS})
    write_json(layout.canvas_dir("padchest_gr", "train") / "identity.json", {"partition": "train"})
    write_json(layout.canvas_dir("padchest_gr", "train") / "manifest.json", {"status": contract.SYNTHETIC_STATUS})
    checkpoints = {}
    for cell in cells:
        for seed in seeds:
            state = synthetic.tiny_cell(cell, len(HEADS)).state_dict()
            for fit in ("full", "fold0"):
                fid = synthetic.fixture_fit_id(cell, seed, fit)           # seed-17 full: the selected S06 fit
                rate = synthetic.FIXTURE_SELECTED_LR[cell] if fid.startswith("S06-") else None
                checkpoints[fid] = synthetic.write_fit(layout, cell, seed, fit, HEADS, state, learning_rate=rate)
    gating.write_marker(root, gating.ProtocolTagMarker(tag=gating.PROTOCOL_TAG_NAME, tag_commit="0" * 40,
                                                       osf_registration_id="synthetic-osf"))
    gating.write_marker(root, gating.FrozenEncodersMarker(checkpoints=checkpoints))
    synthetic.write_marker(layout, seed=7, cells=cells, seeds=seeds)
    return layout


def test_the_switch_alone_or_a_stray_marker_alone_is_refused(tmp_path, monkeypatch):
    layout = Layout(tmp_path)
    monkeypatch.delenv(synthetic.ENV, raising=False)
    assert synthetic.allow_synthetic(layout) is False                          # a real run root
    monkeypatch.setenv(synthetic.ENV, "1")
    with pytest.raises(ContractError, match="holds no SYNTHETIC_RUN.json"):     # a shell left with the switch on
        synthetic.allow_synthetic(layout)
    (tmp_path / synthetic.MARKER).write_text("{}", encoding="utf-8")          # stream 2's probe A: a bare marker
    with pytest.raises(ContractError, match="not a marker written by build_synthetic_run"):
        synthetic.allow_synthetic(layout)
    with pytest.raises(ContractError, match="not a marker written by build_synthetic_run"):
        context({"run_root": str(tmp_path)})
    monkeypatch.delenv(synthetic.ENV)
    with pytest.raises(ContractError, match="never holds a synthetic marker"):
        synthetic.allow_synthetic(layout)


def test_a_fixture_root_is_synthetic_only_with_the_switch(tmp_path, monkeypatch):
    layout = fixture_root(tmp_path)
    monkeypatch.setenv(synthetic.ENV, "1")
    assert synthetic.allow_synthetic(layout) is True and context({"run_root": str(tmp_path)}).synthetic is True
    monkeypatch.delenv(synthetic.ENV)
    with pytest.raises(ContractError, match="never holds a synthetic marker"):
        context({"run_root": str(tmp_path)})


def _edit_json(path, change):
    doc = read_json(path)
    change(doc)
    write_json(path, doc)


def _remark(layout):
    (layout.root / synthetic.MARKER).unlink()
    synthetic.write_marker(layout, seed=7, cells=["cnxt_grid"], seeds=[17])


@pytest.mark.parametrize(("tamper", "message"), [
    (lambda lay: _edit_json(lay.canvas_dir("padchest_gr", "train") / "manifest.json",
                            lambda d: d.update(note="edited")), "differs from the file the synthetic fixture wrote"),
    (lambda lay: write_json(lay.canvas_dir("padchest_gr", "test") / "manifest.json",
                            {"status": "ANALYSIS_ELIGIBLE"}), "did not write"),        # a real cache mixed in
    (lambda lay: write_json(lay.fit_dir("S07-cnxt_grid-s42") / "fit_record.json", {"status": "completed"}),
     "did not write"),                                                                  # a real fit mixed in
    (lambda lay: (lay.canvas_dir("padchest_gr", "train") / "identity.json").unlink(), "lacks some"),
    (lambda lay: _edit_json(lay.root / synthetic.MARKER, lambda d: d.update(cells=[])), "cells and seeds differ"),
    (lambda lay: _edit_json(lay.root / synthetic.MARKER, lambda d: d.update(seeds=[17, 42])),
     "cells and seeds differ"),                                          # the scope cannot be widened or narrowed
    (lambda lay: _edit_json(lay.root / synthetic.MARKER, lambda d: d.update(seed="7")), "not a marker written"),
    (lambda lay: _edit_json(lay.root / synthetic.MARKER, lambda d: d.update(synthetic=1)), "not a marker written"),
    (lambda lay: _edit_json(lay.root / synthetic.MARKER, lambda d: d["fixtures"].pop("FROZEN_ENCODERS.json")),
     "did not write"),
    (lambda lay: (_edit_json(lay.contract("padchest_gr", "manifest"), lambda d: d.update(status="ANALYSIS_ELIGIBLE")),
                  _remark(lay)), "is not a synthetic fixture manifest"),        # hashes consistent, status real
    (lambda lay: (synthetic.write_fit(lay, "cnxt_grid", 17, "fold0", HEADS,
                                      synthetic.tiny_cell("cnxt_grid", len(HEADS)).state_dict(), synthetic_fit=False),
                  _remark(lay)), "is not a synthetic fit record"),
])
def test_a_tampered_or_mixed_fixture_root_is_refused(tmp_path, monkeypatch, tamper, message):
    layout = fixture_root(tmp_path)
    monkeypatch.setenv(synthetic.ENV, "1")
    tamper(layout)
    with pytest.raises(ContractError, match=message):
        synthetic.allow_synthetic(layout)


def test_a_synthetic_context_reads_fixture_inputs_only(tmp_path):
    with pytest.raises(ContractError, match="reads only SYNTHETIC_FIXTURE inputs"):
        contract._status_gate("B_padchest_gr.manifest.json", "ANALYSIS_ELIGIBLE", "VERIFIED", True)
    with pytest.raises(ContractError, match="real input admission is blocked"):    # Codex review of e766f86
        contract._status_gate("B_padchest_gr.manifest.json", "ANALYSIS_ELIGIBLE", "VERIFIED", False)
    with pytest.raises(ContractError, match="read only with allow_synthetic=True"):
        contract._status_gate("B_padchest_gr.manifest.json", contract.SYNTHETIC_STATUS, None, False)
    from cxr_audit.data.canvas import to_canvas

    rng = __import__("numpy").random.default_rng(3)
    imgs = [rng.integers(0, 255, size=(h, w), dtype="uint8") for w, h in ((301, 457), (523, 311))]
    rendered = [to_canvas(img) for img in imgs]
    layout = Layout(tmp_path)
    folder = layout.canvas_dir("padchest_gr", "train")
    inputs.write_cache(folder, partition="train", sample_ids=["padchest_gr/a", "padchest_gr/b"],
                       canvases=[c for c, _ in rendered], geometry=[g for _, g in rendered])
    inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True)
    _edit_json(folder / "manifest.json", lambda d: d.update(status="ANALYSIS_ELIGIBLE"))
    with pytest.raises(ContractError, match="reads only SYNTHETIC_FIXTURE caches"):
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_rules(root, *, record_marker, inventory_synthetic):
    """A FROZEN_RULES marker chain whose recorded mode is ``record_marker`` (the marker file bound in ``rulebooks``)
    and whose bound inventory says ``inventory_synthetic``."""

    gating.write_marker(root, gating.ProtocolTagMarker(tag=gating.PROTOCOL_TAG_NAME, tag_commit="0" * 40,
                                                       osf_registration_id="synthetic-osf"))
    gating.write_marker(root, gating.FrozenEncodersMarker(checkpoints={"S06-cnxt_grid-s17-lr1e-04": "1" * 64}))
    inventory = write_json(root / freeze.RULES_INVENTORY, {"synthetic": inventory_synthetic})
    rulebooks = {freeze.RULES_INVENTORY: _sha(inventory), "rules/x/rulebook.json": "2" * 64}
    if record_marker:
        (root / synthetic.MARKER).write_text(json.dumps({"synthetic": True}), encoding="utf-8")
        rulebooks[synthetic.MARKER] = _sha(root / synthetic.MARKER)
    gating.write_marker(root, gating.FrozenRulesMarker(transitions={"t.npz": "3" * 64}, cut_points={"c.json": "4" * 64},
                                                       rulebooks=rulebooks, tier_criteria_sha256="5" * 64))


def test_a_synthetic_freeze_is_refused_by_a_real_context_and_vice_versa(tmp_path):
    frozen_rules(tmp_path / "synthetic", record_marker=True, inventory_synthetic=True)
    freeze.require_freeze_mode(SimpleNamespace(root=tmp_path / "synthetic", synthetic=True))
    with pytest.raises(freeze.FreezeError, match="records a synthetic freeze; a real run context refuses it"):
        freeze.require_freeze_mode(SimpleNamespace(root=tmp_path / "synthetic", synthetic=False))
    frozen_rules(tmp_path / "real", record_marker=False, inventory_synthetic=False)
    freeze.require_freeze_mode(SimpleNamespace(root=tmp_path / "real", synthetic=False))
    with pytest.raises(freeze.FreezeError, match="records a real freeze; a synthetic run context refuses it"):
        freeze.require_freeze_mode(SimpleNamespace(root=tmp_path / "real", synthetic=True))


def test_a_freeze_whose_inventory_disagrees_or_changed_is_refused(tmp_path):
    frozen_rules(tmp_path / "a", record_marker=False, inventory_synthetic=True)
    with pytest.raises(freeze.FreezeError, match="disagree on whether the freeze is synthetic"):
        freeze.require_freeze_mode(SimpleNamespace(root=tmp_path / "a", synthetic=False))
    frozen_rules(tmp_path / "b", record_marker=True, inventory_synthetic=True)
    write_json(tmp_path / "b" / freeze.RULES_INVENTORY, {"synthetic": False})
    with pytest.raises(freeze.FreezeError, match="binds no unchanged"):
        freeze.require_freeze_mode(SimpleNamespace(root=tmp_path / "b", synthetic=False))
