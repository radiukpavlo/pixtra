"""The S17 current-model pin (Codex review of e766f86, finding 5): ``stageio.audit._encoder``, through which the S17
audits take the full-train encoder's head weights and forward passes, requires the checkpoint hash that
``FROZEN_ENCODERS.json`` records, as S11 and S15 do. Synthetic run roots only."""

from __future__ import annotations

import shutil

import pytest

torch = pytest.importorskip("torch")

from cxr_audit.extract.latents import CheckpointNotFrozen
from cxr_audit.stageio import audit, selection, synthetic
from cxr_audit.stageio.common import context
from cxr_audit.stageio.layout import Layout, fit_id, read_json

FULL = synthetic.fixture_fit_id("cnxt_grid", 17, "full")      # the selected S06 fit, the seed-17 full-train encoder


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("s17") / "run"
    synthetic.build_synthetic_run(root, cells=["cnxt_grid"], seeds=[17], seed=7)
    yield root
    shutil.rmtree(root.parent)  # about 0.6 GB on the container's tmpfs /tmp, released at module end (b418fb6 full: OOM)


def test_the_frozen_original_encoder_is_returned(built, monkeypatch):
    monkeypatch.setenv(synthetic.ENV, "1")
    model, sha, heads = audit._encoder(context({"run_root": str(built)}), "cnxt_grid")
    assert FULL == fit_id("cnxt_grid", 17, "full", slots=selection.bound_slots(built)) == "S06-cnxt_grid-s17-lr1e-04"
    assert sha == read_json(built / "FROZEN_ENCODERS.json")["checkpoints"][FULL]
    assert heads == tuple(synthetic.HEADS) and not model.training


def test_a_self_consistent_replacement_encoder_is_refused(built, tmp_path, monkeypatch):
    root = tmp_path / "run"
    shutil.copytree(built, root)
    layout = Layout(root)
    frozen = read_json(root / "FROZEN_ENCODERS.json")["checkpoints"][FULL]
    state = synthetic.tiny_cell("cnxt_grid", len(synthetic.HEADS)).state_dict()
    for value in state.values():
        if value.is_floating_point():
            value.add_(0.25)
    replaced = synthetic.write_fit(layout, "cnxt_grid", 17, "full", synthetic.HEADS, state,     # every hash consistent
                                   learning_rate=synthetic.FIXTURE_SELECTED_LR["cnxt_grid"])
    synthetic.write_marker(layout, seed=7, cells=["cnxt_grid"], seeds=[17])     # only the fixture inventory rebound
    assert replaced != frozen and read_json(root / "FROZEN_ENCODERS.json")["checkpoints"][FULL] == frozen
    monkeypatch.setenv(synthetic.ENV, "1")
    with pytest.raises(CheckpointNotFrozen, match="differs from the frozen"):
        audit._encoder(context({"run_root": str(root)}), "cnxt_grid")
