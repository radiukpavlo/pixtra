"""Stream 2's native completed fit as S11/S15/S17 read it (``stageio.inputs.load_checkpoint``; stream-2 review of
435d1c6, finding 3, which documents the format of ``train/finetune.py`` at 06c65c2): exactly ``best_weights.pt``, its
SHA-256 sidecar and ``fit_record.json``, fit ids ending ``-f<k>``, the identity taken from the fit record and never
from a name, and a synthetic fixture loaded only in a synthetic run root. Every fit here is of a factorial cell, so it
is read beside the S06 selection Freeze 2 binds (``synthetic.write_frozen_selection``) and must be planned from it
(run and ``lr_selection_sha256``; seed-17 review finding 1). Synthetic weights only."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from cxr_audit.provenance import fit_record
from cxr_audit.provenance.hashing import sha256_json
from cxr_audit.stageio import inputs, selection, synthetic
from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.layout import Layout, fit_id, read_json, write_json
from cxr_audit.stageio.selection import SelectionError

HEADS = list(synthetic.HEADS)


def make(tmp_path, cell="cnxt_grid", seed=17, fit="fold3", *, synthetic_fit=True, state=None):
    layout = Layout(tmp_path)
    digest = synthetic.write_frozen_selection(layout, heads=HEADS)
    model = synthetic.tiny_cell(cell, len(HEADS))
    synthetic.write_fit(layout, cell, seed, fit, HEADS, model.state_dict() if state is None else state,
                        synthetic_fit=synthetic_fit, lr_selection_sha256=digest)
    return layout, layout.fit_dir(fit_id(cell, seed, fit))


def edit(folder, change, *, rebind_spec=True):
    path = folder / inputs.FIT_RECORD
    rec = read_json(path)
    change(rec)
    if rebind_spec:
        rec["inputs"]["spec"] = sha256_json(rec["spec"])
    write_json(path, rec)


def load(layout, cell="cnxt_grid", seed=17, fit="fold3", heads=HEADS, allowed=True):
    return inputs.load_checkpoint(layout, cell, seed, fit, heads=heads, synthetic_allowed=allowed)


def test_fit_ids_are_stream_2s():
    assert fit_id("cnxt_grid", 17, "fold3") == "S08-cnxt_grid-s17-f3" == fit_record.fit_id("S08", "cnxt_grid", 17,
                                                                                            fold=3)
    assert fit_id("rn50_gap", 23, "full") == "S07-rn50_gap-s23" == fit_record.fit_id("S07", "rn50_gap", 23)
    assert fit_id("rn50_gap_v3ref", 17, "full") == "S07-rn50_gap_v3ref-s17"      # no selection: decision 22
    with pytest.raises(ValueError):
        fit_id("cnxt_grid", 17, "fold5")
    with pytest.raises(SelectionError, match="resolves only through the S06 selection slots"):
        fit_id("rn50_gap", 17, "full")                  # the selected S06 fit: no S07-<cell>-s17 (seed-17 trunk) name


def test_a_synthetic_fit_loads_only_in_a_synthetic_root(tmp_path):
    layout, folder = make(tmp_path)
    assert sorted(p.name for p in folder.iterdir()) == sorted(inputs.FIT_FILES)
    fit = load(layout)
    assert fit.heads == tuple(HEADS) and fit.fit_id == "S08-cnxt_grid-s17-f3" and len(fit.sha256) == 64
    assert fit.sha256 == (folder / "best_weights.pt.sha256").read_text(encoding="utf-8").split()[0]
    assert fit.model.a_dim == 512 and not fit.model.training
    with pytest.raises(ContractError, match="only in a synthetic run root"):
        load(layout, allowed=False)


def test_a_real_fit_never_loads_in_a_synthetic_root(tmp_path):
    layout, _ = make(tmp_path, synthetic_fit=False)
    with pytest.raises(ContractError, match="never loads a real fit"):
        load(layout, allowed=True)


def test_a_real_fit_is_rebuilt_by_the_cell_factory_and_loaded_strictly(tmp_path):
    from cxr_audit.models.factory import build_cell

    real = build_cell("rn50_gap", len(HEADS), None, execution_form="subsample_then_conv1x1_stride1")
    layout, _ = make(tmp_path, "rn50_gap", 23, "full", synthetic_fit=False, state=real.state_dict())
    fit = load(layout, "rn50_gap", 23, "full", allowed=False)
    assert fit.fit_id == "S07-rn50_gap-s23" and fit.model.spec.cell_id == "rn50_gap"
    got = fit.model.state_dict()
    assert set(got) == set(real.state_dict()) and all(torch.equal(got[k], v) for k, v in real.state_dict().items())
    layout2, _ = make(tmp_path / "other", "rn50_gap", 23, "full", synthetic_fit=False,
                      state={k: v for k, v in real.state_dict().items() if not k.startswith("head.")})
    with pytest.raises(ContractError, match="does not fit rn50_gap"):    # strict: a missing head is refused
        load(layout2, "rn50_gap", 23, "full", allowed=False)


@pytest.mark.parametrize("change, match", [
    (lambda r: r.update(status="started"), "differ from the requested fit"),
    (lambda r: r.update(fold=2), "differ from the requested fit"),
    (lambda r: r.update(fit_id="S08-cnxt_grid-s17-fold3"), "differ from the requested fit"),
    (lambda r: r.update(cell_id="cnxt_gap"), "differ from the requested fit"),
    (lambda r: r.update(seed=23), "differ from the requested fit"),
    (lambda r: r.update(stage="S07"), "differ from the requested fit"),
    (lambda r: r.update(backbone="resnet50"), "differ from the requested fit"),
    (lambda r: r.update(schema="cxr_audit.fit_record/0"), "differ from the requested fit"),
    (lambda r: r.update(finished_utc=None), "finished_utc"),
    (lambda r: r["spec"].update(heads=HEADS[::-1]), "frozen head order"),
    (lambda r: r["spec"].update(fold=1), "planned for another fit"),
    (lambda r: r["numeric_environment"].update(precision="tf32"), "strict fp32"),
    (lambda r: r["numeric_environment"].update(autocast=True), "strict fp32"),
    (lambda r: r["outputs"].update(selected_weights="0" * 64), "weights digest"),
    (lambda r: r["metrics"]["best"].update(sha256="0" * 64), "weights digest"),
    (lambda r: r["outputs"].update(selected_state="0" * 64), "selected_state"),
    (lambda r: r.update(synthetic_fixture={"arch": "resnet50"}), "unknown synthetic architecture"),
    (lambda r: r["spec"].update(lr_selection_sha256="0" * 64), "binds the S06 selection"),
    (lambda r: r["spec"].update(lr_selection_sha256=None), "binds the S06 selection None"),
    (lambda r: (r.update(run_id="another-wave"), r["spec"].update(run_id="another-wave")),
     "not to the S06 selection's run"),
    (lambda r: r["spec"].update(run_id="another-wave"), "not to the S06 selection's run"),
])
def test_a_fit_record_that_is_not_the_requested_completed_fit_is_refused(tmp_path, change, match):
    layout, folder = make(tmp_path)
    edit(folder, change)
    with pytest.raises(ContractError, match=match):
        load(layout)


def test_the_spec_must_be_the_one_the_record_binds(tmp_path):
    layout, folder = make(tmp_path)
    edit(folder, lambda r: r["spec"].update(recipe={"changed": True}), rebind_spec=False)
    with pytest.raises(ContractError, match="inputs.spec"):
        load(layout)


def test_the_weights_must_match_their_sidecar_and_state_hash(tmp_path):
    layout, folder = make(tmp_path)
    weights = folder / "best_weights.pt"
    data = bytearray(weights.read_bytes())
    data[-1] ^= 0xFF
    weights.write_bytes(bytes(data))
    with pytest.raises(ContractError, match="sidecar"):
        load(layout)
    layout, folder = make(tmp_path / "b")
    other = synthetic.tiny_cell("cnxt_grid", len(HEADS))
    for t in other.state_dict().values():
        if t.is_floating_point():
            t.add_(1.0)
    from cxr_audit.train.checkpoint import save_weights

    digest = save_weights(folder / "best_weights.pt", other.state_dict())        # a consistent sidecar ...
    edit(folder, lambda r: (r["outputs"].update(selected_weights=digest), r["metrics"]["best"].update(sha256=digest)))
    with pytest.raises(ContractError, match="differs from outputs.selected_state"):   # ... but another state
        load(layout)


def test_a_factorial_fit_is_read_only_beside_the_bound_selection(tmp_path):
    layout, _ = make(tmp_path)
    (tmp_path / selection.INVENTORY).unlink()
    with pytest.raises(SelectionError, match="is missing from the run root"):
        load(layout)


def test_the_requested_identity_and_heads_come_from_the_caller(tmp_path):
    layout, folder = make(tmp_path)
    with pytest.raises(ContractError, match="is missing"):
        load(layout, fit="fold2")                                           # never another fold's folder
    with pytest.raises(ContractError, match="frozen head order"):
        load(layout, heads=["Y_pcgr_core"])
    (folder / "checkpoints").mkdir()                                        # resume state left behind
    with pytest.raises(ContractError, match="exactly the files"):
        load(layout)
    (folder / "checkpoints").rmdir()
    (folder / inputs.FIT_RECORD).unlink()
    with pytest.raises(ContractError, match="exactly the files"):
        load(layout)
    assert json.dumps(sorted(inputs.FIT_FILES)) == '["best_weights.pt", "best_weights.pt.sha256", "fit_record.json"]'


DTYPE = "not stored in the dtype the model expects"


@pytest.mark.parametrize(("case", "match"), [("float16", DTYPE), ("float64", DTYPE), ("nan", "non-finite"),
                                             ("inf", "non-finite"), ("int64", DTYPE), ("bool", DTYPE)])
def test_a_state_that_is_not_finite_strict_fp32_is_refused_before_loading(tmp_path, case, match):
    """Codex reviews of e766f86 (finding 2) and 4ce663c (finding 1), through the native ResNet-50 adapter: the file,
    sidecar and state hashes are consistent and the record declares strict FP32, so the stored numbers alone cause
    the refusal; ``int64`` and ``bool`` store one expected FP32 parameter as an integer or Boolean tensor."""

    from cxr_audit.models.factory import build_cell

    real = build_cell("rn50_gap", len(HEADS), None, execution_form="subsample_then_conv1x1_stride1").state_dict()
    state = {k: v.detach().clone() for k, v in real.items()}
    if case in ("float16", "float64"):
        state = {k: v.to(getattr(torch, case)) if v.is_floating_point() else v for k, v in state.items()}
    elif case in ("int64", "bool"):
        key = next(k for k, v in state.items() if v.is_floating_point())
        state[key] = state[key].to(getattr(torch, case))
    else:
        next(v for v in state.values() if v.is_floating_point()).view(-1)[0] = float(case)
    layout, folder = make(tmp_path, "rn50_gap", 23, "full", synthetic_fit=False, state=state)
    rec = read_json(folder / inputs.FIT_RECORD)
    assert rec["outputs"]["selected_state"] == inputs.state_sha256(state)
    assert rec["numeric_environment"]["precision"] == "fp32" and rec["numeric_environment"]["autocast"] is False
    with pytest.raises(ContractError, match=match):
        load(layout, "rn50_gap", 23, "full", allowed=False)


def test_integer_buffers_are_kept_beside_a_finite_fp32_state(tmp_path):
    from cxr_audit.models.factory import build_cell

    real = build_cell("rn50_gap", len(HEADS), None, execution_form="subsample_then_conv1x1_stride1").state_dict()
    assert any(not v.is_floating_point() for v in real.values())                 # BatchNorm counters (int64)
    layout, _ = make(tmp_path, "rn50_gap", 23, "full", synthetic_fit=False, state=real)
    got = load(layout, "rn50_gap", 23, "full", allowed=False).model.state_dict()
    assert all(got[k].dtype == v.dtype for k, v in real.items())
