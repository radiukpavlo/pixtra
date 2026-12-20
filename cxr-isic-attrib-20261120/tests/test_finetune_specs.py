"""Wave-spec builders of S06-S08 (SOP-01 §3.7; PI decision of 18 October 2026: S08 on Modal, no hardware bridge).

Synthetic inputs documents only: the hashes below name no real file and nothing is read or trained here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

from cxr_audit import config
from cxr_audit.config import load_v4, repo_root
from cxr_audit.models.factory import CELL_IDS
from cxr_audit.provenance.hashing import sha256_json
from cxr_audit.train import fit_spec
from cxr_audit.train.crossfit import build_crossfit_waves
from cxr_audit.train.finetune import (
    build_full_train_wave,
    build_sensitivity_wave,
    finetune_full,
)
from cxr_audit.train.lr_select import (
    build_lr_select_wave,
    select_learning_rates,
)

H = "0123456789abcdef" * 4
CODE = {"commit": "a" * 40, "dirty": False, "branch": "test"}
HEADS = ["Y_pcgr_core", "Y_aux_effusion", "Y_aux_cardiomegaly"]
REAL_MODELS = load_v4("models")
# The freeze commit pins the four real S05 trunks (C2). These synthetic waves stage synthetic trunks, so they plan
# against the pre-pin models config: every chexpert_pretrained_init field unset, as before the pins.
MODELS = copy.deepcopy(REAL_MODELS)
for _entry in MODELS["chexpert_pretrained_init"].values():
    _entry.update(dict.fromkeys(_entry))
# W2b's own evidence: the S05b trunks pinned with the staged hash (the integrator's amendment after verification).
PINNED = copy.deepcopy(MODELS)
for _key in ("convnext_tiny_seed23", "convnext_tiny_seed42"):
    PINNED["chexpert_pretrained_init"][_key]["sha256"] = "0123456789abcdef" * 4
FOLD = "fedcba9876543210" * 4
FROZEN = {"heads": HEADS, "sha256": hashlib.sha256(b"synthetic heads.frozen.yaml").hexdigest()}
# Synthetic early-stopped APs at (3e-5, 1e-4, 3e-4); the selection below is 1e-4, 3e-5, 3e-4 and 1e-4.
APS = {"cnxt_grid": (0.70, 0.75, 0.74), "cnxt_gap": (0.72, 0.71, 0.70), "rn50_grid": (0.60, 0.61, 0.62),
       "rn50_gap": (0.50, 0.55, 0.40)}


def _ref(path):
    return {"path": path, "sha256": H}


def _hex(text):
    return hashlib.sha256(text.encode()).hexdigest()


def s06_record(spec, ap, *, epochs=6, selected=3):
    """A completed S06 fit record in the shape run_fit_spec writes, for the selection rule only (no training): the
    executed input hashes are the planned ones, the executed sources are the planned sources, on the L40S in FP32."""

    history = [{"epoch": e, "validation_select_core_ap": ap if e == selected else ap - 0.01 * abs(e - selected),
                "train_images": 100, "validation_select_core_n": 20} for e in range(1, epochs + 1)]
    weights, state = _hex(spec["fit_id"] + "/weights"), _hex(spec["fit_id"] + "/state")
    executed = {**{k: spec["inputs"][k]["sha256"] for k in fit_spec.DATA_INPUTS}, "canvas_shards": _hex("shards"),
                "fold_manifest": spec["fold_manifest_sha256"], "heads_frozen": spec["heads_frozen_sha256"]}
    return {"schema": "cxr_audit.fit_record/1", "fit_id": spec["fit_id"], "stage": "S06", "role": "lr_select",
            "backend": "modal", "status": "completed", "cell_id": spec["cell"], "backbone": spec["backbone"],
            "learning_rate": spec["learning_rate"], "seed": spec["seed"], "fold": None, "run_id": spec["run_id"],
            "spec": spec, "config_hashes": spec["config_hashes"],
            "inputs": {**executed, "init_weights": spec["init"]["sha256"], "spec": sha256_json(spec)},
            "outputs": {"selected_weights": weights, "selected_state": state},
            "selected_epoch": selected, "epochs_run": epochs,
            "metrics": {"best": {"epoch": selected, "validation_select_core_ap": ap, "sha256": weights,
                                 "state_sha256": state},
                        "history": history, "excluded_fold": None, "n_excluded_fold_rows": 0, "n_train_rows": 100,
                        "n_train_table_rows": 100, "n_validation_select_rows": 20, "train_rows_sha256": _hex("train"),
                        "validation_select_rows_sha256": _hex("val"), "partitions_read": ["train", "validation_select"]},
            "numeric_environment": {"gpu_name": "NVIDIA L40S", "precision": "fp32", "autocast": False},
            "git": {**spec["code"], "code_sha256": spec["code"]["source_sha256"]}}


def s06_records(aps=None):
    aps = APS if aps is None else aps
    specs = build_lr_select_wave(run_id="r1", inputs=inputs_doc(), code=CODE, heads_frozen=FROZEN)["specs"]
    grid = (3.0e-5, 1.0e-4, 3.0e-4)
    return [s06_record(s, aps[s["cell"]][grid.index(s["learning_rate"])]) for s in specs]


def inputs_doc():
    return {"schema": fit_spec.INPUTS_SCHEMA,
            "files": {name: _ref(f"padchest_gr/{name}.bin") for name in fit_spec.DATA_INPUTS[:-1]}
            | {"protocol_tag": _ref("markers/PROTOCOL_TAG.json")},
            "trunks": {k: _ref(f"pretrained_trunks/{k}/trunk.pt") for k in
                       ("resnet50_seed17", "convnext_tiny_seed17", "convnext_tiny_seed23", "convnext_tiny_seed42")},
            "imagenet": {"resnet50": {"path": "imagenet/resnet50/resnet50-11ad3fa6.pth",
                                      "sha256": MODELS["backbones"]["resnet50"]["sha256"]}},
            "heads": HEADS, "fold_manifest_sha256": FOLD, "microbatch": {"resnet50": 8, "convnext_tiny": 16}}


@pytest.fixture(autouse=True, scope="module")
def pre_pin_models():
    """Planning and the container-side spec check without an explicit ``models`` read the pre-pin copy, never the
    real pinned file; module scope, so the module-scoped wave fixtures plan under it too."""

    def pre_pin(name, *args):
        return copy.deepcopy(MODELS) if name == "models" else load_v4(name, *args)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fit_spec, "load_v4", pre_pin)
        patch.setattr(config, "load_v4", pre_pin)                # run_fit_spec imports it at call time
        yield


def test_the_freeze_pins_the_four_s05_trunks_and_refuses_a_synthetic_one(selection):
    pins = REAL_MODELS["chexpert_pretrained_init"]
    assert set(pins) == {"resnet50_seed17", "convnext_tiny_seed17", "convnext_tiny_seed23", "convnext_tiny_seed42"}
    for key, pin in pins.items():
        assert pin["fit_id"] == key and type(pin["bytes"]) is int and pin["bytes"] > 0
        assert isinstance(pin["sha256"], str) and len(pin["sha256"]) == 64 and pin["sha256"] != H
        assert set(pin["sha256"]) <= set("0123456789abcdef")
    with pytest.raises(fit_spec.SpecError, match="chexpert_pretrained_init"):
        _plan(build_full_train_wave, selection, models=REAL_MODELS)


@pytest.fixture(scope="module")
def selection():
    return select_learning_rates(s06_records())


def test_s06_wave_is_four_cells_by_the_grid_at_seed_17():
    wave = build_lr_select_wave(run_id="r1", inputs=inputs_doc(), code=CODE, heads_frozen=FROZEN)
    assert wave["schema"] == fit_spec.WAVE_SCHEMA and wave["stage"] == "S06" and wave["platform"] == "modal"
    assert wave["n_specs"] == len(wave["specs"]) == 12
    assert {(s["cell"], s["learning_rate"]) for s in wave["specs"]} == {
        (c, lr) for c in CELL_IDS for lr in (3.0e-5, 1.0e-4, 3.0e-4)}
    assert wave["selection_rule"]["ties"] == "smaller_learning_rate"
    for spec in wave["specs"]:
        assert spec["seed"] == 17 and spec["fold"] is None and spec["role"] == "lr_select"
        assert spec["expected_gpu"] == "NVIDIA L40S" and spec["pretrain_seed"] == 17
        assert spec["init"]["kind"] == "chexpert_trunk" and spec["init"]["key"] == f"{spec['backbone']}_seed17"
        assert spec["microbatch"] * spec["accumulation"] == 32
        assert spec["recipe"]["max_epochs"] == 40 and spec["recipe"]["early_stopping"]["patience"] == 8
        assert spec["recipe"]["early_stopping"]["min_delta"] == 1.0e-4 and spec["recipe"]["weight_decay"] == 1.0e-4
        assert spec["recipe"]["intensity_scale_uniform"] == [0.95, 1.05] and spec["recipe"]["canvas"] == 512
        assert spec["partitions"] == {"train": "train", "selection": "validation_select"}
        assert set(spec["inputs"]) == set(fit_spec.DATA_INPUTS) and spec["heads"] == HEADS
        assert spec["lr_selection_sha256"] is None
    assert len({s["fit_id"] for s in wave["specs"]}) == 12
    assert "S06-cnxt_grid-s17-lr3e-05" in {s["fit_id"] for s in wave["specs"]}
    # The local entrypoint of the Modal app reads exactly these keys.
    assert {"stage", "wave_id", "run_id", "specs"} <= set(json.loads(json.dumps(wave)))


def test_s07_waves_count_16_plus_v3ref_and_4_sensitivity_fits(selection):
    SELECTION = selection
    w2 = build_full_train_wave(run_id="r1", inputs=inputs_doc(), selection=SELECTION, code=CODE, heads_frozen=FROZEN)
    assert w2["n_specs"] == 17 and w2["platform"] == "modal" and w2["stage"] == "S07"
    factorial = [s for s in w2["specs"] if s["cell"] in CELL_IDS]
    assert len(factorial) == 16 and {s["seed"] for s in factorial} == {23, 42, 101, 202}
    assert all(s["learning_rate"] == SELECTION["cells"][s["cell"]]["selected_learning_rate"] for s in factorial)
    (ref,) = [s for s in w2["specs"] if s["cell"] == "rn50_gap_v3ref"]
    assert ref["init"]["kind"] == "imagenet" and ref["learning_rate"] == 1.0e-4 and ref["seed"] == 17
    assert ref["pretrain_seed"] is None and ref["fit_id"] == "S07-rn50_gap_v3ref-s17"
    assert ref["lr_selection_sha256"] is None and w2["lr_selection_sha256"] == SELECTION["selection_sha256"]
    assert all(s["lr_selection_sha256"] == SELECTION["selection_sha256"] for s in factorial)
    w2b = build_sensitivity_wave(run_id="r1", inputs=inputs_doc(), selection=SELECTION, code=CODE, heads_frozen=FROZEN,
                                 models=PINNED)
    assert w2b["n_specs"] == 4 and w2b["wave"] == "W2b"
    assert {(s["cell"], s["pretrain_seed"]) for s in w2b["specs"]} == {
        (c, p) for c in ("cnxt_grid", "cnxt_gap") for p in (23, 42)}
    assert all(s["seed"] == 17 and s["init"]["key"] == f"convnext_tiny_seed{s['pretrain_seed']}" for s in w2b["specs"])
    assert len({s["fit_id"] for s in w2["specs"] + w2b["specs"]}) == 21
    assert all(s["lr_selection_sha256"] == SELECTION["selection_sha256"] for s in w2b["specs"])


def test_s08_is_105_modal_fits_in_cell_by_seed_subwaves(selection):
    waves = build_crossfit_waves(run_id="r1", inputs=inputs_doc(), selection=selection, code=CODE, heads_frozen=FROZEN)
    assert len(waves) == 21 and all(w["n_specs"] == 5 for w in waves)
    specs = [s for w in waves for s in w["specs"]]
    assert len(specs) == 105 and len({s["fit_id"] for s in specs}) == 105
    assert all(w["stage"] == "S08" and w["platform"] == "modal" for w in waves)
    assert all(s["expected_gpu"] == "NVIDIA L40S" and s["role"] == "crossfit" for s in specs)
    for wave in waves:
        assert sorted(s["fold"] for s in wave["specs"]) == [0, 1, 2, 3, 4]
        assert len({(s["cell"], s["seed"]) for s in wave["specs"]}) == 1
    factorial = [s for s in specs if s["cell"] in CELL_IDS]
    assert len(factorial) == 100 and {s["seed"] for s in factorial} == {17, 23, 42, 101, 202}
    ref = [s for s in specs if s["cell"] == "rn50_gap_v3ref"]
    assert len(ref) == 5 and all(s["learning_rate"] == 1.0e-4 and s["init"]["kind"] == "imagenet" for s in ref)
    assert "S08-cnxt_grid-s17-f3" in {s["fit_id"] for s in specs}
    assert all(s["lr_selection_sha256"] == selection["selection_sha256"] for s in factorial)
    assert all(s["lr_selection_sha256"] is None for s in ref)


def test_the_hardware_bridge_is_refused():
    with pytest.raises(PermissionError, match="dropped"):
        finetune_full(run_id="r1", bridge=True, plan=True, inputs="unused.json")


def test_s07_and_s08_refuse_until_s06_has_selected(selection):
    SELECTION = selection
    with pytest.raises(fit_spec.SpecError, match="has not selected"):
        build_full_train_wave(run_id="r1", inputs=inputs_doc(), code=CODE, heads_frozen=FROZEN)
    with pytest.raises(fit_spec.SpecError, match="has not selected"):
        build_crossfit_waves(run_id="r1", inputs=inputs_doc(), code=CODE, heads_frozen=FROZEN)
    finetune = copy.deepcopy(load_v4("finetune"))
    finetune["selected_lr"]["cnxt_grid"] = 3.0e-4
    with pytest.raises(fit_spec.SpecError, match="disagree"):
        build_full_train_wave(run_id="r1", inputs=inputs_doc(), selection=SELECTION, code=CODE, heads_frozen=FROZEN, finetune=finetune)
    bad = copy.deepcopy(SELECTION)
    bad["cells"]["cnxt_grid"]["selected_learning_rate"] = 5.0e-4
    with pytest.raises(fit_spec.SpecError, match="differs from the one S06 wrote"):     # edited after S06
        build_full_train_wave(run_id="r1", inputs=inputs_doc(), selection=bad, code=CODE, heads_frozen=FROZEN)
    bad["selection_sha256"] = fit_spec.selection_digest(bad)                           # even when re-sealed
    with pytest.raises(fit_spec.SpecError, match="not in the grid"):
        build_full_train_wave(run_id="r1", inputs=inputs_doc(), selection=bad, code=CODE, heads_frozen=FROZEN)
    bad = copy.deepcopy(SELECTION)
    del bad["records_sha256"]["S06-rn50_gap-s17-lr3e-04"]
    bad["selection_sha256"] = fit_spec.selection_digest(bad)
    with pytest.raises(fit_spec.SpecError, match="exactly the planned grid"):
        build_crossfit_waves(run_id="r1", inputs=inputs_doc(), selection=bad, code=CODE, heads_frozen=FROZEN)


def test_planning_refuses_dirty_code_missing_trunks_and_bad_microbatches(selection):
    with pytest.raises(fit_spec.SpecError, match="clean"):
        build_lr_select_wave(run_id="r1", inputs=inputs_doc(), code={**CODE, "dirty": True}, heads_frozen=FROZEN)
    doc = inputs_doc()
    del doc["trunks"]["convnext_tiny_seed23"]
    with pytest.raises(fit_spec.SpecError, match="convnext_tiny_seed23"):
        build_sensitivity_wave(run_id="r1", inputs=doc, selection=selection, code=CODE, heads_frozen=FROZEN)
    doc = inputs_doc()
    doc["microbatch"]["resnet50"] = 12
    with pytest.raises(fit_spec.SpecError, match="microbatch"):
        build_lr_select_wave(run_id="r1", inputs=doc, code=CODE, heads_frozen=FROZEN)
    doc = inputs_doc()
    doc["heads"] = ["Y_aux_effusion", "Y_pcgr_core"]
    with pytest.raises(fit_spec.SpecError, match="audited head"):
        build_lr_select_wave(run_id="r1", inputs=doc, code=CODE, heads_frozen=FROZEN)
    for path in ("../outside/train.parquet", "/outside/train.parquet", "./train.parquet", "a//train.parquet",
                 "a/./train.parquet", "a/", "__PIXTRA_DRIVE_ROOT_82179DA17054__/train.parquet", "a\\train.parquet", " train.parquet", ""):
        doc = inputs_doc()
        doc["files"]["train_rows"]["path"] = path
        with pytest.raises(fit_spec.SpecError, match="climb|missing"):
            build_lr_select_wave(run_id="r1", inputs=doc, code=CODE, heads_frozen=FROZEN)


def test_resolve_keeps_every_input_inside_the_canvases_root(tmp_path):
    root, outside = tmp_path / "canvases", tmp_path / "outside"
    (root / "padchest_gr").mkdir(parents=True)
    outside.mkdir()
    (root / "padchest_gr" / "train.parquet").write_bytes(b"x")
    (outside / "train.parquet").write_bytes(b"y")
    assert fit_spec.resolve(root, _ref("padchest_gr/train.parquet")) == (root / "padchest_gr" / "train.parquet").resolve()
    os.symlink(outside / "train.parquet", root / "padchest_gr" / "link.parquet")
    os.symlink(outside, root / "linked_dir")
    for rel in ("padchest_gr/link.parquet", "linked_dir/train.parquet"):
        with pytest.raises(fit_spec.SpecError, match="outside the canvases root"):
            fit_spec.resolve(root, _ref(rel))
    for rel in ("/outside/train.parquet", "../outside/train.parquet"):
        with pytest.raises(fit_spec.SpecError, match="climb"):
            fit_spec.resolve(root, _ref(rel))


def test_validate_spec_item_refuses_tampering():
    spec = build_lr_select_wave(run_id="r1", inputs=inputs_doc(), code=CODE, heads_frozen=FROZEN)["specs"][0]
    fit_spec.validate_spec_item(spec)
    cases = {
        "recipe": lambda s: s["recipe"].__setitem__("max_epochs", 41),
        "planned under": lambda s: s["config_hashes"]["finetune"].__setitem__("loss", H),
        "grid": lambda s: s.__setitem__("learning_rate", 2.0e-4),
        "only cross-fit": lambda s: s.__setitem__("fold", 1),
        "do not run": lambda s: s.__setitem__("platform", "colab"),
        "validation_select only": lambda s: s["partitions"].__setitem__("selection", "validation_gate"),
        "inputs must hold": lambda s: s["inputs"].pop("protocol_tag"),
        "pretraining seed": lambda s: s.__setitem__("pretrain_seed", 99),
        "only factorial S07/S08": lambda s: s.__setitem__("lr_selection_sha256", H),
        "lr_selection_sha256 is missing": lambda s: s.pop("lr_selection_sha256"),
        "climb": lambda s: s["inputs"]["train_rows"].__setitem__("path", "/canvases/train.parquet"),
        "stages the trunk": lambda s: s["init"].__setitem__("path", "trunks/convnext_tiny_seed17.pt"),
        "heads_frozen_sha256": lambda s: s.__setitem__("heads_frozen_sha256", None),
        "fold_manifest_sha256": lambda s: s.pop("fold_manifest_sha256"),
        "travels as markers/PROTOCOL_TAG.json": lambda s: s["inputs"]["protocol_tag"].__setitem__(
            "path", "padchest_gr/PROTOCOL_TAG.json"),
        "source_sha256": lambda s: s["code"].pop("source_sha256"),
    }
    for message, tamper in cases.items():
        bad = copy.deepcopy(spec)
        tamper(bad)
        with pytest.raises(fit_spec.SpecError, match=message):
            fit_spec.validate_spec_item(bad)
    for code in ({"commit": "unknown"}, {"commit": None}, {"commit": "A" * 40}, {"commit": "g" * 40},   # request 1300
                 {"commit": "a" * 39}, {"dirty": True}, {"dirty": "unknown"}, {"dirty": None}):
        bad = copy.deepcopy(spec)
        bad["code"].update(code)
        with pytest.raises(fit_spec.SpecError, match="clean, known 40-hex planning commit"):
            fit_spec.validate_spec_item(bad)
    bad = copy.deepcopy(spec)
    del bad["code"]["commit"]
    with pytest.raises(fit_spec.SpecError, match="clean, known 40-hex planning commit"):
        fit_spec.validate_spec_item(bad)
    models = copy.deepcopy(MODELS)
    models["chexpert_pretrained_init"][spec["init"]["key"]]["sha256"] = "f" * 64
    with pytest.raises(fit_spec.SpecError, match="chexpert_pretrained_init"):
        fit_spec.validate_spec_item(spec, models=models)


def test_learning_rate_selection_takes_the_best_ap_and_ties_toward_the_smaller_rate(selection):
    chosen = {c: v["selected_learning_rate"] for c, v in selection["cells"].items()}
    assert chosen == {"cnxt_grid": 1e-4, "cnxt_gap": 3e-5, "rn50_grid": 3e-4, "rn50_gap": 1e-4}
    assert selection["schema"] == fit_spec.SELECTION_SCHEMA and selection["rule"]["ties"] == "smaller_learning_rate"
    records = s06_records()
    assert selection["records_sha256"] == {r["fit_id"]: sha256_json(r) for r in records}
    assert selection["selection_sha256"] == fit_spec.selection_digest(selection)
    assert fit_spec.check_selection(selection, load_v4("finetune")) == selection["selection_sha256"]
    for entry in selection["cells"].values():
        assert entry["record_sha256"] == selection["records_sha256"][entry["fit_id"]]
        assert entry["selected_weights_sha256"] == _hex(entry["fit_id"] + "/weights")
    assert fit_spec.selected_learning_rates(load_v4("finetune"), selection)["rn50_gap_v3ref"] == 1e-4
    ties = {"cnxt_grid": (0.70, 0.70, 0.70), "cnxt_gap": (0.60, 0.72, 0.72), "rn50_grid": (0.61, 0.61, 0.60),
            "rn50_gap": (0.40, 0.50, 0.50)}
    tied = select_learning_rates(s06_records(ties))
    assert {c: v["selected_learning_rate"] for c, v in tied["cells"].items()} == {
        "cnxt_grid": 3e-5, "cnxt_gap": 1e-4, "rn50_grid": 3e-5, "rn50_gap": 1e-4}


def _resealed(record):
    record["inputs"]["spec"] = sha256_json(record["spec"])
    return record


def _set(path, value):
    def tamper(record):
        target = record
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        return record
    return tamper


def _other_run(record):
    record["run_id"] = record["spec"]["run_id"] = "other-run"
    return _resealed(record)


@pytest.mark.parametrize(("tamper", "message"), [
    (_set(("seed",), 42), "identity differs"),
    (_set(("fold",), 2), "identity differs"),
    (_set(("metrics", "excluded_fold"), 2), "full train split"),
    (_other_run, "differ from the other"),
    (_set(("inputs", "canvas_shards"), "f" * 64), "differ from the other"),
    (_set(("git", "code_sha256"), "e" * 64), "sources differ"),
    (_set(("inputs", "canvas_manifest"), "f" * 64), "canvas_manifest hash differs from the one its spec planned"),
    (_set(("inputs", "heads_frozen"), "f" * 64), "heads_frozen hash differs"),
    (_set(("git", "dirty"), True), "clean, known commit"),
    (_set(("numeric_environment", "gpu_name"), "NVIDIA A100-SXM4-40GB"), "FP32 on NVIDIA L40S"),
    (_set(("metrics", "n_train_table_rows"), 120), "full-train fit"),
    (_set(("metrics", "history", 1, "train_images"), 99), "every train row"),
    (_set(("metrics", "best", "validation_select_core_ap"), float("inf")), "finite number"),
    (_set(("metrics", "best", "validation_select_core_ap"), 1.5), "finite number"),
    (_set(("metrics", "best", "validation_select_core_ap"), True), "finite number"),
    (_set(("outputs", "selected_weights"), None), "selected weights hashes"),
    (_set(("outputs", "selected_state"), "d" * 64), "selected weights hashes"),
    (_set(("selected_epoch",), 0), "selected epoch"),
    (_set(("selected_epoch",), 9), "selected epoch"),
    (_set(("metrics", "history", 2, "validation_select_core_ap"), 0.1), "selected epoch"),
    (_set(("backend",), "workstation"), "Modal L40S fits only"),
    (_set(("status",), "started"), "not completed"),
    (_set(("inputs", "spec"), "c" * 64), "input hashes"),
    (_set(("spec", "recipe", "max_epochs"), 41), "recipe"),
    (_set(("fit_id",), "S06-cnxt_grid-s17-lr5e-04"), "outside the planned S06 grid"),
])
def test_learning_rate_selection_refuses_records_without_consistent_provenance(tamper, message):
    records = s06_records()
    records[4] = tamper(copy.deepcopy(records[4]))
    with pytest.raises(fit_spec.SpecError, match=message):
        select_learning_rates(records)


def _everywhere(path, value):
    return _set(path, value)


@pytest.mark.parametrize(("tamper", "message"), [
    # The 1103 probes: the whole grid agrees on inputs other than the planned ones, or on no executed sources.
    (_everywhere(("inputs", "canvas_manifest"), _hex("canvas_manifest")), "canvas_manifest hash differs"),
    (_everywhere(("git",), None), "clean, known commit"),
    (_everywhere(("git", "dirty"), True), "clean, known commit"),
    (_everywhere(("git", "commit"), "b" * 40), "clean, known commit"),
    (_everywhere(("git", "code_sha256"), _hex("other sources")), "sources differ"),
    (_everywhere(("inputs", "protocol_tag"), _hex("another marker")), "protocol_tag hash differs"),
    (_everywhere(("inputs", "train_rows"), _hex("another train table")), "train_rows hash differs"),
    (_everywhere(("inputs", "validation_select_labels"), _hex("other labels")), "validation_select_labels hash"),
    (_everywhere(("inputs", "fold_manifest"), _hex("provisional folds")), "fold_manifest hash differs"),
    (_everywhere(("metrics", "partitions_read"), ["train"]), "row and partition metrics"),
    (_everywhere(("metrics", "n_validation_select_rows"), 0), "row and partition metrics"),
    (_everywhere(("numeric_environment", "precision"), "tf32"), "FP32"),
])
def test_learning_rate_selection_refuses_a_whole_grid_that_ran_other_inputs_or_sources(tamper, message):
    records = [tamper(copy.deepcopy(r)) for r in s06_records()]
    with pytest.raises(fit_spec.SpecError, match=message):
        select_learning_rates(records)


def test_learning_rate_selection_needs_exactly_the_grid():
    records = s06_records()
    with pytest.raises(fit_spec.SpecError, match="incomplete"):
        select_learning_rates(records[1:])
    with pytest.raises(fit_spec.SpecError, match="two fits"):
        select_learning_rates([*records, records[0]])
    with pytest.raises(fit_spec.SpecError, match="incomplete"):
        select_learning_rates([])


def test_the_v3ref_initializer_is_the_public_staged_file():
    w2 = build_full_train_wave(run_id="r1", inputs=inputs_doc(), selection=select_learning_rates(s06_records()),
                               code=CODE, heads_frozen=FROZEN)
    (ref,) = [s for s in w2["specs"] if s["cell"] == "rn50_gap_v3ref"]
    assert ref["init"]["path"] == "imagenet/resnet50/resnet50-11ad3fa6.pth"
    fit_spec.validate_spec_item(ref)
    bad = copy.deepcopy(ref)
    bad["init"]["path"] = "imagenet/resnet50-11ad3fa6.pth"
    with pytest.raises(fit_spec.SpecError, match="public ImageNet initializer"):
        fit_spec.validate_spec_item(bad)


def test_planning_binds_the_frozen_heads_and_the_accepted_folds(tmp_path):
    wave = build_lr_select_wave(run_id="r1", inputs=inputs_doc(), code=CODE, heads_frozen=FROZEN)
    assert all(s["heads_frozen_sha256"] == FROZEN["sha256"] and s["fold_manifest_sha256"] == FOLD
               for s in wave["specs"])
    with pytest.raises(fit_spec.SpecError, match="frozen head order"):
        build_lr_select_wave(run_id="r1", inputs=inputs_doc(), code=CODE,
                             heads_frozen={"heads": HEADS[:2], "sha256": FROZEN["sha256"]})
    doc = inputs_doc()
    del doc["fold_manifest_sha256"]
    with pytest.raises(fit_spec.SpecError, match="fold manifest"):
        build_lr_select_wave(run_id="r1", inputs=doc, code=CODE, heads_frozen=FROZEN)
    with pytest.raises(fit_spec.SpecError, match="does not exist"):
        fit_spec.frozen_heads(tmp_path)
    path = _heads_repo(tmp_path)
    path.write_text("heads_status: CANDIDATE_NOT_FROZEN\nhead_order: [Y_pcgr_core, Y_aux_effusion]\n", encoding="utf-8")
    with pytest.raises(fit_spec.SpecError, match="candidate"):
        fit_spec.frozen_heads(tmp_path)
    path.write_text(heads_yaml(heads_doc(order=["Y_aux_effusion", "Y_pcgr_core"])), encoding="utf-8")
    with pytest.raises(fit_spec.SpecError, match="audited head"):
        fit_spec.frozen_heads(tmp_path)
    path.write_text(heads_yaml(heads_doc()), encoding="utf-8")
    frozen = fit_spec.frozen_heads(tmp_path)
    assert frozen == {"heads": HEADS, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    spec = build_lr_select_wave(run_id="r1", inputs=inputs_doc(), code=CODE, heads_frozen=frozen)["specs"][0]
    fit_spec.check_frozen_heads(spec, tmp_path)
    with pytest.raises(fit_spec.SpecError, match="differ from this image"):
        fit_spec.check_frozen_heads({**spec, "heads_frozen_sha256": FROZEN["sha256"]}, tmp_path)


POLICY = {"auxiliary_policy": "all_padchest_gr_stratification_categories_except_Normal_with_min_positive_train_studies",
          "min_positive_train_studies": 100}


def heads_doc(order=None):
    """A synthetic frozen head file in the shared schema cxr_audit.heads_frozen/1 (stream 1 S03 contract)."""

    order = list(HEADS if order is None else order)
    definitions = []
    for i, h in enumerate(order):
        if h == "Y_pcgr_core":
            definitions.append({"id": h, "kind": "core", "source_category": None, "positive_train_studies": 900,
                                "reference_feature": "opacity_core"})
        else:
            definitions.append({"id": h, "kind": "auxiliary", "source_category": h[len("Y_aux_"):],
                                "positive_train_studies": 300 - i,
                                "antecedent_exclusions": {"assertions": [f"{h[len('Y_aux_'):]}_present"],
                                                          "location_features": []}})
    return {"schema": "cxr_audit.heads_frozen/1", "heads_status": "FROZEN", "source_s01_manifest_sha256": H,
            "head_selection_policy": dict(POLICY), "head_selection_policy_sha256": sha256_json(POLICY),
            "registry_sha256": "1" * 64, "registry_hash_encoding": "sha256_json", "head_order": order,
            "head_definitions": definitions}


def heads_yaml(doc):
    return json.dumps(doc)                                                    # JSON is valid YAML


def _heads_repo(tmp_path):
    path = tmp_path / fit_spec.HEADS_FROZEN
    path.parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / fit_spec.CLASSIFIER_CONFIG).write_bytes((repo_root() / fit_spec.CLASSIFIER_CONFIG).read_bytes())
    return path


def _drop(*keys):
    return lambda d: [d.pop(k) for k in keys]


def _aux(field, value):
    return lambda d: d["head_definitions"][1].__setitem__(field, value)


@pytest.mark.parametrize(("change", "message"), [
    (_drop("head_definitions"), "exactly the fields"),
    (lambda d: d["head_definitions"].reverse(), "ids and order differ"),
    (lambda d: d["head_definitions"].pop(), "ids and order differ"),
    (lambda d: d["head_definitions"][0].__setitem__("kind", "auxiliary"), "first head is the core head"),
    (lambda d: d["head_definitions"][0].__setitem__("source_category", "opacity"), "source_category null"),
    (lambda d: d["head_definitions"][0].__setitem__("reference_feature", "consolidation"), "opacity_core"),
    (_aux("source_category", " effusion"), "exact source_category"),
    (_aux("positive_train_studies", True), "nonnegative integer"),
    (_aux("positive_train_studies", -1), "nonnegative integer"),
    (_aux("positive_train_studies", 99), "fewer than the frozen 100"),
    (_aux("antecedent_exclusions", {"assertions": [], "location_tokens": []}), "location_features"),
    (_aux("antecedent_exclusions", {"assertions": [], "location_features": ["left lower lobe", ""]}),
     "registry feature names"),
    (lambda d: d["head_definitions"][1].pop("antecedent_exclusions"), "exactly id, kind"),
    (_drop("source_s01_manifest_sha256"), "exactly the fields"),
    (lambda d: d.__setitem__("source_s01_manifest_sha256", "x"), "source_s01_manifest_sha256 must be a SHA-256"),
    (lambda d: d.__setitem__("registry_sha256", None), "registry_sha256 must be a SHA-256"),
    (lambda d: d["head_selection_policy"].__setitem__("min_positive_train_studies", 50), "canonical-JSON hash"),
    (lambda d: (d["head_selection_policy"].__setitem__("min_positive_train_studies", 50),
                d.__setitem__("head_selection_policy_sha256", sha256_json(d["head_selection_policy"]))),
     "differs from classifier.yaml"),
    (lambda d: d.__setitem__("schema", "cxr_audit.heads_frozen/0"), "needs schema"),
    (lambda d: d.__setitem__("heads_status", "frozen"), "not frozen"),
    (_drop("heads_status"), "not frozen"),
    (lambda d: d.__setitem__("note", "x"), "exactly the fields"),
])
def test_the_frozen_head_file_follows_the_shared_schema(tmp_path, change, message):
    path = _heads_repo(tmp_path)
    doc = heads_doc()
    change(doc)
    path.write_text(heads_yaml(doc), encoding="utf-8")
    with pytest.raises(fit_spec.SpecError, match=message):
        fit_spec.frozen_heads(tmp_path)


def _plan(builder, selection, **kw):
    args = {"run_id": "r1", "inputs": inputs_doc(), "selection": selection, "code": CODE, "heads_frozen": FROZEN,
            "models": PINNED}
    args.update(kw)
    return builder(**args)


def _changed_inputs(change):
    doc = inputs_doc()
    change(doc)
    return doc


@pytest.mark.parametrize(("change", "message"), [
    ({"run_id": "another-run"}, "belongs to run"),
    ({"inputs": _changed_inputs(lambda d: d.__setitem__("fold_manifest_sha256", "b" * 64))}, "fold_manifest_sha256"),
    ({"inputs": _changed_inputs(lambda d: d["files"]["train_rows"].__setitem__("sha256", "c" * 64))}, "inputs"),
    ({"inputs": _changed_inputs(lambda d: d["files"]["validation_select_rows"].__setitem__(
        "path", "padchest_gr/validation_select/other.parquet"))}, "inputs"),
    ({"heads_frozen": {"heads": HEADS, "sha256": "d" * 64}}, "heads_frozen_sha256"),
    ({"inputs": _changed_inputs(lambda d: d.__setitem__("heads", HEADS[:2])),
      "heads_frozen": {"heads": HEADS[:2], "sha256": FROZEN["sha256"]}}, "heads"),
    ({"code": {**CODE, "commit": "c" * 40}}, "code"),
    ({"inputs": _changed_inputs(lambda d: d["trunks"]["convnext_tiny_seed17"].__setitem__("sha256", "e" * 64))},
     "initialisation"),
])
@pytest.mark.parametrize("builder", [build_full_train_wave, build_crossfit_waves, build_sensitivity_wave])
def test_s07_and_s08_refuse_an_s06_selection_from_another_context(selection, builder, change, message):
    with pytest.raises(fit_spec.SpecError, match=message):
        _plan(builder, selection, **change)


def test_s07_refuses_another_recipe_or_configuration_than_s06(selection):
    finetune = copy.deepcopy(load_v4("finetune"))
    finetune["dataloader"]["num_workers"] = int(finetune["dataloader"]["num_workers"]) + 1
    with pytest.raises(fit_spec.SpecError, match="config_hashes, recipe"):
        _plan(build_full_train_wave, selection, finetune=finetune)


def test_the_1103_probe_is_refused(selection):
    # An untouched valid r1 selection, consumed by another run with other folds and another train table.
    doc = inputs_doc()
    doc["fold_manifest_sha256"] = "b" * 64
    doc["files"]["train_rows"]["sha256"] = "c" * 64
    with pytest.raises(fit_spec.SpecError, match="belongs to run"):
        build_full_train_wave(run_id="another-run", inputs=doc, selection=selection, code=CODE, heads_frozen=FROZEN)


def test_w2b_changes_only_the_initialiser_and_needs_the_pinned_s05b_trunks(selection):
    w2b = _plan(build_sensitivity_wave, selection)
    assert {s["init"]["key"] for s in w2b["specs"]} == {"convnext_tiny_seed23", "convnext_tiny_seed42"}
    assert all(s["lr_selection_sha256"] == selection["selection_sha256"] for s in w2b["specs"])
    w2 = _plan(build_full_train_wave, selection)
    assert {s["init"]["key"] for s in w2["specs"] if s["cell"] in CELL_IDS} == {"resnet50_seed17", "convnext_tiny_seed17"}
    with pytest.raises(fit_spec.SpecError, match="must be pinned"):
        _plan(build_sensitivity_wave, selection, models=MODELS)               # no verified S05b record yet
    other = copy.deepcopy(PINNED)
    other["chexpert_pretrained_init"]["convnext_tiny_seed42"]["sha256"] = "f" * 64
    with pytest.raises(fit_spec.SpecError, match="must be pinned|chexpert_pretrained_init"):
        _plan(build_sensitivity_wave, selection, models=other)               # pinned, but not the staged trunk
    assert selection["inits"]["convnext_tiny"]["key"] == "convnext_tiny_seed17"


def test_the_container_refuses_other_sources_than_the_planned_ones(tmp_path):
    from cxr_audit.train.finetune import run_fit_spec

    spec = build_lr_select_wave(run_id="r1", inputs=inputs_doc(), code=CODE, heads_frozen=FROZEN)["specs"][0]
    spec["code"]["source_sha256"] = "9" * 64
    with pytest.raises(PermissionError, match="not the ones the wave was planned with"):
        run_fit_spec(spec, canvases_dir=tmp_path, runs_dir=tmp_path, device="cpu", backend={"name": "modal"})
    assert not list(tmp_path.iterdir())                                      # refused before anything was read


# ----------------------------------------------------------------------------- review 1235: the executing checkout


def _clean(commit="a" * 40):
    return {"commit": commit, "dirty": False, "branch": "main"}


def _inspector(monkeypatch, states):
    """The frozen Git inspector, answering per inspected root; records which roots were inspected."""

    from cxr_audit.provenance import manifest

    calls = []

    def inspect(root=None):
        observed = Path(root if root is not None else repo_root()).resolve()
        calls.append(observed)
        return dict(states.get(observed, {"commit": "unknown", "dirty": "unknown", "branch": "unknown"}))
    monkeypatch.setattr(manifest, "git_state", inspect)
    return calls


@pytest.mark.parametrize(("executing", "configuration", "message"), [
    ("clean", "dirty", "configuration root"),          # a clean executing clone cannot use another clone's configs
    ("dirty", "clean", "must be clean"),               # the 1235 probe: a clean configuration root blesses nothing
    ("unknown", "clean", "must be clean"),
])
def test_production_planning_inspects_the_executing_checkout_not_the_configuration_root(
        monkeypatch, tmp_path, executing, configuration, message):
    root = fit_spec.executing_root()
    other = (tmp_path / "configuration-clone").resolve()
    other.mkdir()
    monkeypatch.setenv("CXR_AUDIT_REPO", str(other))
    state = {"clean": _clean(), "dirty": {**_clean(), "dirty": True}, "unknown": {}}
    calls = _inspector(monkeypatch, {root: state[executing], other: state[configuration]})
    with pytest.raises(fit_spec.SpecError, match=message):
        fit_spec.git_code_state(None)
    assert calls == [root]                                                   # only the executing checkout


def test_production_planning_accepts_only_a_clean_executing_checkout(monkeypatch):
    root = fit_spec.executing_root()
    monkeypatch.delenv("CXR_AUDIT_REPO", raising=False)
    calls = _inspector(monkeypatch, {root: _clean()})
    state = fit_spec.git_code_state(None)
    assert state == {**_clean(), "source_sha256": fit_spec.package_source_sha256()} and calls == [root]
    _inspector(monkeypatch, {root: {**_clean(), "dirty": True}})
    with pytest.raises(fit_spec.SpecError, match="must be clean"):
        fit_spec.git_code_state(None)


def test_publication_rechecks_the_executing_commit_and_sources(monkeypatch, tmp_path):
    root = fit_spec.executing_root()
    monkeypatch.delenv("CXR_AUDIT_REPO", raising=False)
    states = {root: _clean()}
    _inspector(monkeypatch, states)
    planned = fit_spec.executing_code_state()
    payload = build_lr_select_wave(run_id="r1", inputs=inputs_doc(), code=CODE, heads_frozen=FROZEN)
    payload["planning"]["synthetic_overrides"] = []          # as a production plan of this checkout would carry
    payload["code"] = planned
    for spec in payload["specs"]:
        spec["code"] = planned
    target = tmp_path / "wave.json"
    states[root] = _clean("b" * 40)                                          # a commit during planning
    with pytest.raises(fit_spec.SpecError, match="changed while the wave was planned"):
        fit_spec.write_wave(payload, target)
    states[root] = {**_clean(), "dirty": True}                               # an edit during planning
    with pytest.raises(fit_spec.SpecError, match="must be clean"):
        fit_spec.write_wave(payload, target)
    states[root] = _clean()
    real = fit_spec.package_source_sha256
    monkeypatch.setattr(fit_spec, "package_source_sha256", lambda: "9" * 64)  # other sources loaded meanwhile
    with pytest.raises(fit_spec.SpecError, match="changed while the wave was planned"):
        fit_spec.write_wave(payload, target)
    monkeypatch.setattr(fit_spec, "package_source_sha256", real)
    assert not target.exists()
    fit_spec.write_wave(payload, target)
    assert json.loads(target.read_text(encoding="utf-8"))["code"] == planned


def test_a_plan_with_synthetic_overrides_is_never_published(tmp_path, selection):
    payload = build_lr_select_wave(run_id="r1", inputs=inputs_doc(), code=CODE, heads_frozen=FROZEN)
    assert payload["planning"]["synthetic_overrides"] == ["code", "heads_frozen"]
    with pytest.raises(fit_spec.SpecError, match="synthetic overrides"):
        fit_spec.write_wave(payload, tmp_path / "w1.json")
    w2b = _plan(build_sensitivity_wave, selection)                           # a caller-supplied W2b pin
    assert "models" in w2b["planning"]["synthetic_overrides"]
    with pytest.raises(fit_spec.SpecError, match="synthetic overrides"):
        fit_spec.write_wave(w2b, tmp_path / "w2b.json")
    ctx = fit_spec.PlanContext(inputs_doc(), code=CODE, heads_frozen=FROZEN, allow_dirty=True)
    assert ctx.synthetic_overrides == ["allow_dirty", "code", "heads_frozen"]
    assert not list(tmp_path.iterdir())
