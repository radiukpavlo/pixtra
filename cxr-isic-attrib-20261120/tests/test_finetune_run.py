"""Synthetic controls for the fine-tuning fit (S06-S08): determinism, bit-exact resume, checkpoint fallback, early
stopping, the Freeze 1 seal, cross-fit row exclusion, the partition firewall, retention and the canvas cache.

Tiny synthetic 32-pixel canvases and a test-size cell (``test_overrides``), CPU only, ``tmp_path`` only. These are
algorithm controls, never cohort results.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch import nn

from cxr_audit import config
from cxr_audit.models.factory import ALL_CELLS, AuditCell
from cxr_audit.models.heads import GAPHead, GridBottleneckHead
from cxr_audit.provenance import gating
from cxr_audit.provenance.hashing import hash_ids, sha256_file
from cxr_audit.train import checkpoint, finetune_data, finetune_loop, fit_spec
from cxr_audit.train.checkpoint import list_checkpoints, verify_checkpoint
from cxr_audit.train.finetune import build_fit_model, run_fit_spec
from cxr_audit.train.finetune_data import (
    CANVAS_SCHEMA,
    FitDataError,
    clear_canvas_cache,
)
from cxr_audit.train.finetune_loop import (
    BEST_WEIGHTS,
    CHECKPOINT_DIR,
    EarlyStopping,
    state_sha256,
)
from cxr_audit.train.fit_spec import INPUTS_SCHEMA, PlanContext

CANVAS = 32
HEADS = ["Y_pcgr_core", "Y_aux_effusion", "Y_aux_cardiomegaly"]
CODE = {"commit": "b" * 40, "dirty": False, "branch": "test"}
SEED = 20260924   # configs/study_v3.yaml seeds.synthetic_controls


REAL_FOLD_ACCEPTANCE = finetune_data.verify_fold_acceptance
REAL_LOAD_V4 = config.load_v4
# The freeze commit pins the four real S05 trunks (C2). These fits stage a synthetic trunk, so planning and the
# container-side spec check read the pre-pin models config: every chexpert_pretrained_init field unset.
PRE_PIN_MODELS = REAL_LOAD_V4("models")
for _entry in PRE_PIN_MODELS["chexpert_pretrained_init"].values():
    _entry.update(dict.fromkeys(_entry))


@pytest.fixture(autouse=True)
def pre_pin_models(monkeypatch):
    def load_v4(name, *args):
        return copy.deepcopy(PRE_PIN_MODELS) if name == "models" else REAL_LOAD_V4(name, *args)
    monkeypatch.setattr(fit_spec, "load_v4", load_v4)          # planning (PlanContext)
    monkeypatch.setattr(config, "load_v4", load_v4)            # run_fit_spec imports it at call time


@pytest.fixture(autouse=True)
def synthetic_fold_receipt(monkeypatch):
    """Stands in for the S03 acceptance receipt, whose schema is not published yet (request 1200 item 1): these
    synthetic fits need accepted folds. Production refuses every descriptor until the receipt verifier exists
    (test_no_fold_status_word_is_accepted_until_the_s03_receipt_exists)."""

    monkeypatch.setattr(finetune_data, "verify_fold_acceptance", lambda root, **_: None)


class Preempted(BaseException):
    """Stands in for a preemption or power cut right after a checkpoint was committed."""


def tiny_trunk() -> nn.Module:
    # 32 -> 16 pixels, as the real trunks map 512 -> 16; dropout makes the RNG state matter for resume.
    return nn.Sequential(nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.Dropout(0.2))


def tiny_cell(cell_id: str, n_heads: int) -> AuditCell:
    spec = ALL_CELLS[cell_id]
    head = GridBottleneckHead(8, n_heads) if spec.bottleneck == "grid" else GAPHead(8, n_heads)
    return AuditCell(dataclasses.replace(spec, a_dim=head.a_dim), tiny_trunk(), head)


OVERRIDES = {"canvas": CANVAS, "model_factory": tiny_cell, "num_workers": 0}


def _key(prefix: str, i: int) -> str:
    return hashlib.sha256(f"{prefix}-{i}".encode()).hexdigest()


FOLD = hashlib.sha256(b"synthetic accepted S01 fold manifest").hexdigest()
FROZEN = {"heads": HEADS, "sha256": hashlib.sha256(b"synthetic heads.frozen.yaml").hexdigest()}
# The canonical transfer types of stream 1's cloud.staging.canonical_transfer_parquet (S03 contract; request 1336).
COLUMN_TYPES = {"upload_key": pa.string(), "partition": pa.string(), "shard": pa.int64(), "offset": pa.int64(),
                "shape": pa.list_(pa.int32(), 2), "dtype": pa.string(), "outer_fold": pa.int64(),
                "labels": pa.list_(pa.int8()), "label_mask": pa.list_(pa.int8())}


def _ref(root, rel):
    return {"path": rel, "sha256": sha256_file(root / rel)}


def _put(root, folder, suffix, write):
    """Write a file, then move it to its content address ``folder/<sha256><suffix>`` as S03 stages it."""

    tmp = root / f".staging{suffix}"
    write(tmp)
    digest = sha256_file(tmp)
    (root / folder).mkdir(parents=True, exist_ok=True)
    tmp.replace(root / folder / f"{digest}{suffix}")
    return {"path": f"{folder}/{digest}{suffix}", "sha256": digest}


def _table(columns, types=None):
    """Non-nullable columns in the given order, as the canonical encoder writes them."""

    kinds = {**COLUMN_TYPES, **(types or {})}
    arrays = {k: pa.array(v, type=kinds.get(k)) for k, v in columns.items()}
    return pa.Table.from_arrays(list(arrays.values()),
                                schema=pa.schema([pa.field(k, a.type, nullable=False) for k, a in arrays.items()]))


def build_synthetic(root, *, n_train=40, n_val=16, mutate_train=None, mutate_manifest=None, marker=True,
                    hooks=None):
    """Synthetic canvas store in the S03 reader-contract layout; returns the inputs document. ``hooks`` tamper with
    one producer output for the negative contract tests: ``arrays``, ``shard_bytes``, ``train_types``,
    ``train_table``, ``val_rows``, ``val_labels`` and ``encode`` (the descriptor bytes)."""

    hooks = hooks or {}
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    arrays = {"train": rng.random((n_train, CANVAS, CANVAS), dtype=np.float32),
              "validation_select": rng.random((n_val, CANVAS, CANVAS), dtype=np.float32)}
    if "arrays" in hooks:
        hooks["arrays"](arrays)
    shards = []
    for partition, x in arrays.items():
        def write(path, x=x, partition=partition):
            buffer = io.BytesIO()
            np.save(buffer, x)
            data = buffer.getvalue()
            path.write_bytes(hooks["shard_bytes"](data) if "shard_bytes" in hooks and partition == "train" else data)
        ref = _put(root, f"padchest_gr/{partition}", ".npy", write)
        shards.append({"path": ref["path"], "partition": partition, "n": len(x),
                       "bytes": (root / ref["path"]).stat().st_size, "sha256": ref["sha256"]})
    # The descriptor exactly as stream 1's S03 generates it (cxr_audit.cloud.staging._canvas_descriptor).
    manifest = {"schema": CANVAS_SCHEMA, "dataset": "padchest_gr", "canvas": CANVAS, "dtype": "float32",
                "heads": HEADS, "shards": shards, "fold_manifest_sha256": FOLD,
                "fold_status": "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON"}
    if mutate_manifest:
        mutate_manifest(manifest)
    encode = hooks.get("encode", lambda doc: (json.dumps(doc, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    manifest_ref = _put(root, "padchest_gr/manifests", ".json", lambda path: path.write_bytes(encode(manifest)))

    def labels(x):
        core = (x.mean(axis=(1, 2)) > np.median(x.mean(axis=(1, 2)))).astype(int)   # learnable from intensity
        aux = rng.integers(0, 2, size=(len(x), len(HEADS) - 1))
        mask = rng.random((len(x), len(HEADS))) > 0.15
        mask[:, 0] = True
        values = np.column_stack([core, aux]) * mask                               # masked entries are 0
        return values.astype(int).tolist(), mask.astype(int).tolist()

    t_labels, t_mask = labels(arrays["train"])
    train = {"upload_key": [_key("t", i) for i in range(n_train)], "partition": ["train"] * n_train,
             "shard": [0] * n_train, "offset": list(range(n_train)), "shape": [[CANVAS, CANVAS]] * n_train,
             "dtype": ["float32"] * n_train, "outer_fold": [i % 5 for i in range(n_train)],
             "labels": t_labels, "label_mask": t_mask}
    if mutate_train:
        mutate_train(train)
    train_table = _table(train, hooks.get("train_types"))
    if "train_table" in hooks:
        train_table = hooks["train_table"](train_table)
    train_ref = _put(root, "padchest_gr/train", ".parquet", lambda path: pq.write_table(train_table, path))
    v_labels, v_mask = labels(arrays["validation_select"])
    v_keys = [_key("v", i) for i in range(n_val)]
    val_rows = {"upload_key": v_keys, "partition": ["validation_select"] * n_val, "shard": [1] * n_val,
                "offset": list(range(n_val)), "shape": [[CANVAS, CANVAS]] * n_val, "dtype": ["float32"] * n_val}
    val_labels = {"upload_key": v_keys, "partition": ["validation_select"] * n_val, "labels": v_labels,
                  "label_mask": v_mask}
    for name, columns in (("val_rows", val_rows), ("val_labels", val_labels)):
        if name in hooks:
            hooks[name](columns)
    rows_ref = _put(root, "padchest_gr/validation_select", ".parquet", lambda path: pq.write_table(_table(val_rows), path))
    labels_ref = _put(root, "padchest_gr/validation_select", ".parquet",
                      lambda path: pq.write_table(_table(val_labels), path))
    if marker:
        gating.write_marker(root / "markers", gating.ProtocolTagMarker(
            tag="protocol-v4.0.0", tag_commit="c" * 40, osf_registration_id="osf-synthetic"))
    torch.manual_seed(0)
    trunk = root / "pretrained_trunks" / "convnext_tiny_seed17" / "trunk.pt"
    trunk.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema": "cxr_audit.pretrained_trunk/1", "backbone": "convnext_tiny", "trunk": tiny_trunk().state_dict(),
                "pre_head_norm": None, "execution_form": None, "identity": {"synthetic": True}}, trunk)
    marker_ref = ({"path": "markers/PROTOCOL_TAG.json", "sha256": sha256_file(root / "markers" / "PROTOCOL_TAG.json")}
                  if marker else {"path": "markers/PROTOCOL_TAG.json", "sha256": "0" * 64})
    return {"schema": INPUTS_SCHEMA,
            "files": {"canvas_manifest": manifest_ref, "train_rows": train_ref, "validation_select_rows": rows_ref,
                      "validation_select_labels": labels_ref, "protocol_tag": marker_ref},
            "trunks": {"convnext_tiny_seed17": _ref(root, "pretrained_trunks/convnext_tiny_seed17/trunk.pt")},
            "imagenet": {}, "heads": HEADS, "fold_manifest_sha256": FOLD,
            "microbatch": {"convnext_tiny": 8, "resnet50": 8}}


def make_spec(inputs, *, stage="S06", role="lr_select", cell="cnxt_grid", seed=17, fold=None, lr=1.0e-4,
              run_id="synthetic-run"):
    ctx = PlanContext(inputs, code=CODE, heads_frozen=FROZEN)
    fit = f"{stage}-{cell}-s{seed}" + (f"-f{fold}" if fold is not None else "") + f"-lr{lr:.0e}"
    selection = "e" * 64 if stage in ("S07", "S08") else None          # a synthetic S06 selection hash
    return ctx.spec(run_id=run_id, stage=stage, role=role, platform="workstation", cell=cell, seed=seed, fold=fold,
                    learning_rate=lr, pretrain_seed=17, fit_id=fit, lr_selection_sha256=selection)


def run(spec, root, runs, *, on_checkpoint=None, overrides=OVERRIDES):
    return run_fit_spec(spec, canvases_dir=root, runs_dir=runs, device="cpu", backend={"name": "workstation"},
                        on_checkpoint=on_checkpoint, test_overrides=overrides)


def interrupt_after(n):
    calls = {"n": 0}

    def hook():
        calls["n"] += 1
        if calls["n"] == n:
            raise Preempted
    return hook


def same_trajectory(a, b):
    keys = ("train_loss_mean", "validation_select_core_ap", "validation_select_loss", "order_sha256",
            "validation_select_core_logits_sha256", "improved")
    assert [[h[k] for k in keys] for h in a["metrics"]["history"]] == [[h[k] for k in keys] for h in b["metrics"]["history"]]
    assert a["outputs"]["selected_state"] == b["outputs"]["selected_state"]
    assert a["selected_epoch"] == b["selected_epoch"] and a["epochs_run"] == b["epochs_run"]


@pytest.fixture()
def store(tmp_path):
    clear_canvas_cache()
    root = tmp_path / "canvases"
    return root, build_synthetic(root)


def test_two_identical_runs_give_identical_state_hashes(store, tmp_path):
    root, inputs = store
    spec = make_spec(inputs)
    a = run(spec, root, tmp_path / "runs_a")
    b = run(spec, root, tmp_path / "runs_b")
    assert a["status"] == b["status"] == "completed"
    same_trajectory(a, b)
    loaded = torch.load(tmp_path / "runs_a" / spec["run_id"] / spec["fit_id"] / BEST_WEIGHTS, weights_only=True)
    assert state_sha256(loaded) == a["outputs"]["selected_state"]


def test_interrupted_and_resumed_fit_equals_the_uninterrupted_one(store, tmp_path):
    root, inputs = store
    spec = make_spec(inputs)
    reference = run(spec, root, tmp_path / "ref")
    with pytest.raises(Preempted):
        run(spec, root, tmp_path / "cut", on_checkpoint=interrupt_after(3))
    record = json.loads((tmp_path / "cut" / spec["run_id"] / spec["fit_id"] / "fit_record.json").read_text())
    assert record["status"] == "started" and record["epochs_run"] == 3
    resumed = run(spec, root, tmp_path / "cut")
    same_trajectory(reference, resumed)
    assert resumed["resume"]["attempts"] == 2 and resumed["resume"]["resumes"] == 1
    assert resumed["resume"]["log"][0]["checkpoint"]["which"] == "newest"
    assert resumed["resume"]["log"][0]["resumed_after_epoch"] == 3


def test_a_twice_preempted_fit_keeps_every_checkpoint_load(store, tmp_path):
    root, inputs = store
    spec = make_spec(inputs)
    reference = run(spec, root, tmp_path / "ref")
    record_path = tmp_path / "cut" / spec["run_id"] / spec["fit_id"] / "fit_record.json"
    with pytest.raises(Preempted):
        run(spec, root, tmp_path / "cut", on_checkpoint=interrupt_after(1))
    with pytest.raises(Preempted):
        run(spec, root, tmp_path / "cut", on_checkpoint=interrupt_after(2))      # after the resume publication and
                                                                                  # one more epoch
    second = json.loads(record_path.read_text())
    assert second["status"] == "started" and second["epochs_run"] == 2
    assert second["resume"]["attempts"] == 2 and second["resume"]["resumes"] == 1
    assert [e["resumed_after_epoch"] for e in second["resume"]["log"]] == [1]
    resumed = run(spec, root, tmp_path / "cut")
    same_trajectory(reference, resumed)
    assert resumed["resume"]["attempts"] == 3 and resumed["resume"]["resumes"] == 2
    assert [e["resumed_after_epoch"] for e in resumed["resume"]["log"]] == [1, 2]
    assert resumed["resume"]["log"][0] == second["resume"]["log"][0]


def test_a_checkpoint_load_is_recorded_before_the_first_resumed_step(store, tmp_path, monkeypatch):
    root, inputs = store
    spec = make_spec(inputs)
    record_path = tmp_path / "cut" / spec["run_id"] / spec["fit_id"] / "fit_record.json"
    with pytest.raises(Preempted):
        run(spec, root, tmp_path / "cut", on_checkpoint=interrupt_after(1))

    def preempt(*args, **kwargs):
        raise Preempted
    with monkeypatch.context() as patch, pytest.raises(Preempted):
        patch.setattr(finetune_loop, "optimizer_step", preempt)
        run(spec, root, tmp_path / "cut")
    record = json.loads(record_path.read_text())
    assert record["status"] == "started" and record["epochs_run"] == 1
    assert record["resume"]["resumes"] == 1 and record["resume"]["log"][0]["checkpoint"]["which"] == "newest"
    assert record["outputs"]["last_checkpoint"] == record["resume"]["log"][0]["checkpoint"]["sha256"]


def test_a_checkpoint_load_is_explicitly_published_before_the_first_resumed_step(store, tmp_path, monkeypatch):
    """Review 2300 item 1, classifier follow-up: the explicit publication callback (runs_volume.commit on Modal)
    already has the load event at the first resumed optimizer step."""

    root, inputs = store
    spec = make_spec(inputs)
    record_path = tmp_path / "cut" / spec["run_id"] / spec["fit_id"] / "fit_record.json"
    with pytest.raises(Preempted):
        run(spec, root, tmp_path / "cut", on_checkpoint=interrupt_after(1))
    published = []

    def preempt(*args, **kwargs):
        raise Preempted
    with monkeypatch.context() as patch, pytest.raises(Preempted):
        patch.setattr(finetune_loop, "optimizer_step", preempt)
        run(spec, root, tmp_path / "cut", on_checkpoint=lambda: published.append(json.loads(record_path.read_text())))
    assert len(published) == 1 and published[0]["epochs_run"] == 1
    assert published[0]["resume"]["resumes"] == 1 and published[0]["resume"]["log"][0]["resumed_after_epoch"] == 1


def test_a_failed_successor_write_keeps_the_verified_predecessor_and_resumes_from_it(store, tmp_path, monkeypatch):
    root, inputs = store
    spec = make_spec(inputs)
    reference = run(spec, root, tmp_path / "ref")
    folder = tmp_path / "cut" / spec["run_id"] / spec["fit_id"] / CHECKPOINT_DIR
    original = checkpoint._write_text_durable

    def cut_at_third_sidecar(path, text):
        if path.name == "ckpt-0000003.pt.sha256":
            raise Preempted                     # the successor is renamed but its sidecar was never written
        original(path, text)
    monkeypatch.setattr(checkpoint, "_write_text_durable", cut_at_third_sidecar)
    with pytest.raises(Preempted):
        run(spec, root, tmp_path / "cut")
    monkeypatch.setattr(checkpoint, "_write_text_durable", original)       # keeps the synthetic receipt patch
    (step3, successor), (step2, predecessor) = list_checkpoints(folder)
    assert (step3, step2) == (3, 2) and verify_checkpoint(successor) is None and verify_checkpoint(predecessor)
    resumed = run(spec, root, tmp_path / "cut")
    same_trajectory(reference, resumed)
    event = resumed["resume"]["log"][0]
    assert event["checkpoint"]["which"] == "previous" and event["checkpoint"]["rejected"] == [successor.name]
    assert event["resumed_after_epoch"] == 2


def test_a_corrupt_single_checkpoint_refuses_a_silent_restart(store, tmp_path):
    root, inputs = store
    spec = make_spec(inputs)
    with pytest.raises(Preempted):
        run(spec, root, tmp_path / "cut", on_checkpoint=interrupt_after(4))
    folder = tmp_path / "cut" / spec["run_id"] / spec["fit_id"] / CHECKPOINT_DIR
    ((step, newest),) = list_checkpoints(folder)                 # one durable checkpoint: no older fallback
    assert step == 4
    with open(newest, "ab") as fh:
        fh.write(b"torn write")
    with pytest.raises(PermissionError, match="none verifies"):
        run(spec, root, tmp_path / "cut")


def test_a_stop_between_better_weights_and_their_checkpoint_redoes_that_epoch(store, tmp_path, monkeypatch):
    root, inputs = store
    spec = make_spec(inputs)
    original_update = finetune_loop.EarlyStopping.update

    def update(self, epoch, value):
        if epoch <= 3:                      # the synthetic AP saturates at once: make epochs 2 and 3 improve too
            self.best, self.best_epoch, self.bad_epochs = float(value), int(epoch), 0
            return True
        return original_update(self, epoch, value)
    monkeypatch.setattr(finetune_loop.EarlyStopping, "update", update)
    reference = run(spec, root, tmp_path / "ref")
    epoch = 2
    assert [h["improved"] for h in reference["metrics"]["history"][:3]] == [True, True, True]
    fit_dir = tmp_path / "cut" / spec["run_id"] / spec["fit_id"]
    original = finetune_loop.save_checkpoint

    def stop_before_checkpoint(folder, step, state, **kwargs):
        if step == epoch:
            raise Preempted                     # best_weights.pt already holds this epoch; its checkpoint does not
        return original(folder, step, state, **kwargs)
    with monkeypatch.context() as patch, pytest.raises(Preempted):
        patch.setattr(finetune_loop, "save_checkpoint", stop_before_checkpoint)
        run(spec, root, tmp_path / "cut")
    record = json.loads((fit_dir / "fit_record.json").read_text())
    ahead = verify_checkpoint(fit_dir / BEST_WEIGHTS)
    assert record["epochs_run"] == epoch - 1 and ahead is not None
    assert ahead != record["metrics"]["best"]["sha256"]               # the weights file is ahead of the record
    resumed = run(spec, root, tmp_path / "cut")
    same_trajectory(reference, resumed)
    event = resumed["resume"]["log"][0]
    assert event["best_weights_ahead_of_checkpoint"] is True and event["resumed_after_epoch"] == epoch - 1
    assert verify_checkpoint(fit_dir / BEST_WEIGHTS) == resumed["outputs"]["selected_weights"]


def test_one_full_checkpoint_exists_and_completion_keeps_weights_sidecar_and_record(store, tmp_path):
    root, inputs = store
    spec = make_spec(inputs)
    fit_dir = tmp_path / "runs" / spec["run_id"] / spec["fit_id"]
    seen = []

    def inspect():
        if not (fit_dir / CHECKPOINT_DIR).exists():          # the commit after completion: resume state is gone
            seen.append("final")
            return
        names = os.listdir(fit_dir / CHECKPOINT_DIR)
        full = [n for n in names if n.startswith("ckpt-") and n.endswith(".pt")]
        assert len(full) == 1 and not [n for n in names if n.endswith(".tmp")]
        assert verify_checkpoint(fit_dir / BEST_WEIGHTS) is not None
        assert {p.name for p in fit_dir.iterdir()} <= {CHECKPOINT_DIR, BEST_WEIGHTS, BEST_WEIGHTS + ".sha256",
                                                      "fit_record.json"}
        seen.append(len(full))

    record = run(spec, root, tmp_path / "runs", on_checkpoint=inspect)
    assert seen[-1] == "final" and set(seen[:-1]) == {1} and len(seen) == record["epochs_run"] + 1
    assert sorted(os.listdir(fit_dir)) == sorted([BEST_WEIGHTS, BEST_WEIGHTS + ".sha256", "fit_record.json"])
    assert verify_checkpoint(fit_dir / BEST_WEIGHTS) == record["outputs"]["selected_weights"]
    weights = torch.load(fit_dir / BEST_WEIGHTS, weights_only=True)
    assert set(weights) == set(tiny_cell("cnxt_grid", len(HEADS)).state_dict())      # model state_dict only
    # A rerun of a completed fit returns its record unchanged and trains nothing.
    again = run(spec, root, tmp_path / "runs")
    assert again == record and sorted(os.listdir(fit_dir)) == sorted(record_files())


def record_files():
    return [BEST_WEIGHTS, BEST_WEIGHTS + ".sha256", "fit_record.json"]


def test_canvases_are_verified_once_per_process(store, tmp_path):
    root, inputs = store
    run(make_spec(inputs, lr=1.0e-4), root, tmp_path / "runs")
    assert finetune_data.CANVAS_CACHE_STATS == {"loads": 1, "hits": 0}
    run(make_spec(inputs, lr=3.0e-4), root, tmp_path / "runs")
    assert finetune_data.CANVAS_CACHE_STATS == {"loads": 1, "hits": 1}
    assert not list((tmp_path / "runs").rglob("*.npy"))                       # no data copied into runs_dir


def test_fit_record_fields(store, tmp_path):
    root, inputs = store
    spec = make_spec(inputs)
    record = run(spec, root, tmp_path / "runs")
    assert record["schema"] == "cxr_audit.fit_record/1" and record["status"] == "completed"
    assert (record["fit_id"], record["stage"], record["role"], record["backend"]) == (spec["fit_id"], "S06", "lr_select",
                                                                                    "workstation")
    assert record["run_id"] == spec["run_id"] and record["spec"] == spec and record["learning_rate"] == 1.0e-4
    assert set(record["inputs"]) == {"canvas_manifest", "canvas_shards", "train_rows", "validation_select_rows",
                                     "validation_select_labels", "protocol_tag", "init_weights", "spec",
                                     "fold_manifest", "heads_frozen"}
    assert record["inputs"]["fold_manifest"] == FOLD and record["inputs"]["heads_frozen"] == FROZEN["sha256"]
    assert set(record["outputs"]) == {"selected_weights", "selected_state"}
    assert record["git"]["commit"] == CODE["commit"] and len(record["git"]["code_sha256"]) == 64
    flags = record["numeric_environment"]["flags"]
    assert flags["deterministic_algorithms"] is True and flags["cudnn_benchmark"] is False
    assert flags["cuda_matmul_allow_tf32"] is False and flags["float32_matmul_precision"] == "highest"
    assert record["numeric_environment"]["flags_at_end"]["deterministic_algorithms"] is True
    metrics = record["metrics"]
    assert len(metrics["history"]) == record["epochs_run"] == len(metrics["selection_trace"])
    assert record["selected_epoch"] == metrics["best"]["epoch"]
    assert metrics["best"]["validation_select_core_ap"] == max(metrics["selection_trace"][: record["selected_epoch"]])
    assert metrics["selection"]["stopped_by"] in ("early_stopping", "max_epochs")
    assert metrics["n_train_rows"] == 40 and metrics["n_validation_select_rows"] == 16
    assert "cross_hardware" not in metrics                                        # the bridge was dropped
    assert metrics["partitions_read"] == ["train", "validation_select"]
    text = json.dumps(record)
    assert not any(_key(p, i) in text for p in ("t", "v") for i in range(40))    # no row keys in the record


def test_early_stopping_patience_and_min_delta():
    stop = EarlyStopping(patience=3, min_delta=1e-4)
    assert stop.update(1, 0.50) and stop.best_epoch == 1
    assert not stop.update(2, 0.50005)          # below min_delta: no improvement
    assert stop.update(3, 0.5002) and stop.bad_epochs == 0
    assert not stop.update(4, 0.40) and not stop.update(5, 0.5003) and not stop.should_stop
    assert not stop.update(6, 0.5) and stop.should_stop and stop.best_epoch == 3
    assert EarlyStopping.from_dict(stop.to_dict()).to_dict() == stop.to_dict()
    with pytest.raises(ValueError):
        stop.update(7, float("nan"))


def test_the_fit_stops_after_patience_epochs_without_improvement(store, tmp_path):
    root, inputs = store
    record = run(make_spec(inputs), root, tmp_path / "runs")
    trace, best = record["metrics"]["selection_trace"], record["selected_epoch"]
    if record["metrics"]["selection"]["stopped_by"] == "early_stopping":
        assert len(trace) == best + 8
        assert all(ap <= trace[best - 1] + 1e-4 for ap in trace[best:])
    else:
        assert len(trace) == 40


def test_seal_refuses_without_a_verified_protocol_tag(store, tmp_path):
    root, inputs = store
    spec = make_spec(inputs)
    marker = root / "markers" / "PROTOCOL_TAG.json"
    good = marker.read_bytes()
    marker.unlink()
    with pytest.raises(gating.MarkerMissing):
        run(spec, root, tmp_path / "runs")
    assert not (tmp_path / "runs").exists()                                    # refused before anything was written
    marker.write_text(json.dumps({"marker": "PROTOCOL_TAG.json", "tag": "protocol-v3.0.0"}), encoding="utf-8")
    with pytest.raises(gating.MarkerInvalid):
        run(spec, root, tmp_path / "runs")
    marker.unlink()
    gating.write_marker(root / "markers", gating.ProtocolTagMarker(tag="protocol-v4.0.0", tag_commit="d" * 40,
                                                                    osf_registration_id="osf-other"))
    with pytest.raises(gating.PartitionAccessError, match="differs"):
        run(spec, root, tmp_path / "runs")
    marker.write_bytes(good)
    assert run(spec, root, tmp_path / "runs")["status"] == "completed"


def test_crossfit_fold_fit_trains_only_outside_its_held_out_fold(store, tmp_path):
    root, inputs = store
    spec = make_spec(inputs, stage="S08", role="crossfit", seed=23, fold=2)
    record = run(spec, root, tmp_path / "runs")
    metrics = record["metrics"]
    assert metrics["excluded_fold"] == 2 and metrics["n_excluded_fold_rows"] == 8 and metrics["n_train_rows"] == 32
    kept = sorted(_key("t", i) for i in range(40) if i % 5 != 2)
    assert metrics["train_rows_sha256"] == hash_ids(kept)
    assert all(h["train_images"] == 32 for h in metrics["history"])
    data = finetune_data.load_fit_data(spec, root, canvas=CANVAS, n_folds=5, marker_root=root / "markers")
    assert (data.train.fold[data.rows] != 2).all() and len(data.rows) == 32


@pytest.mark.parametrize("case", ["gate_row", "test_shard", "shared_key"])
def test_partition_firewall_refuses_sealed_rows(tmp_path, case):
    clear_canvas_cache()
    root = tmp_path / "canvases"
    if case == "gate_row":
        inputs = build_synthetic(root, mutate_train=lambda t: t["partition"].__setitem__(3, "validation_gate"))
    elif case == "test_shard":
        inputs = build_synthetic(root, mutate_manifest=lambda m: m["shards"][0].__setitem__("partition", "test"))
    else:
        inputs = build_synthetic(root, mutate_train=lambda t: t["upload_key"].__setitem__(0, _key("v", 0)))
    with pytest.raises(FitDataError):
        run(make_spec(inputs), root, tmp_path / "runs")


def test_a_changed_spec_cannot_take_over_an_existing_fit(store, tmp_path):
    root, inputs = store
    spec = make_spec(inputs)
    with pytest.raises(Preempted):
        run(spec, root, tmp_path / "runs", on_checkpoint=interrupt_after(2))
    changed = dict(spec, microbatch=16, accumulation=2)
    with pytest.raises(PermissionError, match="another spec"):
        run(changed, root, tmp_path / "runs")


def test_overrides_are_refused_on_a_cloud_backend(store, tmp_path):
    root, inputs = store
    spec = PlanContext(inputs, code=CODE, heads_frozen=FROZEN).spec(run_id="r", stage="S06", role="lr_select", platform="modal",
                                               cell="cnxt_grid", seed=17, fold=None, learning_rate=1.0e-4,
                                               pretrain_seed=17, fit_id="S06-cnxt_grid-s17-lr1e-04")
    with pytest.raises(PermissionError, match="synthetic workstation tests only"):
        run_fit_spec(spec, canvases_dir=root, runs_dir=tmp_path / "runs", device="cpu", backend={"name": "modal"},
                     test_overrides=OVERRIDES)
    with pytest.raises(PermissionError, match="cannot run on backend"):
        run(spec, root, tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_worker_processes_give_the_same_fit(store, tmp_path):
    root, inputs = store
    spec = make_spec(inputs)
    a = run(spec, root, tmp_path / "w0")
    b = run(spec, root, tmp_path / "w1", overrides={**OVERRIDES, "num_workers": 1})
    same_trajectory(a, b)


def test_real_gap_cell_loads_the_trunk_and_its_layernorm(tmp_path):
    from cxr_audit.config import load_v4
    from cxr_audit.models.factory import build_cell

    models = load_v4("models")
    torch.manual_seed(1)
    source = build_cell("cnxt_gap", 3, None, execution_form=None)
    payload = {"schema": "cxr_audit.pretrained_trunk/1", "backbone": "convnext_tiny",
               "trunk": source.trunk.state_dict(), "pre_head_norm": source.head.norm.state_dict(),
               "execution_form": None}
    torch.save(payload, tmp_path / "trunk.pt")
    item = {"cell": "cnxt_gap", "backbone": "convnext_tiny", "heads": HEADS,
            "init": {"kind": "chexpert_trunk", "path": "trunk.pt", "sha256": sha256_file(tmp_path / "trunk.pt")}}
    torch.manual_seed(2)
    model = build_fit_model(item, tmp_path, models)
    for key, value in source.trunk.state_dict().items():
        assert torch.equal(model.trunk.state_dict()[key], value)
    assert torch.equal(model.head.norm.weight, source.head.norm.weight)
    torch.save({**payload, "execution_form": "subsample_then_conv1x1_stride1"}, tmp_path / "trunk.pt")
    with pytest.raises(PermissionError, match="execution form"):
        build_fit_model({**item, "init": {**item["init"], "sha256": sha256_file(tmp_path / "trunk.pt")}}, tmp_path, models)
    with pytest.raises(RuntimeError):                                        # WeightsHashMismatch
        build_fit_model(item, tmp_path, models)


def _with_comment_in_npy_header(data):
    offset = data.index(b"\n") + 1                       # the header ends with the first newline
    header = data[:offset]
    assert header[-2:-1] == b" "                          # a canonical padding space before the newline
    return header[:-2] + b"#\n" + data[offset:]          # same length: numpy still parses it


def _shift(columns, key, index, value):
    columns[key][index] = value


@pytest.mark.parametrize(("case", "kwargs", "message"), [
    ("other folds", {"mutate_manifest": lambda m: m.__setitem__("fold_manifest_sha256", "f" * 64)},
     "fold manifest differs"),
    ("extra descriptor key", {"mutate_manifest": lambda m: m.__setitem__("note", "x")}, "exactly the descriptor keys"),
    ("non-canonical descriptor", {"hooks": {"encode": lambda d: json.dumps(d).encode()}}, "canonical S03 encoding"),
    ("shard not content-addressed", {"mutate_manifest": lambda m: m["shards"][0].__setitem__(
        "path", "shards/train.npy")}, "content-addressed|not found"),
    ("extra shard key", {"mutate_manifest": lambda m: m["shards"][0].__setitem__("source", "x")}, "exactly the keys"),
    ("bytes after the array", {"hooks": {"shard_bytes": lambda b: b + b"\0" * 16}}, "byte count|extra bytes"),
    ("comment in the NPY header", {"hooks": {"shard_bytes": _with_comment_in_npy_header}}, "canonical 1.0 header"),
    ("values above 1", {"hooks": {"arrays": lambda a: a["train"].__setitem__((0, 0, 0), 1.5)}}, "within \\[0, 1\\]"),
    ("boolean labels", {"mutate_train": lambda t: t.__setitem__("labels", [[bool(v) for v in r] for r in t["labels"]]),
                        "hooks": {"train_types": {"labels": pa.list_(pa.bool_())}}}, "list<int8>"),
    ("null masked label", {"mutate_train": lambda t: t["labels"].__setitem__(0, [1, None, 0])}, "binary integers"),
    ("masked label not 0", {"mutate_train": lambda t: (t["labels"].__setitem__(0, [1, 1, 1]),
                                                       t["label_mask"].__setitem__(0, [1, 0, 1]))},
     "canonical 0"),
    ("short label vector", {"mutate_train": lambda t: (t["labels"].__setitem__(0, [1, 0]),
                                                       t["label_mask"].__setitem__(0, [1, 1]))}, "entries"),
    ("labels without partition", {"hooks": {"val_labels": lambda c: c.pop("partition")}}, "columns must be exactly"),
    ("undeclared column", {"mutate_train": lambda t: t.__setitem__("report_text", ["x"] * 40)},
     "columns must be exactly"),
    ("pandas metadata", {"hooks": {"train_table": lambda t: t.replace_schema_metadata({b"pandas": b"{}"})}},
     "pandas index"),
    ("offset gap", {"mutate_train": lambda t: _shift(t, "offset", 0, 40)}, "exactly once"),
    ("two keys on one row", {"mutate_train": lambda t: _shift(t, "offset", 1, 0)}, "same canvas row"),
    ("wrong canvas shape", {"mutate_train": lambda t: _shift(t, "shape", 0, [CANVAS, CANVAS - 1])}, "describe a float32"),
    ("fold out of range", {"mutate_train": lambda t: _shift(t, "outer_fold", 0, 7)}, "outer_fold must be in"),
    ("float folds", {"hooks": {"train_types": {"outer_fold": pa.float32()}}}, "integer column"),
    # Request 1336 item 2: exactly the canonical transfer types and order, never a variant.
    ("boolean masks", {"mutate_train": lambda t: t.__setitem__("label_mask", [[bool(v) for v in r]
                                                                              for r in t["label_mask"]]),
                       "hooks": {"train_types": {"label_mask": pa.list_(pa.bool_())}}}, "label_mask must be list<int8>"),
    ("variable-length shape", {"hooks": {"train_types": {"shape": pa.list_(pa.int32())}}},
     r"shape must be fixed_size_list<int32>\[2\]"),
    ("int64 shape", {"hooks": {"train_types": {"shape": pa.list_(pa.int64(), 2)}}}, "shape must be fixed_size"),
    ("int32 offsets", {"hooks": {"train_types": {"offset": pa.int32()}}}, "offset must be an int64"),
    ("nullable column", {"hooks": {"train_table": lambda t: t.cast(pa.schema([f.with_nullable(True)
                                                                             for f in t.schema]))}}, "non-nullable"),
    ("reordered columns", {"hooks": {"train_table": lambda t: t.select(["partition", *[n for n in t.column_names
                                                                                     if n != "partition"]])}},
     "canonical transfer order"),
])
def test_the_reader_refuses_inputs_outside_the_s03_contract(tmp_path, case, kwargs, message):
    clear_canvas_cache()
    root = tmp_path / "canvases"
    inputs = build_synthetic(root, **kwargs)
    spec = make_spec(inputs)
    with pytest.raises(FitDataError, match=message):
        finetune_data.load_fit_data(spec, root, canvas=CANVAS, n_folds=5, marker_root=root / "markers")


def test_the_reader_accepts_masks_as_int8_and_records_the_bound_folds(tmp_path):
    clear_canvas_cache()
    root = tmp_path / "canvases"
    inputs = build_synthetic(root, hooks={"train_types": {"label_mask": pa.list_(pa.int8())}},
                             mutate_train=lambda t: t.__setitem__("label_mask", [[int(m) for m in r]
                                                                                 for r in t["label_mask"]]))
    data = finetune_data.load_fit_data(make_spec(inputs), root, canvas=CANVAS, n_folds=5, marker_root=root / "markers")
    assert data.input_hashes["fold_manifest"] == FOLD and len(data.train) == 40 and len(data.val) == 16


@pytest.mark.parametrize("status", ["ACCEPTED_SAVED_V3_MATCH", "pending", "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON",
                                    "VERIFIED"])
def test_no_fold_status_word_is_accepted_until_the_s03_receipt_exists(tmp_path, monkeypatch, status):
    monkeypatch.setattr(finetune_data, "verify_fold_acceptance", REAL_FOLD_ACCEPTANCE)    # the production verifier
    clear_canvas_cache()
    root = tmp_path / "canvases"
    inputs = build_synthetic(root, mutate_manifest=lambda m: m.__setitem__("fold_status", status))
    with pytest.raises(FitDataError, match="S03 acceptance receipt required; schema pending"):
        finetune_data.load_fit_data(make_spec(inputs), root, canvas=CANVAS, n_folds=5, marker_root=root / "markers")
    with pytest.raises(FitDataError, match="S03 acceptance receipt required; schema pending"):   # again
        finetune_data.load_fit_data(make_spec(inputs), root, canvas=CANVAS, n_folds=5, marker_root=root / "markers")
    assert finetune_data.CANVAS_CACHE_STATS == {"loads": 0, "hits": 0}    # refused before any load or cache reuse


def test_the_receipt_hold_comes_before_any_descriptor_or_shard_read(tmp_path, monkeypatch):
    clear_canvas_cache()
    root = tmp_path / "canvases"
    spec = make_spec(build_synthetic(root))
    finetune_data.load_fit_data(spec, root, canvas=CANVAS, n_folds=5, marker_root=root / "markers")   # warm cache
    monkeypatch.setattr(finetune_data, "verify_fold_acceptance", REAL_FOLD_ACCEPTANCE)    # the production hold

    def reached(*_args, **_kwargs):
        raise AssertionError("a descriptor or shard was read, hashed or reused before the receipt hold")
    for name in ("_verified", "_verify_manifest", "_check_npy", "sha256_file", "_read_table"):
        monkeypatch.setattr(finetune_data, name, reached)
    for cold in (False, True):                                             # cache reuse, then a cold cache
        if cold:
            clear_canvas_cache()
        with pytest.raises(FitDataError, match="S03 acceptance receipt required; schema pending"):
            finetune_data.load_fit_data(spec, root, canvas=CANVAS, n_folds=5, marker_root=root / "markers")


PRODUCER = os.environ.get("CXR_S1_PRODUCER_STAGING", "")


@pytest.mark.skipif(not PRODUCER or not Path(PRODUCER).is_file(),
                    reason="stream 1's canonical producer is not mounted (CXR_S1_PRODUCER_STAGING, read only)")
def test_rows_from_the_canonical_stream1_producer_are_read_as_written(tmp_path):
    """Request 1336 item 2: stream 1's actual cloud.staging.canonical_transfer_parquet (read only, extracted by AST so
    that two cxr_audit installations never mix) writes synthetic canonical rows; this reader accepts them unchanged."""

    import ast

    import pandas as pd

    tree = ast.parse(Path(PRODUCER).read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "canonical_transfer_parquet")

    class CloudPolicyError(Exception):
        pass
    namespace = {"CloudPolicyError": CloudPolicyError, "io": io, "json": json}
    exec(compile(ast.Module(body=[node], type_ignores=[]), PRODUCER, "exec"), namespace)  # noqa: S102 - read-only producer
    encode = namespace["canonical_transfer_parquet"]
    keys = [_key("t", 0), _key("t", 1)]
    train = pd.DataFrame({"upload_key": keys, "partition": ["train"] * 2, "shard": [0, 0], "offset": [0, 1],
                          "shape": [[512, 512]] * 2, "dtype": ["float32"] * 2, "outer_fold": [0, 3],
                          "labels": [[1, 0, 0], [0, 0, 1]], "label_mask": [[1, 1, 0], [1, 0, 1]],
                          "boxes": [[[10.0, 20.0, 30.5, 40.25]], []]})
    path = tmp_path / "train.parquet"
    path.write_bytes(encode(train))
    data = finetune_data._read_table(path, finetune_data.TRAIN_COLUMNS, finetune_data.TRAIN_OPTIONAL, "train_rows",
                                     "train", 512)
    assert data["shape"] == [[512, 512]] * 2 and data["outer_fold"] == [0, 3]
    assert data["boxes"] == [[[10.0, 20.0, 30.5, 40.25]], []]
    labels, mask = finetune_data._labels(data, [0, 1], 3, "train_rows")
    assert labels.tolist() == [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    assert mask.tolist() == [[True, True, False], [True, False, True]]
    v_keys = [_key("v", 0)]
    rows = pd.DataFrame({"upload_key": v_keys, "partition": ["validation_select"], "shard": [1], "offset": [0],
                         "shape": [[512, 512]], "dtype": ["float32"]})
    labels_table = pd.DataFrame({"upload_key": v_keys, "partition": ["validation_select"], "labels": [[0, 1, 0]],
                                 "label_mask": [[1, 1, 1]]})
    for name, frame, columns in (("rows", rows, finetune_data.CANVAS_COLUMNS),
                                 ("labels", labels_table, finetune_data.VAL_LABEL_COLUMNS)):
        target = tmp_path / f"validation_select_{name}.parquet"
        target.write_bytes(encode(frame))
        assert finetune_data._read_table(target, columns, (), name, "validation_select", 512)["upload_key"] == v_keys
