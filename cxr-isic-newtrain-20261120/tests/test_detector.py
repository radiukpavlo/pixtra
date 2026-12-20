"""Synthetic controls for S09 ``detector-train``: the ported deterministic RoIAlign, the §8.4 recipe and builder,
the W4 spec, the localization-status and S03 admission holds and the Freeze 1 seal, the box and localization-status
contract, train-only canvas inspection, determinism, bit-exact resume with durable and explicitly published resume
provenance, and retention.

Tiny synthetic 32-pixel canvases and boxes, a test-size Faster R-CNN (``test_overrides``), CPU only, ``tmp_path``
only; one test builds the real ResNet-50 FPN detector from a synthetic (random) V1-shaped weight file. These are
algorithm controls, never cohort results.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from torch import nn

from cxr_audit.config import load_v4
from cxr_audit.models import roi_align
from cxr_audit.provenance import gating
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.train import detector, detector_data, detector_model, finetune_data
from cxr_audit.train.checkpoint import list_checkpoints
from cxr_audit.train.detector import (
    CHECKPOINT_DIR,
    FIT_RECORD,
    RESOLVED,
    WEIGHTS,
    build_detector_wave,
    detector_recipe,
    load_detector_config,
    run_detector_spec,
    validate_detector_spec,
)
from cxr_audit.train.finetune_data import (
    CANVAS_SCHEMA,
    FOLD_RECEIPT_PENDING,
    FitDataError,
    clear_canvas_cache,
)
from cxr_audit.train.finetune_loop import state_sha256
from cxr_audit.train.fit_spec import INPUTS_SCHEMA, SpecError

CANVAS = 32
HEADS = ["Y_pcgr_core", "Y_aux_effusion", "Y_aux_cardiomegaly"]
CODE = {"commit": "b" * 40, "dirty": False, "branch": "test"}
SEED = 20260924   # configs/study_v3.yaml seeds.synthetic_controls
FOLD = hashlib.sha256(b"synthetic accepted S01 fold manifest").hexdigest()
FROZEN = {"heads": HEADS, "sha256": hashlib.sha256(b"synthetic heads.frozen.yaml").hexdigest()}
V1_FILE = "imagenet/resnet50/resnet50-0676ba61.pth"
REPO = Path(__file__).resolve().parents[1]
REAL_FOLD_ACCEPTANCE = finetune_data.verify_fold_acceptance
REAL_LOCALIZATION_STATUS = detector_data.verify_localization_status
REAL_V1_PIN = detector.require_v1_initializer
STATUS_FILE = "synthetic_localization_status.json"       # test-only stand-in, written by build_store
COLUMN_TYPES = {"upload_key": pa.string(), "partition": pa.string(), "shard": pa.int64(), "offset": pa.int64(),
                "shape": pa.list_(pa.int32(), 2), "dtype": pa.string(), "outer_fold": pa.int64(),
                "labels": pa.list_(pa.int8()), "label_mask": pa.list_(pa.int8()),
                "boxes": pa.list_(pa.list_(pa.float64(), 4))}


@pytest.fixture(autouse=True)
def synthetic_fold_receipt(monkeypatch):
    """Stands in for the S03 acceptance receipt, the S09 localization-status receipt and the pinned full V1 digest,
    none of which is published yet (request 1200 item 1; review 2300 contract items 1 and 2): the status is the
    synthetic store's own ``STATUS_FILE`` and the synthetic V1 file is trusted. Production refuses every input
    (test_admission_hold_refuses_before_any_payload_is_read, test_localization_hold_refuses_before_any_payload_is_read,
    test_an_unpinned_v1_initializer_is_refused_before_any_data_access)."""

    monkeypatch.setattr(finetune_data, "verify_fold_acceptance", lambda root, **_: None)
    monkeypatch.setattr(detector, "require_v1_initializer", lambda item, path: None)
    monkeypatch.setattr(detector_data, "verify_localization_status",
                        lambda root, item: json.loads((Path(root) / STATUS_FILE).read_text(encoding="utf-8")))


class Preempted(BaseException):
    """Stands in for a preemption or power cut right after a checkpoint was committed."""


def tiny_detector() -> nn.Module:
    """A test-size Faster R-CNN with the same RPN, RoI sampler and box pooler code paths as the real one."""

    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.ops import MultiScaleRoIAlign

    backbone = nn.Sequential(nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU(),
                             nn.Conv2d(8, 8, 3, stride=2, padding=1), nn.ReLU())
    backbone.out_channels = 8
    return FasterRCNN(backbone, num_classes=2, min_size=CANVAS, max_size=CANVAS,
                      rpn_anchor_generator=AnchorGenerator(sizes=((8, 16),), aspect_ratios=((0.5, 1.0, 2.0),)),
                      box_roi_pool=MultiScaleRoIAlign(featmap_names=["0"], output_size=4, sampling_ratio=2),
                      rpn_batch_size_per_image=32, box_batch_size_per_image=32, representation_size=32)


OVERRIDES = {"canvas": CANVAS, "epochs": 3, "model_factory": tiny_detector, "num_workers": 0}


def _key(prefix: str, i: int) -> str:
    return hashlib.sha256(f"{prefix}-{i}".encode()).hexdigest()


def _put(root, folder, suffix, write):
    tmp = root / f".staging{suffix}"
    write(tmp)
    digest = sha256_file(tmp)
    (root / folder).mkdir(parents=True, exist_ok=True)
    tmp.replace(root / folder / f"{digest}{suffix}")
    return {"path": f"{folder}/{digest}{suffix}", "sha256": digest}


def _table(columns):
    arrays = {k: pa.array(v, type=COLUMN_TYPES.get(k)) for k, v in columns.items()}
    return pa.Table.from_arrays(list(arrays.values()),
                                schema=pa.schema([pa.field(k, a.type, nullable=False) for k, a in arrays.items()]))


def _npy(x):
    def write(path):
        buffer = io.BytesIO()
        np.save(buffer, x)
        path.write_bytes(buffer.getvalue())
    return write


def build_store(root, *, n_train=12, n_val=6, mutate_train=None, marker=True, weights=b"synthetic V1 weights",
                keep=None, status=None):
    """Synthetic canvas store in the S03 reader-contract layout with a combined train + validation_select
    descriptor; returns the run's inputs document. Row 1 is an unlocalized positive, row 2 has a masked core label,
    every third row is a complete negative; the other rows are positives with one bright box. ``keep`` selects
    generated rows before anything is written (the shard and the table stay a bijection). The localization-status
    stand-in (``STATUS_FILE``) follows the final table (a boxed positive is all-localized, an unboxed one has an
    unlocalized finding); ``status(states, train)`` may then change it, keyed by row position."""

    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    images = (rng.random((n_train, CANVAS, CANVAS)) * 0.3).astype(np.float32)
    labels, masks, boxes = [], [], []
    for i in range(n_train):
        aux = rng.integers(0, 2, size=len(HEADS) - 1).tolist()
        if i == 2:
            labels.append([0, *aux])
            masks.append([0, 1, 1])
            boxes.append([])
            continue
        masks.append([1, 1, 1])
        if i % 3 == 0 or i == 1:
            labels.append([1 if i == 1 else 0, *aux])
            boxes.append([])
            continue
        x1, y1 = (float(v) for v in rng.integers(2, 14, size=2))
        w, h = (float(v) for v in rng.integers(6, 14, size=2))
        images[i, int(y1):int(y1 + h), int(x1):int(x1 + w)] = 0.9
        labels.append([1, *aux])
        boxes.append([[x1, y1, x1 + w, y1 + h]])
    if keep is not None:
        images = images[keep]
        labels, masks, boxes = ([v[i] for i in keep] for v in (labels, masks, boxes))
        n_train = len(keep)
    val = rng.random((n_val, CANVAS, CANVAS), dtype=np.float32)
    shards = []
    for partition, x in (("train", images), ("validation_select", val)):
        ref = _put(root, f"padchest_gr/{partition}", ".npy", _npy(x))
        shards.append({"path": ref["path"], "partition": partition, "n": len(x),
                       "bytes": (root / ref["path"]).stat().st_size, "sha256": ref["sha256"]})
    manifest = {"schema": CANVAS_SCHEMA, "dataset": "padchest_gr", "canvas": CANVAS, "dtype": "float32",
                "heads": HEADS, "shards": shards, "fold_manifest_sha256": FOLD,
                "fold_status": "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON"}
    manifest_ref = _put(root, "padchest_gr/manifests", ".json", lambda path: path.write_bytes(
        (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")))
    train = {"upload_key": [_key("t", i) for i in range(n_train)], "partition": ["train"] * n_train,
             "shard": [0] * n_train, "offset": list(range(n_train)), "shape": [[CANVAS, CANVAS]] * n_train,
             "dtype": ["float32"] * n_train, "outer_fold": [i % 5 for i in range(n_train)], "labels": labels,
             "label_mask": masks, "boxes": boxes}
    if mutate_train:
        mutate_train(train)
    states = {}
    for i, key in enumerate(train["upload_key"]):
        if train["label_mask"][i][0]:
            boxed = bool(train.get("boxes", [[]] * len(train["upload_key"]))[i])
            states[i] = (detector_data.NEGATIVE if not train["labels"][i][0]
                         else detector_data.LOCALIZED if boxed else detector_data.UNLOCALIZED)
    if status:
        status(states, train)
    (root / STATUS_FILE).write_text(json.dumps({train["upload_key"][i]: v for i, v in states.items()}),
                                    encoding="utf-8")
    train_ref = _put(root, "padchest_gr/train", ".parquet", lambda path: pq.write_table(_table(train), path))
    v_keys = [_key("v", i) for i in range(n_val)]
    val_rows = {"upload_key": v_keys, "partition": ["validation_select"] * n_val, "shard": [1] * n_val,
                "offset": list(range(n_val)), "shape": [[CANVAS, CANVAS]] * n_val, "dtype": ["float32"] * n_val}
    val_labels = {"upload_key": v_keys, "partition": ["validation_select"] * n_val,
                  "labels": [[i % 2, 0, 1] for i in range(n_val)], "label_mask": [[1, 1, 1]] * n_val}
    rows_ref = _put(root, "padchest_gr/validation_select", ".parquet",
                    lambda path: pq.write_table(_table(val_rows), path))
    labels_ref = _put(root, "padchest_gr/validation_select", ".parquet",
                      lambda path: pq.write_table(_table(val_labels), path))
    if marker:
        gating.write_marker(root / "markers", gating.ProtocolTagMarker(
            tag="protocol-v4.0.0", tag_commit="c" * 40, osf_registration_id="osf-synthetic"))
    marker_ref = ({"path": "markers/PROTOCOL_TAG.json", "sha256": sha256_file(root / "markers" / "PROTOCOL_TAG.json")}
                  if marker else {"path": "markers/PROTOCOL_TAG.json", "sha256": "0" * 64})
    weights_path = root / V1_FILE
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(weights, Path):
        weights_path.write_bytes(weights.read_bytes())
    else:
        weights_path.write_bytes(weights)
    return {"schema": INPUTS_SCHEMA,
            "files": {"canvas_manifest": manifest_ref, "train_rows": train_ref, "validation_select_rows": rows_ref,
                      "validation_select_labels": labels_ref, "protocol_tag": marker_ref},
            "trunks": {}, "imagenet": {"resnet50_detector": {"path": V1_FILE, "sha256": sha256_file(weights_path)}},
            "heads": HEADS, "fold_manifest_sha256": FOLD, "microbatch": {"detector": 2}}


def plan(inputs, monkeypatch, **kwargs):
    """The W4 spec; torchvision's published SHA-256 prefix is replaced by the synthetic file's own prefix."""

    prefix = inputs["imagenet"]["resnet50_detector"]["sha256"][:8]
    monkeypatch.setattr(detector, "weights_hash_prefix", lambda: prefix)
    wave = build_detector_wave(run_id="synthetic-run", inputs=inputs, platform="workstation", code=CODE,
                               heads_frozen=FROZEN, **kwargs)
    return wave, wave["specs"][0]


def run(spec, root, runs, *, on_checkpoint=None, overrides=OVERRIDES):
    return run_detector_spec(spec, canvases_dir=root, runs_dir=runs, device="cpu", backend={"name": "workstation"},
                             on_checkpoint=on_checkpoint, test_overrides=overrides)


def interrupt_after(n):
    calls = {"n": 0}

    def hook():
        calls["n"] += 1
        if calls["n"] == n:
            raise Preempted
    return hook


def same_trajectory(a, b):
    keys = ("epoch", "optimizer_steps", "train_images", "train_loss_mean", "loss_components_mean", "order_sha256")
    assert [[h[k] for k in keys] for h in a["metrics"]["history"]] == [[h[k] for k in keys] for h in b["metrics"]["history"]]
    assert a["outputs"]["detector_state"] == b["outputs"]["detector_state"]
    assert a["epochs_run"] == b["epochs_run"] == a["selected_epoch"]


@pytest.fixture()
def store(tmp_path, monkeypatch):
    clear_canvas_cache()
    root = tmp_path / "canvases"
    inputs = build_store(root)
    _, spec = plan(inputs, monkeypatch)
    return root, inputs, spec


# ----------------------------------------------------------------------------------------------- RoIAlign port


def _roi_case(aligned):
    gen = torch.Generator().manual_seed(3)
    feat = torch.randn(2, 8, 24, 24, generator=gen, dtype=torch.float32)
    k = 40
    xy = torch.rand(k, 2, generator=gen) * 160
    wh = torch.rand(k, 2, generator=gen) * 60 + 4
    rois = torch.cat([torch.randint(0, 2, (k, 1), generator=gen).float(), xy, xy + wh], 1)
    rois[:3, 1:] = torch.tensor([-20.0, -20.0, 220.0, 220.0])            # boxes crossing the border
    g_out = torch.randn(k, 8, 7, 7, generator=gen)
    x = feat.clone().requires_grad_(True)
    ref_y = torch.ops.torchvision.roi_align(x, rois, 0.125, 7, 7, 2, aligned)
    ref_y.backward(g_out)
    return feat, rois, g_out, ref_y.detach(), x.grad.detach()


@pytest.mark.parametrize("aligned", [False, True])
def test_sorted_roi_align_matches_the_native_op_and_repeats(aligned):
    feat, rois, g_out, ref_y, ref_g = _roi_case(aligned)
    grads = []
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)             # protocol mode, as in the stress self-check
    try:
        for _ in range(3):
            x = feat.clone().requires_grad_(True)
            y = roi_align.sorted_roi_align(x, rois, 7, spatial_scale=0.125, sampling_ratio=2, aligned=aligned)
            y.backward(g_out)
            grads.append(x.grad.detach().clone())
    finally:
        torch.use_deterministic_algorithms(previous)
    assert torch.equal(y.detach(), ref_y)                                            # the native forward
    assert float(torch.linalg.norm(grads[0] - ref_g) / torch.linalg.norm(ref_g)) <= 1e-5
    assert all(torch.equal(grads[0], g) for g in grads[1:])


def _functions(path, names):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    found = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names}
    for node in found.values():
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None),
                                                                           ast.Constant):
            node.body = node.body[1:]                                                   # docstrings may differ
    return {n: ast.dump(found[n]) for n in names}


def test_roi_align_port_is_unchanged_from_the_stress_reference():
    names = ("_corners", "roi_align_backward_sorted", "_SortedRoIAlign", "sorted_roi_align",
             "install_deterministic_roi_align")
    reference = _functions(REPO / "scripts" / "stress" / "deterministic_ops.py", names)
    assert _functions(Path(roi_align.__file__), names) == reference


# ----------------------------------------------------------------------------------------------- recipe and spec


def test_recipe_is_the_frozen_detector_config():
    recipe = detector_recipe(load_detector_config(), load_v4("finetune"))
    assert recipe["learning_rate"] == 0.005 and recipe["momentum"] == 0.9 and recipe["weight_decay"] == 0.0005
    assert recipe["effective_batch"] == 8 and recipe["epochs"] == 30 and recipe["seed"] == 17
    assert recipe["builder_args"] == {"weights": None, "weights_backbone": "ResNet50_Weights.IMAGENET1K_V1",
                                      "trainable_backbone_layers": 3, "num_classes": 2}
    assert recipe["base_class_kwargs"] == {"min_size": 512, "max_size": 512, "box_score_thresh": 0.05,
                                           "box_nms_thresh": 0.5, "box_detections_per_img": 100}
    assert recipe["numerics"]["precision"] == "fp32_strict_ieee" and recipe["selection"] == "final_epoch"


@pytest.mark.parametrize("mutate", [
    lambda d: d["training"].update(optimizer="adamw"),
    lambda d: d["training"].update(schedule="cosine"),
    lambda d: d["builder_args"].update(num_classes=3),
    lambda d: d["builder_args"].update(weights_backbone="ResNet50_Weights.IMAGENET1K_V2"),
    lambda d: d["training"]["execution_form"].update(roi_align_backward="native"),
    lambda d: d.update(shared_weights_with_classifier=True),
    lambda d: d["base_class_kwargs"].update(min_size=640),
])
def test_recipe_refuses_values_the_code_does_not_implement(mutate):
    cfg = load_detector_config()
    mutate(cfg)
    with pytest.raises(SpecError):
        detector_recipe(cfg, load_v4("finetune"))


def test_published_v1_file_and_hash_prefix():
    assert detector_model.weights_file_name() == "resnet50-0676ba61.pth"
    assert detector_model.weights_hash_prefix() == "0676ba61"


def test_w4_wave_binds_the_train_split_only(store):
    _, _, spec = store
    assert spec["fit_id"] == "S09-frcnn_r50_fpn-s17" and spec["stage"] == "S09" and spec["role"] == "detector"
    assert set(spec["inputs"]) == {"canvas_manifest", "train_rows", "protocol_tag"}
    assert spec["partitions"] == {"train": "train"} and spec["microbatch"] == 2 and spec["accumulation"] == 4
    assert spec["init"]["kind"] == "imagenet_v1" and spec["init"]["path"] == V1_FILE
    assert "validation_select" not in json.dumps(spec["inputs"])


@pytest.mark.parametrize("change", [
    lambda s: s["inputs"].update(validation_select_labels=dict(s["inputs"]["train_rows"])),
    lambda s: s.update(seed=42),
    lambda s: s.update(fit_id="S09-other-s17"),
    lambda s: s.update(learning_rate=0.01),
    lambda s: s.update(microbatch=3),
    lambda s: s.update(partitions={"train": "train", "selection": "validation_select"}),
    lambda s: s["init"].update(sha256="f" * 64),
    lambda s: s["init"].update(path="imagenet/resnet50/resnet50-11ad3fa6.pth"),
    lambda s: s["code"].update(dirty=True),
    lambda s: s.update(schema="cxr_audit.fit_spec/1"),
])
def test_spec_validation_refuses(store, change):
    _, _, spec = store
    bad = json.loads(json.dumps(spec))
    change(bad)
    with pytest.raises(SpecError):
        validate_detector_spec(bad)


def test_production_prefix_refuses_a_file_torchvision_did_not_publish(store, monkeypatch):
    _, _, spec = store
    monkeypatch.setattr(detector, "weights_hash_prefix", detector_model.weights_hash_prefix)
    with pytest.raises(SpecError, match="0676ba61"):
        validate_detector_spec(spec)


# ----------------------------------------------------------------------------------------------- gates


def test_admission_hold_refuses_before_any_payload_is_read(store, tmp_path, monkeypatch):
    root, _, spec = store
    monkeypatch.setattr(finetune_data, "verify_fold_acceptance", REAL_FOLD_ACCEPTANCE)

    def reached(*_, **__):
        raise AssertionError("a payload was read before the S03 acceptance receipt verified")
    monkeypatch.setattr(finetune_data, "_verify_manifest", reached)
    monkeypatch.setattr(finetune_data, "_verified", reached)
    monkeypatch.setattr(detector_data, "_verified", reached)
    monkeypatch.setattr(detector_data, "_read_table", reached)
    with pytest.raises(FitDataError, match=FOLD_RECEIPT_PENDING):
        run(spec, root, tmp_path / "runs")
    fit_dir = tmp_path / "runs" / spec["run_id"] / spec["fit_id"]
    assert not fit_dir.exists() or not any(fit_dir.iterdir())


def test_localization_hold_refuses_before_any_payload_is_read(store, tmp_path, monkeypatch):
    root, _, spec = store
    monkeypatch.setattr(detector_data, "verify_localization_status", REAL_LOCALIZATION_STATUS)

    def reached(*_, **__):
        raise AssertionError("a payload was read before the S09 localization-status receipt verified")
    for module, name in ((finetune_data, "load_canvas_manifest"), (detector_data, "load_canvas_manifest"),
                         (finetune_data, "_verify_manifest"), (finetune_data, "_verified"),
                         (detector_data, "_verified"), (detector_data, "_read_table")):
        monkeypatch.setattr(module, name, reached)
    with pytest.raises(FitDataError, match=detector_data.LOCALIZATION_PENDING):
        run(spec, root, tmp_path / "runs")
    fit_dir = tmp_path / "runs" / spec["run_id"] / spec["fit_id"]
    assert not fit_dir.exists() or not any(fit_dir.iterdir())


def test_an_unpinned_v1_initializer_is_refused_before_any_data_access(store, tmp_path, monkeypatch):
    """Review 2300 contract item 2: without an independently authenticated full V1 SHA-256 pinned in configs (the
    pre-pin state, made here by removing the C2 pin from a copy), the staged file's own hash (which the spec carries)
    is not accepted; nothing is invented."""

    root, _, spec = store
    monkeypatch.setattr(detector, "require_v1_initializer", REAL_V1_PIN)
    models = load_v4("models")
    pin = models[detector.V1_PIN_SECTION][detector.V1_PIN_KEY]           # the C2 freeze pin (second-sourced)
    assert pin["file"] == "resnet50-0676ba61.pth" and pin["bytes"] == 102530333
    assert pin["sha256"].startswith("0676ba61") and len(pin["sha256"]) == 64     # the file name's published prefix
    assert detector.V1_PIN_KEY not in models["backbones"]
    models.pop(detector.V1_PIN_SECTION)                                    # the pre-pin state: still refused
    monkeypatch.setattr(detector, "load_v4", lambda name, *args: models if name == "models" else load_v4(name, *args))

    def reached(*_, **__):
        raise AssertionError("data were read before the V1 initializer was authenticated")
    monkeypatch.setattr(detector_data, "verify_localization_status", reached)
    monkeypatch.setattr(finetune_data, "verify_fold_acceptance", reached)
    with pytest.raises(PermissionError, match="independently authenticated full SHA-256"):
        run(spec, root, tmp_path / "runs")
    fit_dir = tmp_path / "runs" / spec["run_id"] / spec["fit_id"]
    assert not fit_dir.exists() or not any(fit_dir.iterdir())


def test_a_pinned_v1_initializer_must_match_name_digest_and_bytes(store):
    root, _, spec = store
    path = root / V1_FILE
    good = {"file": "resnet50-0676ba61.pth", "sha256": spec["init"]["sha256"], "bytes": path.stat().st_size}
    REAL_V1_PIN(spec, path, {detector.V1_PIN_SECTION: {detector.V1_PIN_KEY: good}})
    for change in ({"sha256": "f" * 64}, {"bytes": good["bytes"] + 1}, {"file": "resnet50-11ad3fa6.pth"}):
        with pytest.raises(PermissionError, match="differs from the pinned"):
            REAL_V1_PIN(spec, path, {detector.V1_PIN_SECTION: {detector.V1_PIN_KEY: {**good, **change}}})
    for key in (detector.V1_PIN_KEY, "resnet50_detector_v1"):                    # never under the locked section
        with pytest.raises(PermissionError, match="which the S05 recipe lock hashes"):
            REAL_V1_PIN(spec, path, {"backbones": {key: good}, detector.V1_PIN_SECTION: {detector.V1_PIN_KEY: good}})


def test_the_v1_pin_section_leaves_the_s05_locked_model_inputs_hash_unchanged(tmp_path):
    """Main review ac6379a and Codex disposition 1220: recipe_lock.model_inputs_sha256 hashes models.yaml
    ``backbones``, ``input`` and ``new_layer_init``; the amendment's ``detector_initializers`` section must leave that
    locked hash as it is (a pin under ``backbones`` would not)."""

    from cxr_audit.train.recipe_lock import model_inputs_sha256

    repo = Path(__file__).resolve().parents[1]
    target = tmp_path / "configs" / "v4" / "models.yaml"
    target.parent.mkdir(parents=True)
    text = (repo / "configs" / "v4" / "models.yaml").read_text(encoding="utf-8")
    target.write_text(text, encoding="utf-8")
    locked = model_inputs_sha256(tmp_path)
    assert locked == model_inputs_sha256(repo)
    pin = {"file": "resnet50-0676ba61.pth", "sha256": "0676ba61" + "0" * 56, "bytes": 1}
    models = load_v4("models", tmp_path)
    assert models[detector.V1_PIN_SECTION][detector.V1_PIN_KEY]["file"] == "resnet50-0676ba61.pth"   # the C2 pin
    models[detector.V1_PIN_SECTION] = {detector.V1_PIN_KEY: pin}
    target.write_text(yaml.safe_dump(models, sort_keys=False), encoding="utf-8")
    assert model_inputs_sha256(tmp_path) == locked
    models.pop(detector.V1_PIN_SECTION)
    models["backbones"][detector.V1_PIN_KEY] = pin
    target.write_text(yaml.safe_dump(models, sort_keys=False), encoding="utf-8")
    assert model_inputs_sha256(tmp_path) != locked


def test_the_detector_microbatch_binds_by_role_not_by_the_shared_backbone(tmp_path, monkeypatch):
    """Review 2300 contract item 4: the classifiers' ``resnet50`` microbatch is never taken for the detector."""

    clear_canvas_cache()
    inputs = build_store(tmp_path / "canvases")
    inputs["microbatch"] = {"resnet50": 4, "detector": 2}
    _, spec = plan(inputs, monkeypatch)
    assert spec["microbatch"] == 2 and spec["accumulation"] == 4
    inputs["microbatch"] = {"resnet50": 4}
    with pytest.raises(SpecError, match="microbatch"):
        plan(inputs, monkeypatch)


def test_freeze1_marker_is_required(tmp_path, monkeypatch):
    clear_canvas_cache()
    root = tmp_path / "canvases"
    inputs = build_store(root, marker=False)
    _, spec = plan(inputs, monkeypatch)
    with pytest.raises(gating.PartitionAccessError):
        run(spec, root, tmp_path / "runs")


def test_overrides_are_refused_off_the_workstation(store, tmp_path):
    root, _, spec = store
    modal = {**spec, "platform": "modal", "expected_gpu": "NVIDIA L40S"}
    with pytest.raises(PermissionError):
        run_detector_spec(modal, canvases_dir=root, runs_dir=tmp_path / "runs", device="cpu",
                          backend={"name": "workstation"}, test_overrides=OVERRIDES)


# ----------------------------------------------------------------------------------------------- box contract


@pytest.mark.parametrize("mutate,message", [
    (lambda t: t["boxes"].__setitem__(0, [[1.0, 1.0, 5.0, 5.0]]), "core-negative row carries a box"),
    (lambda t: t["boxes"].__setitem__(4, [[5.0, 5.0, 5.0, 9.0]]), "positive width and height"),
    (lambda t: t["boxes"].__setitem__(4, [[5.0, 5.0, 40.0, 9.0]]), "inside the 32-pixel"),
    (lambda t: [b.clear() for b in t["boxes"]], "no localized core-positive"),
    (lambda t: t.pop("boxes"), "columns must be exactly"),
])
def test_box_contract_is_enforced(tmp_path, monkeypatch, mutate, message):
    clear_canvas_cache()
    root = tmp_path / "canvases"
    inputs = build_store(root, mutate_train=mutate)
    _, spec = plan(inputs, monkeypatch)
    with pytest.raises(FitDataError, match=message):
        run(spec, root, tmp_path / "runs")


def _load(tmp_path, monkeypatch, **kwargs):
    clear_canvas_cache()
    root = tmp_path / "canvases"
    inputs = build_store(root, **kwargs)
    _, spec = plan(inputs, monkeypatch)
    return root, inputs, spec


def test_a_box_degenerate_only_in_float32_is_refused_and_the_transport_is_unchanged(tmp_path, monkeypatch):
    """Review 2300 item 2: [5, 5, 5 + 2**-24, 9] is a positive float64 box but a zero-width float32 target."""

    root, inputs, spec = _load(tmp_path, monkeypatch, mutate_train=lambda t: t["boxes"].__setitem__(
        4, [[5.0, 5.0, 5.0 + 2.0 ** -24, 9.0]]))
    source = root / inputs["files"]["train_rows"]["path"]
    before = source.read_bytes()
    with pytest.raises(FitDataError, match="model-facing float32"):
        detector_data.load_detector_data(spec, root, canvas=CANVAS, n_folds=5)
    assert source.read_bytes() == before


def test_model_facing_targets_are_float32_with_positive_extents(store):
    root, _, spec = store
    data = detector_data.load_detector_data(spec, root, canvas=CANVAS, n_folds=5)
    assert all(box.dtype == np.float32 and box.shape[1:] == (4,) for box in data.boxes)
    assert all(bool((box[:, 2:] > box[:, :2]).all()) for box in data.boxes if len(box))


def _mark(i, state):
    return lambda states, train: states.__setitem__(i, state)


def test_a_mixed_positive_is_excluded_even_though_it_carries_a_box(tmp_path, monkeypatch):
    """Review 2300 contract item 1: a nonempty box list alone never establishes complete localization; row 4 has a
    box for one core finding and an unlocalized other one."""

    root, _, spec = _load(tmp_path, monkeypatch, status=_mark(4, detector_data.UNLOCALIZED))
    data = detector_data.load_detector_data(spec, root, canvas=CANVAS, n_folds=5)
    rows = data.counts
    assert rows["n_excluded_positive_unlocalized"] == 2 and rows["n_excluded_positive_mixed"] == 1
    assert rows["n_positive"] == 5 and rows["n_boxes"] == 5 and rows["n_detector_rows"] == 9
    assert len(data.input_hashes["localization_status"]) == 64
    assert _key("t", 4) not in data.keys


@pytest.mark.parametrize("status,message", [
    (_mark(1, detector_data.LOCALIZED), "all-localized core-positive row carries no box"),
    (_mark(4, detector_data.NEGATIVE), "core-positive row is marked complete_negative"),
    (_mark(0, detector_data.LOCALIZED), "core-negative row is not marked complete_negative"),
    (_mark(0, "localized"), "every state must be one of"),
    (lambda states, train: states.pop(0), "cover exactly the train rows with an observed core label"),
    (_mark(2, detector_data.UNLOCALIZED), "cover exactly the train rows with an observed core label"),  # masked row
])
def test_localization_status_must_agree_with_labels_and_boxes(tmp_path, monkeypatch, status, message):
    root, _, spec = _load(tmp_path, monkeypatch, status=status)
    with pytest.raises(FitDataError, match=message):
        detector_data.load_detector_data(spec, root, canvas=CANVAS, n_folds=5)


def test_only_train_canvases_are_opened_from_a_combined_descriptor(store, monkeypatch):
    """Review 2300 item 3: the combined descriptor's validation_select shard is listed, never resolved, hashed or
    opened; the global shard indices are kept."""

    root, inputs, spec = store
    descriptor = json.loads((root / inputs["files"]["canvas_manifest"]["path"]).read_text())
    by_partition = {s["partition"]: root / s["path"] for s in descriptor["shards"]}
    opened, hashed = [], []
    load, digest = finetune_data.np.load, finetune_data.sha256_file

    def spy_load(path, *args, **kwargs):
        opened.append(Path(path).resolve())
        return load(path, *args, **kwargs)

    def spy_hash(path, *args, **kwargs):
        hashed.append(Path(path).resolve())
        return digest(path, *args, **kwargs)
    monkeypatch.setattr(finetune_data.np, "load", spy_load)
    monkeypatch.setattr(finetune_data, "sha256_file", spy_hash)
    data = detector_data.load_detector_data(spec, root, canvas=CANVAS, n_folds=5)
    validation = by_partition["validation_select"].resolve()
    assert by_partition["train"].resolve() in opened and validation not in opened and validation not in hashed
    assert data.shards[1] is None and data.shards[0] == str(by_partition["train"].resolve())
    assert data.inspection == {"canvas_partitions_verified": ["train"],
                               "canvas_partitions_listed_not_opened": ["validation_select"],
                               "n_shards_verified": 1, "n_shards_listed": 2, "tables_read": ["train_rows"]}
    full = finetune_data.load_canvas_manifest(root, inputs["files"]["canvas_manifest"], canvas=CANVAS, heads=HEADS,
                                              fold_manifest_sha256=FOLD)
    assert all(p is not None for p in full[0]) and validation in opened               # the classifiers' full check


# ----------------------------------------------------------------------------------------------- training


def test_two_identical_runs_give_identical_weights_and_a_complete_record(store, tmp_path, monkeypatch):
    root, _, spec = store
    calls = {"n": 0}
    original = roi_align.roi_align_backward_sorted

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)
    monkeypatch.setattr(roi_align, "roi_align_backward_sorted", counted)
    a = run(spec, root, tmp_path / "runs_a")
    assert calls["n"] > 0                                     # the box pooler's backward is the sorted form
    b = run(spec, root, tmp_path / "runs_b")
    assert a["status"] == b["status"] == "completed"
    same_trajectory(a, b)
    fit_dir = tmp_path / "runs_a" / spec["run_id"] / spec["fit_id"]
    assert sorted(p.name for p in fit_dir.iterdir()) == sorted([FIT_RECORD, RESOLVED, WEIGHTS, WEIGHTS + ".sha256"])
    loaded = torch.load(fit_dir / WEIGHTS, weights_only=True)
    assert state_sha256(loaded) == a["outputs"]["detector_state"]
    assert sha256_file(fit_dir / RESOLVED) == a["outputs"]["resolved_defaults"]
    assert a["stage"] == "S09" and a["role"] == "detector" and a["cell_id"] == "frcnn_r50_fpn"
    assert a["metrics"]["partitions_read"] == ["train"] and a["epochs_run"] == 3 and a["selected_epoch"] == 3
    assert a["metrics"]["canvas_inspection"]["canvas_partitions_listed_not_opened"] == ["validation_select"]
    rows = a["metrics"]["rows"]
    assert rows["n_train_table_rows"] == 12 and rows["n_excluded_positive_unlocalized"] == 1
    assert rows["n_excluded_positive_mixed"] == 0
    assert rows["n_excluded_core_label_masked"] == 1 and rows["n_detector_rows"] == 10
    assert rows["n_positive"] == 6 and rows["n_negative"] == 4 and rows["n_boxes"] == 6
    assert set(a["inputs"]) == {"canvas_manifest", "canvas_shards", "train_rows", "fold_manifest", "heads_frozen",
                                "localization_status", "protocol_tag", "init_weights", "spec"}
    assert a["resume"]["attempts"] == 1 and a["resume"]["resumes"] == 0 and a["resume"]["log"] == []
    assert all(h["optimizer_steps"] == 2 and h["train_images"] == 10 for h in a["metrics"]["history"])


def test_resumed_fit_equals_the_uninterrupted_one_and_keeps_every_load(store, tmp_path):
    root, _, spec = store
    reference = run(spec, root, tmp_path / "ref")
    record_path = tmp_path / "cut" / spec["run_id"] / spec["fit_id"] / FIT_RECORD
    with pytest.raises(Preempted):
        run(spec, root, tmp_path / "cut", on_checkpoint=interrupt_after(1))
    first = json.loads(record_path.read_text())
    assert first["status"] == "started" and first["epochs_run"] == 1 and first["resume"]["resumes"] == 0
    with pytest.raises(Preempted):     # call 1 publishes the resume load, call 2 follows the next epoch
        run(spec, root, tmp_path / "cut", on_checkpoint=interrupt_after(2))
    second = json.loads(record_path.read_text())
    assert second["epochs_run"] == 2 and second["resume"]["resumes"] == 1
    assert [e["resumed_after_epoch"] for e in second["resume"]["log"]] == [1]       # durable before training
    assert len(list_checkpoints(record_path.parent / CHECKPOINT_DIR)) == 1
    resumed = run(spec, root, tmp_path / "cut")
    same_trajectory(reference, resumed)
    assert resumed["resume"]["attempts"] == 3 and resumed["resume"]["resumes"] == 2
    assert [e["resumed_after_epoch"] for e in resumed["resume"]["log"]] == [1, 2]
    assert all(e["checkpoint"]["which"] == "newest" for e in resumed["resume"]["log"])


def test_a_resume_load_is_explicitly_published_before_the_first_resumed_step(store, tmp_path, monkeypatch):
    """Review 2300 item 1: the explicit publication callback (runs_volume.commit on Modal) has the load event before
    the first resumed optimizer step, not only after the next epoch."""

    root, _, spec = store
    record_path = tmp_path / "cut" / spec["run_id"] / spec["fit_id"] / FIT_RECORD
    published = []

    def publish():
        published.append(json.loads(record_path.read_text()))
        if len(published) == 1:
            raise Preempted                                  # right after the epoch-1 checkpoint was published
    with pytest.raises(Preempted):
        run(spec, root, tmp_path / "cut", on_checkpoint=publish)
    checkpoint_sha = published[0]["outputs"]["last_checkpoint"]

    def preempt(*_, **__):
        raise Preempted
    with monkeypatch.context() as patch, pytest.raises(Preempted):
        patch.setattr(detector, "detector_step", preempt)
        run(spec, root, tmp_path / "cut", on_checkpoint=publish)
    assert len(published) == 2
    last = published[-1]
    assert last["epochs_run"] == 1 and last["resume"]["attempts"] == 2 and last["resume"]["resumes"] == 1
    assert [(e["resumed_after_epoch"], e["checkpoint"]["sha256"]) for e in last["resume"]["log"]] == [(1, checkpoint_sha)]
    assert last == json.loads(record_path.read_text())


def test_a_failed_resume_publication_stops_before_any_resumed_step(store, tmp_path, monkeypatch):
    root, _, spec = store
    with pytest.raises(Preempted):
        run(spec, root, tmp_path / "cut", on_checkpoint=interrupt_after(1))
    steps = []

    def publish():
        raise OSError("synthetic publication failure")
    monkeypatch.setattr(detector, "detector_step", lambda *a, **k: steps.append(1))
    with pytest.raises(OSError, match="synthetic publication failure"):
        run(spec, root, tmp_path / "cut", on_checkpoint=publish)
    assert steps == []
    record = json.loads((tmp_path / "cut" / spec["run_id"] / spec["fit_id"] / FIT_RECORD).read_text())
    assert record["status"] == "failed" and record["epochs_run"] == 1 and record["resume"]["resumes"] == 1


def test_completed_fit_is_returned_unchanged_and_verified(store, tmp_path):
    root, _, spec = store
    done = run(spec, root, tmp_path / "runs")
    assert run(spec, root, tmp_path / "runs") == done
    (tmp_path / "runs" / spec["run_id"] / spec["fit_id"] / WEIGHTS).write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="fail verification"):
        run(spec, root, tmp_path / "runs")


def test_a_checkpoint_of_another_identity_is_refused(store, tmp_path):
    root, _, spec = store
    with pytest.raises(Preempted):
        run(spec, root, tmp_path / "runs", on_checkpoint=interrupt_after(1))
    with pytest.raises(PermissionError, match="another spec, input or override"):
        run(spec, root, tmp_path / "runs", overrides={**OVERRIDES, "epochs": 4})


# ----------------------------------------------------------------------------------------------- real builder


@pytest.fixture(scope="module")
def v1_shaped_weights(tmp_path_factory):
    """A random ResNet-50 state dict under the published V1 file name (never the real weights: no download)."""

    from torchvision.models import resnet50

    torch.manual_seed(5)
    path = tmp_path_factory.mktemp("v1") / "resnet50-0676ba61.pth"
    torch.save(resnet50(weights=None).state_dict(), path)
    return path


def test_real_builder_is_the_specified_network(v1_shaped_weights, monkeypatch):
    from torchvision.ops import misc

    from cxr_audit.models.backbones import Subsampled1x1, WeightsHashMismatch

    monkeypatch.setattr(roi_align.torchvision.ops.poolers, "roi_align", roi_align.torchvision.ops.roi_align)
    recipe = detector_recipe(load_detector_config(), load_v4("finetune"))
    digest = sha256_file(v1_shaped_weights)
    torch.manual_seed(17)
    model = detector_model.build_detector(v1_shaped_weights, digest, recipe)
    body = model.backbone.body
    reference = torch.load(v1_shaped_weights, weights_only=True)
    assert torch.equal(body.conv1.weight, reference["conv1.weight"])
    assert torch.equal(body.layer2[0].downsample[0].conv.weight, reference["layer2.0.downsample.0.weight"])
    assert isinstance(body.bn1, misc.FrozenBatchNorm2d)
    assert all(isinstance(getattr(body, n)[0].downsample[0], Subsampled1x1) for n in ("layer2", "layer3", "layer4"))
    assert detector_model.trainable_backbone_layers(model) == ["layer2", "layer3", "layer4"]
    assert roi_align.deterministic_roi_align_installed()
    assert model.transform.min_size == (512,) and model.transform.max_size == 512
    assert model.roi_heads.score_thresh == 0.05 and model.roi_heads.nms_thresh == 0.5
    assert model.roi_heads.detections_per_img == 100 and model.roi_heads.box_predictor.cls_score.out_features == 2
    defaults = detector_model.resolved_defaults(model, recipe)
    assert defaults["backbone"]["norm_layer"] == "FrozenBatchNorm2d"
    assert defaults["transform"]["image_mean"] == [0.485, 0.456, 0.406]
    assert defaults["execution_forms"]["roi_align_installed"] is True
    json.dumps(defaults)
    with pytest.raises(WeightsHashMismatch):
        detector_model.build_detector(v1_shaped_weights, "0" * 64, recipe)


def test_real_detector_trains_one_step_end_to_end(tmp_path, monkeypatch, v1_shaped_weights):
    """End to end with the real ResNet-50 FPN (random V1-shaped weights): one epoch of two rows on CPU."""

    clear_canvas_cache()
    root = tmp_path / "canvases"
    inputs = build_store(root, n_train=5, keep=[3, 4], weights=v1_shaped_weights)    # one negative, one positive
    _, spec = plan(inputs, monkeypatch)
    record = run(spec, root, tmp_path / "runs", overrides={"canvas": CANVAS, "epochs": 1, "num_workers": 0})
    assert record["status"] == "completed" and record["metrics"]["rows"]["n_detector_rows"] == 2
    assert record["metrics"]["rows"]["n_positive"] == 1 and record["metrics"]["history"][0]["optimizer_steps"] == 1
    resolved = (tmp_path / "runs" / spec["run_id"] / spec["fit_id"] / RESOLVED).read_text(encoding="utf-8")
    assert "FrozenBatchNorm2d" in resolved and "sorted_index_put_accumulate" in resolved
