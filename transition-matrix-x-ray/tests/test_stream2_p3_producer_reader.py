"""Stream 2 P3 producer-to-reader compatibility on the actual S03 /3 producer bytes (proposal
``20261021-2210_stream2_P3_complete_S06_descriptor_PROPOSAL``; stream 1 component merged as ``b7b2d25``).

The generator-bound complete placement component is run end to end on stream 1's own synthetic fixtures. Its actual
published bytes (the combined canonical descriptor, the unchanged typed train table and train shards, and the
generator-bound validation placement table and shards) are laid out content-addressed as on the S03 volume and read
through the S06 reader ``finetune_data.load_fit_data``. Reader controls on tiny synthetic data, never cohort results.

Labels: the producer opens no validation labels and claims no label/key bijection. Before the Freeze 1 gate no label
file exists at all. Past the gate, a synthetic test-only ``PROTOCOL_TAG.json`` (shape-only; contract draft F-1 will
harden this gate) and a stream-2 test-only label table bound to the generator's keys exercise the reader's own label
checks. Neither is producer output, an approval or a validation result.
"""
from __future__ import annotations

import copy
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import test_stream1_complete_copy as complete_tests
import test_stream1_copy_io as copy_tests

from cxr_audit.cloud import complete_placement as cp
from cxr_audit.cloud import synthetic_validation as sv
from cxr_audit.cloud import typed_transport as tt
from cxr_audit.cloud.staging import canonical_transfer_parquet, plan_transport_rows
from cxr_audit.provenance import gating
from cxr_audit.train import finetune_data
from cxr_audit.train.finetune_data import (
    FitDataError,
    clear_canvas_cache,
    load_fit_data,
)

bundle = complete_tests.bundle
small_release = complete_tests.small_release
release_fixture = complete_tests.release_fixture
source = complete_tests.source
train_capture = complete_tests.train_capture
complete = complete_tests.complete

CANVAS = 512


@pytest.fixture(autouse=True)
def synthetic_fold_receipt(monkeypatch):
    """Stands in for the unpublished S03 fold acceptance receipt, as in ``test_detector``. Production refuses every
    descriptor (``finetune_data.verify_fold_acceptance``)."""

    monkeypatch.setattr(finetune_data, "verify_fold_acceptance", lambda root, **_: None)
    clear_canvas_cache()
    yield
    clear_canvas_cache()


def _put(root, rel, raw):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {"path": rel, "sha256": hashlib.sha256(raw).hexdigest()}


def _addressed(root, folder, suffix, raw):
    return _put(root, f"{folder}/{hashlib.sha256(raw).hexdigest()}{suffix}", raw)


@pytest.fixture
def produced(complete, tmp_path):
    """Run the actual /3 producer once and lay its published bytes out in the S03 volume layout."""

    data = complete
    report = complete_tests.run(data)
    content = report["canvas_descriptor"]["content"]
    copied = {}
    for item in [*data["train"]["document"]["shards"], *data["doc"]["validation_shards"]]:
        raw = Path(item["file"]["path"]).read_bytes()
        copied[hashlib.sha256(raw).hexdigest()] = raw
    root = tmp_path / "volume"
    for entry in content["shards"]:
        raw = copied[entry["sha256"]]          # a KeyError would mean the descriptor names bytes never copied
        assert len(raw) == entry["bytes"]
        _put(root, entry["path"], raw)
    descriptor_raw = cp._canonical(content)
    assert hashlib.sha256(descriptor_raw).hexdigest() == report["canvas_descriptor"]["sha256"]
    train_raw = data["train"]["table"].read_bytes()
    val_raw = Path(data["doc"]["validation_rows"]["path"]).read_bytes()
    val_ref = _addressed(root, "padchest_gr/validation_select", ".parquet", val_raw)
    assert val_ref["path"] == report["validation_rows_table"]["path"]
    absent = hashlib.sha256(b"no validation label file exists before the Freeze 1 gate").hexdigest()
    heads = list(content["heads"])
    item = {"inputs": {"canvas_manifest": _addressed(root, "padchest_gr/manifests", ".json", descriptor_raw),
                       "train_rows": {**_addressed(root, "padchest_gr/train", ".parquet", train_raw),
                                      "table_schema": tt.TABLE_SCHEMA},
                       "validation_select_rows": val_ref,
                       "validation_select_labels": {"path": f"padchest_gr/validation_select/{absent}.parquet",
                                                    "sha256": absent}},
            "heads": heads, "fold_manifest_sha256": content["fold_manifest_sha256"],
            "heads_frozen_sha256": hashlib.sha256(b"synthetic heads.frozen").hexdigest()}
    folds = [row["outer_fold"] for row in tt.decode(train_raw, heads)]
    return {"complete": data, "report": report, "content": content, "root": root, "item": item,
            "train_raw": train_raw, "val_raw": val_raw, "heads": heads, "n_folds": max(folds) + 1,
            "k": len(data["initial_report"]["canvas_descriptor"]["content"]["shards"]),
            "markers": tmp_path / "markers"}


def load(data):
    clear_canvas_cache()
    return load_fit_data(data["item"], data["root"], canvas=CANVAS, n_folds=data["n_folds"],
                         marker_root=data["markers"])


def _replace(data, name, folder, raw, **extra):
    data["item"]["inputs"][name] = {**_addressed(data["root"], folder, ".parquet", raw), **extra}


def _descriptor(data, content):
    data["item"]["inputs"]["canvas_manifest"] = _addressed(data["root"], "padchest_gr/manifests", ".json",
                                                           cp._canonical(content))


def _labels_past_the_gate(data):
    """A synthetic shape-only Freeze 1 marker and a stream-2 TEST-ONLY label table keyed by the generator's upload
    keys. Neither is producer output, an approval or a validation result; they only let the reader's own label
    checks run on the producer's placement."""

    data["markers"].mkdir(parents=True, exist_ok=True)
    gating.write_marker(data["markers"], gating.ProtocolTagMarker(
        tag="protocol-v4.0.0", tag_commit="c" * 40, osf_registration_id="osf-synthetic"))
    rows = cp.decode_placement(data["val_raw"])
    n_heads = len(data["heads"])
    labels = pd.DataFrame({"upload_key": [row["upload_key"] for row in rows],
                           "partition": ["validation_select"] * len(rows),
                           "labels": [[(i + 1) % 2] + [0] * (n_heads - 1) for i in range(len(rows))],
                           "label_mask": [[1] * n_heads for _ in rows]})
    _replace(data, "validation_select_labels", "padchest_gr/validation_select", canonical_transfer_parquet(labels))
    return rows


# ------------------------------------------------------------------------------------------------ positive controls

def test_actual_producer_bytes_pass_every_reader_check_up_to_the_freeze1_label_gate(produced, monkeypatch):
    data = produced
    reached = []
    real = finetune_data.require_partition_access

    def spy(partition, run_root, purpose="outcomes"):
        reached.append((partition, Path(run_root), purpose))
        return real(partition, run_root, purpose=purpose)

    monkeypatch.setattr(finetune_data, "require_partition_access", spy)
    with pytest.raises(gating.MarkerMissing):
        load(data)
    # Every descriptor, shard, train-table and placement check passed; only the outcome gate refused.
    assert reached == [("validation_select", data["markers"], "outcomes")]
    assert not (data["root"] / data["item"]["inputs"]["validation_select_labels"]["path"]).exists()
    clear_canvas_cache()
    paths, partitions, sizes, _ = finetune_data.load_canvas_manifest(
        data["root"], data["item"]["inputs"]["canvas_manifest"], canvas=CANVAS, heads=data["heads"],
        fold_manifest_sha256=data["content"]["fold_manifest_sha256"], table_schema=tt.TABLE_SCHEMA)
    k = data["k"]
    initial = data["complete"]["initial_report"]["canvas_descriptor"]["content"]["shards"]
    assert k == 2 and data["content"]["shards"][:k] == initial
    assert partitions == ["train"] * k + ["validation_select"] * (len(partitions) - k)
    assert sizes[:k] == [13, 11] and sum(sizes[k:]) == data["complete"]["doc"]["fixture"]["n"]
    assert all(path is not None for path in paths)


def test_past_the_gate_the_reader_sees_generator_pixels_and_the_unchanged_train_table(produced):
    data = produced
    rows = _labels_past_the_gate(data)
    fit = load(data)
    k, spec = data["k"], data["complete"]["doc"]["fixture"]
    producer_train = tt.decode(data["train_raw"], data["heads"])
    assert fit.train.keys == sorted(row["upload_key"] for row in producer_train) and len(fit.train) == 24
    assert fit.val.keys == sorted(row["upload_key"] for row in rows) and len(fit.val) == spec["n"]
    assert set(fit.val.shard.tolist()) == {k} and set(fit.train.shard.tolist()) == set(range(k))
    assert fit.input_hashes["train_rows"] == hashlib.sha256(data["train_raw"]).hexdigest()
    assert data["complete"]["train"]["table"].read_bytes() == data["train_raw"]
    # Every validation canvas the reader would open is bit-identical to the generator's pixel for that key.
    shard_size = data["complete"]["train"]["document"]["shard_size"]
    generated = sv.generate(spec, secret=copy_tests.SECRET, shard_size=shard_size, start_index=k)
    source_pixels = np.load(io.BytesIO(generated["source_shards"][0]), allow_pickle=False)
    ids = [row["source_id"] for row in generated["source_rows"]]
    position = {a.upload_key: a.source_position
                for a in plan_transport_rows(ids, copy_tests.SECRET, partition="validation_select",
                                             shard_size=shard_size, start_index=k)}
    for key, shard, offset in zip(fit.val.keys, fit.val.shard.tolist(), fit.val.offset.tolist(), strict=True):
        canvas = np.load(fit.shards[shard], mmap_mode="r", allow_pickle=False)[offset]
        assert np.asarray(canvas).tobytes() == source_pixels[position[key]].tobytes()


# ------------------------------------------------------------------------------------------------ refusals

@pytest.mark.parametrize("direction", ["validation_into_train_prefix", "train_into_validation_delta"])
def test_rows_never_cross_the_global_partition_boundary_in_either_direction(produced, direction):
    data = produced
    if direction == "validation_into_train_prefix":
        rows = cp.decode_placement(data["val_raw"])
        rows[0]["shard"] = 0
        _replace(data, "validation_select_rows", "padchest_gr/validation_select",
                 canonical_transfer_parquet(pd.DataFrame(rows, columns=cp.CANVAS_COLUMNS)))
        what = "validation_select_rows"
    else:
        rows = tt.decode(data["train_raw"], data["heads"])
        rows[0]["shard"] = data["k"]
        _replace(data, "train_rows", "padchest_gr/train", tt.encode(rows, data["heads"]), table_schema=tt.TABLE_SCHEMA)
        what = "train_rows"
    with pytest.raises(FitDataError, match=f"{what}: a row points into another partition's shard"):
        load(data)


def test_a_tampered_train_prefix_is_refused(produced):
    data = produced
    content = copy.deepcopy(data["content"])
    content["shards"][0], content["shards"][1] = content["shards"][1], content["shards"][0]
    _descriptor(data, content)
    with pytest.raises(FitDataError, match="train_rows: the keys do not cover every row of shard 0 exactly once"):
        load(data)


def test_a_repeated_shard_digest_is_refused(produced):
    data = produced
    content = copy.deepcopy(data["content"])
    content["shards"].append(copy.deepcopy(content["shards"][-1]))
    _descriptor(data, content)
    with pytest.raises(FitDataError, match=r"n, bytes or SHA-256 is invalid or repeated"):
        load(data)


def test_a_train_key_in_the_validation_placement_is_refused(produced):
    data = produced
    rows = cp.decode_placement(data["val_raw"])
    train_keys = sorted(row["upload_key"] for row in tt.decode(data["train_raw"], data["heads"]))[:len(rows)]
    for row, key in zip(rows, train_keys, strict=True):  # sorted onto sorted: placement order is unchanged
        row["upload_key"] = key
    _replace(data, "validation_select_rows", "padchest_gr/validation_select",
             canonical_transfer_parquet(pd.DataFrame(rows, columns=cp.CANVAS_COLUMNS)))
    with pytest.raises(FitDataError, match="a pseudonymous key appears in train and validation_select"):
        load(data)
