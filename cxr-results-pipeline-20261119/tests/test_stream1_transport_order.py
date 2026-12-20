"""Synthetic per-partition HMAC ordering and local transport assignment plans."""
import hashlib
import hmac
import json

import numpy as np
import pandas as pd
import pytest
import test_stream1_staging as staging_tests

from cxr_audit.cloud import staging
from cxr_audit.cloud.allowlist import CloudPolicyError

transport_fixture = staging_tests.transport_fixture
RATES = staging_tests.RATES
item = staging_tests.item
SECRET = b"synthetic-local-secret-for-tests!"


def test_plan_reassigns_positions_from_hmac_order_independently_of_source_rank():
    sources = [f"synthetic-source-{index:02d}" for index in range(6)]
    expected = sorted((hmac.new(SECRET, source.encode(), hashlib.sha256).hexdigest(), source)
                      for source in sources)
    plan = staging.plan_transport_rows(sources, SECRET, partition="train", shard_size=2)
    assert [row.upload_key for row in plan] == [key for key, _ in expected]
    assert [sources[row.source_position] for row in plan] == [source for _, source in expected]
    assert [row.source_position for row in plan] != list(range(len(sources)))
    assert [(row.shard, row.offset) for row in plan] == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
    assert all(row.partition == "train" for row in plan)
    # Input permutation cannot change the upload-key-to-transport-position map.
    permuted = list(reversed(sources))
    other = staging.plan_transport_rows(permuted, SECRET, partition="train", shard_size=2)
    assert [(row.upload_key, row.shard, row.offset) for row in plan] == [
        (row.upload_key, row.shard, row.offset) for row in other]
    assert [permuted[row.source_position] for row in other] == [source for _, source in expected]
    assert all(source not in repr(plan) for source in sources)
    assert all(key not in repr(plan) for key, _ in expected)


def test_validation_plan_requires_explicit_append_start_and_keeps_its_own_key_order():
    plan = staging.plan_transport_rows(["synthetic-validation-b", "synthetic-validation-a"], SECRET,
                                       partition="validation_select", shard_size=1, start_index=7)
    assert [row.upload_key for row in plan] == sorted(row.upload_key for row in plan)
    assert [(row.shard, row.offset) for row in plan] == [(7, 0), (8, 0)]
    for start in (None, 0):
        with pytest.raises(CloudPolicyError):
            staging.plan_transport_rows(["synthetic-validation"], SECRET,
                                        partition="validation_select", start_index=start)


@pytest.mark.parametrize("sources,options,secret", [
    ([], {}, SECRET), (["same", "same"], {}, SECRET), ([""], {}, SECRET),
    ([7], {}, SECRET), ("source-string-is-not-a-row-sequence", {}, SECRET),
    (["source"], {"partition": "test"}, SECRET),
    (["source"], {"shard_size": 0}, SECRET), (["source"], {"shard_size": True}, SECRET),
    (["source"], {"start_index": 1}, SECRET), (["source"], {"start_index": False}, SECRET),
    (["source"], {"partition": "validation_select", "start_index": -1}, SECRET),
    (["a", "b"], {"partition": "validation_select", "start_index": 2**63 - 1, "shard_size": 1}, SECRET),
    (["source"], {}, b"short"),
])
def test_invalid_local_plans_refuse_without_echoing_private_inputs(sources, options, secret):
    with pytest.raises((CloudPolicyError, ValueError)) as error:
        staging.plan_transport_rows(sources, secret, **{"partition": "train", **options})
    assert str(secret) not in str(error.value)
    if isinstance(sources, list):
        assert all(value not in str(error.value) for value in sources if isinstance(value, str) and len(value) > 6)


def test_plan_refuses_hmac_collision(monkeypatch):
    monkeypatch.setattr(staging, "pseudonymous_key", lambda *args: "a" * 64)
    with pytest.raises(CloudPolicyError, match="duplicate pseudonymous"):
        staging.plan_transport_rows(["one", "two"], SECRET, partition="train")


@pytest.mark.parametrize("encoding", ["csv", "parquet"])
def test_canonical_bytes_with_descending_keys_still_refuse(transport_fixture, tmp_path, encoding):
    canvas, frame, _, transport = transport_fixture
    path = tmp_path / ("descending." + encoding)
    encoder = staging.canonical_transfer_csv if encoding == "csv" else staging.canonical_transfer_parquet
    before = encoder(frame.iloc[::-1])
    path.write_bytes(before)
    with pytest.raises(CloudPolicyError, match="field, key or partition checks") as error:
        staging.build_dry_run([item(canvas), item(path, kind="manifest")], destination="modal",
                              run_root=tmp_path, rates=RATES, transport=transport)
    assert "ascending pseudonymous" in str(error.value.__cause__)
    assert path.read_bytes() == before


def test_sorted_keys_cannot_keep_reversed_source_offsets(transport_fixture, tmp_path):
    canvas, frame, path, transport = transport_fixture
    frame["offset"] = [1, 0]
    path.write_bytes(staging.canonical_transfer_csv(frame))
    before = path.read_bytes()
    with pytest.raises(CloudPolicyError, match="crosslinks") as error:
        staging.build_dry_run([item(canvas), item(path, kind="manifest")], destination="modal",
                              run_root=tmp_path, rates=RATES, transport=transport)
    assert "positions must increase" in str(error.value.__cause__)
    assert path.read_bytes() == before


@pytest.mark.parametrize("encoding", ["csv", "parquet"])
def test_planned_synthetic_repacking_passes_structure_with_acceptance_still_pending(tmp_path, encoding):
    sources = [f"synthetic-source-{index:02d}" for index in range(6)]
    plan = staging.plan_transport_rows(sources, SECRET, partition="train", shard_size=2)
    canvases = np.stack([np.full((512, 512), index / 8, dtype=np.float32) for index in range(6)])
    records, payloads, descriptors = [], [], []
    boxes = [[-0.0, 0.123456789012345, 10.000000000000002, 12.5]]
    for index in range(3):
        assignments = [row for row in plan if row.shard == index]
        path = tmp_path / f"canvas-{index}.npy"
        np.save(path, canvases[[row.source_position for row in assignments]])
        payload = item(path)
        payloads.append(payload)
        descriptors.append({"partition": "train", "index": index, "sha256": payload["sha256"]})
        for row in assignments:
            assert np.array_equal(np.load(path)[row.offset], canvases[row.source_position])
            records.append({"upload_key": row.upload_key, "partition": row.partition,
                            "shard": row.shard, "offset": row.offset, "shape": [512, 512], "dtype": "float32",
                            "outer_fold": row.source_position % 5, "labels": [row.source_position % 2],
                            "label_mask": [1], "boxes": boxes})
    frame = pd.DataFrame(records)
    path = tmp_path / ("keys." + encoding)
    encoder = staging.canonical_transfer_csv if encoding == "csv" else staging.canonical_transfer_parquet
    path.write_bytes(encoder(frame))
    transport = {"schema": "cxr_audit.s03_transport/1", "head_order": ["Y_pcgr_core"],
                 "fold_status": "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON", "fold_manifest_sha256": "f" * 64,
                 "shards": descriptors}
    report = staging.build_dry_run([*payloads, item(path, kind="manifest")], destination="modal",
                                   run_root=tmp_path, rates=RATES, transport=transport)
    assert report["transport_crosslinks"]["rows"] == 6
    assert report["transport_crosslinks"]["fold_binding_verified"] is False
    assert report["status"] == "DRAFT_HG9_BLOCKED" and report["uploads_performed"] == 0
    assert "S01/S02 acceptance and source partition proof" in report["preconditions_remaining"]
    decoded = (pd.read_csv(path) if encoding == "csv" else pd.read_parquet(path)).iloc[0].boxes
    values = json.loads(decoded) if isinstance(decoded, str) else np.asarray(decoded.tolist()).tolist()
    assert np.signbit(values[0][0]) and values[0][1:] == boxes[0][1:]
    assert all(source not in path.read_bytes().decode("utf-8", errors="ignore") for source in sources)
    assert "source_position" not in frame.columns


@pytest.mark.parametrize("mutation", ["unchanged", "shard_positions", "descriptor_order", "partition_order", "validation_only"])
def test_structure_refuses_noncanonical_global_shard_layout(tmp_path, monkeypatch, mutation):
    monkeypatch.setattr(staging, "require_partition_access", lambda *a, **kw: ())
    train = tmp_path / "train.npy"
    validation = tmp_path / "validation.npy"
    np.save(train, np.zeros((1, 512, 512), dtype=np.float32))
    np.save(validation, np.ones((1, 512, 512), dtype=np.float32))
    payloads = [item(train), item(validation, partition="validation_select")]
    descriptors = [{"partition": "train", "index": 0, "sha256": payloads[0]["sha256"]},
                   {"partition": "validation_select", "index": 1, "sha256": payloads[1]["sha256"]}]
    rows = []
    # Validation's key deliberately sorts before train's key. Ordering is per partition.
    for partition, key, index in [("train", "b" * 64, 0), ("validation_select", "a" * 64, 1)]:
        row = {"upload_key": key, "partition": partition, "shard": index, "offset": 0,
               "shape": [512, 512], "dtype": "float32"}
        if partition == "train":
            row.update(outer_fold=0, labels=[0], label_mask=[1])
        rows.append(row)
    if mutation == "shard_positions":
        rows[0]["shard"], rows[1]["shard"] = 1, 0
    elif mutation == "descriptor_order":
        descriptors.reverse()
    elif mutation == "partition_order":
        rows[0]["shard"], rows[1]["shard"] = 1, 0
        descriptors[0]["index"], descriptors[1]["index"] = 1, 0
        descriptors.reverse()
    elif mutation == "validation_only":
        rows = [rows[1] | {"shard": 0}]
        payloads = [payloads[1]]
        descriptors = [descriptors[1] | {"index": 0}]
    for index, row in enumerate(rows):
        path = tmp_path / f"keys-{index}.csv"
        path.write_bytes(staging.canonical_transfer_csv(pd.DataFrame([row])))
        payloads.append(item(path, partition=row["partition"], kind="manifest"))
    transport = {"schema": "cxr_audit.s03_transport/1", "head_order": ["Y_pcgr_core"],
                 "fold_status": "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON", "fold_manifest_sha256": "f" * 64,
                 "shards": descriptors}
    if mutation == "unchanged":
        report = staging.build_dry_run(payloads, destination="modal", run_root=tmp_path, rates=RATES, transport=transport)
        assert report["transport_crosslinks"]["rows"] == 2
        assert report["status"] == "DRAFT_HG9_BLOCKED" and report["uploads_performed"] == 0
    else:
        with pytest.raises(CloudPolicyError, match="crosslinks"):
            staging.build_dry_run(payloads, destination="modal", run_root=tmp_path, rates=RATES, transport=transport)


def test_sorted_keys_cannot_retain_reversed_source_shard_ranks(transport_fixture, tmp_path):
    _, frame, path, transport = transport_fixture
    payloads = []
    for index in range(2):
        canvas = tmp_path / f"separate-{index}.npy"
        np.save(canvas, np.full((1, 512, 512), index, dtype=np.float32))
        payloads.append(item(canvas))
    transport["shards"] = [{"partition": "train", "index": index, "sha256": payload["sha256"]}
                           for index, payload in enumerate(payloads)]
    frame["shard"], frame["offset"] = [1, 0], [0, 0]
    path.write_bytes(staging.canonical_transfer_csv(frame))
    with pytest.raises(CloudPolicyError, match="crosslinks") as error:
        staging.build_dry_run([*payloads, item(path, kind="manifest")], destination="modal",
                              run_root=tmp_path, rates=RATES, transport=transport)
    assert "positions must increase" in str(error.value.__cause__)


def test_separate_label_locations_must_match_the_sorted_canvas_keys(transport_fixture, tmp_path):
    canvas, frame, path, transport = transport_fixture
    labels = frame[["upload_key", "partition", "shard", "offset", "labels", "label_mask"]].copy()
    labels["offset"] = [1, 0]
    label_path = tmp_path / "labels.csv"
    label_path.write_bytes(staging.canonical_transfer_csv(labels))
    frame = frame.drop(columns=["labels", "label_mask"])
    path.write_bytes(staging.canonical_transfer_csv(frame))
    with pytest.raises(CloudPolicyError, match="crosslinks") as error:
        staging.build_dry_run([item(canvas), item(path, kind="manifest"), item(label_path, kind="labels")],
                              destination="modal", run_root=tmp_path, rates=RATES, transport=transport)
    assert "Label transport positions differ" in str(error.value.__cause__)
