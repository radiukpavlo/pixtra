"""Producer-to-reader compatibility of typed transport v2: the canonical ``cxr_audit.padchest_canvases/2`` descriptor,
shards and typed table published by stream 1's actual-copy inspection (``copy_io._canvas_descriptor``) load through the
S09 detector reader end to end, and through the S06 descriptor and train-table readers; refusal in both directions and
of a repeated shard digest. Synthetic stream 1 copy fixtures only, ``tmp_path`` only; algorithm controls, never cohort
results. S06 end to end needs one descriptor that also lists the validation_select shards, which this producer does not
publish (review 9662651 N3); its coverage here stops at the descriptor and the train table. Every synthetic source row
holds the same canvas, so whole shards of equal size are byte-identical: the positive controls copy at 16 rows per shard
(two shards of different sizes, distinct digests), and the repeated-digest refusal uses the producer's own default
7-row copy, whose first three shards share one digest. Stream 1's release has a single core positive, made
unlocalized there, so the S09 positive control (the detector needs a localized core positive) uses the variant release
below.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import test_detector as base
import test_stream1_copy_io as s1io
from test_stream1_padchest_adapter import csv_text, receipt

from cxr_audit.provenance import gating
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.train import detector, detector_data, finetune_data
from cxr_audit.train.detector import build_detector_wave
from cxr_audit.train.finetune_data import FitDataError, clear_canvas_cache

V2 = "cxr_audit.transport_table/2"
CANVAS = 512                                    # the producer verifies (n, 512, 512) float32 copies
captured = s1io.captured
source = s1io.source
bundle = s1io.bundle
small_release = s1io.small_release
DISTINCT = pytest.mark.parametrize("captured", [16], indirect=True)   # two shards of 16 and 8 rows


@pytest.fixture
def release_fixture(small_release):
    """Stream 1's 24-row synthetic release (``test_stream1_copy_source.release_fixture``), except that study 0 keeps its
    core boxes (the localized core positive) and its copy, study 3 (report and master row, whose ``label_group`` carries
    the core label), is the typed NOT_LOCALIZABLE core positive; the other 20 added studies copy study 1 as there.
    Synthetic files only."""

    root, config, binding = small_release
    studies = json.loads((root / "reports.json").read_bytes())
    unlocalized = copy.deepcopy(studies[0])
    unlocalized["findings"][0]["boxes"] = []                # typed NOT_LOCALIZABLE, never a [] negative
    with zipfile.ZipFile(root / "master.zip") as archive:
        master = list(csv.DictReader(io.StringIO(archive.read("master.csv").decode())))
    projection = list(csv.DictReader(io.StringIO((root / "projection.csv").read_text())))
    images = json.loads((root / "images.json").read_bytes())
    for i in range(3, 24):
        name, study = f"synthetic{i}.png", f"synthetic-study-{i}"
        (root / name).write_bytes((root / "synthetic1.png").read_bytes())
        template = 0 if i == 3 else 1                       # study 3 copies study 0's report AND master row
        row = {**master[template], "StudyID": study, "ImageID": name, "PatientID": f"synthetic-p{i}"}
        master.append(row)
        report = unlocalized if template == 0 else studies[1]
        studies.append({**copy.deepcopy(report), "StudyID": study, "ImageID": name})
        projection.append({**projection[1], "ImageID": name})
        images.append({**images[1], "image_id": name, "source": receipt(root / name, root)})
    with zipfile.ZipFile(root / "master.zip", "w") as archive:
        archive.writestr("master.csv", csv_text(master))
    (root / "reports.json").write_text(json.dumps(studies))
    (root / "projection.csv").write_text(csv_text(projection))
    (root / "images.json").write_text(json.dumps(images))
    split = [{key: row[key] for key in ("StudyID", "ImageID", "PatientID", "split")} for row in master]
    (root / "split_index.csv").write_text(csv_text(split))
    for role, filename in (("annotations", "reports.json"), ("patient_mapping", "master.zip"),
                           ("projection", "projection.csv")):
        binding["runtime"]["sources"][role] = receipt(root / filename, root)
    binding["runtime"]["image_manifest"] = receipt(root / "images.json", root)
    binding["runtime"]["training_source_contract"]["split_index"] = receipt(root / "split_index.csv", root)
    config.write_text(json.dumps(binding))
    return root, config, binding


@pytest.fixture(autouse=True)
def external_status(monkeypatch):
    """The S03 fold receipt and the V1 pin stand-ins of ``test_detector``. The v1 route consults the external
    localization status before any payload; its stand-in holds no row (every v1 case here is refused before it would
    be used) and records each call, which the v2 route must never make."""

    monkeypatch.setattr(finetune_data, "verify_fold_acceptance", lambda root, **_: None)
    monkeypatch.setattr(detector, "require_v1_initializer", lambda item, path: None)
    calls = []
    monkeypatch.setattr(detector_data, "verify_localization_status", lambda root, item: calls.append(item) or {})
    return calls


def _canonical(content):
    return (json.dumps(content, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _published(captured):
    result = s1io.run(captured)
    generated = result["canvas_descriptor"]
    raw = _canonical(generated["content"])
    assert len(raw) == generated["bytes"] and hashlib.sha256(raw).hexdigest() == generated["sha256"]
    assert generated["accepted"] is False
    return result, generated["content"], raw


def _distinct(content):
    digests = [shard["sha256"] for shard in content["shards"]]
    assert len(digests) >= 2 and len(set(digests)) == len(digests)


def _store(root, captured, content, raw):
    """The reader layout built only from the producer's bytes: descriptor, shards and typed table, content-addressed."""

    root.mkdir(parents=True, exist_ok=True)
    manifest_ref = base._put(root, "padchest_gr/manifests", ".json", lambda path: path.write_bytes(raw))
    entries = sorted(captured["document"]["shards"], key=lambda x: x["index"])
    for shard, entry in zip(content["shards"], entries, strict=True):
        data = Path(entry["file"]["path"]).read_bytes()
        ref = base._put(root, "padchest_gr/train", ".npy", lambda path, data=data: path.write_bytes(data))
        assert ref["path"] == shard["path"] and ref["sha256"] == shard["sha256"]
    table = captured["table"].read_bytes()
    train_ref = base._put(root, "padchest_gr/train", ".parquet", lambda path: path.write_bytes(table))
    gating.write_marker(root / "markers", gating.ProtocolTagMarker(
        tag="protocol-v4.0.0", tag_commit="c" * 40, osf_registration_id="osf-synthetic"))
    marker_ref = {"path": "markers/PROTOCOL_TAG.json", "sha256": sha256_file(root / "markers" / "PROTOCOL_TAG.json")}
    weights = root / base.V1_FILE
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(b"synthetic V1 weights")
    # S09 carries and reads only DETECTOR_INPUTS; the planner's validation_select references are never opened here.
    unread = {name: {"path": f"padchest_gr/validation_select/{digit * 64}.parquet", "sha256": digit * 64}
              for name, digit in (("validation_select_rows", "1"), ("validation_select_labels", "2"))}
    return {"schema": base.INPUTS_SCHEMA,
            "files": {"canvas_manifest": manifest_ref, "train_rows": {**train_ref, "table_schema": V2},
                      **unread, "protocol_tag": marker_ref},
            "trunks": {}, "imagenet": {"resnet50_detector": {"path": base.V1_FILE, "sha256": sha256_file(weights)}},
            "heads": list(content["heads"]), "fold_manifest_sha256": content["fold_manifest_sha256"],
            "microbatch": {"detector": 2}}


def _plan(inputs, monkeypatch):
    prefix = inputs["imagenet"]["resnet50_detector"]["sha256"][:8]
    monkeypatch.setattr(detector, "weights_hash_prefix", lambda: prefix)
    frozen = {"heads": list(inputs["heads"]), "sha256": base.FROZEN["sha256"]}
    wave = build_detector_wave(run_id="synthetic-run", inputs=inputs, platform="workstation", code=base.CODE,
                               heads_frozen=frozen)
    return wave["specs"][0]


def _expected(rows):
    """The agreed S09 mapping on the producer's rows: kept rows ordered by upload_key, and the exclusion counts."""

    kept, masked, unlocalized = [], 0, 0
    for row in rows:
        if not row["label_mask"][0]:
            masked += 1
        elif row["labels"][0] == 1 and row["box_state"] == "NOT_LOCALIZABLE":
            unlocalized += 1
        else:
            kept.append(row)
    return sorted(kept, key=lambda row: row["upload_key"]), masked, unlocalized


def _v1_descriptor(content):
    """The same producer shards under the /1 descriptor: no table version, schema /1."""

    return {**{k: v for k, v in content.items() if k != "train_rows_table_schema"},
            "schema": finetune_data.CANVAS_SCHEMA}


def _v1_table(rows):
    """The producer's rows in the v1 wire contract: no box_state, non-null boxes."""

    columns = {name: [row[name] for row in rows] for name in base.COLUMN_TYPES if name != "boxes"}
    columns["boxes"] = [row["boxes"] or [] for row in rows]
    return base._table(columns)


# ------------------------------------------------------------------------------------------------ positive controls


@DISTINCT
def test_s09_loads_the_producers_descriptor_shards_and_typed_table(captured, tmp_path, monkeypatch, external_status):
    clear_canvas_cache()
    result, content, raw = _published(captured)
    _distinct(content)
    root = tmp_path / "store"
    spec = _plan(_store(root, captured, content, raw), monkeypatch)
    assert spec["inputs"]["train_rows"]["table_schema"] == V2
    data = detector_data.load_detector_data(spec, root, canvas=CANVAS, n_folds=5)
    kept, masked, unlocalized = _expected(captured["rows"])
    assert any(row["labels"][0] == 1 for row in kept) and unlocalized == 1   # one localized, one unlocalized
    assert data.keys == [row["upload_key"] for row in kept]
    for boxes, row in zip(data.boxes, kept, strict=True):
        assert np.array_equal(boxes, np.asarray(row["boxes"] or np.zeros((0, 4)), dtype=boxes.dtype).reshape(-1, 4))
    assert data.counts["n_train_table_rows"] == len(captured["rows"]) == result["rows_compared"]
    assert data.counts["n_excluded_core_label_masked"] == masked
    assert data.counts["n_excluded_positive_unlocalized"] == unlocalized
    assert data.counts["n_excluded_positive_mixed"] == "NE"
    assert data.inspection["train_rows_table_schema"] == V2
    assert data.inspection["canvas_partitions_verified"] == ["train"]
    assert data.inspection["n_shards_verified"] == len(content["shards"]) == result["shards_compared"]
    assert data.input_hashes["canvas_manifest"] == hashlib.sha256(raw).hexdigest()
    assert external_status == []


@DISTINCT
def test_s06_reads_the_producers_descriptor_and_typed_train_table(captured, tmp_path):
    """S06 end to end also needs validation_select shards in the same descriptor (not published yet); here the
    descriptor with every train shard, and the typed train table, go through the S06 readers."""

    clear_canvas_cache()
    _, content, raw = _published(captured)
    root = tmp_path / "store"
    files = _store(root, captured, content, raw)["files"]
    shards, partitions, sizes, _ = finetune_data.load_canvas_manifest(
        root, files["canvas_manifest"], canvas=CANVAS, heads=list(content["heads"]),
        fold_manifest_sha256=content["fold_manifest_sha256"], scope=("train",), table_schema=V2)
    assert partitions == ["train"] * len(content["shards"]) and all(path is not None for path in shards)
    assert sizes == [shard["n"] for shard in content["shards"]]
    table = finetune_data._read_typed_table(root / files["train_rows"]["path"], list(content["heads"]), "train_rows",
                                            CANVAS)
    assert table["upload_key"] == [row["upload_key"] for row in captured["rows"]]
    assert table["label_mask"] == [row["label_mask"] for row in captured["rows"]]
    assert table["box_state"] == [row["box_state"] for row in captured["rows"]]


# -------------------------------------------------------------------------------------------- refusal, both directions


@DISTINCT
@pytest.mark.parametrize(("descriptor", "declared", "table", "message"), [
    ("v2", False, "typed", "descriptor keys"),             # the producer's /2 descriptor on the undeclared v1 route
    ("v1", True, "typed", "descriptor keys"),              # the producer's shards under /1, v2 declared
    ("v1", False, "typed", "columns must be exactly"),     # the producer's typed table on the undeclared v1 route
    ("v2", True, "v1", "typed transport v2 table is refused"),  # the producer's descriptor, v2 declared, a v1 table
])
def test_the_producers_payloads_are_refused_off_their_declared_route(captured, tmp_path, monkeypatch, external_status,
                                                                     descriptor, declared, table, message):
    clear_canvas_cache()
    _, content, raw = _published(captured)
    root = tmp_path / "store"
    inputs = _store(root, captured, content, raw)
    files = inputs["files"]
    if descriptor == "v1":
        files["canvas_manifest"] = base._put(root, "padchest_gr/manifests", ".json",
                                             lambda path: path.write_bytes(_canonical(_v1_descriptor(content))))
    if table == "v1":
        files["train_rows"] = {**base._put(root, "padchest_gr/train", ".parquet",
                                           lambda path: pq.write_table(_v1_table(captured["rows"]), path)),
                               "table_schema": V2}
    if not declared:
        files["train_rows"].pop("table_schema")
    spec = _plan(inputs, monkeypatch)
    assert ("table_schema" in spec["inputs"]["train_rows"]) is declared
    with pytest.raises(FitDataError, match=message):
        detector_data.load_detector_data(spec, root, canvas=CANVAS, n_folds=5)
    assert (external_status == []) is declared                # only the v1 route consults the external status


@DISTINCT
def test_s09_refuses_the_producers_descriptor_at_another_canvas_size(captured, tmp_path, monkeypatch):
    clear_canvas_cache()
    _, content, raw = _published(captured)
    root = tmp_path / "store"
    spec = _plan(_store(root, captured, content, raw), monkeypatch)
    with pytest.raises(FitDataError, match="float32 canvases of 32 pixels"):
        detector_data.load_detector_data(spec, root, canvas=32, n_folds=5)


def test_the_producers_repeated_shard_digest_is_refused_never_deduplicated(captured, tmp_path, monkeypatch):
    """Review 9662651 disposition: the copy comparator allows byte-identical copy files, and the producer then lists one
    digest for several shards (here its default 7-row copy: shards 0-2 are identical). The reader refuses the shard
    whose SHA-256 repeats an earlier one before opening it; no shard, row or label is merged or dropped. An admitted
    producer must instead fail closed at build time (P3 invariant)."""

    clear_canvas_cache()
    _, content, raw = _published(captured)
    digests = [shard["sha256"] for shard in content["shards"]]
    assert len(digests) == 4 and digests[0] == digests[1] == digests[2] != digests[3]
    root = tmp_path / "store"
    spec = _plan(_store(root, captured, content, raw), monkeypatch)
    with pytest.raises(FitDataError, match="shard 1: n, bytes or SHA-256 is invalid or repeated"):
        detector_data.load_detector_data(spec, root, canvas=CANVAS, n_folds=5)
