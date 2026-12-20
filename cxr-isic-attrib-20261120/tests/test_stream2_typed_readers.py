"""Synthetic controls for the typed transport v2 readers of S06 and S09 (request
``20261021-0928_v4-stream2-training_v2_table_version_field_PROPOSAL``; agreed interface
``reviews/20261021_stream1_typed_geometry_copy_interface_PROPOSED.md``): the declared version is read before any
payload, the S03 descriptor must repeat it, the v2 table goes through ``typed_transport.decode``, and the S09 status is
derived from each row's typed core geometry with refusal in both directions. Tiny synthetic 32-pixel canvases,
``tmp_path`` only; algorithm controls, never cohort results.
"""
from __future__ import annotations

import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import test_detector as base

from cxr_audit.cloud import typed_transport as tt
from cxr_audit.train import detector, detector_data, finetune_data, fit_spec
from cxr_audit.train.finetune_data import FitDataError, clear_canvas_cache

V2 = "cxr_audit.transport_table/2"


@pytest.fixture(autouse=True)
def synthetic_receipts(monkeypatch):
    """The S03 fold receipt and the V1 pin stand-ins of ``test_detector``. The v1 status stand-in reads the store's
    ``STATUS_FILE``; a v2 load must never consult it (``refuse_external_status``)."""

    monkeypatch.setattr(finetune_data, "verify_fold_acceptance", lambda root, **_: None)
    monkeypatch.setattr(detector, "require_v1_initializer", lambda item, path: None)
    monkeypatch.setattr(detector_data, "verify_localization_status",
                        lambda root, item: json.loads((root / base.STATUS_FILE).read_text(encoding="utf-8")))


def refuse_external_status(monkeypatch):
    def refuse(root, item):
        raise AssertionError("a v2 load consulted the external localization status")
    monkeypatch.setattr(detector_data, "verify_localization_status", refuse)


def _v2_row(row):
    label, observed, boxes = row["labels"][0], row["label_mask"][0], row.pop("boxes")
    if not observed:
        state, boxes = "UNCERTAIN", None
    elif label == 1:
        state, boxes = ("OBSERVED", boxes) if boxes else ("NOT_LOCALIZABLE", None)
    else:
        state, boxes = "OBSERVED", []
    return {**row, "box_state": state, "boxes": boxes}


def typed_store(root, *, descriptor_version=V2, declared=V2, table="typed", **kwargs):
    """The ``test_detector`` store with its train table re-encoded as typed transport v2, a descriptor that declares
    ``descriptor_version`` (``None``: keep the v1 descriptor) and a fit-spec reference that declares ``declared``."""

    inputs = base.build_store(root, **kwargs)
    files = inputs["files"]
    v1_rows = pq.read_table(root / files["train_rows"]["path"]).to_pylist()
    if table == "typed":
        raw = tt.encode([_v2_row(dict(row)) for row in v1_rows], base.HEADS)
        train_ref = base._put(root, "padchest_gr/train", ".parquet", lambda path: path.write_bytes(raw))
    else:
        train_ref = dict(files["train_rows"])
    if descriptor_version is not None:
        manifest = json.loads((root / files["canvas_manifest"]["path"]).read_text(encoding="utf-8"))
        manifest.update(schema="cxr_audit.padchest_canvases/2", train_rows_table_schema=descriptor_version)
        files["canvas_manifest"] = base._put(root, "padchest_gr/manifests", ".json", lambda path: path.write_bytes(
            (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")))
    files["train_rows"] = {**train_ref, **({"table_schema": declared} if declared is not None else {})}
    return inputs


def _spec(tmp_path, monkeypatch, name="canvases", **kwargs):
    clear_canvas_cache()
    root = tmp_path / name
    inputs = typed_store(root, **kwargs)
    _, spec = base.plan(inputs, monkeypatch)
    return root, inputs, spec


# ------------------------------------------------------------------------------------------------ positive controls


def test_v2_detector_status_equals_the_v1_stand_in_and_reports_mixed_as_ne(tmp_path, monkeypatch):
    clear_canvas_cache()
    v1_root = tmp_path / "v1"
    _, v1_spec = base.plan(base.build_store(v1_root), monkeypatch)
    v1 = detector_data.load_detector_data(v1_spec, v1_root, canvas=base.CANVAS, n_folds=5)
    root, _, spec = _spec(tmp_path, monkeypatch)
    assert spec["inputs"]["train_rows"]["table_schema"] == V2
    refuse_external_status(monkeypatch)
    data = detector_data.load_detector_data(spec, root, canvas=base.CANVAS, n_folds=5)
    assert data.keys == v1.keys
    assert all(np.array_equal(a, b) for a, b in zip(data.boxes, v1.boxes, strict=True))
    assert data.input_hashes["localization_status"] == v1.input_hashes["localization_status"]
    assert data.counts["n_excluded_positive_mixed"] == "NE" and v1.counts["n_excluded_positive_mixed"] == 0
    assert {k: v for k, v in data.counts.items() if k != "n_excluded_positive_mixed"} == \
        {k: v for k, v in v1.counts.items() if k != "n_excluded_positive_mixed"}
    assert data.counts["n_excluded_core_label_masked"] == 1 and data.counts["n_excluded_positive_unlocalized"] == 1
    assert data.inspection["train_rows_table_schema"] == V2
    assert "train_rows_table_schema" not in v1.inspection


def test_v2_fine_tuning_rows_equal_v1(tmp_path, monkeypatch):
    clear_canvas_cache()
    v1_root = tmp_path / "v1"
    v1_inputs = base.build_store(v1_root)
    root = tmp_path / "v2"
    inputs = typed_store(root)
    loaded = []
    for store_root, store_inputs in ((v1_root, v1_inputs), (root, inputs)):
        item = {"inputs": store_inputs["files"], "heads": base.HEADS, "fold_manifest_sha256": base.FOLD,
                "heads_frozen_sha256": base.FROZEN["sha256"], "fold": None}
        loaded.append(finetune_data.load_fit_data(item, store_root, canvas=base.CANVAS, n_folds=5,
                                                  marker_root=store_root / "markers"))
    v1, v2 = loaded
    assert v2.train.keys == v1.train.keys
    assert np.array_equal(v2.train.labels, v1.train.labels) and np.array_equal(v2.train.mask, v1.train.mask)
    assert np.array_equal(v2.train.fold, v1.train.fold) and np.array_equal(v2.rows, v1.rows)


# -------------------------------------------------------------------------------------------------- version binding


def test_an_unknown_declared_version_is_refused_before_any_payload(tmp_path, monkeypatch):
    root, _, spec = _spec(tmp_path, monkeypatch)
    spec["inputs"]["train_rows"]["table_schema"] = "cxr_audit.transport_table/3"

    def never(*args, **kwargs):
        raise AssertionError("a payload was read before the declared version was checked")
    for module in (finetune_data, detector_data):
        monkeypatch.setattr(module, "load_canvas_manifest", never)
    with pytest.raises(FitDataError, match="table_schema must be exactly"):
        detector_data.load_detector_data(spec, root, canvas=base.CANVAS, n_folds=5)
    with pytest.raises(FitDataError, match="table_schema must be exactly"):
        finetune_data.load_fit_data(spec, root, canvas=base.CANVAS, n_folds=5, marker_root=root / "markers")


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"descriptor_version": None}, "descriptor keys"),                      # v2 declared, v1 descriptor
    ({"declared": None}, "descriptor keys"),                                # v2 descriptor, nothing declared
    ({"descriptor_version": "cxr_audit.transport_table/3"}, "table version differs from the fit spec"),
    ({"table": "v1"}, "typed transport v2 table is refused"),               # v2 declared on a v1 table
])
def test_the_descriptor_and_the_table_must_agree_with_the_declared_version(tmp_path, monkeypatch, kwargs, message):
    root, _, spec = _spec(tmp_path, monkeypatch, **kwargs)
    if spec["inputs"]["train_rows"].get("table_schema"):
        refuse_external_status(monkeypatch)
    with pytest.raises(FitDataError, match=message):
        detector_data.load_detector_data(spec, root, canvas=base.CANVAS, n_folds=5)


def test_the_undeclared_v1_route_rejects_a_v2_table(tmp_path, monkeypatch):
    """Integrator disposition of the proposal: absence selects only reader contract v1, which must still reject a
    v2 payload even under a v1 descriptor (the typed columns and nullable boxes are outside the v1 wire contract)."""

    root, inputs, spec = _spec(tmp_path, monkeypatch, descriptor_version=None, declared=None)
    assert "table_schema" not in spec["inputs"]["train_rows"]
    with pytest.raises(FitDataError, match="columns must be exactly"):
        detector_data.load_detector_data(spec, root, canvas=base.CANVAS, n_folds=5)
    item = {"inputs": inputs["files"], "heads": base.HEADS, "fold_manifest_sha256": base.FOLD,
            "heads_frozen_sha256": base.FROZEN["sha256"], "fold": None}
    with pytest.raises(FitDataError, match="columns must be exactly"):
        finetune_data.load_fit_data(item, root, canvas=base.CANVAS, n_folds=5, marker_root=root / "markers")


def test_a_cached_descriptor_keeps_its_declared_version(tmp_path, monkeypatch):
    root, inputs, _ = _spec(tmp_path, monkeypatch)
    ref = inputs["files"]["canvas_manifest"]
    common = {"canvas": base.CANVAS, "heads": base.HEADS, "fold_manifest_sha256": base.FOLD}
    finetune_data.load_canvas_manifest(root, ref, table_schema=V2, **common)
    with pytest.raises(FitDataError, match="table version differs from the fit spec"):
        finetune_data.load_canvas_manifest(root, ref, table_schema=None, **common)


def test_a_typed_table_that_breaks_the_mapping_is_refused(tmp_path, monkeypatch):
    """A v2 table whose bytes skip the producer's validation: a core-negative row that carries a box."""

    root, inputs, spec = _spec(tmp_path, monkeypatch)
    path = root / inputs["files"]["train_rows"]["path"]
    rows = tt.decode(path.read_bytes(), base.HEADS)
    negative = next(r for r in rows if r["label_mask"][0] == 1 and r["labels"][0] == 0)
    negative["boxes"] = [[1.0, 1.0, 5.0, 5.0]]
    out = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows, schema=tt.schema()), out, version="2.6", data_page_version="1.0",
                   compression="NONE", use_dictionary=False, write_statistics=False, store_schema=True,
                   row_group_size=65536)
    forged = base._put(root, "padchest_gr/train", ".parquet", lambda p: p.write_bytes(out.getvalue()))
    spec["inputs"]["train_rows"] = {**forged, "table_schema": V2}
    refuse_external_status(monkeypatch)
    with pytest.raises(FitDataError, match="typed transport v2 table is refused"):
        detector_data.load_detector_data(spec, root, canvas=base.CANVAS, n_folds=5)


# ------------------------------------------------------------------------------- derived status, both directions


def _one(label, observed, state, boxes):
    data = {"upload_key": ["k"], "box_state": [state], "boxes": [boxes]}
    labels = np.array([[float(label)]], dtype=np.float32)
    mask = np.array([[bool(observed)]])
    return data, [0], labels, mask


@pytest.mark.parametrize("row", [
    (0, 0, "OBSERVED", None), (0, 0, "UNCERTAIN", []), (0, 0, "NOT_LOCALIZABLE", None),
    (1, 1, "OBSERVED", []), (1, 1, "OBSERVED", None), (1, 1, "NOT_LOCALIZABLE", []),
    (1, 1, "NOT_LOCALIZABLE", [[1.0, 1.0, 2.0, 2.0]]), (1, 1, "UNCERTAIN", None), (1, 1, "QC_BLOCKED", None),
    (0, 1, "OBSERVED", None), (0, 1, "OBSERVED", [[1.0, 1.0, 2.0, 2.0]]), (0, 1, "NOT_LOCALIZABLE", None),
    (0, 1, "UNCERTAIN", None),
])
def test_every_off_mapping_typed_row_stops_the_fit(row):
    with pytest.raises(FitDataError, match="typed geometry"):
        detector_data._typed_status(*_one(*row))


@pytest.mark.parametrize(("row", "state"), [
    ((0, 0, "UNCERTAIN", None), None), ((0, 0, "QC_BLOCKED", None), None),
    ((1, 1, "OBSERVED", [[1.0, 1.0, 2.0, 2.0]]), detector_data.LOCALIZED),
    ((1, 1, "NOT_LOCALIZABLE", None), detector_data.UNLOCALIZED), ((0, 1, "OBSERVED", []), detector_data.NEGATIVE),
])
def test_the_five_agreed_rows_map_to_their_status(row, state):
    assert detector_data._typed_status(*_one(*row)) == ({} if state is None else {"k": state})


# ---------------------------------------------------------------------------------------------------- fit spec


def test_only_train_rows_may_declare_exactly_v2(tmp_path):
    inputs = base.build_store(tmp_path / "canvases")
    ok = dict(inputs, files={**inputs["files"], "train_rows": {**inputs["files"]["train_rows"], "table_schema": V2}})
    assert fit_spec.load_inputs(ok)["files"]["train_rows"]["table_schema"] == V2
    assert "table_schema" not in fit_spec.load_inputs(inputs)["files"]["train_rows"]
    for name, value in (("train_rows", "cxr_audit.transport_table/1"), ("validation_select_rows", V2)):
        bad = dict(inputs, files={**inputs["files"], name: {**inputs["files"][name], "table_schema": value}})
        with pytest.raises(fit_spec.SpecError, match="only train_rows may declare"):
            fit_spec.load_inputs(bad)


def test_the_declared_version_names_the_typed_transport_codec():
    assert fit_spec.TRAIN_ROWS_V2 == finetune_data.TRANSPORT_V2 == tt.TABLE_SCHEMA == V2
