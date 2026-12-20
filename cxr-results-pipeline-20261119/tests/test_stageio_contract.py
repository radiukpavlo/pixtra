"""The S01 contract reader and the stage-I/O helpers (``cxr_audit.stageio``) on synthetic fixtures only.

No real contract, canvas, checkpoint or sealed partition is read; every run root is a pytest temporary folder.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from cxr_audit.provenance import gating
from cxr_audit.stageio import contract
from cxr_audit.stageio.common import (
    calibrated,
    fit_temperature,
    load_transition,
    max_f1_threshold,
    save_transition,
)
from cxr_audit.stageio.layout import Layout, jsonable, write_json

IDS = [f"padchest_gr/s{i:03d}" for i in range(12)]
PIDS = [f"padchest_gr/p{i // 2:03d}" for i in range(12)]
SPLITS = ["train"] * 6 + ["validation_select"] * 2 + ["validation_gate"] * 2 + ["test"] * 2


def fixture(root, *, values=None, states=None, boxes=None, registry=None):
    reg = registry or contract.load_registry()
    n = len(IDS)
    vals = values if values is not None else [0.1 * i for i in range(n)]
    sts = states if states is not None else ["OBSERVED"] * n
    feats = {"box_union_fraction": (vals, sts, ["E3_BOX_GEOMETRY" if s == "OBSERVED" else None for s in sts])}
    labels = {"Y_pcgr_core": ([i % 2 for i in range(n)], ["OBSERVED"] * n)}
    anchor = [i % 2 == 0 for i in range(n)]
    folds = [(i // 2) % 5 if s == "train" else None for i, s in enumerate(SPLITS)]
    layout = Layout(root)
    contract.write_fixture(layout, "padchest_gr", sample_ids=IDS[::-1], patient_ids=PIDS[::-1], splits=SPLITS[::-1],
                           features={k: tuple(list(x)[::-1] for x in v) for k, v in feats.items()},
                           labels={k: tuple(list(x)[::-1] for x in v) for k, v in labels.items()},
                           anchor=anchor[::-1], outer_fold=folds[::-1],
                           boxes=None if boxes is None else boxes[::-1], registry=reg)
    return layout, reg


def test_fixture_round_trip_keeps_the_observed_rule_and_registry_order(tmp_path):
    layout, reg = fixture(tmp_path)
    B = contract.read_b_table(layout, "padchest_gr", ["train"], allow_synthetic=True, registry=reg)
    assert B.names == reg.names and list(B.sample_ids) == sorted(B.sample_ids) and len(B.sample_ids) == 6
    j = B.names.index("box_union_fraction")
    assert B.M[:, j].all() and np.allclose(B.values[:, j], [0.1 * i for i in range(6)])
    other = B.names.index("box_n")
    assert not B.M[:, other].any() and np.isnan(B.values[:, other]).all() and set(B.states[:, other]) == {"UNSUPPORTED"}
    alloc = contract.read_allocations(layout, allow_synthetic=True)
    assert alloc.outer_fold[alloc.split != "train"].tolist() == [-1] * 6
    Y = contract.read_y_table(layout, "padchest_gr", ["train"], allow_synthetic=True)
    assert Y.heads == ("Y_pcgr_core",) and Y.head("Y_pcgr_core").tolist() == [0, 1, 0, 1, 0, 1]


def test_synthetic_and_unready_builds_are_refused(tmp_path, real_input_admitted):
    layout, reg = fixture(tmp_path)
    with pytest.raises(contract.ContractError, match="synthetic"):
        contract.read_b_table(layout, "padchest_gr", ["train"], registry=reg)
    path = layout.contract("padchest_gr", "manifest")
    man = json.loads(path.read_text(encoding="utf-8"))
    for status, folds, match in (("BUILT_NOT_YET_ANALYSIS_ELIGIBLE", "VERIFIED", "not analysis-eligible"),
                                 ("ANALYSIS_ELIGIBLE", "PROVISIONAL", "VERIFIED")):
        write_json(path, {**man, "status": status, "outer_folds_status": folds})
        with pytest.raises(contract.ContractError, match=match):                 # a real context
            contract.read_b_table(layout, "padchest_gr", ["train"], registry=reg)
        with pytest.raises(contract.ContractError, match="reads only SYNTHETIC_FIXTURE"):   # never a mixed root
            contract.read_b_table(layout, "padchest_gr", ["train"], allow_synthetic=True, registry=reg)


def test_v2_encodings_and_the_fold_manifest_are_bound(tmp_path, real_input_admitted):
    layout, reg = fixture(tmp_path)
    path = layout.contract("padchest_gr", "manifest")
    man = json.loads(path.read_text(encoding="utf-8"))
    assert man["registry_sha256"] == reg.sha256 and man["registry_hash_encoding"] == contract.REGISTRY_HASH_ENCODING
    write_json(path, {**man, "registry_hash_encoding": "yaml_bytes"})
    with pytest.raises(contract.ContractError, match="registry hash encoding"):
        contract.read_manifest(layout, "padchest_gr", allow_synthetic=True, registry=reg)
    write_json(path, man)
    apath = layout.contract("padchest_gr", "allocations_manifest")
    am = json.loads(apath.read_text(encoding="utf-8"))
    assert am["fold_manifest_sha256"] == contract.fold_manifest_sha256(["padchest_gr/p000", "padchest_gr/p001",
                                                                         "padchest_gr/p002"], [0, 1, 2])
    write_json(apath, {**am, "fold_manifest_sha256": "0" * 64})
    with pytest.raises(contract.ContractError, match="fold manifest hash"):
        contract.read_allocations(layout, allow_synthetic=True)
    write_json(apath, {**am, "status": contract.PROVISIONAL_FOLDS})
    contract.read_allocations(layout, allow_synthetic=True)          # a synthetic build carries no fold authority
    write_json(path, {**man, "status": "ANALYSIS_ELIGIBLE", "outer_folds_status": "VERIFIED"})
    with pytest.raises(contract.ContractError, match="PROVISIONAL"):
        contract.read_allocations(layout)


def test_native_reference_geometry_keeps_empty_inventories_and_nulls(tmp_path):
    boxes = [[[10.0, 20.0, 110.0, 220.0]], [], None] * 4
    layout, _ = fixture(tmp_path, boxes=boxes)
    geo = contract.read_reference_geometry(layout, "padchest_gr", ["train"], allow_synthetic=True)
    assert geo.sample_ids[:3] == tuple(IDS[:3]) and geo.boxes[:3] == (((10.0, 20.0, 110.0, 220.0),), (), None)
    assert list(geo.box_state[:3]) == ["OBSERVED", "OBSERVED", "NOT_LOCALIZABLE"] and set(geo.width) == {512}
    with pytest.raises(gating.PartitionAccessError):
        contract.read_reference_geometry(layout, "padchest_gr", ["test"], allow_synthetic=True)


def _served_geometry(monkeypatch, edit):
    """Serve the reference-geometry table with ``edit`` applied after its hash check: a producer that wrote these rows
    under a matching hash (the Stream 1 typed-geometry proposal of 21 October 2026)."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    read = pq.read_table

    def served(path, *args, **kwargs):
        table = read(path, *args, **kwargs)
        if "box_state" not in table.column_names:
            return table
        cols = {name: table.column(name).to_pylist() for name in table.column_names}
        edit(cols)
        return pa.table(cols)

    monkeypatch.setattr(pq, "read_table", served)


def _first_row(state, boxes):
    def edit(cols):
        cols["box_state"][0], cols["official_boxes"][0] = state, boxes
    return edit


@pytest.mark.parametrize(("state", "box", "message"), [
    ("NOT_MENTIONED", None, "box_state 'NOT_MENTIONED' is not one of"),        # an S01 state, not a geometry state
    ("MISSING", None, "box_state 'MISSING' is not one of"),
    ("OBSERVED", [10.0, 20.0, 10.0, 220.0], "Degenerate or out-of-frame"),      # zero width
    ("OBSERVED", [10.0, 20.0, 600.0, 220.0], "Degenerate or out-of-frame"),     # beyond the 512-pixel frame
    ("OBSERVED", [float("nan"), 20.0, 110.0, 220.0], "finite xyxy"),
    ("OBSERVED", [10.0, 20.0, 110.0], "finite xyxy"),
])
def test_an_unknown_geometry_state_or_a_malformed_box_is_refused(tmp_path, monkeypatch, state, box, message):
    layout, _ = fixture(tmp_path, boxes=[[[10.0, 20.0, 110.0, 220.0]]] * len(IDS))
    _served_geometry(monkeypatch, _first_row(state, None if box is None else [box]))
    with pytest.raises(contract.ContractError, match=message):
        contract.read_reference_geometry(layout, "padchest_gr", ["train"], allow_synthetic=True)


GEOMETRY_ROWS = {"observed": ("OBSERVED", [[10.0, 20.0, 110.0, 220.0]]), "observed_empty": ("OBSERVED", []),
                 "typed_null": ("UNCERTAIN", None)}


def _dimensions(state, boxes, width, height):
    """Row 0 in ``state`` with ``boxes``, and every row's native dimensions set to ``width`` x ``height`` (a column
    of one type, as a producer would write it)."""

    def edit(cols):
        _first_row(state, boxes)(cols)
        cols["image_width"] = [width] * len(cols["image_width"])
        cols["image_height"] = [height] * len(cols["image_height"])
    return edit


@pytest.mark.parametrize("row", sorted(GEOMETRY_ROWS))
@pytest.mark.parametrize(("width", "height"), [(0, 512), (-512, 512), (512, 0), (True, True), (512.5, 512),
                                               (512.0, 512.0), (None, 512)],
                         ids=["zero", "negative", "zero_height", "bool", "fractional", "integral_float", "null"])
def test_native_dimensions_must_be_positive_integers_on_every_row(tmp_path, monkeypatch, row, width, height):
    """Codex review of 419a8c4 (P2): the dimensions are checked before any conversion whatever the row's state, so no
    other frame is ever invented by coercion."""

    layout, _ = fixture(tmp_path, boxes=[[[10.0, 20.0, 110.0, 220.0]]] * len(IDS))
    _served_geometry(monkeypatch, _dimensions(*GEOMETRY_ROWS[row], width, height))
    with pytest.raises(contract.ContractError, match="row 0: Image dimensions must be positive integers"):
        contract.read_reference_geometry(layout, "padchest_gr", ["train"], allow_synthetic=True)


@pytest.mark.parametrize("row", sorted(GEOMETRY_ROWS))
def test_valid_native_dimensions_are_kept_exactly(tmp_path, monkeypatch, row):
    state, boxes = GEOMETRY_ROWS[row]
    layout, _ = fixture(tmp_path, boxes=[[[10.0, 20.0, 110.0, 220.0]]] * len(IDS))
    _served_geometry(monkeypatch, _dimensions(state, boxes, 640, 480))
    geo = contract.read_reference_geometry(layout, "padchest_gr", ["train"], allow_synthetic=True)
    n = len(geo.sample_ids)
    assert geo.width.tolist() == [640] * n and geo.height.tolist() == [480] * n
    assert geo.box_state[0] == state and geo.boxes[0] == (None if boxes is None else tuple(map(tuple, boxes)))
    assert geo.boxes[1] == ((10.0, 20.0, 110.0, 220.0),)


@pytest.mark.parametrize("state", ["UNCERTAIN", "QC_BLOCKED", "NOT_LOCALIZABLE"])
def test_the_typed_null_geometry_states_are_kept_as_null(tmp_path, monkeypatch, state):
    layout, _ = fixture(tmp_path, boxes=[[[10.0, 20.0, 110.0, 220.0]]] * len(IDS))
    _served_geometry(monkeypatch, _first_row(state, None))
    geo = contract.read_reference_geometry(layout, "padchest_gr", ["train"], allow_synthetic=True)
    assert geo.box_state[0] == state and geo.boxes[0] is None
    assert geo.boxes[1] == ((10.0, 20.0, 110.0, 220.0),)                   # float64 values and order kept


def test_changed_files_and_broken_state_rules_are_refused(tmp_path):
    layout, reg = fixture(tmp_path, states=["NOT_APPLICABLE"] + ["OBSERVED"] * (len(IDS) - 1))
    with pytest.raises(contract.ContractError, match="only OBSERVED"):
        contract.read_b_table(layout, "padchest_gr", ["train"], allow_synthetic=True, registry=reg)
    layout, reg = fixture(tmp_path / "b")
    with layout.outcome("padchest_gr", "Y", "train").open("ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(contract.ContractError, match="changed after the build"):
        contract.read_y_table(layout, "padchest_gr", ["train"], allow_synthetic=True)


def test_reads_gate_hash_and_open_only_the_requested_partition(tmp_path, monkeypatch):
    """Codex review of 8eb71c6, finding 3: no sealed payload is hashed or opened to serve another partition."""

    from pathlib import Path

    import pyarrow.parquet as pq

    layout, reg = fixture(tmp_path, boxes=[[[10.0, 20.0, 110.0, 220.0]]] * len(IDS))
    touched: list[Path] = []
    read, digest = pq.read_table, contract.sha256_file
    monkeypatch.setattr(pq, "read_table", lambda p, *a, **k: (touched.append(Path(p)), read(p, *a, **k))[1])
    monkeypatch.setattr(contract, "sha256_file", lambda p: (touched.append(Path(p)), digest(p))[1])
    contract.read_manifest(layout, "padchest_gr", allow_synthetic=True, registry=reg)
    assert touched == []                                         # the master manifest hashes no payload
    contract.read_b_table(layout, "padchest_gr", ["train"], allow_synthetic=True, registry=reg)
    contract.read_y_table(layout, "padchest_gr", ["train"], allow_synthetic=True)
    contract.read_reference_geometry(layout, "padchest_gr", ["train"], allow_synthetic=True)
    assert touched and {p.parent.name for p in touched} == {"train"}
    touched.clear()
    for reader in (contract.read_b_table, contract.read_y_table, contract.read_reference_geometry):
        with pytest.raises(gating.PartitionAccessError):
            reader(layout, "padchest_gr", ["train", "test"], allow_synthetic=True)
    assert touched and all(p.parent.name == "train" for p in touched)   # refused at the test gate; nothing sealed


def test_a_combined_outcome_file_is_refused(tmp_path):
    layout, reg = fixture(tmp_path)
    path = layout.contract("padchest_gr", "manifest")
    man = json.loads(path.read_text(encoding="utf-8"))
    write_json(path, {**man, "files": {"B_padchest_gr.parquet": "0" * 64}})
    with pytest.raises(contract.ContractError, match="separated by partition"):
        contract.read_manifest(layout, "padchest_gr", allow_synthetic=True, registry=reg)
    write_json(path, {k: v for k, v in man.items() if k != "partition_files"})
    with pytest.raises(contract.ContractError, match="partition_files"):
        contract.read_manifest(layout, "padchest_gr", allow_synthetic=True, registry=reg)


def test_sealed_partitions_follow_the_freeze_markers(tmp_path):
    layout, reg = fixture(tmp_path)
    with pytest.raises(gating.PartitionAccessError):
        contract.read_b_table(layout, "padchest_gr", ["validation_select"], allow_synthetic=True, registry=reg)
    gating.write_marker(tmp_path, gating.ProtocolTagMarker(tag=gating.PROTOCOL_TAG_NAME, tag_commit="c" * 40,
                                                           osf_registration_id="osf-test"))
    B = contract.read_b_table(layout, "padchest_gr", ["validation_select"], allow_synthetic=True, registry=reg)
    assert set(B.partitions) == {"validation_select"}
    for sealed in ("validation_gate", "test"):
        with pytest.raises(gating.PartitionAccessError):
            contract.read_y_table(layout, "padchest_gr", [sealed], allow_synthetic=True)


def test_joins_refuse_absent_and_duplicate_identifiers(tmp_path):
    layout, reg = fixture(tmp_path)
    B = contract.read_b_table(layout, "padchest_gr", ["train"], allow_synthetic=True, registry=reg)
    assert B.rows(list(B.sample_ids[::-1])).sample_ids == B.sample_ids[::-1]
    with pytest.raises(contract.ContractError, match="absent"):
        B.rows(["padchest_gr/none"])
    with pytest.raises(contract.ContractError, match="duplicate"):
        B.rows([B.sample_ids[0]] * 2)
    with pytest.raises(contract.ContractError):
        contract.join_check(["a", "b"], ["b", "a"])


def test_json_writer_turns_ne_values_into_null(tmp_path):
    path = write_json(tmp_path / "x.json", {"a": float("nan"), "b": np.float64(1.5), "c": (np.int64(2), np.inf)})
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": None, "b": 1.5, "c": [2, None]}
    assert jsonable([np.array([1.0, np.nan])]) == [[1.0, None]]


def test_transition_round_trip_and_decision_helpers(tmp_path):
    from cxr_audit.transition.ridge import fit_transition

    rng = np.random.default_rng(0)
    A = rng.normal(size=(60, 6))
    B = np.column_stack([A[:, 0] + 0.1 * rng.normal(size=60), (A[:, 1] > 0).astype(float)])
    t = fit_transition(A, B, np.ones_like(B, bool), np.arange(60) // 2, ("fraction", "bool"))
    back = load_transition(save_transition(tmp_path / "t.npz", t))
    assert np.allclose(back.predict_scores(A), t.predict_scores(A), equal_nan=True)
    z = rng.normal(size=200)
    y = (z + 0.5 * rng.normal(size=200) > 0).astype(int)
    temp = fit_temperature(10.0 * z, y)                       # true logit scale is about 3.4 z
    assert 1.5 < temp < 6.0
    p = calibrated(10.0 * z, temp)
    t_star, f1 = max_f1_threshold(p, y)
    assert 0.0 < t_star < 1.0 and f1 > 0.6
    tie = max_f1_threshold(np.array([0.2, 0.5, 0.8, 0.9]), np.array([1, 0, 0, 1]))
    assert tie == (0.9, 2 / 3)                                   # F1 ties at 0.2 and 0.9: the larger wins


# --- the real-input acceptance hold (Codex review of e766f86, acceptance-admission follow-up) ------------------------

HOLD = "real input admission is blocked"
FORGED = {"acceptance_status": "ACCEPTED", "acceptance_receipt_sha256": "1" * 64, "final_acceptance": True}


@pytest.mark.parametrize("edit", [
    lambda man: {**man, "status": "ANALYSIS_ELIGIBLE", "outer_folds_status": "VERIFIED"},     # real status words
    lambda man: {**man, "status": "ANALYSIS_ELIGIBLE", "outer_folds_status": "VERIFIED", **FORGED},   # forged fields
    lambda man: {**man, "status": "COMPONENTS_INSPECTED_ACCEPTANCE_PENDING", "outer_folds_status": "VERIFIED"},
    lambda man: man,                                                     # a synthetic fixture read as real
])
def test_a_real_context_hits_the_real_input_hold_whatever_the_manifest_says(tmp_path, edit):
    layout, reg = fixture(tmp_path)
    path = layout.contract("padchest_gr", "manifest")
    write_json(path, edit(json.loads(path.read_text(encoding="utf-8"))))
    for read in (lambda: contract.read_manifest(layout, "padchest_gr", registry=reg),
                 lambda: contract.read_b_table(layout, "padchest_gr", ["train"], registry=reg),
                 lambda: contract.read_y_table(layout, "padchest_gr", ["train"]),
                 lambda: contract.read_reference_geometry(layout, "padchest_gr", ["train"]),
                 lambda: contract.read_allocations(layout)):
        with pytest.raises(contract.ContractError, match=HOLD):
            read()
    with pytest.raises(contract.ContractError, match=HOLD):      # the status gate itself, as Codex's case
        contract._status_gate(path.name, "ANALYSIS_ELIGIBLE", "VERIFIED", False)


def test_the_real_input_hold_comes_before_the_manifest_is_opened(tmp_path, monkeypatch):
    layout, reg = fixture(tmp_path)
    path = layout.contract("padchest_gr", "manifest")
    path.write_bytes(b"\x00 not json")                          # an unreadable manifest is never parsed
    touched = []
    monkeypatch.setattr(contract, "read_json", lambda p: touched.append(p))
    monkeypatch.setattr(contract, "sha256_file", lambda p: touched.append(p))
    with pytest.raises(contract.ContractError, match=HOLD):
        contract.read_manifest(layout, "padchest_gr", registry=reg)
    path.unlink()                                               # a missing (cold) manifest: the hold, not "missing"
    with pytest.raises(contract.ContractError, match=HOLD):
        contract.read_manifest(layout, "padchest_gr", registry=reg)
    assert touched == []


def test_behind_the_hold_a_real_status_manifest_passes_its_structural_checks(tmp_path, real_input_admitted):
    layout, reg = fixture(tmp_path)
    path = layout.contract("padchest_gr", "manifest")
    man = json.loads(path.read_text(encoding="utf-8"))
    write_json(path, {**man, "status": "ANALYSIS_ELIGIBLE", "outer_folds_status": "VERIFIED"})
    assert contract.read_manifest(layout, "padchest_gr", registry=reg)["status"] == "ANALYSIS_ELIGIBLE"


def test_reader_receipts_record_the_checks_they_follow(tmp_path):
    """C23 reader receipts: each reader builds its receipt from the values it checked (raw parquet digest, parsed
    manifest objects, ordered-row digest); ``rows()`` carries it; the selected-row identity is separate from it."""

    import dataclasses

    from cxr_audit.provenance.hashing import hash_ids, sha256_file, sha256_json

    layout, _reg = fixture(tmp_path)
    man = json.loads(layout.contract("padchest_gr", "manifest").read_text(encoding="utf-8"))
    am = json.loads(layout.contract("padchest_gr", "allocations_manifest").read_text(encoding="utf-8"))
    alloc = contract.read_allocations(layout, allow_synthetic=True)
    (r,) = alloc.receipts
    assert r.to_dict() == {
        "schema": contract.RECEIPT_SCHEMA, "source": "allocations", "dataset": "padchest_gr", "partition": None,
        "file": "contracts/train_allocations.parquet",
        "file_sha256": sha256_file(layout.contract("padchest_gr", "allocations")),
        "file_sha256_bound_by": "train_allocations.manifest.json:file_sha256",
        "file_digest_encoding": "sha256_file_raw_bytes", "rows": len(IDS), "ordered_row_sha256": hash_ids(sorted(IDS)),
        "ordered_row_checked_against": "train_allocations.manifest.json:ordered_row_sha256",
        "row_hash_encoding": contract.ROW_HASH_ENCODING, "manifest_sha256_json": sha256_json(man),
        "manifest_digest_encoding": "sha256_json_validated_manifest_object",
        "allocation_manifest_sha256_json": sha256_json(am), "fold_manifest_sha256": am["fold_manifest_sha256"],
        "fold_hash_encoding": contract.FOLD_HASH_ENCODING, "head_order": [],
        "atomicity": "HASH_THEN_PARSE_SEPARATE_READS"}
    assert json.loads(json.dumps(r.to_dict())) == r.to_dict()                 # owned plain JSON values
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.file_sha256 = "0" * 64
    subset = sorted(IDS)[6:8][::-1]
    selected = alloc.rows(subset)
    assert selected.receipts == alloc.receipts
    assert contract.selection_identity(selected) == {"receipts": [r.to_dict()], "n": 2,
                                                     "selected_ordered_row_sha256": hash_ids(subset)}
    assert hash_ids(subset) != r.ordered_row_sha256                          # a selection is not the full source
    Y = contract.read_y_table(layout, "padchest_gr", ["train"], allow_synthetic=True)
    (y,) = Y.receipts
    train = sorted(s for s, p in zip(IDS, SPLITS, strict=True) if p == "train")
    entries = man["partition_files"]["train"]
    assert (y.source, y.partition, y.file, y.rows, y.head_order) == (
        "Y", "train", "contracts/train/Y_padchest_gr.parquet", 6, ("Y_pcgr_core",))
    y_path = layout.outcome("padchest_gr", "Y", "train")
    assert y.file_sha256 == sha256_file(y_path) == entries["Y_padchest_gr.parquet"]["sha256"]
    assert y.file_sha256_bound_by == "B_padchest_gr.manifest.json:partition_files/train/Y_padchest_gr.parquet/sha256"
    # the reader checks Y's rows against the B entry (never the Y entry's own row digest), so the receipt names B
    assert y.ordered_row_sha256 == hash_ids(train) == entries["B_padchest_gr.parquet"]["ordered_row_sha256"]
    assert y.ordered_row_checked_against == ("B_padchest_gr.manifest.json:partition_files/train/B_padchest_gr.parquet/"
                                             "ordered_row_sha256")
    assert (y.allocation_manifest_sha256_json, y.fold_manifest_sha256, y.fold_hash_encoding) == (None, None, None)
    assert y.manifest_sha256_json == sha256_json(man) and Y.rows(train[::-1]).receipts == Y.receipts


def test_refused_reads_build_no_receipt_and_the_gate_comes_first(tmp_path, monkeypatch):
    """A receipt is built only after the reader's last check: never for a sealed or changed payload, and after the
    partition gate of every requested partition."""

    layout, _reg = fixture(tmp_path)
    events: list[tuple[str, str | None]] = []
    receipt, gate = contract.SourceReceipt, contract.require_partition_access
    monkeypatch.setattr(contract, "SourceReceipt", lambda **kw: (events.append(("receipt", kw["partition"])),
                                                                 receipt(**kw))[1])
    monkeypatch.setattr(contract, "require_partition_access", lambda part, *a, **k: (events.append(("gate", part)),
                                                                                    gate(part, *a, **k))[1])
    contract.read_y_table(layout, "padchest_gr", ["train"], allow_synthetic=True)
    assert events == [("gate", "train"), ("receipt", "train")]
    events.clear()
    with pytest.raises(gating.PartitionAccessError):
        contract.read_y_table(layout, "padchest_gr", ["train", "test"], allow_synthetic=True)
    assert events == [("gate", "train"), ("gate", "test")]                   # refused at the sealed gate
    events.clear()
    contract.read_allocations(layout, allow_synthetic=True)
    assert events == [("receipt", None)]
    events.clear()
    for path, reader in ((layout.outcome("padchest_gr", "Y", "train"),
                          lambda: contract.read_y_table(layout, "padchest_gr", ["train"], allow_synthetic=True)),
                         (layout.contract("padchest_gr", "allocations"),
                          lambda: contract.read_allocations(layout, allow_synthetic=True))):
        with path.open("ab") as fh:
            fh.write(b"tampered")
        with pytest.raises(contract.ContractError, match="changed after the build"):
            reader()
        assert not [e for e in events if e[0] == "receipt"]
        events.clear()


def test_receipt_envelopes_are_typed_and_legacy_tables_keep_their_constructors(tmp_path):
    """``check_receipts`` refuses a missing, foreign or malformed envelope and other selected rows; positional
    ``YTable``/``Allocations`` construction keeps working with ``receipts == ()``."""

    import dataclasses

    layout, _reg = fixture(tmp_path)
    alloc = contract.read_allocations(layout, allow_synthetic=True)
    Y = contract.read_y_table(layout, "padchest_gr", ["train"], allow_synthetic=True)
    legacy_y = contract.YTable(Y.dataset, Y.sample_ids, Y.partitions, Y.heads, Y.values, Y.states)
    legacy_a = contract.Allocations(alloc.sample_ids, alloc.patient_ids, alloc.split, alloc.anchor, alloc.outer_fold)
    assert legacy_y.receipts == () and legacy_a.receipts == ()
    ids_a, ids_y = list(alloc.sample_ids), list(Y.sample_ids)

    def check(table, source="allocations", selected=None, partitions=None):
        contract.check_receipts(table, source=source, layout=layout, dataset="padchest_gr",
                                selected_ids=ids_a if selected is None else selected, partitions=partitions)

    check(alloc)
    check(Y, "Y", ids_y, ["train"])
    check(alloc.rows(ids_a[:4]), selected=ids_a[:4])             # full-source receipt, smaller valid selection
    check(alloc.rows(ids_a[::-1]), selected=ids_a[::-1])         # a valid reordered selection
    check(Y.rows(ids_y[:3]), "Y", ids_y[:3], ["train"])
    ra, ry = alloc.receipts[0], Y.receipts[0]

    def with_a(**kw):
        return dataclasses.replace(alloc, receipts=(dataclasses.replace(ra, **kw),))

    for table in (legacy_a, dataclasses.replace(alloc, receipts=(ra, ra)), dataclasses.replace(alloc, receipts=[ra]),
                  dataclasses.replace(alloc, receipts=(ra.to_dict(),)), with_a(schema="other"), with_a(source="Y"),
                  with_a(dataset="mimic"), with_a(partition="train"), with_a(file="contracts/other.parquet"),
                  with_a(atomicity="ATOMIC"), with_a(row_hash_encoding="other"), with_a(fold_hash_encoding=None),
                  with_a(file_sha256="0" * 63), with_a(rows=True), with_a(head_order=("Y_pcgr_core",)),
                  with_a(file_sha256_bound_by="other:file_sha256"),
                  with_a(ordered_row_checked_against="other:ordered_row_sha256"),
                  with_a(rows=0), with_a(rows=len(ids_a) - 1)):
        with pytest.raises(contract.ContractError):
            check(table)
    with pytest.raises(contract.ContractError, match="selected rows"):
        check(alloc.rows(ids_a[::-1]))
    with pytest.raises(contract.ContractError, match="selected rows"):
        check(alloc.rows(ids_a[:4]))

    def with_y(**kw):
        return dataclasses.replace(Y, receipts=(dataclasses.replace(ry, **kw),))

    for table in (legacy_y, with_y(partition="validation_select"), with_y(file="contracts/train/B_padchest_gr.parquet"),
                  with_y(head_order=("other",)), with_y(source="allocations"), with_y(manifest_digest_encoding="raw"),
                  with_y(fold_manifest_sha256=ra.fold_manifest_sha256),
                  dataclasses.replace(Y, dataset="mimic"),
                  with_y(file_sha256_bound_by=("B_padchest_gr.manifest.json:partition_files/train/"
                                              "B_padchest_gr.parquet/sha256")),
                  with_y(ordered_row_checked_against=("B_padchest_gr.manifest.json:partition_files/train/"
                                                     "Y_padchest_gr.parquet/ordered_row_sha256")),
                  with_y(rows=len(ids_y) - 1),
                  dataclasses.replace(Y, partitions=np.array(["test"] * len(ids_y), dtype=object)),
                  dataclasses.replace(Y, partitions=Y.partitions[:-1])):
        with pytest.raises(contract.ContractError):
            check(table, "Y", ids_y, ["train"])
    with pytest.raises(contract.ContractError, match="partitions"):
        check(Y, "Y", ids_y, ["train", "validation_select"])                 # a receipt for every requested partition
    with pytest.raises(contract.ContractError, match="unknown receipt source"):
        check(dataclasses.replace(alloc, receipts=(dataclasses.replace(ra, source="other"),)), "other")


def test_the_s16_label_port_enforces_receipts_and_label_target_is_unchanged(tmp_path, monkeypatch):
    """R-1: ``label_target`` keeps its route (a legacy YTable without receipts still works); only the S16 port
    ``label_target_with_receipt`` refuses it. R-2: the port's observed identity covers every observed selected row,
    while the certification population is the anchors with an observed label: an observed non-anchor tells them
    apart."""

    import dataclasses

    from cxr_audit.provenance.hashing import hash_ids
    from cxr_audit.stageio import fitting
    from cxr_audit.stageio.common import Context
    from cxr_audit.stageio.evaluation import certification_population

    layout, reg = fixture(tmp_path)
    ctx = Context(layout, True, reg)
    ids = sorted(s for s, p in zip(IDS, SPLITS, strict=True) if p == "train")
    target, seen = fitting.label_target(ctx, ["train"], ids, "Y_pcgr_core")
    target2, seen2, labels = fitting.label_target_with_receipt(ctx, ["train"], ids, "Y_pcgr_core")
    assert np.array_equal(target, target2) and np.array_equal(seen, seen2)
    anchors = contract.read_allocations(layout, allow_synthetic=True).rows(ids).anchor.astype(bool)
    observed = [s for s, o in zip(ids, seen, strict=True) if o]
    own = certification_population(ids, anchors, seen=seen)
    assert any(o and not a for o, a in zip(seen, anchors, strict=True))     # an observed non-anchor row
    assert labels["n_observed"] == len(observed) == 6 and labels["observed_ids_sha256"] == hash_ids(observed)
    assert own.identity()["n"] == 3 and own.identity()["ordered_sample_ids_sha256"] != labels["observed_ids_sha256"]
    assert (labels["selected_ordered_row_sha256"], labels["n"], labels["head"]) == (hash_ids(ids), 6, "Y_pcgr_core")
    real = fitting.read_y_table
    monkeypatch.setattr(fitting, "read_y_table", lambda *a, **k: dataclasses.replace(real(*a, **k), receipts=()))
    legacy_target, legacy_seen = fitting.label_target(ctx, ["train"], ids, "Y_pcgr_core")
    assert np.array_equal(legacy_target, target) and np.array_equal(legacy_seen, seen)
    with pytest.raises(contract.ContractError, match="no verified reader receipt"):
        fitting.label_target_with_receipt(ctx, ["train"], ids, "Y_pcgr_core")
