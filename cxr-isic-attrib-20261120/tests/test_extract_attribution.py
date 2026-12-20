"""S11 extraction (SPECIFICATION.md §8.3, E25) and grid attribution scoring (§8.5, §13.5.4, E33) on synthetic
models and boxes. No checkpoint, canvas or sealed partition is read."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import deterministic_state
from torch import nn

from cxr_audit.audits import grid_attribution as ga
from cxr_audit.extract import attribution, latents
from cxr_audit.models.factory import ALL_CELLS, AuditCell
from cxr_audit.models.heads import GAPHead, GridBottleneckHead
from cxr_audit.provenance import gating

H = "a" * 64
FIT = "S06-cnxt_grid-s17-lr1e-04"                     # the selected S06 fit: the seed-17 full-train encoder
HEADS = ("Y_pcgr_core", "Y_aux_effusion", "Y_aux_cardiomegaly")   # synthetic head identifiers


def grid_model(n_heads: int = 3, seed: int = 0) -> AuditCell:
    torch.manual_seed(seed)
    model = AuditCell(ALL_CELLS["cnxt_grid"], nn.Conv2d(3, 8, 1), GridBottleneckHead(8, n_heads))
    with torch.no_grad():
        model.head.bn.running_mean.uniform_(-0.2, 0.2)
        model.head.bn.running_var.uniform_(0.5, 1.5)
    return model.eval()


def samples(n: int, seed: int = 1) -> list[tuple[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    return [(f"s{i:03d}", torch.randn(3, 16, 16, generator=g)) for i in reversed(range(n))]


def freeze_encoders(root, checkpoints=None):
    gating.write_marker(root, gating.ProtocolTagMarker(tag="protocol-v4.0.0", tag_commit="c" * 40,
                                                       osf_registration_id="osf-abc12"))
    gating.write_marker(root, gating.FrozenEncodersMarker(checkpoints=checkpoints or {FIT: H}))


# --- S11 extract-latents -------------------------------------------------------------------------------------------

def test_extraction_refuses_before_encoder_freeze(tmp_path):
    with pytest.raises(latents.FrozenFlagMissing):
        latents.extract_latents(grid_model(), samples(4), partition="train", run_root=tmp_path, fit_id=FIT,
                                checkpoint_sha256=H)


def test_extraction_refuses_an_unfrozen_checkpoint(tmp_path):
    freeze_encoders(tmp_path)
    with pytest.raises(latents.CheckpointNotFrozen):
        latents.extract_latents(grid_model(), samples(4), partition="train", run_root=tmp_path, fit_id=FIT,
                                checkpoint_sha256="b" * 64)
    with pytest.raises(latents.CheckpointNotFrozen):
        latents.extract_latents(grid_model(), samples(4), partition="train", run_root=tmp_path,
                                fit_id="S08-cnxt_grid-s17-fold1", checkpoint_sha256=H)


def test_validation_select_latents_need_the_protocol_tag_only_after_encoders(tmp_path):
    freeze_encoders(tmp_path)
    table = latents.extract_latents(grid_model(), samples(3), partition="validation_select", run_root=tmp_path,
                                    fit_id=FIT, checkpoint_sha256=H)
    assert table.partition == "validation_select" and len(table.sample_ids) == 3


def test_a_failing_extraction_hands_back_the_entry_state(tmp_path, deterministic_entry, monkeypatch):
    freeze_encoders(tmp_path)
    model = grid_model().train()

    def failing_latent_and_logits(batch):
        assert deterministic_state() == (True, False) and not model.training          # strict and eval inside
        raise RuntimeError("synthetic failure inside the batch loop")

    monkeypatch.setattr(model, "latent_and_logits", failing_latent_and_logits)
    with pytest.raises(RuntimeError, match="synthetic failure inside the batch loop"):
        latents.extract_latents(model, samples(2), partition="train", run_root=tmp_path, fit_id=FIT,
                                checkpoint_sha256=H)
    assert model.training is True and deterministic_state() == deterministic_entry


def test_extraction_sorts_ids_checks_e25_and_round_trips(tmp_path, deterministic_entry):
    import pyarrow.parquet as pq

    freeze_encoders(tmp_path)
    model = grid_model()
    inside = []
    model.trunk.register_forward_pre_hook(lambda module, args: inside.append(deterministic_state()))
    table = latents.extract_latents(model, samples(7), partition="train", run_root=tmp_path, fit_id=FIT,
                                    checkpoint_sha256=H, batch_size=3, heads=HEADS)
    assert inside and set(inside) == {(True, False)}                                   # strict, never warn-only
    assert list(table.sample_ids) == sorted(table.sample_ids)
    assert table.A.shape == (7, 512) and table.A.dtype == np.float32 and table.logits.shape == (7, 3)
    assert table.checks["e25_max_relative_error"] <= latents.E25_RTOL
    assert table.checks["rows_failed"] == 0 and model.training is False
    assert deterministic_state() == deterministic_entry

    path = table.to_parquet(latents.latent_path(tmp_path, "cnxt_grid", 17, "full", "train"))
    assert path.as_posix().endswith("formal/cnxt_grid/seed17/full/A_train.parquet")
    back = pq.read_table(path)
    assert back.column_names[0] == "sample_id" and back.num_columns == 513
    assert back.column("sample_id").to_pylist() == list(table.sample_ids)
    np.testing.assert_array_equal(np.column_stack([back.column(c).to_numpy() for c in back.column_names[1:]]),
                                  table.A)
    assert path.with_suffix(".json").read_bytes().count(b"\r") == 0
    # the logits companion: aligned, typed, head-named and bound to this A file
    logits = pq.read_table(latents.logits_path(path))
    assert logits.column_names == ["sample_id", *(f"logit__{h}" for h in HEADS)]
    assert logits.column("sample_id").to_pylist() == list(table.sample_ids)
    back_table = latents.read_latent_table(path)
    assert back_table.heads == HEADS and back_table.sample_ids == table.sample_ids
    np.testing.assert_array_equal(back_table.A, table.A)
    np.testing.assert_array_equal(back_table.logits, table.logits)
    assert back_table.logits.dtype == np.float32 and back_table.checks == table.checks


def test_logits_companion_refuses_missing_heads_and_broken_bindings(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    freeze_encoders(tmp_path)
    table = latents.extract_latents(grid_model(), samples(4), partition="train", run_root=tmp_path, fit_id=FIT,
                                    checkpoint_sha256=H)
    target = latents.latent_path(tmp_path, "cnxt_grid", 17, "full", "train")
    with pytest.raises(latents.ExtractionCheckError):
        table.to_parquet(target)                                   # no head identifiers: logits cannot be persisted
    with pytest.raises(latents.ExtractionCheckError):
        latents.extract_latents(grid_model(), samples(4), partition="train", run_root=tmp_path, fit_id=FIT,
                                checkpoint_sha256=H, heads=HEADS[:2])
    table.heads = HEADS
    path = table.to_parquet(target)
    lpath = latents.logits_path(path)
    original = pq.read_table(lpath)
    reordered = original.take(pa.array([1, 0, 2, 3]))              # rows permuted: alignment broken
    pq.write_table(reordered.replace_schema_metadata(original.schema.metadata), lpath)
    with pytest.raises(latents.ExtractionCheckError):
        latents.read_latent_table(path)
    table.to_parquet(target)
    other = latents.extract_latents(grid_model(seed=5), samples(4), partition="train", run_root=tmp_path,
                                    fit_id=FIT, checkpoint_sha256=H, heads=HEADS)
    other_dir = tmp_path / "other"
    other.to_parquet(latents.latent_path(other_dir, "cnxt_grid", 17, "full", "train"))
    swapped = latents.latent_path(other_dir, "cnxt_grid", 17, "full", "train")
    lpath.write_bytes(latents.logits_path(swapped).read_bytes())  # a companion of another A file
    with pytest.raises(latents.ExtractionCheckError):
        latents.read_latent_table(path)


# --- L1 reader receipt (C23; additive, the reader's checks unchanged) ------------------------------------------------

OLD_TABLE_FIELDS = ("cell_id", "fit_id", "partition", "checkpoint_sha256", "sample_ids", "A", "logits",
                    "failed_sample_ids", "checks", "heads")


def written_latents(tmp_path):
    freeze_encoders(tmp_path)
    table = latents.extract_latents(grid_model(), samples(4), partition="train", run_root=tmp_path, fit_id=FIT,
                                    checkpoint_sha256=H, heads=HEADS)
    return table, table.to_parquet(latents.latent_path(tmp_path, "cnxt_grid", 17, "full", "train"))


def rebind(path, *, update=None, a_table=None, l_table=None):
    """Rewrite A, its logits and the sidecar coherently: ``update`` goes into all three metadata objects and both
    digests are re-bound, so the reader's self-consistency checks cannot notice (synthetic tampering)."""

    import pyarrow.parquet as pq

    lpath, side = latents.logits_path(path), path.with_suffix(".json")
    on_disk_a, on_disk_l = pq.read_table(path), pq.read_table(lpath)
    a_meta = {**json.loads(on_disk_a.schema.metadata[b"cxr_audit"]), **(update or {})}
    l_meta = {**json.loads(on_disk_l.schema.metadata[b"cxr_audit"]), **(update or {})}
    sidecar = {**json.loads(side.read_text(encoding="utf-8")), **(update or {})}
    a_tab = on_disk_a if a_table is None else a_table
    l_tab = on_disk_l if l_table is None else l_table
    pq.write_table(a_tab.replace_schema_metadata({"cxr_audit": json.dumps(a_meta)}), path)
    l_meta["a_sha256"] = sidecar["a_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    pq.write_table(l_tab.replace_schema_metadata({"cxr_audit": json.dumps(l_meta)}), lpath)
    sidecar["logits_sha256"] = hashlib.sha256(lpath.read_bytes()).hexdigest()
    side.write_text(json.dumps(sidecar), encoding="utf-8")
    return path


def test_latent_table_keeps_its_arity_equality_and_persisted_bytes(tmp_path):
    names = [f.name for f in dataclasses.fields(latents.LatentTable)]
    assert tuple(names) == (*OLD_TABLE_FIELDS, "receipt")                    # one trailing field, old order kept
    assert {f.name: f.compare for f in dataclasses.fields(latents.LatentTable)}["receipt"] is False
    assert tuple(f.name for f in dataclasses.fields(latents.LatentTable) if f.compare) == OLD_TABLE_FIELDS
    ids, A, L = ("s000", "s001"), np.zeros((2, 3), np.float32), np.zeros((2, 3), np.float32)
    seven = latents.LatentTable("cnxt_grid", FIT, "train", H, ids, A, L)
    ten = latents.LatentTable("cnxt_grid", FIT, "train", H, ids, A, L, ("s002",), {"rows_failed": 1}, HEADS)
    assert (seven.failed_sample_ids, seven.checks, seven.heads, seven.receipt) == ((), {}, (), None)
    assert (ten.failed_sample_ids, ten.checks, ten.heads, ten.receipt) == (("s002",), {"rows_failed": 1}, HEADS, None)
    with pytest.raises(TypeError):
        latents.LatentTable("cnxt_grid", FIT, "train", H, ids, A)            # six arguments: logits stays required
    ten.heads = HEADS[::-1]                                                  # still a mutable table
    ten.heads = HEADS
    # extraction never builds a receipt; a read-back one changes neither equality nor the persisted bytes
    table, path = written_latents(tmp_path)
    assert table.receipt is None
    back = latents.read_latent_table(path)
    assert back.receipt is not None
    one = latents.LatentTable("cnxt_grid", FIT, "train", H, ("s000",), np.ones((1, 1), np.float32),
                              np.ones((1, 1), np.float32), heads=HEADS[:1])          # 1x1: array == is unambiguous
    assert dataclasses.replace(one, receipt=back.receipt) == one
    assert dataclasses.replace(one, fit_id="S06-other") != one
    with_receipt = dataclasses.replace(table, receipt=back.receipt)
    other = with_receipt.to_parquet(latents.latent_path(tmp_path / "again", "cnxt_grid", 17, "full", "train"))
    for name in (path.name, latents.logits_path(path).name, path.with_suffix(".json").name):
        assert (other.parent / name).read_bytes() == (path.parent / name).read_bytes()
    sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert set(sidecar) == {"cell_id", "fit_id", "partition", "checkpoint_sha256", "ordered_id_sha256",
                            "ordered_id_hash_format", "n_rows", "dim_a", "heads", "a_sha256", "logits_file",
                            "logits_sha256", "failed_sample_ids", "checks"}


def test_reader_receipt_records_only_checked_values_and_is_owned_and_immutable(tmp_path):
    _, path = written_latents(tmp_path)
    lpath = latents.logits_path(path)
    receipt = latents.read_latent_table(path).receipt
    ids = [f"s{i:03d}" for i in range(4)]                                    # sorted, as extraction writes them
    assert receipt == latents.LatentReceipt(                                 # independent synthetic recomputation
        schema="cxr_audit.latent_reader_receipt/1", a_file="A_train.parquet", logits_file="logits_train.parquet",
        sidecar_file="A_train.json", a_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        logits_sha256=hashlib.sha256(lpath.read_bytes()).hexdigest(), file_digest_encoding="sha256_file_raw_bytes",
        rows=4, ordered_id_sha256=hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest(),
        row_hash_encoding="utf8_newline_join_no_trailing_newline", cell_id="cnxt_grid", fit_id=FIT,
        partition="train", checkpoint_sha256=H, heads=HEADS, atomicity="PARSE_THEN_HASH_SEPARATE_READS")
    assert all(type(getattr(receipt, f)) is str for f in receipt.__dataclass_fields__ if f not in ("rows", "heads"))
    assert type(receipt.rows) is int and type(receipt.heads) is tuple and all(type(h) is str for h in receipt.heads)
    assert not any("sidecar_sha256" in f or "checks" in f or "failed" in f for f in receipt.__dataclass_fields__)
    with pytest.raises(dataclasses.FrozenInstanceError):
        receipt.fit_id = "S06-other"
    out = receipt.to_dict()
    assert set(out) == set(receipt.__dataclass_fields__) and out["heads"] == list(HEADS)
    assert json.loads(json.dumps(out)) == out                                # plain JSON values
    out["heads"].append("Y_extra")
    out["fit_id"] = "S06-other"
    assert receipt.heads == HEADS and receipt.fit_id == FIT and receipt.to_dict()["heads"] == list(HEADS)


def test_reader_keeps_its_parse_then_hash_order_and_two_hash_calls(tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    _, path = written_latents(tmp_path)
    events = []
    real_text, real_table = Path.read_text, pq.read_table
    real_sha, real_ids = latents.sha256_file, latents.hash_ids

    def read_text(self, *args, **kwargs):
        events.append(("read_text", self.name))
        return real_text(self, *args, **kwargs)

    def read_table(source, *args, **kwargs):
        events.append(("read_table", Path(source).name))
        return real_table(source, *args, **kwargs)

    def sha256_file(source):
        events.append(("sha256_file", Path(source).name))
        return real_sha(source)

    def hash_ids(ids):
        events.append(("hash_ids", len(ids)))
        return real_ids(ids)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(pq, "read_table", read_table)
    monkeypatch.setattr(latents, "sha256_file", sha256_file)
    monkeypatch.setattr(latents, "hash_ids", hash_ids)
    back = latents.read_latent_table(path)
    assert events == [("read_text", "A_train.json"), ("read_table", "A_train.parquet"),
                      ("read_table", "logits_train.parquet"), ("hash_ids", 4),
                      ("sha256_file", "A_train.parquet"), ("sha256_file", "logits_train.parquet")]
    assert back.receipt is not None and back.receipt.atomicity == latents.LATENT_RECEIPT_ATOMICITY
    assert latents.LATENT_RECEIPT_ATOMICITY == "PARSE_THEN_HASH_SEPARATE_READS"


def test_reader_refusals_are_unchanged_and_build_no_receipt(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table, path = written_latents(tmp_path)
    target, lpath, side = path, latents.logits_path(path), path.with_suffix(".json")
    sidecar = json.loads(side.read_text(encoding="utf-8"))
    del sidecar["fit_id"]
    side.write_text(json.dumps(sidecar), encoding="utf-8")
    with pytest.raises(KeyError):                                            # missing metadata key
        latents.read_latent_table(path)
    table.to_parquet(target)
    side.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):                                          # malformed sidecar JSON
        latents.read_latent_table(path)
    table.to_parquet(target)
    pq.write_table(pq.read_table(lpath).replace_schema_metadata(None), lpath)
    with pytest.raises(TypeError):                                           # logits schema metadata missing
        latents.read_latent_table(path)
    table.to_parquet(target)
    a_tab = pq.read_table(path)
    a64 = a_tab.set_column(1, a_tab.schema.field(1).name, a_tab.column(1).cast(pa.float64()))
    rebind(path, a_table=a64)                                                # coherent, but not float32
    with pytest.raises(latents.ExtractionCheckError, match="float32"):
        latents.read_latent_table(path)
    table.to_parquet(target)
    rebind(path, update={"cell_id": "cnxt_gap"})
    side.write_text(side.read_text(encoding="utf-8").replace('"cnxt_gap"', '"cnxt_grid"'), encoding="utf-8")
    with pytest.raises(latents.ExtractionCheckError, match="cell_id differs"):
        latents.read_latent_table(path)
    table.to_parquet(target)
    assert latents.read_latent_table(path).receipt is not None              # a clean rewrite reads back normally


def test_reader_receipt_records_self_consistency_not_marker_authority(tmp_path):
    _, path = written_latents(tmp_path)
    rebind(path, update={"fit_id": "S06-cnxt_grid-s17-lr1e-03", "checkpoint_sha256": "b" * 64})
    back = latents.read_latent_table(path)                                   # coherent wrong strings: accepted
    assert (back.fit_id, back.checkpoint_sha256) == ("S06-cnxt_grid-s17-lr1e-03", "b" * 64)
    assert (back.receipt.fit_id, back.receipt.checkpoint_sha256) == ("S06-cnxt_grid-s17-lr1e-03", "b" * 64)
    with pytest.raises(latents.CheckpointNotFrozen):                         # the marker, not the reader, refuses
        latents.require_frozen_checkpoint(tmp_path, back.receipt.fit_id, back.receipt.checkpoint_sha256)


def test_unsupported_identity_or_head_metadata_keeps_the_ordinary_return_without_a_receipt(tmp_path):
    import pyarrow.parquet as pq

    table, path = written_latents(tmp_path)
    rebind(path, update={"partition": None})                                 # coherent JSON null
    back = latents.read_latent_table(path)
    assert back.partition is None and back.receipt is None and back.sample_ids == table.sample_ids
    np.testing.assert_array_equal(back.A, table.A)
    table.to_parquet(path)
    rebind(path, update={"fit_id": [FIT]})                                   # coherent container
    back = latents.read_latent_table(path)
    assert back.fit_id == [FIT] and back.receipt is None
    table.to_parquet(path)
    lpath = latents.logits_path(path)
    renamed = pq.read_table(lpath).rename_columns(["sample_id", "logit__1", "logit__2", "logit__3"])
    rebind(path, update={"heads": [1, 2, 3]}, l_table=renamed)               # coherent non-string heads
    back = latents.read_latent_table(path)
    assert back.heads == (1, 2, 3) and back.receipt is None
    np.testing.assert_array_equal(back.logits, table.logits)


def test_duplicate_ids_and_bad_fit_names_are_refused(tmp_path):
    freeze_encoders(tmp_path)
    dup = samples(2) + samples(1)
    with pytest.raises(latents.ExtractionCheckError):
        latents.extract_latents(grid_model(), dup, partition="train", run_root=tmp_path, fit_id=FIT,
                                checkpoint_sha256=H)
    with pytest.raises(ValueError):
        latents.latent_path(tmp_path, "cnxt_grid", 17, "fold", "train")


def test_non_finite_rows_are_excluded_and_listed(tmp_path):
    freeze_encoders(tmp_path)
    rows = samples(4)
    rows[0] = (rows[0][0], torch.full((3, 16, 16), float("nan")))
    table = latents.extract_latents(grid_model(), rows, partition="train", run_root=tmp_path, fit_id=FIT,
                                    checkpoint_sha256=H)
    assert table.failed_sample_ids == (rows[0][0],)
    assert rows[0][0] not in table.sample_ids and np.isfinite(table.A).all()


def test_e25_check_detects_a_mismatch():
    model = grid_model()
    with torch.no_grad():
        a, logits = model.latent_and_logits(torch.stack([x for _, x in samples(2)]))
    A, L = a.numpy(), logits.numpy()
    assert latents._e25_check(model, A, L)["e25_max_relative_error"] <= latents.E25_RTOL
    with pytest.raises(latents.ExtractionCheckError):
        latents._e25_check(model, A, L + 0.01)


def test_e25_check_is_per_object_so_a_large_row_cannot_mask_a_small_one():
    model = grid_model()
    with torch.no_grad():
        a, _ = model.latent_and_logits(torch.stack([x for _, x in samples(2)]))
    A = a.numpy().astype(np.float64)
    A[0] *= 1e4                                                    # one high-logit object, one ordinary object
    W = model.head.linear.weight.detach().double().numpy()
    b = model.head.linear.bias.detach().double().numpy()
    L = (A @ W.T + b).astype(np.float32)
    A = A.astype(np.float32)
    assert latents._e25_check(model, A, L)["e25_max_relative_error"] <= latents.E25_RTOL
    mass = np.abs(A[1].astype(np.float64) * W[0]).sum()
    bad = L.copy()
    bad[1, 0] += np.float32(1e-3 * mass)                          # a 1e-3 relative failure in the ordinary row
    assert 1e-3 * mass / np.abs(L.astype(np.float64) - b).max() < latents.E25_RTOL   # a batch-global norm misses it
    with pytest.raises(latents.ExtractionCheckError):
        latents._e25_check(model, A, bad)


def test_external_extraction_is_sealed_until_the_encoder_freeze(tmp_path):
    with pytest.raises(latents.FrozenFlagMissing):
        latents.extract_external(cohort="rsna", checkpoint_dir=tmp_path)
    with pytest.raises(ValueError):
        latents.extract_external(cohort="chexpert", checkpoint_dir=tmp_path)
    freeze_encoders(tmp_path)
    table = latents.extract_external("rsna", tmp_path, model=grid_model(), samples=samples(2), fit_id=FIT,
                                     checkpoint_sha256=H)
    assert table.partition == "external_rsna"


def test_alignment_check():
    latents.assert_aligned(["a", "b"], ("a", "b"))
    with pytest.raises(latents.ExtractionCheckError):
        latents.assert_aligned(["a", "b"], ["b", "a"])


# --- §8.5 attribution maps ------------------------------------------------------------------------------------------

def test_exact_grid_maps_sum_to_logit_minus_bias():
    model = grid_model()
    x = torch.stack([s for _, s in samples(3)])
    with torch.no_grad():
        logits = model(x).double().numpy()
        reference = model.cell_contributions(x).double().numpy()
    bias = model.head.linear.bias.detach().double().numpy()
    for h in range(3):
        C = attribution.exact_grid_maps(model, x, h)
        assert C.shape == (3, 4, 4) and C.dtype == np.float64
        np.testing.assert_allclose(C.sum(axis=(1, 2)), logits[:, h] - bias[h], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(C, reference[:, h], rtol=1e-5, atol=1e-6)


def test_gap_cells_have_no_exact_grid_attribution_but_have_grad_cam():
    torch.manual_seed(0)
    gap = AuditCell(ALL_CELLS["cnxt_gap"], nn.Conv2d(3, 768, 1), GAPHead(768, 2)).eval()
    x = torch.stack([s for _, s in samples(2)])
    with pytest.raises(TypeError):
        attribution.exact_grid_maps(gap, x, 0)
    cam = attribution.grad_cam(gap, x, 1)
    assert cam.shape == (2, 16, 16)


def test_grad_cam_is_relu_clipped_and_max_normalised():
    model = grid_model().train()
    x = torch.stack([s for _, s in samples(4)])
    cam = attribution.grad_cam(model, x, 0)
    assert model.training is True
    assert cam.shape == (4, 16, 16) and cam.min() >= 0 and cam.max() <= 1 + 1e-12
    peaks = cam.reshape(4, -1).max(axis=1)
    assert np.all((peaks == 0) | np.isclose(peaks, 1.0))
    canvas = attribution.to_canvas(cam)
    assert canvas.shape == (4, 512, 512)
    np.testing.assert_allclose(attribution.to_canvas(np.ones((1, 16, 16))), 1.0)


# --- §13.5.4 scoring against the boxes (E33) ------------------------------------------------------------------------

def test_block_coverage_is_exact_and_counts_overlaps_once():
    beta = ga.block_coverage([[0, 0, 128, 128]])
    assert beta[0, 0] == 1.0 and beta.sum() == 1.0
    beta = ga.block_coverage([[0, 0, 64, 128], [32, 0, 64, 128]])
    assert beta[0, 0] == pytest.approx(0.5) and beta.sum() == pytest.approx(0.5)
    beta = ga.block_coverage([[64, 64, 192, 192]])
    np.testing.assert_allclose(beta[:2, :2], 0.25)
    assert ga.union_area(np.array([[0, 0, 2, 2], [1, 1, 3, 3]])) == pytest.approx(7.0)


def test_boxes_outside_the_canvas_are_rejected():
    with pytest.raises(ValueError):
        ga.block_coverage([[-1, 0, 10, 10]])
    with pytest.raises(ValueError):
        ga.block_coverage([[10, 10, 5, 20]])


def test_e33_energy_and_pointing_on_the_grid():
    boxes = [[0, 0, 128, 128]]
    m = np.zeros((4, 4))
    m[0, 0], m[3, 3] = 3.0, 1.0
    assert ga.energy_inside(m, boxes) == pytest.approx(0.75)
    assert ga.pointing_hit(m, boxes) is True
    m[3, 3] = 5.0
    assert ga.pointing_hit(m, boxes) is False
    m_neg = -np.ones((4, 4))
    m_neg[0, 0] = 2.0
    assert ga.energy_inside(m_neg, boxes) == pytest.approx(1.0)
    assert np.isnan(ga.energy_inside(np.zeros((4, 4)), boxes))
    beta = ga.block_coverage([[100, 300, 400, 500]])
    assert ga.energy_inside(ga.null_maps("uniform", (4, 4)), [[100, 300, 400, 500]]) == pytest.approx(beta.mean())


def test_full_resolution_scoring_and_nulls():
    boxes = [[256, 256, 512, 512]]
    m = np.zeros((512, 512))
    m[300, 300] = 1.0
    assert ga.energy_inside(m, boxes) == 1.0 and ga.pointing_hit(m, boxes) is True
    centre = ga.null_maps("centre", (512, 512))
    assert centre.sum() == pytest.approx(1.0) and np.unravel_index(centre.argmax(), centre.shape) in {
        (255, 255), (255, 256), (256, 255), (256, 256)}
    assert ga.energy_inside(centre, boxes) == pytest.approx(0.25, abs=1e-9)
    grid_centre = ga.null_maps("centre", (4, 4))
    assert grid_centre.sum() == pytest.approx(1.0) and grid_centre[1:3, 1:3].min() == 0.25
    np.testing.assert_allclose(ga.block_sum(np.ones((16, 16))), 16.0)
    with pytest.raises(ValueError):
        ga.null_maps("edges", (4, 4))
