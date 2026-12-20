"""PI FINAL 20261111-1951 item 2: the data-support-only S13 producer, on synthetic run roots only.

Map to the allocation's items (narrowed commit B): (1) the producer:
:func:`test_1_the_report_holds_only_the_data_support_gates_and_names_its_producer`,
:func:`test_1_it_reads_only_b_the_allocations_and_the_full_train_only_rows` and the ``test_1_*`` refusals; (2)
:func:`test_2_its_support_entries_equal_the_joint_s13s`; (3) F8, in ``test_s17_decision_span_binding.py``
(``test_f8_*``); (4) S19 under D-F12 = data_support, in ``test_expected_scope.py``
(``test_data_support_takes_every_cells_members_from_either_s13_report``,
``test_the_reconstruction_gate_setting_is_unchanged_and_refuses_a_data_support_only_report``) and
:func:`test_4_the_s19_constants_restate_the_producers`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cxr_audit import cli
from cxr_audit.eval import expected_scope as es
from cxr_audit.provenance.hashing import hash_ids, sha256_file
from cxr_audit.stageio import fitting, synthetic
from cxr_audit.stageio.common import read_frame
from cxr_audit.stageio.layout import Layout

CELL, SEED = "cnxt_grid", 17
PARTITIONS = ("train", "validation_select", "validation_gate", "test")
UNIT = ("--cell", CELL, "--seed", str(SEED))


def stage(root, *args) -> int:
    return cli.main([*args, "--run-root", str(root)])


def files(root) -> dict[str, str]:
    return {f.relative_to(root).as_posix(): sha256_file(f) for f in root.rglob("*") if f.is_file()}


def recording(calls, real):
    def read(path, *args, **kwargs):
        calls.append(Path(path).resolve())
        return real(path, *args, **kwargs)

    return read


@pytest.fixture(scope="module")
def units(tmp_path_factory):
    """One root: the full-train-only S12, then the data-support-only S13 with its frame and latent reads recorded;
    its report kept; then the full-train-only receipt set aside and the joint S12 and joint S13 run on the same
    latents (the joint report replaces the first one at the same path)."""

    mp = pytest.MonkeyPatch()
    mp.setenv(synthetic.ENV, "1")
    try:
        root = tmp_path_factory.mktemp("s13_data_support_only") / "run"
        synthetic.build_synthetic_run(root, cells=(CELL,), seeds=(SEED,))
        for part in PARTITIONS:
            assert stage(root, "extract-latents", *UNIT, "--partition", part) == 0
        L = Layout(root)
        assert stage(root, "transition-fit", *UNIT, "--full-train-only") == 0
        s12 = L.transition(CELL, SEED, "full").parent.parent
        gate_path = L.crossfit(CELL, SEED) / "semantic_gate.json"
        rows_path = L.reconstructed(CELL, SEED, "train_mapper_full")
        rows_sha, ids = sha256_file(rows_path), read_frame(rows_path)["sample_id"].tolist()
        frames, latent_reads = [], []
        from cxr_audit.extract import latents

        with pytest.MonkeyPatch.context() as inner:
            inner.setattr(fitting, "read_frame", recording(frames, fitting.read_frame))
            inner.setattr(latents, "read_latent_table", recording(latent_reads, latents.read_latent_table))
            assert stage(root, "semantic-gate", *UNIT, "--data-support-only") == 0
        only = json.loads(gate_path.read_text(encoding="utf-8"))
        oof_absent = not L.reconstructed(CELL, SEED, "train_oof").exists()
        receipt = s12 / fitting.FULL_TRAIN_ONLY_RECEIPT
        kept = receipt.with_name(receipt.name + ".kept")
        receipt.rename(kept)                             # the joint S12 and S13 refuse while it exists
        assert stage(root, "transition-fit", *UNIT) == 0
        assert stage(root, "semantic-gate", *UNIT) == 0
        joint = json.loads(gate_path.read_text(encoding="utf-8"))
        yield {"root": root, "L": L, "only": only, "joint": joint, "frames": frames, "latent_reads": latent_reads,
               "rows_sha": rows_sha, "ids": ids, "oof_absent": oof_absent, "receipt": receipt, "kept": kept}
    finally:
        mp.undo()


def test_1_the_report_holds_only_the_data_support_gates_and_names_its_producer(units):
    report = units["only"]
    assert report["stage"] == "S13" and report["producer"] == fitting.DATA_SUPPORT_ONLY_PRODUCER
    assert report["s12_path"] == fitting.FULL_TRAIN_ONLY_PATH
    assert report["authority"] == "PI FINAL 20261111-1951 item 2"
    assert {k: report[k] for k in fitting.S13_RECONSTRUCTION_ITEMS} == dict.fromkeys(
        fitting.S13_RECONSTRUCTION_ITEMS, fitting.NOT_OBTAINED)
    assert report["support"] and fitting.is_data_support_only(report)
    assert not fitting.is_data_support_only(units["joint"]) and "producer" not in units["joint"]


def test_1_it_reads_only_b_the_allocations_and_the_full_train_only_rows(units):
    L, report, ids = units["L"], units["only"], units["ids"]
    assert units["frames"] == [L.reconstructed(CELL, SEED, "train_mapper_full").resolve()]
    assert units["latent_reads"] == [] and units["oof_absent"]          # no train_oof exists on that unit at all
    reads = report["producer_reads"]
    assert set(reads) == {"s12_rows", "b", "allocations"}
    assert reads["s12_rows"]["cohort"] == "train_mapper_full" and reads["s12_rows"]["sha256"] == units["rows_sha"]
    assert reads["s12_rows"]["rows"] == report["n_train_rows"] == len(ids)
    assert reads["s12_rows"]["ordered_row_sha256"] == hash_ids(ids)
    assert reads["b"]["selected_ordered_row_sha256"] == hash_ids(ids)
    assert len(reads["b"]["manifest"]["digest"]) == 64 and len(reads["b"]["payload"]["sha256"]) == 64
    assert [r["source"] for r in reads["allocations"]["receipts"]] == ["allocations"]
    assert reads["allocations"]["selected_ordered_row_sha256"] == hash_ids(ids)


def test_2_its_support_entries_equal_the_joint_s13s(units):
    only, joint = units["only"], units["joint"]
    assert only["support"] == joint["support"]
    assert only["n_train_rows"] == joint["n_train_rows"]
    assert fitting.support_passed(only) == fitting.support_passed(joint)


def test_1_neither_s13_runs_on_the_other_paths_unit_and_nothing_is_written(units):
    root, receipt, kept = units["root"], units["receipt"], units["kept"]
    before = files(root)
    assert stage(root, "semantic-gate", *UNIT, "--data-support-only") == cli.EXIT_REFUSED   # joint receipt exists
    kept.rename(receipt)
    try:
        assert stage(root, "semantic-gate", *UNIT) == cli.EXIT_REFUSED      # the full-train-only receipt exists
    finally:
        receipt.rename(kept)
    assert files(root) == before


def test_1_a_unit_without_the_full_train_only_receipt_is_refused_before_any_read(tmp_path, monkeypatch):
    monkeypatch.setenv(synthetic.ENV, "1")
    root = tmp_path / "run"
    synthetic.build_synthetic_run(root, cells=(CELL,), seeds=(SEED,))
    before = files(root)
    assert stage(root, "semantic-gate", *UNIT, "--data-support-only") == cli.EXIT_REFUSED
    assert files(root) == before


def test_4_the_s19_constants_restate_the_producers():
    assert es.DATA_SUPPORT_ONLY_PRODUCER == fitting.DATA_SUPPORT_ONLY_PRODUCER
    assert es.NOT_OBTAINED == fitting.NOT_OBTAINED
    assert es.S13_RECONSTRUCTION_ITEMS == fitting.S13_RECONSTRUCTION_ITEMS
