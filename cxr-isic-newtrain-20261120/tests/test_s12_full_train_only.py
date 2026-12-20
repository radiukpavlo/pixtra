"""PI FINAL 20261111-1923 items 1-2: the full-train-only S12 path, on synthetic run roots only.

Map to the allocation's tests: (a) :func:`test_a_full_transition_and_full_reconstructions_are_identical_to_the_joint`;
(b) :func:`test_b_reads_no_fold_table_and_keeps_the_g1a_gates_and_read_records`; (c)
:func:`test_c_every_cross_fit_item_is_typed_not_obtained_and_absent`; (d)
:func:`test_d_the_joint_full_transition_is_the_unchanged_computation` and
:func:`test_d_the_joint_receipt_keeps_its_producer_and_has_no_path_field`; (e) the ``test_e_*`` refusals.

PI FINAL 20261111-2035 (Q10 = (A)): identity is required when all six train tables hold the same rows (test (a)); a
fold-specific extraction failure gives the documented difference (``test_q10a_*``); the joint path is unchanged from
main, and the full-train-only receipt records the fitted row count and ids digest.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cxr_audit import cli
from cxr_audit.provenance.hashing import hash_ids, sha256_file
from cxr_audit.stageio import fitting, freeze, synthetic
from cxr_audit.stageio.common import context, read_frame
from cxr_audit.stageio.layout import FOLDS, Layout

CELL, SEED = "cnxt_grid", 17
PARTITIONS = ("train", "validation_select", "validation_gate", "test")
FOLD_FITS = tuple(f"fold{k}" for k in FOLDS)
GATES = [*(("s12_preflight", p) for p in fitting.LATENT_PARTITIONS),
         *(("s12_read", p) for p in ("train", *fitting.LATENT_PARTITIONS))]


def stage(root, *args) -> int:
    return cli.main([*args, "--run-root", str(root)])


def files(root) -> dict[str, str]:
    return {f.relative_to(root).as_posix(): sha256_file(f) for f in root.rglob("*") if f.is_file()}


def recording_gate(calls):
    real = freeze.latents_gate

    def gate(ctx, part, boundary):
        calls.append((boundary, part))
        return real(ctx, part, boundary)

    return gate


def fold_latent_files(root) -> list:
    ctx = context({"run_root": str(root)})
    return [p for fit in FOLD_FITS for part in PARTITIONS for p in freeze.latent_files(ctx, CELL, SEED, fit, part)]


def move_away(paths) -> None:
    for p in paths:
        p.rename(p.with_name(p.name + ".away"))


def restore(paths) -> None:
    for p in paths:
        p.with_name(p.name + ".away").rename(p)


def _extracted_root(base):
    root = base / "run"
    synthetic.build_synthetic_run(root, cells=(CELL,), seeds=(SEED,))
    for part in PARTITIONS:
        assert stage(root, "extract-latents", "--cell", CELL, "--seed", str(SEED), "--partition", part) == 0
    return root


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One root: the full-train-only path with every fold latent table moved away and its reads and gates recorded;
    its outputs kept; then the fold tables restored, the full-only receipt set aside, and the joint path run on the
    same latents."""

    mp = pytest.MonkeyPatch()
    mp.setenv(synthetic.ENV, "1")
    try:
        root = _extracted_root(tmp_path_factory.mktemp("s12_full_train_only"))
        L = Layout(root)
        folds = fold_latent_files(root)
        move_away(folds)                                 # no fold table exists while the full-only path runs
        gates, reads = [], []
        from cxr_audit.extract import latents

        real_read = latents.read_latent_table

        def read(path, *args, **kwargs):
            reads.append(Path(path).resolve())
            return real_read(path, *args, **kwargs)

        with pytest.MonkeyPatch.context() as inner:
            inner.setattr(freeze, "latents_gate", recording_gate(gates))
            inner.setattr(latents, "read_latent_table", read)
            assert stage(root, "transition-fit", "--cell", CELL, "--seed", str(SEED), "--full-train-only") == 0
        s12 = L.transition(CELL, SEED, "full").parent.parent
        receipt_path = s12 / fitting.FULL_TRAIN_ONLY_RECEIPT
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        cohorts = ["train_mapper_full", *receipt["reconstructed_partitions"]]
        full_only = {"T": L.transition(CELL, SEED, "full").read_bytes(),
                     "frames": {c: read_frame(L.reconstructed(CELL, SEED, c)) for c in cohorts}}
        cross = [s12 / fitting.S12_JOINT_RECEIPT, L.crossfit(CELL, SEED) / "semantic_gate.json",
                 *(L.transition(CELL, SEED, f) for f in (*FOLD_FITS, *freeze.MAPPER_FITS)),
                 *(L.reconstructed(CELL, SEED, c) for c in ("train_oof", "train_encoder_conditional",
                                                            *freeze.MAPPER_COHORTS[1:],
                                                            *(f"{p}_ens" for p in PARTITIONS[1:])))]
        absent = {p.relative_to(root).as_posix(): not p.exists() for p in cross}
        restore(folds)
        kept = receipt_path.with_name(receipt_path.name + ".kept")
        receipt_path.rename(kept)                        # the joint path refuses while the full-only receipt exists
        assert stage(root, "transition-fit", "--cell", CELL, "--seed", str(SEED)) == 0
        joint = {"T": L.transition(CELL, SEED, "full").read_bytes(),
                 "frames": {c: read_frame(L.reconstructed(CELL, SEED, c)) for c in cohorts},
                 "receipt": json.loads((s12 / fitting.S12_JOINT_RECEIPT).read_text(encoding="utf-8"))}
        yield {"root": root, "L": L, "gates": gates, "reads": reads, "folds": folds, "receipt": receipt,
               "full_only": full_only, "joint": joint, "absent": absent, "kept": kept, "receipt_path": receipt_path}
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    """A root with every latent table extracted and no S12 product, for refusals that must write nothing."""

    mp = pytest.MonkeyPatch()
    mp.setenv(synthetic.ENV, "1")
    try:
        yield _extracted_root(tmp_path_factory.mktemp("s12_fresh"))
    finally:
        mp.undo()


def test_a_full_transition_and_full_reconstructions_are_identical_to_the_joint(run):
    """Q10 = (A): identity on equal row sets; every latent table of this root holds the same rows."""

    from cxr_audit.extract.latents import read_latent_table
    from cxr_audit.stageio.common import load_transition

    L = run["L"]
    for part in PARTITIONS:
        assert len({read_latent_table(L.latent(CELL, SEED, f, part)).sample_ids for f in ("full", *FOLD_FITS)}) == 1
    assert run["full_only"]["T"] == run["joint"]["T"]              # identical bytes of the full-train T
    t = load_transition(run["L"].transition(CELL, SEED, "full"))
    assert np.isfinite(t.W).any()                                   # a real fit, not two empty files
    for cohort, frame in run["full_only"]["frames"].items():
        assert frame.equals(run["joint"]["frames"][cohort]), cohort


def test_b_reads_no_fold_table_and_keeps_the_g1a_gates_and_read_records(run):
    L = run["L"]
    fold_tables = {L.latent(CELL, SEED, f, p).resolve() for f in FOLD_FITS for p in PARTITIONS}
    assert run["reads"] and not set(run["reads"]) & fold_tables
    assert set(run["reads"]) <= {L.latent(CELL, SEED, "full", p).resolve() for p in PARTITIONS}
    assert run["gates"] == GATES                                    # the joint path's G1-a gate order, unchanged
    record = run["receipt"]["producer_receipts"]
    assert record["schema"] == freeze.PRODUCER_RECEIPTS_SCHEMA
    assert record["producer"] == fitting.FULL_TRAIN_ONLY_PRODUCER != freeze.S12_PRODUCER
    present = run["receipt"]["reconstructed_partitions"]          # a JSON object: its key order is not the read order
    assert [(r["fit"], r["partition"]) for r in record["reads"]] == [   # the planned order, as the G1-a gates
        ("full", "train"), *(("full", p) for p in fitting.LATENT_PARTITIONS if p in present)]


def test_c_every_cross_fit_item_is_typed_not_obtained_and_absent(run):
    receipt = run["receipt"]
    assert receipt["s12_path"] == fitting.FULL_TRAIN_ONLY_PATH
    assert receipt["not_obtained"] == {i: fitting.NOT_OBTAINED for i in fitting.FULL_TRAIN_ONLY_NOT_OBTAINED}
    assert len(fitting.FULL_TRAIN_ONLY_NOT_OBTAINED) == 11
    assert not {"calibrators", "decoders", "decoding", "mapper_files"} & set(receipt)
    assert set(receipt["files"]) == {"full"}
    assert all(run["absent"].values()), [k for k, v in run["absent"].items() if not v]
    fitted = run["full_only"]["frames"]["train_mapper_full"]["sample_id"].tolist()   # the fitted train rows
    assert receipt["n_train_rows"] == len(fitted) and receipt["train_ids_sha256"] == hash_ids(fitted)
    assert receipt["train_ids_hash_format"] == fitting.TRAIN_IDS_HASH_FORMAT == "provenance.hashing.hash_ids"


def test_d_the_joint_full_transition_is_the_unchanged_computation():
    from cxr_audit.transition import ridge

    rng = np.random.default_rng(7)
    n, k, l = 80, 6, 3
    groups = np.repeat(np.arange(40), 2).astype(str)
    folds = np.repeat(np.arange(40) % 5, 2)
    A_full = rng.normal(size=(n, k))
    A_cf = {f: A_full + rng.normal(scale=0.1, size=(n, k)) for f in range(5)}
    B = A_full[:, :l] @ rng.normal(size=(l, l)) + rng.normal(scale=0.2, size=(n, l))
    M = np.ones((n, l), dtype=bool)
    kinds = ["fraction"] * l                         # a registered kind (transforms.PRIMARY), real-valued B
    joint = ridge.fit_transitions(A_full, A_cf, B, M, groups, folds, kinds)
    before = ridge.fit_transition(A_full, B, M, groups, kinds, salt="full|inner")   # the pre-change expression
    alone = ridge.fit_full_transition(A_full, B, M, groups, kinds)
    for t in (joint.full, alone):
        assert np.array_equal(t.W, before.W, equal_nan=True) and np.array_equal(t.c, before.c, equal_nan=True)
        assert np.array_equal(t.lam, before.lam, equal_nan=True)
        assert np.array_equal(t.coords.V, before.coords.V)


def test_d_the_joint_receipt_keeps_its_producer_and_has_no_path_field(run):
    receipt = run["joint"]["receipt"]
    assert receipt["producer_receipts"]["producer"] == freeze.S12_PRODUCER
    assert "s12_path" not in receipt and "not_obtained" not in receipt
    assert "train_ids_sha256" not in receipt         # Q10 = (A): transition_fit.json keeps its bytes from main
    assert {"calibrators", "decoders", "mapper_files"} <= set(receipt)


def test_e_an_ambiguous_path_request_is_refused_before_anything_is_read(fresh):
    before = files(fresh)
    args = ("transition-fit", "--cell", CELL, "--seed", str(SEED), "--full-train-only")
    assert stage(fresh, *args, "--nonlinear-comparator") == cli.EXIT_REFUSED
    assert stage(fresh, *args, "--nonlinear-settings", "x.json") == cli.EXIT_REFUSED
    assert files(fresh) == before


def test_e_an_unplanned_full_table_is_refused_before_any_read(fresh, monkeypatch):
    before, calls = files(fresh), []
    planned = tuple(p for p in fitting.LATENT_PARTITIONS if p != "test")      # the present test table is unplanned
    monkeypatch.setattr(freeze, "planned_latent_partitions", lambda ctx, cell: planned)
    monkeypatch.setattr(freeze, "latents_gate", recording_gate(calls))
    assert stage(fresh, "transition-fit", "--cell", CELL, "--seed", str(SEED), "--full-train-only") == cli.EXIT_REFUSED
    assert calls == [] and files(fresh) == before


def test_e_the_joint_path_never_falls_back_when_fold_tables_are_missing(fresh):
    folds = fold_latent_files(fresh)
    move_away(folds)
    try:
        before = files(fresh)
        try:                         # the joint reader's own error on a missing fold table, unchanged by this path
            code = stage(fresh, "transition-fit", "--cell", CELL, "--seed", str(SEED))
        except OSError:
            code = cli.EXIT_REFUSED
        assert code == cli.EXIT_REFUSED
        after = files(fresh)
    finally:
        restore(folds)
    assert not any(r.endswith(fitting.FULL_TRAIN_ONLY_RECEIPT) for r in after)
    assert not any(r.endswith(fitting.S12_JOINT_RECEIPT) for r in after)
    assert {r: after.get(r) for r in before} == before


def test_e_the_two_paths_never_mix_in_one_unit(run):
    root, args = run["root"], ("transition-fit", "--cell", CELL, "--seed", str(SEED))
    before = files(root)
    assert stage(root, *args, "--full-train-only") == cli.EXIT_REFUSED     # joint products exist
    run["kept"].rename(run["receipt_path"])
    try:
        assert stage(root, *args) == cli.EXIT_REFUSED                      # the full-only receipt exists
    finally:
        run["receipt_path"].rename(run["kept"])
    assert files(root) == before


# --- PI FINAL 20261111-2035 (Q10 = (A)): the documented exception under a fold-specific extraction failure -------------

FAILED = ("train", "validation_select")                  # a fit partition and an evaluated partition


def drop_last_row(root, fit, part) -> str:
    """Rewrite one latent table as an extraction that excluded and listed its last row (S11's non-finite exclusion,
    ``extract/latents.py``), with A, logits and sidecar bound to each other again; returns the excluded id."""

    import dataclasses

    from cxr_audit.extract.latents import read_latent_table

    path = Layout(root).latent(CELL, SEED, fit, part)
    table = read_latent_table(path)
    dropped = table.sample_ids[-1]
    dataclasses.replace(table, sample_ids=table.sample_ids[:-1], A=table.A[:-1], logits=table.logits[:-1],
                        failed_sample_ids=(*table.failed_sample_ids, dropped), receipt=None).to_parquet(path)
    return dropped


@pytest.fixture(scope="module")
def fold_failure(tmp_path_factory):
    """One root whose fold0 encoder excluded one train row and one validation_select row that the full encoder kept;
    the full tables, B and the allocations are untouched. The full-train-only path runs first, then (its receipt set
    aside) the joint path on the same latents."""

    from cxr_audit.extract.latents import read_latent_table

    mp = pytest.MonkeyPatch()
    mp.setenv(synthetic.ENV, "1")
    try:
        root = _extracted_root(tmp_path_factory.mktemp("s12_fold_failure"))
        L = Layout(root)
        full_ids = {p: list(read_latent_table(L.latent(CELL, SEED, "full", p)).sample_ids) for p in FAILED}
        dropped = {p: drop_last_row(root, "fold0", p) for p in FAILED}
        cohorts = {"train": "train_mapper_full", "validation_select": "validation_select"}

        def outputs():
            return {"T": L.transition(CELL, SEED, "full").read_bytes(),
                    "ids": {p: read_frame(L.reconstructed(CELL, SEED, c))["sample_id"].tolist()
                            for p, c in cohorts.items()}}

        assert stage(root, "transition-fit", "--cell", CELL, "--seed", str(SEED), "--full-train-only") == 0
        s12 = L.transition(CELL, SEED, "full").parent.parent
        receipt_path = s12 / fitting.FULL_TRAIN_ONLY_RECEIPT
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        full_only = outputs()
        receipt_path.rename(receipt_path.with_name(receipt_path.name + ".kept"))
        assert stage(root, "transition-fit", "--cell", CELL, "--seed", str(SEED)) == 0
        joint = {**outputs(), "oof": read_frame(L.reconstructed(CELL, SEED, "train_oof"))["sample_id"].tolist(),
                 "receipt": json.loads((s12 / fitting.S12_JOINT_RECEIPT).read_text(encoding="utf-8"))}
        yield {"full_ids": full_ids, "dropped": dropped, "receipt": receipt, "full_only": full_only, "joint": joint}
    finally:
        mp.undo()


def test_q10a_a_fold_specific_failure_gives_the_documented_row_difference(fold_failure):
    """The full-train-only path fits and reconstructs the full table's rows; the joint path, unchanged from main, the
    six-table intersection. So the two full transitions differ: the documented exception of Q10 = (A)."""

    f = fold_failure
    for part in FAILED:
        assert f["dropped"][part] in f["full_ids"][part]
        assert f["full_only"]["ids"][part] == f["full_ids"][part]
        assert f["joint"]["ids"][part] == [s for s in f["full_ids"][part] if s != f["dropped"][part]]
    assert f["joint"]["oof"] == f["joint"]["ids"]["train"]           # joint train_mapper_full keeps the train_oof rows
    assert f["full_only"]["T"] != f["joint"]["T"]


def test_q10a_the_receipts_make_the_difference_visible(fold_failure):
    f = fold_failure
    train = f["full_ids"]["train"]
    assert f["receipt"]["n_train_rows"] == len(train) and f["receipt"]["train_ids_sha256"] == hash_ids(train)
    assert f["joint"]["receipt"]["n_train_rows"] == len(train) - 1               # the joint path's own count, as at main
    assert f["joint"]["receipt"]["rows_dropped"] == 1
    assert "train_ids_sha256" not in f["joint"]["receipt"]
