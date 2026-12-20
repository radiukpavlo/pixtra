"""R2 producer read history (PI FINAL 1416, integrator request 1447): the S14 producers record what they read and
the rules freeze compares it, read by read, with the files it binds (``stageio.freeze``, *Producer read history*).

Synthetic tables written by the real ``LatentTable.to_parquet``; the slot, head and encoder authority is stubbed, as
in the decision-input tests of ``tests/test_stageio_freeze.py``. Authored, not run.
"""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest

from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.stageio import fitting, freeze
from cxr_audit.stageio.layout import Layout

CELL, HEAD = "cnxt_grid", "Y_pcgr_core"
SLOT = "S06-cnxt_grid-s17-lr1e-04"
VS = "validation_select"


def ctx_at(root):
    return SimpleNamespace(root=root, layout=Layout(root), synthetic=True)


def write_table(root, fit, part, *, seed=17, logits=(-1.0, 0.5, 2.0), fit_id=SLOT):
    np = pytest.importorskip("numpy")
    pytest.importorskip("pyarrow")
    from cxr_audit.extract.latents import LatentTable

    ids = ("r0", "r1", "r2")
    table = LatentTable(cell_id=CELL, fit_id=fit_id, partition=part, checkpoint_sha256="1" * 64, sample_ids=ids,
                        A=np.arange(2 * len(ids), dtype=np.float32).reshape(-1, 2),
                        logits=np.asarray(logits, dtype=np.float32)[:, None], heads=(HEAD,))
    return table.to_parquet(Layout(root).latent(CELL, seed, fit, part))


def write_s12(root, parts):
    path = Layout(root).transition(CELL, 17, "full").parent.parent / "transition_fit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"reconstructed_partitions": {p: 3 for p in parts}}), encoding="utf-8")
    return path


def stub_authority(monkeypatch, slot=SLOT):
    open_latents_gates(monkeypatch)                 # bare-root unit fixture; real authority is separate in e2e
    monkeypatch.setattr(freeze, "_expected_slot", lambda ctx, cell, seed, fit: slot)
    monkeypatch.setattr(freeze, "_expected_heads", lambda ctx: (HEAD,))
    monkeypatch.setattr(freeze, "_frozen_encoder", lambda ctx, fid, sha: None)


def open_latents_gates(monkeypatch, calls=None):
    """G1-a: record and pass each fresh latents gate call (these run roots hold no markers; the real gate is exercised
    on a built run root in ``tests/test_stageio_e2e.py``)."""

    calls = [] if calls is None else calls
    monkeypatch.setattr(freeze, "latents_gate", lambda ctx, part, boundary: calls.append((boundary, part)) or ())
    return calls


def inventory(ctx):
    bound, _ = freeze.resolve(ctx, freeze.threshold_input_items(ctx, CELL, 17), "FROZEN_RULES.json", ("transitions",))
    return bound["transitions"]


def recorded(root, monkeypatch):
    """Six ``validation_select`` tables, the producer history S14 writes into ``thresholds.json`` for them, and the
    inventory's digests of the eighteen files."""

    ctx = ctx_at(root)
    for fit in freeze.FITS:
        write_table(root, fit, VS)
    stub_authority(monkeypatch)
    reads: list = []
    fitting._latents(ctx, CELL, 17, VS, receipts=reads)
    path = ctx.layout.thresholds(CELL, 17)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cell": CELL, "seed": 17, "split": VS,
                                "producer_receipts": freeze.producer_record("thresholds", reads)}), encoding="utf-8")
    return ctx, path, inventory(ctx)


def problems(ctx, path, transitions):
    return freeze._producer_problems(ctx, path, CELL, 17, "thresholds", freeze.THRESHOLD_READS, transitions, {})


def codes(found):
    return sorted({code for code, _ in found})


def test_each_read_records_the_reader_digests_its_own_sidecar_digest_and_the_identity(tmp_path, monkeypatch):
    ctx, path, transitions = recorded(tmp_path, monkeypatch)
    history = json.loads(path.read_text(encoding="utf-8"))["producer_receipts"]
    assert (history["schema"], history["producer"]) == (freeze.PRODUCER_RECEIPTS_SCHEMA, "thresholds")
    reads = history["reads"]
    assert [(r["fit"], r["partition"]) for r in reads] == list(freeze.THRESHOLD_READS)
    for r in reads:
        files = freeze.latent_files(ctx, CELL, 17, r["fit"], VS)
        assert [r["a_file"], r["logits_file"], r["sidecar_file"]] == [f.relative_to(tmp_path).as_posix()
                                                                       for f in files]
        assert [r["a_sha256"], r["logits_sha256"], r["sidecar_sha256"]] == [sha256_file(f) for f in files]
        assert [r["a_sha256"], r["logits_sha256"], r["sidecar_sha256"]] == [transitions[r[k]] for k in (
            "a_file", "logits_file", "sidecar_file")]
        assert (r["fit_id"], r["heads"], r["rows"], r["checkpoint_sha256"]) == (SLOT, [HEAD], 3, "1" * 64)
        receipt = r["reader_receipt"]
        assert (receipt["a_sha256"], receipt["logits_sha256"]) == (r["a_sha256"], r["logits_sha256"])
        assert (receipt["partition"], receipt["cell_id"], receipt["a_file"]) == (VS, CELL, f"A_{VS}.parquet")
        assert "sidecar_sha256" not in receipt                   # the reader parses the sidecar and never hashes it
        assert r["atomicity"] == freeze.PRODUCER_ATOMICITY
    assert problems(ctx, path, transitions) == []


def test_without_a_sink_the_reader_is_unchanged_and_records_nothing(tmp_path, monkeypatch):
    ctx = ctx_at(tmp_path)
    for fit in freeze.FITS:
        write_table(tmp_path, fit, VS)

    def never(*args, **kwargs):
        raise AssertionError("a read without a sink recorded a producer receipt")

    monkeypatch.setattr(freeze, "producer_read", never)
    tables = fitting._latents(ctx, CELL, 17, VS)
    assert list(tables) == list(freeze.FITS) and all(t.receipt is not None for t in tables.values())


def test_out_of_fold_decisions_are_unchanged_by_the_sink_and_record_the_five_fold_reads(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    ctx = ctx_at(tmp_path)
    for k, logits in enumerate(((-1.0, 0.5, 2.0), (0.1, -0.2, 0.3), (2.0, 2.0, -2.0), (0.0, 0.0, 0.0), (1, 1, 1))):
        write_table(tmp_path, f"fold{k}", "train", logits=logits)
    ids, folds = ["r0", "r1", "r2"], np.asarray([0, 1, 2])
    thresholds = {f"fold{k}": {HEAD: {"temperature": 1.0 + k / 10, "threshold": 0.5}} for k in range(5)}
    plain = fitting.oof_decisions(ctx, CELL, 17, ids, folds, HEAD, thresholds)
    reads: list = []
    recorded_d = fitting.oof_decisions(ctx, CELL, 17, ids, folds, HEAD, thresholds, receipts=reads)
    assert np.array_equal(plain, recorded_d)
    assert [(r["fit"], r["partition"]) for r in reads] == list(freeze.DECISION_READS)


def test_a_read_without_a_matching_reader_receipt_is_refused_at_the_producer(tmp_path, monkeypatch):
    from cxr_audit.extract.latents import read_latent_table

    ctx, _, _ = recorded(tmp_path, monkeypatch)
    table = read_latent_table(freeze.latent_files(ctx, CELL, 17, "fold2", VS)[0])
    with pytest.raises(freeze.ProducerReceiptError) as exc:
        freeze.producer_read(ctx, CELL, 17, "fold2", VS, dataclasses.replace(table, receipt=None))
    assert exc.value.codes == ("PRODUCER_RECEIPT_MISSING",)
    write_table(tmp_path, "fold2", "train")
    foreign = read_latent_table(freeze.latent_files(ctx, CELL, 17, "fold2", "train")[0]).receipt
    for receipt in (foreign, dataclasses.replace(table.receipt, rows=4),
                    dataclasses.replace(table.receipt, fit_id="S08-cnxt_grid-s17-f2")):
        with pytest.raises(freeze.ProducerReceiptError) as exc:
            freeze.producer_read(ctx, CELL, 17, "fold2", VS, dataclasses.replace(table, receipt=receipt))
        assert exc.value.codes == ("PRODUCER_RECEIPT_MISMATCH",)
    assert isinstance(exc.value, freeze.FreezeError)                 # a refusal, never a crash (cli.EXIT_REFUSED)


def test_the_rules_inventory_binds_every_fold_validation_select_triple_once(tmp_path, monkeypatch):
    ctx = ctx_at(tmp_path)
    items = freeze.threshold_input_items(ctx, CELL, 17)
    base = f"formal/{CELL}/seed17"
    expected = [f"{base}/{fit}/{name}_{VS}.{ext}" for fit in freeze.FITS
                for name, ext in (("A", "parquet"), ("logits", "parquet"), ("A", "json"))]
    assert [it.rel for it in items] == expected
    assert all(it.group == "transitions" and not it.ne_allowed and it.missing for it in items)
    assert all(callable(it.check) for it in items)
    checks = []

    def identity(_ctx, _cell, _seed, fit, _cache):
        assert (_ctx, _cell, _seed) == (ctx, CELL, 17)
        checks.append(("identity", fit))
        return {"fit_id": SLOT, "heads": (HEAD,)}

    def table(_ctx, _cell, _seed, fit, part, expected_identity):
        assert (_ctx, _cell, _seed, part) == (ctx, CELL, 17, VS)
        assert expected_identity == {"fit_id": SLOT, "heads": (HEAD,)}
        checks.append(("table", fit))

    with monkeypatch.context() as mp:
        mp.setattr(freeze, "latents_gate", lambda c, p, b: checks.append(("gate", b, p)) or ())
        mp.setattr(freeze, "_decision_identity", identity)
        mp.setattr(freeze, "_latent_table", table)
        for it in items:
            it.check(tmp_path / it.rel)
    assert checks == [entry for fit in freeze.FITS for entry in (
        ("gate", "freeze_item", VS), ("identity", fit), ("table", fit),
        ("gate", "freeze_item", VS), ("gate", "freeze_item", VS))]
    skipped = freeze.threshold_input_items(ctx, CELL, 17, {expected[0]})
    assert [it.rel for it in skipped] == expected[3:]
    write_s12(tmp_path, (VS, "test"))                              # S12 reconstructed validation_select
    for part in (VS, "test"):                                      # G1-a: the full tables' presence decides the set
        write_table(tmp_path, "full", part)
    open_latents_gates(monkeypatch)
    scope = freeze.Scope("test", {CELL: (17, 23)}, (HEAD,), (CELL,))
    rels = [it.rel for it in freeze.rules_items(ctx, scope)]
    assert set(expected) <= set(rels) and rels.count(expected[0]) == 1      # each fit's table: one decision input
    assert {f"formal/{CELL}/seed23/fold{k}/A_{VS}.parquet" for k in range(5)} <= set(rels)


def test_a_self_consistent_rewrite_after_the_read_passes_the_inventory_but_not_the_history(tmp_path, monkeypatch):
    ctx, path, _ = recorded(tmp_path, monkeypatch)
    write_table(tmp_path, "fold2", VS, logits=(-1.0, 0.75, 2.0))      # A, logits and sidecar agree with each other
    transitions = inventory(ctx)                                      # every inventory check accepts the new files
    found = problems(ctx, path, transitions)
    assert codes(found) == ["PRODUCER_DIGEST_DIFFERS"]
    assert all("the fold2 validation_select read" in m for _, m in found)
    assert {"logits_sha256", "sidecar_sha256"} <= {m.split(": its ")[1].split(" ")[0] for _, m in found}


def _drop_history(data):
    data.pop("producer_receipts")


def _other_producer(data):
    data["producer_receipts"]["producer"] = "out_of_fold_decisions"


def _atomic_claim(data):
    data["producer_receipts"]["reads"][0]["atomicity"] = "ATOMIC_SNAPSHOT"


def _drop_read(data):
    data["producer_receipts"]["reads"].pop(3)


def _reorder(data):
    data["producer_receipts"]["reads"].reverse()


def _other_file(data):
    r = data["producer_receipts"]["reads"][2]
    r["a_file"] = r["a_file"].replace(VS, "train")


def _digest(data):
    r = data["producer_receipts"]["reads"][1]
    r["logits_sha256"] = r["reader_receipt"]["logits_sha256"] = "0" * 64


def _receipt_rows(data):
    data["producer_receipts"]["reads"][4]["reader_receipt"]["rows"] = 4


def _receipt_extra_field(data):
    data["producer_receipts"]["reads"][4]["reader_receipt"]["sidecar_sha256"] = "0" * 64


def _identity(data):
    r = data["producer_receipts"]["reads"][0]
    r["fit_id"] = r["reader_receipt"]["fit_id"] = "S08-cnxt_grid-s17-f0"


@pytest.mark.parametrize(("edit", "expected"), [
    (_drop_history, ["PRODUCER_RECEIPTS_MISSING"]),
    (_other_producer, ["PRODUCER_RECEIPTS_SCHEMA"]),
    (_atomic_claim, ["PRODUCER_RECEIPTS_SCHEMA"]),
    (_drop_read, ["PRODUCER_READ_SET_DIFFERS"]),
    (_reorder, ["PRODUCER_READ_SET_DIFFERS"]),
    (_other_file, ["PRODUCER_READ_SET_DIFFERS"]),
    (_digest, ["PRODUCER_DIGEST_DIFFERS"]),
    (_receipt_rows, ["PRODUCER_RECEIPT_MISMATCH"]),
    (_receipt_extra_field, ["PRODUCER_RECEIPT_MISMATCH"]),
    (_identity, ["PRODUCER_IDENTITY_DIFFERS"]),
])
def test_each_changed_history_is_refused_with_its_typed_code(tmp_path, monkeypatch, edit, expected):
    ctx, path, transitions = recorded(tmp_path, monkeypatch)
    data = json.loads(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert codes(problems(ctx, path, transitions)) == expected
    assert set(expected) <= set(freeze.PRODUCER_REFUSALS)


def test_an_unbound_file_or_a_foreign_authority_is_refused(tmp_path, monkeypatch):
    ctx, path, transitions = recorded(tmp_path, monkeypatch)
    sidecar = f"formal/{CELL}/seed17/fold4/A_{VS}.json"
    assert codes(problems(ctx, path, {k: v for k, v in transitions.items() if k != sidecar})) == [
        "PRODUCER_FILE_UNBOUND"]
    stub_authority(monkeypatch, slot="S08-cnxt_grid-s17-f0")
    assert codes(problems(ctx, path, transitions)) == ["PRODUCER_IDENTITY_DIFFERS"]
    stub_authority(monkeypatch)

    def unfrozen(ctx, fid, sha):
        raise freeze.FreezeError(f"{fid} is not listed in FROZEN_ENCODERS.json")

    monkeypatch.setattr(freeze, "_frozen_encoder", unfrozen)
    found = problems(ctx, path, transitions)
    assert codes(found) == ["PRODUCER_IDENTITY_DIFFERS"] and len(found) == 6


def test_the_typed_refusal_carries_every_problem_and_its_codes():
    err = freeze.ProducerReceiptError([("PRODUCER_DIGEST_DIFFERS", "a"), ("PRODUCER_FILE_UNBOUND", "b"),
                                       ("PRODUCER_DIGEST_DIFFERS", "c")], "FROZEN_RULES.json")
    assert isinstance(err, freeze.FreezeError)
    assert err.codes == ("PRODUCER_DIGEST_DIFFERS", "PRODUCER_FILE_UNBOUND") and len(err.problems) == 3
    assert str(err).startswith("FROZEN_RULES.json refused: PRODUCER_DIGEST_DIFFERS: a; PRODUCER_FILE_UNBOUND: b")
    assert len(set(freeze.PRODUCER_REFUSALS)) == len(freeze.PRODUCER_REFUSALS) == 9       # G1-a added one code
    assert freeze.PRODUCER_REFUSALS[-1] == "PRODUCER_PARTITION_UNPLANNED"


# --- the Y read history of thresholds.json (root ruling 1 of review 1611) -----------------------------------------

YIDS = ("r0", "r1", "r2")


def y_receipt(root, man, **change):
    """A C23 Y reader receipt of ``validation_select`` as ``contract.read_y_table`` builds it for ``man``."""

    from cxr_audit.provenance.hashing import sha256_json
    from cxr_audit.stageio import contract

    layout, vs = Layout(root), VS
    yfile, bfile = layout.outcome("padchest_gr", "Y", vs), layout.outcome("padchest_gr", "B", vs)
    mname = layout.contract("padchest_gr", "manifest").name
    fields = {"schema": contract.RECEIPT_SCHEMA, "source": "Y", "dataset": "padchest_gr", "partition": vs,
              "file": yfile.relative_to(root).as_posix(),
              "file_sha256": man["partition_files"][vs][yfile.name]["sha256"],
              "file_sha256_bound_by": f"{mname}:partition_files/{vs}/{yfile.name}/sha256",
              "file_digest_encoding": contract.RAW_FILE_DIGEST_ENCODING, "rows": 5,
              "ordered_row_sha256": man["partition_files"][vs][bfile.name]["ordered_row_sha256"],
              "ordered_row_checked_against": f"{mname}:partition_files/{vs}/{bfile.name}/ordered_row_sha256",
              "row_hash_encoding": contract.ROW_HASH_ENCODING, "manifest_sha256_json": sha256_json(man),
              "manifest_digest_encoding": contract.MANIFEST_DIGEST_ENCODING, "allocation_manifest_sha256_json": None,
              "fold_manifest_sha256": None, "fold_hash_encoding": None, "head_order": (HEAD,),
              "atomicity": contract.RECEIPT_ATOMICITY}
    return contract.SourceReceipt(**{**fields, **change})


def label_doc(root, monkeypatch):
    """A ``thresholds.json`` document with the six latent reads and the six Y reads S14 records for them, and a
    stubbed current manifest (no outcome payload exists or is read)."""

    from cxr_audit.provenance.hashing import hash_ids
    from cxr_audit.stageio import contract

    man = {"partition_files": {VS: {"Y_padchest_gr.parquet": {"sha256": "a" * 64},
                                    "B_padchest_gr.parquet": {"ordered_row_sha256": "b" * 64}}},
           "head_order": [HEAD]}
    monkeypatch.setattr(contract, "read_manifest", lambda *a, **k: man)
    receipt = y_receipt(root, man).to_dict()
    latent = [{"fit": f, "partition": p, "rows": len(YIDS), "ordered_id_sha256": hash_ids(YIDS)}
              for f, p in freeze.THRESHOLD_READS]
    labels = [{"schema": freeze.PRODUCER_LABEL_READ_SCHEMA, "fit": f, "partition": p, "source": "Y",
               "receipts": [dict(receipt)], "n": len(YIDS), "selected_ordered_row_sha256": hash_ids(YIDS),
               "head_order": [HEAD], "atomicity": freeze.PRODUCER_LABEL_ATOMICITY} for f, p in freeze.THRESHOLD_READS]
    return man, {"producer_receipts": freeze.producer_record("thresholds", latent),
                 "label_receipts": freeze.producer_label_record(labels)}


def label_codes(root, doc):
    return codes(freeze._label_problems(ctx_at(root), "thresholds.json", doc, {}))


def test_the_recorded_y_reads_of_the_current_source_pass(tmp_path, monkeypatch):
    from cxr_audit.stageio.contract import SourceReceipt

    _, doc = label_doc(tmp_path, monkeypatch)
    assert label_codes(tmp_path, doc) == []
    receipt = doc["label_receipts"]["reads"][0]["receipts"][0]      # the freeze's key set is the reader's own
    assert set(receipt) == {f.name for f in dataclasses.fields(SourceReceipt)}


def _y_drop(doc):
    doc.pop("label_receipts")


def _y_schema(doc):
    doc["label_receipts"]["producer"] = "out_of_fold_decisions"


def _y_drop_read(doc):
    doc["label_receipts"]["reads"].pop(3)


def _y_read_schema(doc):
    doc["label_receipts"]["reads"][2]["atomicity"] = "ATOMIC"


def _y_two_receipts(doc):
    r = doc["label_receipts"]["reads"][1]
    r["receipts"] = r["receipts"] * 2


def _y_envelope(doc):
    doc["label_receipts"]["reads"][0]["receipts"][0]["partition"] = "validation_gate"


def _y_extra_field(doc):
    doc["label_receipts"]["reads"][0]["receipts"][0]["parsed_values_sha256"] = "c" * 64


def _y_selection(doc):
    doc["label_receipts"]["reads"][4]["selected_ordered_row_sha256"] = "d" * 64


def _y_count(doc):
    doc["label_receipts"]["reads"][4]["n"] = 2


def _y_stale_source(doc):
    for r in doc["label_receipts"]["reads"]:
        r["receipts"][0]["file_sha256"] = "e" * 64        # one source, but not the current manifest's


def _y_mixed_source(doc):
    doc["label_receipts"]["reads"][5]["receipts"][0]["rows"] = 6


@pytest.mark.parametrize(("edit", "expected"), [
    (_y_drop, "PRODUCER_LABEL_RECEIPTS_MISSING"), (_y_schema, "PRODUCER_LABEL_RECEIPTS_SCHEMA"),
    (_y_drop_read, "PRODUCER_LABEL_READ_SET_DIFFERS"), (_y_read_schema, "PRODUCER_LABEL_RECEIPTS_SCHEMA"),
    (_y_two_receipts, "PRODUCER_LABEL_RECEIPT_MISMATCH"), (_y_envelope, "PRODUCER_LABEL_RECEIPT_MISMATCH"),
    (_y_extra_field, "PRODUCER_LABEL_RECEIPT_MISMATCH"), (_y_selection, "PRODUCER_LABEL_SELECTION_DIFFERS"),
    (_y_count, "PRODUCER_LABEL_SELECTION_DIFFERS"), (_y_stale_source, "PRODUCER_LABEL_SOURCE_DIFFERS"),
    (_y_mixed_source, "PRODUCER_LABEL_SOURCE_DIFFERS")])
def test_each_y_history_edit_is_refused_with_its_code(tmp_path, monkeypatch, edit, expected):
    _, doc = label_doc(tmp_path, monkeypatch)
    edit(doc)
    assert label_codes(tmp_path, doc) == [expected]


def test_a_manifest_changed_after_the_reads_is_refused(tmp_path, monkeypatch):
    man, doc = label_doc(tmp_path, monkeypatch)
    man["partition_files"][VS]["Y_padchest_gr.parquet"]["sha256"] = "f" * 64   # Y rewritten and re-bound after S14
    found = freeze._label_problems(ctx_at(tmp_path), "thresholds.json", doc, {})
    assert codes(found) == ["PRODUCER_LABEL_SOURCE_DIFFERS"] and len(found) == 6


def test_the_producer_refuses_a_y_read_without_its_receipt_or_envelope(tmp_path):
    np = pytest.importorskip("numpy")
    from cxr_audit.stageio.contract import YTable

    table = SimpleNamespace(sample_ids=YIDS)
    bare = YTable("padchest_gr", YIDS, np.asarray([VS] * 3), (HEAD,), np.zeros((3, 1)), np.zeros((3, 1)))
    with pytest.raises(freeze.ProducerReceiptError) as exc:
        freeze.producer_label_read(ctx_at(tmp_path), "full", bare, table)
    assert exc.value.codes == ("PRODUCER_LABEL_RECEIPT_MISSING",)
    man = {"partition_files": {VS: {"Y_padchest_gr.parquet": {"sha256": "a" * 64},
                                    "B_padchest_gr.parquet": {"ordered_row_sha256": "b" * 64}}}}
    foreign = dataclasses.replace(bare, receipts=(y_receipt(tmp_path, man, partition="validation_gate"),))
    with pytest.raises(freeze.ProducerReceiptError) as exc:
        freeze.producer_label_read(ctx_at(tmp_path), "full", foreign, table)
    assert exc.value.codes == ("PRODUCER_LABEL_RECEIPT_MISMATCH",)


@pytest.mark.parametrize("bad", [1, [{"fit": []}]], ids=["non_list_reads", "unhashable_fit"])
def test_malformed_latent_history_gives_label_refusals_instead_of_a_type_error(tmp_path, monkeypatch, bad):
    _, doc = label_doc(tmp_path, monkeypatch)
    doc["producer_receipts"]["reads"] = bad
    assert label_codes(tmp_path, doc) == ["PRODUCER_LABEL_SELECTION_DIFFERS"]


def refusing(exc, calls):
    def read_manifest(*args, **kwargs):
        calls.append(args)
        raise exc
    return read_manifest


@pytest.mark.parametrize("make", [
    lambda c: c.ContractError(c.REAL_INPUT_HOLD), lambda c: c.ContractError("built against another registry"),
    lambda c: FileNotFoundError("manifest.json"), lambda c: json.JSONDecodeError("Expecting value", "", 0)],
    ids=["real_input_hold", "registry", "missing", "not_json"])
def test_a_refused_manifest_read_is_one_typed_label_refusal_per_record_and_is_read_once(tmp_path, monkeypatch, make):
    from cxr_audit.stageio import contract

    _, doc = label_doc(tmp_path, monkeypatch)
    calls: list = []
    monkeypatch.setattr(contract, "read_manifest", refusing(make(contract), calls))
    ctx, cache = ctx_at(tmp_path), {}
    for rel in ("thresholds/a/thresholds.json", "thresholds/b/thresholds.json"):
        found = freeze._label_problems(ctx, rel, doc, cache)
        assert codes(found) == ["PRODUCER_LABEL_MANIFEST_REFUSED"] and len(found) == 1 and rel in found[0][1]
    assert len(calls) == 1                                    # one attempt per freeze; the refusal is cached


def test_a_programmer_error_in_the_manifest_read_is_not_swallowed(tmp_path, monkeypatch):
    from cxr_audit.stageio import contract

    _, doc = label_doc(tmp_path, monkeypatch)
    monkeypatch.setattr(contract, "read_manifest", refusing(TypeError("a programmer error"), []))
    with pytest.raises(TypeError, match="a programmer error"):
        freeze._label_problems(ctx_at(tmp_path), "thresholds.json", doc, {})


def test_a_refused_manifest_read_keeps_the_independent_latent_history_problems(tmp_path, monkeypatch):
    """The discriminating refusal control: with the manifest refused (on fd2f7cf a raw ``ContractError`` left
    ``producer_history_problems`` and pre-empted every other problem), the history check now returns its
    latent-history problem beside the typed label refusal, for ``freeze_rules`` to raise as one
    ``ProducerReceiptError``."""

    from cxr_audit.stageio import contract

    ctx, path, transitions = recorded(tmp_path, monkeypatch)
    _, labelled = label_doc(tmp_path, monkeypatch)
    doc = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**doc, "label_receipts": labelled["label_receipts"]}), encoding="utf-8")
    monkeypatch.setattr(contract, "read_manifest", refusing(contract.ContractError(contract.REAL_INPUT_HOLD), []))
    changed = {**transitions, next(iter(transitions)): "0" * 64}
    found = freeze.producer_history_problems(ctx, freeze.Scope("test", {CELL: (17,)}, (), ()), changed)
    assert codes(found) == ["PRODUCER_DIGEST_DIFFERS", "PRODUCER_LABEL_MANIFEST_REFUSED"]


def test_the_label_codes_are_separate_from_the_latent_codes():
    assert len(set(freeze.PRODUCER_LABEL_REFUSALS)) == len(freeze.PRODUCER_LABEL_REFUSALS) == 8
    assert not set(freeze.PRODUCER_LABEL_REFUSALS) & set(freeze.PRODUCER_REFUSALS)


# --- G1-a: S12's own read history (integrator allocation 1939) ------------------------------------------------------

def s12_recorded(root, monkeypatch, seed=17, parts=(VS,)):
    """The six ``train`` tables and all six fits of ``parts`` at ``seed``, the read history S12 writes into
    ``transition_fit.json`` for them (``fitting._latents`` with a sink, in S12's order) and the inventory's digests of
    the decision inputs ``rules_items`` binds for that construction set. Returns the context, the receipt path, the
    inventory and the gate record."""

    ctx = ctx_at(root)
    for fit in freeze.FITS:
        for part in ("train", *parts):
            write_table(root, fit, part, seed=seed)
    stub_authority(monkeypatch)
    gates = open_latents_gates(monkeypatch)
    reads: list = []
    for part in ("train", *parts):
        fitting._latents(ctx, CELL, seed, part, receipts=reads)
    path = Layout(root).transition(CELL, seed, "full").parent.parent / "transition_fit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"stage": "S12", "cell": CELL, "seed": seed,
                                "reconstructed_partitions": {p: 3 for p in parts},
                                "producer_receipts": freeze.producer_record(freeze.S12_PRODUCER, reads)}),
                    encoding="utf-8")
    bound, _ = freeze.resolve(ctx, freeze.decision_input_items(ctx, CELL, seed, parts), "FROZEN_RULES.json",
                              ("transitions",))
    gates.clear()
    return ctx, path, bound["transitions"], gates


def s12_codes(ctx, transitions, seed=17, cell=CELL):
    return codes(freeze.s12_history_problems(ctx, freeze.Scope("test", {cell: (seed,)}, (), ()), transitions))


def test_s12_records_its_own_reads_and_the_history_passes_against_the_inventory(tmp_path, monkeypatch):
    ctx, path, transitions, gates = s12_recorded(tmp_path, monkeypatch)
    history = json.loads(path.read_text(encoding="utf-8"))["producer_receipts"]
    assert (history["schema"], history["producer"]) == (freeze.PRODUCER_RECEIPTS_SCHEMA, freeze.S12_PRODUCER)
    assert [(r["fit"], r["partition"]) for r in history["reads"]] == list(freeze.s12_expected_reads((VS,)))
    assert len(history["reads"]) == 12
    assert s12_codes(ctx, transitions) == []
    assert gates == [("freeze_history", p) for p in fitting.LATENT_PARTITIONS]     # a fresh gate before each probe


def test_the_full_train_read_of_a_stability_seed_is_bound_and_compared(tmp_path, monkeypatch):
    ctx, _path, transitions, _ = s12_recorded(tmp_path, monkeypatch, seed=23)
    assert f"formal/{CELL}/seed23/full/A_train.parquet" in transitions               # G1-a: bound at every seed
    assert s12_codes(ctx, transitions, seed=23) == []
    write_table(tmp_path, "full", "train", seed=23, logits=(-1.0, 0.75, 2.0))        # rewritten after S12 read it
    bound, _ = freeze.resolve(ctx, freeze.decision_input_items(ctx, CELL, 23, (VS,)), "FROZEN_RULES.json",
                              ("transitions",))                                       # self-consistent: accepted
    found = freeze.s12_history_problems(ctx, freeze.Scope("test", {CELL: (23,)}, (), ()), bound["transitions"])
    assert codes(found) == ["PRODUCER_DIGEST_DIFFERS"] and all("the full train read" in m for _, m in found)


def _s12_drop_history(data):
    data.pop("producer_receipts")


def _s12_drop_train_read(data):
    data["producer_receipts"]["reads"].pop(0)


def _s12_other_producer(data):
    data["producer_receipts"]["producer"] = "thresholds"


@pytest.mark.parametrize(("edit", "expected"), [
    (_s12_drop_history, ["PRODUCER_RECEIPTS_MISSING"]), (_s12_drop_train_read, ["PRODUCER_READ_SET_DIFFERS"]),
    (_s12_other_producer, ["PRODUCER_RECEIPTS_SCHEMA"])])
def test_each_changed_s12_history_is_refused_with_its_typed_code(tmp_path, monkeypatch, edit, expected):
    ctx, path, transitions, _ = s12_recorded(tmp_path, monkeypatch)
    data = json.loads(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert s12_codes(ctx, transitions) == expected


def test_a_planned_partition_created_after_s12_is_a_read_set_difference_not_a_grant(tmp_path, monkeypatch):
    ctx, _, transitions, _ = s12_recorded(tmp_path, monkeypatch)
    write_table(tmp_path, "full", "validation_gate")                 # a late file: present now, never read by S12
    assert s12_codes(ctx, transitions) == ["PRODUCER_READ_SET_DIFFERS"]


def test_a_present_unplanned_full_table_is_reported_and_never_bound(tmp_path, monkeypatch):
    ref = "rn50_gap_v3ref"                                            # planned: pooled validation and test only
    ctx = ctx_at(tmp_path)
    open_latents_gates(monkeypatch)
    table = Layout(tmp_path).latent(ref, 17, "full", "external_rsna")
    table.parent.mkdir(parents=True)
    table.write_bytes(b"not read")
    receipt = Layout(tmp_path).transition(ref, 17, "full").parent.parent / "transition_fit.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"stage": "S12", "cell": ref, "seed": 17}), encoding="utf-8")
    found = freeze.s12_history_problems(ctx, freeze.Scope("test", {ref: (17,)}, (), ()), {})
    assert codes(found) == ["PRODUCER_PARTITION_UNPLANNED", "PRODUCER_RECEIPTS_MISSING"]
    assert "external_rsna" in found[0][1]
    assert not any("external_rsna" in it.rel for it in freeze.decision_input_items(
        ctx, ref, 17, freeze.s12_partitions(ctx, ref, 17, "freeze_construction")))


def test_a_history_gate_refusal_propagates_unchanged(tmp_path, monkeypatch):
    from cxr_audit.provenance.gating import PartitionAccessError

    ctx, _, transitions, _ = s12_recorded(tmp_path, monkeypatch)

    def refuse(ctx, part, boundary):
        if part == "validation_gate":
            raise PartitionAccessError(f"injected {boundary} refusal of {part}")
        return ()

    monkeypatch.setattr(freeze, "latents_gate", refuse)
    with pytest.raises(PartitionAccessError, match="injected freeze_history refusal of validation_gate") as exc:
        freeze.s12_history_problems(ctx, freeze.Scope("test", {CELL: (17,)}, (), ()), transitions)
    assert not isinstance(exc.value, freeze.ProducerReceiptError)    # a permission refusal, never a history code
