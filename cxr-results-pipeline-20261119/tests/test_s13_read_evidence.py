"""Open item O12 (non-rule pre-freeze schema R12 356ead64, section 9 O12; section 4.6): the joint S13's producer-time
read evidence ``semantic_gate.reads.json``, on synthetic run roots only.

O12's four tests: (1) the byte rule, :func:`test_1_the_report_bytes_equal_mains_on_the_same_inputs`; (2) the run id,
:func:`test_2_run_id_is_the_passed_run_id_or_null_and_the_report_bytes_do_not_change`; (3) the evidence fields, the
report binding and the write order, :func:`test_3_the_evidence_fields_and_its_binding_to_the_report_and_the_run`,
:func:`test_3_the_report_is_written_and_read_back_before_the_evidence` and
:func:`test_3_a_failed_write_leaves_no_evidence_fresh_or_the_prior_evidence_on_a_rerun`; (4)
:func:`test_4_the_data_support_only_producer_writes_no_evidence_file`.

The baselines do not come from the O12 code. Each is a ``stageio/fitting.py`` read from Git, pinned by size and
SHA-256 and compiled as its own module, as in the O7 commit-F byte test (tests/test_stageio_e2e.py):
- main's (482db2d), whose ``gate_stage`` writes the S13 report at main;
- the O12 base's (cfe0ad4f; its fitting.py is 21aac0d0's), whose ``data_support_only_stage`` writes the
  data-support-only report before O12.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import etm_read_audit as audit
import pytest

from cxr_audit import cli
from cxr_audit.provenance import gating
from cxr_audit.provenance.hashing import hash_ids, sha256_file
from cxr_audit.stageio import fitting, synthetic
from cxr_audit.stageio.common import DATASET, read_frame
from cxr_audit.stageio.layout import Layout

CELL, SEED = "cnxt_grid", 17
PARTITIONS = ("train", "validation_select", "validation_gate", "test")
UNIT = ("--cell", CELL, "--seed", str(SEED))
RUN_ID = "v4-S13-cnxt_grid-17-na-20261112T0000Z"           # an SOP-05 form label, passed unchanged as --run-id
FITTING = "src/cxr_audit/stageio/fitting.py"
MAIN = ("482db2d93be32c2f54592f38d5a978931a1e2c08", 70349,
        "f89ec3db17651c7f5fd5215d25990f99e8e62243c26238016cb1d7753c9e8c18")
BASE = ("cfe0ad4f9d9c11e90f6856f6dec1b6d31944a9d8", 85226,
        "b55e9a75f6f4f6228bb98c6ec9e84ed84c6c54ad429d7418f84fa70561570b96")
EVIDENCE_FIELDS = {"schema", "producer", "stage", "cell", "seed", "report", "run", "producer_reads"}


def stage(root, *args) -> int:
    return cli.main([*args, "--run-root", str(root)])


def _fitting_at(pin):
    """``stageio/fitting.py`` at a pinned commit as its own module object, compiled from the Git blob after its size
    and SHA-256 are checked against ``pin`` (as ``_evaluation_at_f`` in tests/test_stageio_e2e.py). It imports the
    same ``cxr_audit`` modules as the current code."""

    import subprocess
    import sys
    import types

    from cxr_audit.config import repo_root

    commit, size, digest = pin
    source = subprocess.run(["git", "show", f"{commit}:{FITTING}"], cwd=repo_root(), capture_output=True,
                            check=True).stdout
    assert (len(source), hashlib.sha256(source).hexdigest()) == (size, digest)
    module = types.ModuleType(f"cxr_audit.stageio._fitting_at_{commit[:8]}")
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, module.__name__, module)
        exec(compile(source, f"{commit}:{FITTING}", "exec"), module.__dict__)  # noqa: S102 - pinned source
    return module


@pytest.fixture(scope="module")
def unit(tmp_path_factory):
    """One synthetic root (Freeze 2 fixture, so ``FROZEN_ENCODERS.json`` exists).

    1. The full-train-only S12 and the data-support-only S13, first by the O12 code (CLI), then by the base's own
       ``data_support_only_stage``.
    2. With that receipt set aside: the joint S12, then main's own ``gate_stage`` (the baseline report).
    3. With that report removed: a fresh O12 S13 with ``--run-id`` (its opens recorded by the O7 read audit), then
       the O12 S13 again with ``--run-root`` alone.

    Each output is kept as it was written."""

    mp = pytest.MonkeyPatch()
    mp.setenv(synthetic.ENV, "1")
    try:
        root = tmp_path_factory.mktemp("s13_read_evidence") / "run"
        synthetic.build_synthetic_run(root, cells=(CELL,), seeds=(SEED,))
        for part in PARTITIONS:
            assert stage(root, "extract-latents", *UNIT, "--partition", part) == 0
        L = Layout(root)
        gate = L.crossfit(CELL, SEED) / "semantic_gate.json"
        evidence = L.crossfit(CELL, SEED) / fitting.S13_READ_EVIDENCE
        encoders = root / gating.FROZEN_ENCODERS
        assert encoders.is_file()
        assert stage(root, "transition-fit", *UNIT, "--full-train-only") == 0
        assert stage(root, "semantic-gate", *UNIT, "--data-support-only") == 0
        only = {"o12": gate.read_bytes(), "evidence": evidence.exists()}
        _fitting_at(BASE).data_support_only_stage(cell=CELL, seed=str(SEED), run_root=str(root))
        only |= {"base": gate.read_bytes(), "evidence_after_base": evidence.exists()}
        receipt = L.transition(CELL, SEED, "full").parent.parent / fitting.FULL_TRAIN_ONLY_RECEIPT
        receipt.rename(receipt.with_name(receipt.name + ".kept"))   # the joint S12 and S13 refuse while it exists
        assert stage(root, "transition-fit", *UNIT) == 0
        _fitting_at(MAIN).gate_stage(cell=CELL, seed=str(SEED), run_root=str(root))
        main = gate.read_bytes()
        main_evidence = evidence.exists()
        gate.unlink()                                               # the O12 S13 below is fresh: no prior pair
        with audit.recorded_opens(root) as events:
            assert stage(root, "semantic-gate", *UNIT, "--run-id", RUN_ID) == 0
        with_id = {"report": gate.read_bytes(), "evidence": evidence.read_bytes(), "events": list(events)}
        assert stage(root, "semantic-gate", *UNIT) == 0
        without_id = {"report": gate.read_bytes(), "evidence": evidence.read_bytes()}
        yield {"root": root, "L": L, "gate": gate, "evidence": evidence, "encoders_sha": sha256_file(encoders),
               "only": only, "main": main, "main_evidence": main_evidence, "with_id": with_id,
               "without_id": without_id}
    finally:
        mp.undo()


def test_1_the_report_bytes_equal_mains_on_the_same_inputs(unit):
    """The byte rule (FINAL 2217 item 3): on the same inputs, the O12 code's ``semantic_gate.json`` equals, byte for
    byte, the report main's own ``gate_stage`` writes; main wrote no evidence file, and the report holds none."""

    assert unit["with_id"]["report"] == unit["main"]
    assert unit["without_id"]["report"] == unit["main"]
    assert unit["main_evidence"] is False
    report = json.loads(unit["main"])
    assert "producer" not in report and "producer_reads" not in report and "run" not in report


def test_2_run_id_is_the_passed_run_id_or_null_and_the_report_bytes_do_not_change(unit):
    """R10 (Q14 = A): ``run.run_id`` is the ``--run-id`` passed, and ``null`` with ``--run-root`` alone. The report
    bytes are the same either way, and nothing else in the evidence changes."""

    with_id, without_id = json.loads(unit["with_id"]["evidence"]), json.loads(unit["without_id"]["evidence"])
    assert with_id["run"]["run_id"] == RUN_ID
    assert without_id["run"]["run_id"] is None
    assert unit["with_id"]["report"] == unit["without_id"]["report"]
    assert with_id["run"]["frozen_encoders_sha256"] == without_id["run"]["frozen_encoders_sha256"]
    assert {k: v for k, v in with_id.items() if k != "run"} == {k: v for k, v in without_id.items() if k != "run"}


def test_3_the_evidence_fields_and_its_binding_to_the_report_and_the_run(unit):
    """Section 4.6's fields, all present and no other: the constants, the unit (equal to the report's), the report's
    run-root path and the SHA-256 of its exact bytes as written, the run block, and the three producer-time reads
    in the section 4.8 shapes (the ``train_oof`` file bytes, its row count and ``sample_id`` order digest; the train
    B read; the allocations reader's selection identity)."""

    root, L = unit["root"], unit["L"]
    evidence, report_bytes = json.loads(unit["with_id"]["evidence"]), unit["with_id"]["report"]
    report = json.loads(report_bytes)
    assert set(evidence) == EVIDENCE_FIELDS
    assert evidence["schema"] == fitting.S13_READ_EVIDENCE_SCHEMA == "cxr_audit.s13_read_evidence/1"
    assert evidence["producer"] == fitting.S13_READ_EVIDENCE_PRODUCER == "semantic_gate"
    assert (evidence["stage"], evidence["cell"], evidence["seed"]) == (report["stage"], report["cell"],
                                                                       report["seed"]) == ("S13", CELL, SEED)
    assert evidence["report"] == {"file": unit["gate"].relative_to(root).as_posix(),
                                  "sha256": hashlib.sha256(report_bytes).hexdigest()}
    assert evidence["run"] == {"frozen_encoders_sha256": unit["encoders_sha"], "run_id": RUN_ID}
    reads = evidence["producer_reads"]
    assert set(reads) == {"s12_rows", "b", "allocations"}
    oof = L.reconstructed(CELL, SEED, "train_oof")
    ids = read_frame(oof)["sample_id"].tolist()
    assert len(ids) == report["n_train_rows"]
    assert reads["s12_rows"] == {"cohort": "train_oof", "file": oof.relative_to(root).as_posix(),
                                 "sha256": sha256_file(oof), "rows": len(ids), "ordered_row_sha256": hash_ids(ids)}
    assert reads["b"]["dataset"] == DATASET
    assert reads["b"]["payload"]["file"] == L.outcome(DATASET, "B", "train").name
    assert len(reads["b"]["manifest"]["digest"]) == 64 and len(reads["b"]["payload"]["sha256"]) == 64
    assert reads["b"]["selected_ordered_row_sha256"] == hash_ids(ids)
    assert [r["source"] for r in reads["allocations"]["receipts"]] == ["allocations"]
    assert reads["allocations"]["selected_ordered_row_sha256"] == hash_ids(ids)


def test_3_the_report_is_written_and_read_back_before_the_evidence(unit):
    """The write order, from the O7 read audit's recording of the fresh O12 S13: the ``train_oof`` file is opened to
    be hashed before it is parsed (two reads before the report); the report's temporary is written, then the report
    is read back (hashed), and only then is the evidence's temporary written. Nothing writes the evidence earlier."""

    root, events = unit["root"], unit["with_id"]["events"]
    rel = {"oof": unit["L"].reconstructed(CELL, SEED, "train_oof").relative_to(root).as_posix(),
           "report": unit["gate"].relative_to(root).as_posix(),
           "evidence": unit["evidence"].relative_to(root).as_posix()}
    seen = [(Path(p).as_posix(), w) for p, w in events]

    def at(suffix, write, after=-1):
        return next(i for i, (p, w) in enumerate(seen) if i > after and w is write and p.endswith(suffix))

    report_written = at(rel["report"] + ".tmp", True)
    assert sum(1 for p, w in seen[:report_written] if not w and p.endswith(rel["oof"])) >= 2
    report_read = at(rel["report"], False, report_written)
    evidence_written = at(rel["evidence"] + ".tmp", True, report_read)
    assert all(not p.endswith((rel["evidence"], rel["evidence"] + ".tmp"))
               for p, _ in seen[:evidence_written])
    assert audit.opened(events, root, write=True) >= {rel["report"] + ".tmp", rel["evidence"] + ".tmp"}


def test_3_a_failed_write_leaves_no_evidence_fresh_or_the_prior_evidence_on_a_rerun(unit, monkeypatch):
    """Section 4.6 "When it is written":
    - a fresh S13 (no prior pair) whose report write fails leaves no evidence file;
    - a re-run interrupted after a byte-identical report keeps the prior evidence, which still matches the report
      bytes (content-equivalent, admissible);
    - a re-run interrupted after a changed report keeps the prior evidence, which no longer matches (R22 refuses
      it).

    The changed report stands in for a re-run on changed inputs. The unit is restored by a complete run at the end."""

    root, gate, evidence = unit["root"], unit["gate"], unit["evidence"]
    monkeypatch.setenv(synthetic.ENV, "1")
    real = fitting.write_json
    options = {"cell": CELL, "seed": str(SEED), "run_root": str(root), "run_id": RUN_ID}

    def writer(fail: str, change_report: bool = False):
        def write(path, obj):
            if Path(path).name == fail:
                raise OSError(f"injected failure writing {fail}")
            if change_report and Path(path).name == "semantic_gate.json":
                obj = {**obj, "n_train_rows": obj["n_train_rows"] + 1}
            return real(path, obj)
        return write

    gate.unlink()
    evidence.unlink()
    with monkeypatch.context() as mp:
        mp.setattr(fitting, "write_json", writer("semantic_gate.json"))
        with pytest.raises(OSError, match="injected failure"):
            fitting.gate_stage(**options)
    assert not gate.exists()
    assert not evidence.exists()

    fitting.gate_stage(**options)
    prior = evidence.read_bytes()
    assert json.loads(prior)["report"]["sha256"] == sha256_file(gate)
    with monkeypatch.context() as mp:
        mp.setattr(fitting, "write_json", writer(fitting.S13_READ_EVIDENCE))
        with pytest.raises(OSError, match="injected failure"):
            fitting.gate_stage(**options)
    assert evidence.read_bytes() == prior
    assert json.loads(prior)["report"]["sha256"] == sha256_file(gate)       # unchanged report: still matches

    with monkeypatch.context() as mp:
        mp.setattr(fitting, "write_json", writer(fitting.S13_READ_EVIDENCE, change_report=True))
        with pytest.raises(OSError, match="injected failure"):
            fitting.gate_stage(**options)
    assert evidence.read_bytes() == prior
    assert json.loads(prior)["report"]["sha256"] != sha256_file(gate)       # changed report: no longer matches

    fitting.gate_stage(**options)
    assert gate.read_bytes() == unit["main"]
    assert evidence.read_bytes() == prior


def test_4_the_data_support_only_producer_writes_no_evidence_file(unit):
    """The data-support-only S13 keeps its ``producer_reads`` inside its own report (section 4.8) and writes no
    ``semantic_gate.reads.json``; its report bytes equal the base's own ``data_support_only_stage`` output, so the
    shared ``_producer_reads`` changed nothing there."""

    only = unit["only"]
    assert only["evidence"] is False
    assert only["evidence_after_base"] is False
    assert only["o12"] == only["base"]
    report = json.loads(only["o12"])
    assert report["producer"] == fitting.DATA_SUPPORT_ONLY_PRODUCER
    assert set(report["producer_reads"]) == {"s12_rows", "b", "allocations"}
    assert report["producer_reads"]["s12_rows"]["cohort"] == "train_mapper_full"
