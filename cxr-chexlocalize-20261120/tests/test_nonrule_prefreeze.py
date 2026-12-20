"""INC-1 of the outcome-(ii) increment (O1, O5, O9 and their O10 record-side tests): the non-rule pre-freeze record
``NONRULE_PREFREEZE.json`` of schema R13 (``ad5f68cd``, docs/protocols/NONRULE_PREFREEZE_RECORD_SCHEMA_DRAFT.md), with
schema R14's evidence contract and evidence location (``a84b5437``, section 5.3) and schema R16's pin-then-reopen
evidence path admission (``49e5b7e5``, section 5.3), on synthetic run roots only.

One module root holds a mixed scope: the primary cell ``cnxt_grid`` seed 17 on the joint S12 path (joint S13 run with
``--run-id``, so its read evidence carries the run id) and ``cnxt_gap`` seed 17 on the full-train-only path (with its
data-support-only S13). The record is written once by ``rule-discovery --freeze-nonrule``; every reader test then
changes one thing (a record copy with a recomputed body hash, or a file restored afterwards) and checks the typed code.

Labelled synthetic stand-ins (ruling 20261111-224400Z items 1 and 3): the DR-7, DR-8 and DR-9 pins
(:data:`SYNTHETIC_DR`), the measured git state (:func:`fake_git`), the container hostname and the host's container
evidence file, the outcome input file. None is evidence of anything, and none authorizes a run.

Deferred to INC-2 (S15 gate, O6): R8b, R13's comparison with S15's measured identity, R15's read admission, R18, R14's
S15-artifact ordering and the instrumented Phase A test of the S15 gate. Not in INC-1: the gates.yaml test (O2, DR-7).
"""

from __future__ import annotations

import contextlib
import datetime
import functools
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import etm_read_audit as audit
import pytest

from cxr_audit import cli, stages
from cxr_audit.config import repo_root
from cxr_audit.provenance import gating
from cxr_audit.provenance.hashing import sha256_file, sha256_json
from cxr_audit.stageio import evaluation, fitting, freeze, synthetic
from cxr_audit.stageio.common import DATASET, context
from cxr_audit.stageio.contract import ContractError

JOINT, ONLY, SEED = "cnxt_grid", "cnxt_gap", 17
PARTITIONS = ("train", "validation_select", "validation_gate", "test")
RUN_ID = "v4-S10-all-17-na-20261112T0000Z"            # the one run-root label (schema section 4.6), SOP-05 form
OTHER_RUN_ID = "v4-S10-all-17-na-20261112T0100Z"
REAL_PINS = freeze.NONRULE_DECISIONS                  # read at import, before the module fixture patches it
SYNTHETIC_DR = tuple((name, f"SYNTHETIC-TEST-ONLY pin, not the adopted {name} row", digit * 64)
                     for name, digit in (("DR-7", "7"), ("DR-8", "8"), ("DR-9", "9")))
CONTAINER = "c" * 64
EVIDENCE = {"container_id": CONTAINER, "image_id": "sha256:" + "f" * 64, "container_name": "synthetic-test-only",
            "inspect_utc": "2026-11-12T00:00:00Z",
            "inspect_argv": ["docker", "inspect", "--format", "{{.Id}} {{.Image}} {{.Name}}", "synthetic-test-only"]}
ARGV = EVIDENCE["inspect_argv"]
EVIDENCE_PATH = Path(freeze.EXECUTION_EVIDENCE) / f"{CONTAINER}.json"     # the run-root contract path (schema R14)
BAD_EVIDENCE = {                                  # one breach of the section 5.3 evidence contract each (schema R14)
    "field": {k: v for k, v in EVIDENCE.items() if k != "container_name"},
    "unknown": {**EVIDENCE, "note": "x"},
    "image": {**EVIDENCE, "image_id": "f" * 64},
    "null": {**EVIDENCE, "container_name": None},
    "empty": {**EVIDENCE, "container_name": ""},
    "name_form": {**EVIDENCE, "container_name": "/synthetic-test-only"},
    "utc_form": {**EVIDENCE, "inspect_utc": "2026-11-12 00:00:00Z"},
    "utc_instant": {**EVIDENCE, "inspect_utc": "2026-02-30T00:00:00Z"},
    "argv_string": {**EVIDENCE, "inspect_argv": " ".join(ARGV)},
    "argv_shape": {**EVIDENCE, "inspect_argv": ARGV[:4]},
    "argv_empty_item": {**EVIDENCE, "inspect_argv": [*ARGV[:3], "", ARGV[4]]},
    "argv_format": {**EVIDENCE, "inspect_argv": [*ARGV[:3], "{{.Id}} {{.Image}}", ARGV[4]]},
    "argv_target": {**EVIDENCE, "inspect_argv": [*ARGV[:4], "another-container"]},
}
OUTCOME = {"determination": {"ref": "requests/20000101-0000_PI_SYNTHETIC_TEST_ONLY_outcome_ii_FINAL.md",
                             "sha256": "d" * 64, "utc": "2000-01-01T00:00:00Z"},
           "w1_w4_acceptance": [{"ref": "SYNTHETIC-TEST-ONLY W1 and W4 acceptance", "sha256": "e" * 64}],
           "crossfit_track": "fits_completed_accepted", "scope_records": []}
COMMIT = "a" * 40
MAIN = "482db2d93be32c2f54592f38d5a978931a1e2c08"
MAIN_FREEZE = ("src/cxr_audit/stageio/freeze.py", 122849,
               "11eb3d5a17b944bbb32dfeef99a32284f3f02ac7a51e3fbba88e18357a063ba6")
MAIN_STAGES = ("src/cxr_audit/stages.py", 25113, "3007aea00f98bab26d0bdfe7142e05fe07d7fd592e0ef3e9c7f286bae47e9d0c")
MAIN_FITTING = ("src/cxr_audit/stageio/fitting.py", 70349,
                "f89ec3db17651c7f5fd5215d25990f99e8e62243c26238016cb1d7753c9e8c18")
MAIN_RESULTS_RECORD = ("src/cxr_audit/eval/results_record.py", 86565,
                       "8a4edbd031a30b35321804d7d6d1ae5ea9b9ac1c88e7333e896bcb158894cbf1")
MAIN_NONLINEAR = ("src/cxr_audit/stageio/nonlinear.py", 229886,
                  "3ca656097cd2e8b90aaa9ca9c32966322f56dbb98e6f90e07163a4054bedca94")
SCHEMA_COPY = ("docs/protocols/schemas/nonrule_prefreeze_record.schema.json", 21497,
               "a674812f8b260d5d616b0f5ae1dca5a5b234ea88cd729b52f1015cd6e544e95b")       # schema R14 a84b5437 = R16


def fake_git(*args: str) -> str:
    """Synthetic stand-in for the measured tree: HEAD is :data:`COMMIT` and the tree is clean."""

    return COMMIT + "\n" if args[0] == "rev-parse" else ""


def unit(cell: str) -> tuple[str, ...]:
    return ("--cell", cell, "--seed", str(SEED))


def stage(root: Path, *args: str) -> int:
    return cli.main([*args, "--run-root", str(root)])


def put(path: Path, doc) -> tuple[Path, str]:
    data = json.dumps(doc, indent=2, sort_keys=True).encode("utf-8")
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setenv(synthetic.ENV, "1")
    mp.setattr(freeze, "NONRULE_DECISIONS", (*REAL_PINS[:9], *SYNTHETIC_DR))
    mp.setattr(freeze, "_git", fake_git)
    mp.setattr(freeze, "_hostname", lambda: CONTAINER[:12])
    try:
        base = tmp_path_factory.mktemp("nonrule")
        root = base / "run"
        synthetic.build_synthetic_run(root, cells=(JOINT, ONLY), seeds=(SEED,))
        for cell in (JOINT, ONLY):
            for part in PARTITIONS:
                assert stage(root, "extract-latents", *unit(cell), "--partition", part) == 0
        assert stage(root, "transition-fit", *unit(JOINT)) == 0
        assert stage(root, "semantic-gate", *unit(JOINT), "--run-id", RUN_ID) == 0
        assert stage(root, "transition-fit", *unit(ONLY), "--full-train-only") == 0
        assert stage(root, "semantic-gate", *unit(ONLY), "--data-support-only") == 0
        inputs = base / "inputs"
        inputs.mkdir()
        (root / freeze.EXECUTION_EVIDENCE).mkdir()
        state = {"root": root, "inputs": inputs, "outcome": put(inputs / "outcome.json", OUTCOME),
                 "evidence": (EVIDENCE_PATH.as_posix(), put(root / EVIDENCE_PATH, EVIDENCE)[1])}
        state["summary"] = write(state)
        yield state
    finally:
        mp.undo()


def options(run, *, run_id: str | None = RUN_ID, outcome=None, evidence=None) -> dict:
    outcome, evidence = outcome or run["outcome"], evidence or run["evidence"]
    return {"freeze_nonrule": True, "run_root": str(run["root"]), "run_id": run_id,
            "nonrule_outcome": str(outcome[0]), "nonrule_outcome_sha256": outcome[1],
            "image_evidence": str(evidence[0]), "image_evidence_sha256": evidence[1]}


def write(run, **kwargs):
    """The record writer through its S14 entry point (``rule-discovery --freeze-nonrule``)."""

    return fitting.rule_discovery_stage(**options(run, **kwargs))


def ctx_of(root: Path):
    return context({"run_root": str(root)})


def record(run) -> dict:
    return json.loads((run["root"] / freeze.NONRULE_PREFREEZE).read_text(encoding="utf-8"))


def rehash(rec: dict) -> dict:
    rec["record_body_sha256"] = sha256_json({k: v for k, v in rec.items() if k != "record_body_sha256"})
    return rec


def check(run, run_id: str | None = RUN_ID, *, rec: dict | None = None, ctx=None) -> dict:
    return freeze.check_nonrule_record(ctx or ctx_of(run["root"]), run_id, record=rec)


def codes(run, run_id: str | None = RUN_ID, *, rec: dict | None = None, ctx=None) -> tuple[str, ...]:
    with pytest.raises(freeze.NonruleRecordError) as info:
        check(run, run_id, rec=rec, ctx=ctx)
    return info.value.codes


def write_codes(run, *, ctx=None, **kwargs) -> tuple[str, ...]:
    """The writer's refusal codes; with ``ctx`` the writer is called on that context (built before a marker the stage
    context itself would refuse was added)."""

    call = functools.partial(write, run, **kwargs) if ctx is None else functools.partial(
        freeze.freeze_nonrule, ctx, options(run, **kwargs))
    with pytest.raises(freeze.NonruleRecordError) as info:
        call()
    assert not (run["root"] / freeze.NONRULE_PREFREEZE).exists()          # a refused write writes nothing
    assert not (run["root"] / freeze.NONRULE_INVENTORY).exists()
    return info.value.codes


@contextlib.contextmanager
def replaced(path: Path, content: bytes | None):
    """``path`` replaced by ``content`` (``None``: removed) for the block, then its exact bytes restored."""

    saved = path.read_bytes() if path.exists() else None
    try:
        if content is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        yield path
    finally:
        if saved is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(saved)


@contextlib.contextmanager
def added(root: Path, rel: str, content: bytes = b"{}"):
    """A new file for the block; it and the folders made for it are removed afterwards."""

    path = root / rel
    made = [p for p in reversed(path.parents) if not p.exists()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)
        for folder in reversed(made):
            with contextlib.suppress(OSError):
                folder.rmdir()


def edited(path: Path, change) -> bytes:
    doc = json.loads(path.read_text(encoding="utf-8"))
    change(doc)
    return json.dumps(doc, indent=2, sort_keys=True).encode("utf-8")


@contextlib.contextmanager
def without_record(run):
    """The written record and inventory set aside for a writer test, then restored byte for byte."""

    paths = [run["root"] / freeze.NONRULE_PREFREEZE, run["root"] / freeze.NONRULE_INVENTORY]
    saved = {p: p.read_bytes() for p in paths}
    for p in paths:
        p.unlink()
    try:
        yield
    finally:
        for p in paths:
            p.unlink(missing_ok=True)
            p.write_bytes(saved[p])


def crossfit(run, cell: str):
    return run["root"] / "crossfit" / cell / f"seed{SEED}"


def s12_dir(run, cell: str):
    return run["root"] / "transitions" / cell / f"seed{SEED}"


# --- acceptance and the supported fallbacks ---------------------------------------------------------------------------

def test_the_written_record_holds_the_derived_sets_and_the_measured_identity(run):
    """Sections 3-6: the record as written; the JSON Schema is the byte-identical copy of schema R14's."""

    root = run["root"]
    rec = record(run)
    path, size, digest = SCHEMA_COPY
    data = (repo_root() / path).read_bytes()
    assert (len(data), hashlib.sha256(data).hexdigest()) == (size, digest)
    assert run["summary"]["stage"] == "FN" and rec["run_id"] == RUN_ID and rec["mode"] == "synthetic"
    assert rec["parent_sha256"] == sha256_file(root / gating.FROZEN_ENCODERS)
    assert rec["synthetic_run_sha256"] == sha256_file(root / synthetic.MARKER)
    assert rec["code"] == {"code_commit": COMMIT, "dirty": False, "image_id": EVIDENCE["image_id"],
                           "image_evidence_sha256": run["evidence"][1],
                           "uv_lock_sha256": sha256_file(repo_root() / "uv.lock"),
                           "etm_effective_config_sha256": sha256_json(freeze.etm_effective_config(ctx_of(root)))}
    assert rec["outcome"]["decisions"] == [{"ref": r, "sha256": s} for _, r, s in (*REAL_PINS[:9], *SYNTHETIC_DR)]
    assert rec["s12_paths"] == {
        f"{JOINT}/s{SEED}": {"path": "joint", "path_evidence": {
            "path": f"transitions/{JOINT}/seed{SEED}/transition_fit.json",
            "sha256": sha256_file(s12_dir(run, JOINT) / "transition_fit.json")}},
        f"{ONLY}/s{SEED}": {"path": "full_train_only", "path_evidence": {
            "path": f"transitions/{ONLY}/seed{SEED}/{fitting.FULL_TRAIN_ONLY_RECEIPT}",
            "sha256": sha256_file(s12_dir(run, ONLY) / fitting.FULL_TRAIN_ONLY_RECEIPT)}}}
    assert rec["inventory"]["sha256"] == sha256_file(root / freeze.NONRULE_INVENTORY)
    assert rec["ordering"]["exposure_evidence"]["result"] == "NO_PRIOR_EXPOSURE"
    assert rec["admission"] == {"expected_digest_source": "admission_record"}
    assert set(rec["locked"]["decoders"]) == {f"transitions/{JOINT}/seed{SEED}/transition_fit.json"}
    roles = {e["role"] for e in rec["locked"]["etm_inputs"].values()}
    assert roles == {"master_manifest", "allocations_manifest", "allocations", "reference_geometry", "etm_canvas",
                     "s06_selection", "checkpoint_weights", "checkpoint_sidecar", "fit_record"}
    sealed = rec["locked"]["etm_inputs"]["contracts/validation_select/reference_geometry_padchest_gr.parquet"]
    assert sealed["binding"] == "manifest_recorded_sha256" and sealed["partition"] == "validation_select"
    assert rec["locked"]["repo_inputs"] and all(k.startswith(("configs/", "registry/"))
                                                for k in rec["locked"]["repo_inputs"])
    assert freeze._schema_problems(rec) == []
    assert check(run)["record_body_sha256"] == rec["record_body_sha256"]


def test_the_mixed_scope_is_admitted_with_each_unit_checked_by_its_own_route(run, monkeypatch):
    """Supported fallbacks: no discovery.json, thresholds.json or refit bootstrap exists and the record is admitted;
    the joint report is checked by R22 only, the data-support-only report by R24 only, the joint S12 history by
    ``s12_history_problems`` and the full-train-only one by the section 4.7 route, which admits its cell without any
    full latent triple in ``locked.products``."""

    root = run["root"]
    calls: dict[str, list] = {}
    for name in ("s13_read_evidence_problems", "data_support_report_problems", "s12_fulltrain_history_problems",
                 "s12_history_problems"):
        original = getattr(freeze, name)

        def spy(*args, _name=name, _original=original, **kwargs):
            calls.setdefault(_name, []).append(args[1] if _name != "s12_history_problems" else dict(args[1].seeds))
            return _original(*args, **kwargs)
        monkeypatch.setattr(freeze, name, spy)
    rec = check(run)
    assert calls == {"s12_history_problems": [{JOINT: (SEED,)}], "s13_read_evidence_problems": [JOINT],
                     "s12_fulltrain_history_problems": [ONLY], "data_support_report_problems": [ONLY]}
    assert not [p for p in root.rglob("*") if p.name in ("discovery.json", "thresholds.json")]
    assert not (root / "rules").exists() and rec["rule_files_present"] == {}
    products = rec["locked"]["products"]
    assert not [rel for rel in products if rel.startswith(f"formal/{ONLY}/")]
    assert products[f"crossfit/{ONLY}/seed{SEED}/semantic_gate.json"]["product_class"] == "s13_data_support_report"
    assert products[f"crossfit/{JOINT}/seed{SEED}/semantic_gate.json"]["product_class"] == "s13_receipt"
    assert products[f"crossfit/{JOINT}/seed{SEED}/semantic_gate.reads.json"]["product_class"] == "s13_read_evidence"
    assert f"crossfit/{ONLY}/seed{SEED}/semantic_gate.reads.json" not in products
    assert rec["not_obtained"]["crossfit_items"] == {f"{ONLY}/s{SEED}": {
        "status": "NOT_OBTAINED", "items": list(freeze.CROSSFIT_ITEMS),
        "decision_refs": [{"ref": r, "sha256": s} for n, r, s in (*REAL_PINS[:9], *SYNTHETIC_DR)
                          if n in ("FINAL 1923", "FINAL 1951", "DR-9")]}}


def test_an_all_full_train_only_scope_is_admitted(run):
    """A scope record removes the primary cell: every retained unit is full-train-only, with its crossfit_items entry
    and one locked data-support-only report; a partial rule file of the removed cell is listed out of scope, never
    used."""

    root = run["root"]
    scope_record = {"ref": "SYNTHETIC-TEST-ONLY scope record", "sha256": "5" * 64,
                    "removes": {"cells": [JOINT], "seeds": {}, "heads": []}}
    outcome = put(run["inputs"] / "outcome_all_fto.json",
                  {**OUTCOME, "crossfit_track": "fits_incomplete", "scope_records": [scope_record]})
    partial = f"rules/{JOINT}/seed{SEED}/Y_pcgr_core/discovery.json"
    with without_record(run), added(root, partial):
        write(run, outcome=outcome)
        rec = check(run)
        assert rec["scope"]["seeds"] == {ONLY: [SEED]} and rec["scope"]["etm_cells"] == [ONLY]
        assert set(rec["s12_paths"]) == set(rec["not_obtained"]["crossfit_items"]) == {f"{ONLY}/s{SEED}"}
        reports = [r for r, e in rec["locked"]["products"].items() if e["product_class"].startswith("s13")]
        assert reports == [f"crossfit/{ONLY}/seed{SEED}/semantic_gate.json"]
        assert rec["locked"]["decoders"] == {}
        assert rec["rule_files_present"] == {partial: {"sha256": sha256_file(root / partial), "status": "NOT_OBTAINED",
                                                       "in_scope": False, "use": "never"}}


# --- the writer's refusals (nothing written) --------------------------------------------------------------------------

def test_the_writer_refuses_without_run_id_and_the_cli_exposes_the_options(run):
    """The operating condition (R10, O5): no --run-id, no record, through the stage function and the CLI."""

    root = run["root"]
    with without_record(run):
        assert write_codes(run, run_id=None) == ("R12",)
        args = ["rule-discovery", "--freeze-nonrule", "--nonrule-outcome", str(run["outcome"][0]),
                "--nonrule-outcome-sha256", run["outcome"][1], "--image-evidence", str(run["evidence"][0]),
                "--image-evidence-sha256", run["evidence"][1]]
        assert stage(root, *args) == cli.EXIT_REFUSED
        assert not (root / freeze.NONRULE_PREFREEZE).exists()
    parsed = cli.build_parser().parse_args([*args, "--run-id", RUN_ID])
    assert parsed.freeze_nonrule is True and parsed.nonrule_outcome_sha256 == run["outcome"][1]
    assert parsed.image_evidence_sha256 == run["evidence"][1]


def test_the_r19_pins_live_in_code_and_pending_rows_refuse(run, monkeypatch):
    """Reading 2: the nine FINALs are pinned in code; the DR-7, DR-8 and DR-9 rows are pending and fail closed, for
    the writer and the reader."""

    assert [n for n, _, _ in REAL_PINS] == ["FINAL 0804", "FINAL 1729", "FINAL 1544", "FINAL 1842", "FINAL 1923",
                                           "FINAL 1951", "FINAL 2027", "FINAL 2217", "FINAL 2311", "DR-7", "DR-8",
                                           "DR-9"]
    assert all(r is not None and len(s) == 64 for _, r, s in REAL_PINS[:9])
    assert all((r, s) == (None, None) for _, r, s in REAL_PINS[9:])
    assert {n: s for n, _, s in REAL_PINS}["FINAL 2311"] == (
        "6edfa1f38c369a7f883ce75a7fdd1fc5e97c1ea41f5cbbfafeaa64cb09e15190")
    monkeypatch.setattr(freeze, "NONRULE_DECISIONS", REAL_PINS)
    assert "R19" in codes(run)
    with without_record(run):
        assert write_codes(run) == ("R19",)


@pytest.mark.parametrize("change", [*BAD_EVIDENCE, "duplicate", "digest", "hostname", "location", "file_name"])
def test_the_container_evidence_is_cross_checked(run, monkeypatch, change):
    """Section 5.3 (option A, narrowed in R14, admitted under R15): the evidence's digest, the evidence contract (exact
    keys, no duplicate, each value's type and form, the inspect target), its run-root-relative contract path, its file
    name and the hostname cross-check; every failure is CONTAINER_EVIDENCE_INVALID."""

    root = run["root"]
    data = json.dumps(BAD_EVIDENCE.get(change, EVIDENCE), sort_keys=True).encode("utf-8")
    if change == "duplicate":
        data = data[:-1] + f', "image_id": "sha256:{"e" * 64}"}}'.encode()
    rel = {"location": str(root / EVIDENCE_PATH),                      # an absolute path: refused by its shape
           "file_name": f"{freeze.EXECUTION_EVIDENCE}/{'d' * 64}.json"}.get(change, EVIDENCE_PATH.as_posix())
    digest = "0" * 64 if change == "digest" else hashlib.sha256(data).hexdigest()
    if change == "hostname":
        monkeypatch.setattr(freeze, "_hostname", lambda: "d" * 12)
    with without_record(run), replaced(root / EVIDENCE_PATH if change == "location" else root / rel, data):
        assert write_codes(run, evidence=(rel, digest)) == ("CONTAINER_EVIDENCE_INVALID",)


def test_the_inspect_target_may_be_the_container_id(run):
    """Section 5.3 evidence contract: the inspect target is the container id or the container name."""

    data = json.dumps({**EVIDENCE, "inspect_argv": [*ARGV[:4], CONTAINER]}, sort_keys=True).encode("utf-8")
    with without_record(run), replaced(run["root"] / EVIDENCE_PATH, data):
        assert write(run, evidence=(EVIDENCE_PATH.as_posix(), hashlib.sha256(data).hexdigest()))["stage"] == "FN"


# --- R15/R16: the evidence path admission (schema section 5.3), before any evidence byte is read ---------------------

SENTINEL = b"PROTECTED SENTINEL: a stand-in for the sealed geometry; its bytes must never be read"


@pytest.fixture
def evidence_root(tmp_path, monkeypatch):
    """A synthetic run root with a valid evidence file and a protected sentinel file, and a descriptor-aware spy on
    os.open (schema R16, O5): each call's name, flags and dir_fd, its kind (``pin`` for a metadata-only O_PATH open,
    ``open`` for a content-capable one) and the ``(st_dev, st_ino)`` of the descriptor it returned. "No content open of
    the sentinel" is then checked by inode, not by name. ``swap`` holds an optional action run just before or just
    after the O_PATH pin, for the deterministic swap test."""

    root = tmp_path / "root"
    (root / freeze.EXECUTION_EVIDENCE).mkdir(parents=True)
    sentinel = root / "sentinel.bin"
    sentinel.write_bytes(SENTINEL)
    data = json.dumps(EVIDENCE, sort_keys=True).encode("utf-8")
    (root / EVIDENCE_PATH).write_bytes(data)
    found = os.stat(sentinel)
    events: list[types.SimpleNamespace] = []
    swap: dict[str, Any] = {}
    real_open = os.open
    path_flag = getattr(os, "O_PATH", 0)

    def spy_open(path, flags, *args, **kwargs):
        kind = "pin" if path_flag and flags & path_flag else "open"
        if kind == "pin" and "before_pin" in swap:
            swap.pop("before_pin")()
        event = types.SimpleNamespace(kind=kind, name=str(path), flags=flags, dir_fd=kwargs.get("dir_fd"), inode=None)
        events.append(event)
        fd = real_open(path, flags, *args, **kwargs)
        opened = os.fstat(fd)
        event.inode = (opened.st_dev, opened.st_ino)
        if kind == "pin" and "after_pin" in swap:
            swap.pop("after_pin")()
        return fd

    monkeypatch.setattr(os, "open", spy_open)
    return types.SimpleNamespace(root=root, data=data, events=events, swap=swap, leaf=EVIDENCE_PATH.name,
                                 sentinel=sentinel, sentinel_inode=(found.st_dev, found.st_ino))


def _names(ev, kind: str) -> list[str]:
    return [e.name for e in ev.events if e.kind == kind]


def _no_content_open_of_the_sentinel(ev) -> bool:
    """No content-capable descriptor on the sentinel's inode, and the sentinel's bytes unchanged (schema R16)."""

    return (all(e.inode != ev.sentinel_inode for e in ev.events if e.kind == "open")
            and ev.sentinel.read_bytes() == SENTINEL)


@pytest.mark.skipif(not freeze.LINK_SAFE_OPEN, reason="schema R16 admission runs in the Linux container")
def test_r15_a_valid_evidence_file_is_read_through_the_admission(evidence_root):
    """Schema R16: the anchor and the directory are opened, the leaf only pinned (O_PATH), and the one content open is
    the /proc/self/fd reopen of that pin, never the leaf's name."""

    ev = evidence_root
    assert freeze.read_evidence_file(ev.root, EVIDENCE_PATH.as_posix()) == ev.data
    assert [e.kind for e in ev.events] == ["open", "open", "pin", "open"]
    assert _names(ev, "pin") == [ev.leaf]
    assert _names(ev, "open")[:2] == [str(ev.root), freeze.EXECUTION_EVIDENCE]
    assert _names(ev, "open")[2].startswith(f"{freeze.PROC_FD}/")
    assert ev.events[3].inode == ev.events[2].inode


@pytest.mark.parametrize("rel", [
    "absolute", f"../root/{EVIDENCE_PATH.as_posix()}", f"./{EVIDENCE_PATH.as_posix()}",
    f"{freeze.EXECUTION_EVIDENCE}//{CONTAINER}.json", f"{freeze.EXECUTION_EVIDENCE}/../{CONTAINER}.json",
    f"{freeze.EXECUTION_EVIDENCE}{chr(92)}{CONTAINER}.json", f"__PIXTRA_DRIVE_ROOT_82179DA17054__/{EVIDENCE_PATH.as_posix()}",
    f"{freeze.EXECUTION_EVIDENCE}/{CONTAINER.upper()}.json", f"{freeze.EXECUTION_EVIDENCE}/{CONTAINER}.json.bak",
    f"{EVIDENCE_PATH.as_posix()}\n", "sentinel.bin"])
def test_r15_a_path_of_another_shape_refuses_before_any_filesystem_call(evidence_root, rel):
    """Schema R16 step 1: ``re.fullmatch``, so a trailing newline (which ``$`` would accept) refuses too."""

    ev = evidence_root
    rel = str(ev.root / EVIDENCE_PATH) if rel == "absolute" else rel
    with pytest.raises(freeze.NonruleRecordError) as info:
        freeze.read_evidence_file(ev.root, rel)
    assert info.value.codes == ("CONTAINER_EVIDENCE_INVALID",) and ev.events == []


def _leaf_symlink_to_sentinel(ev):
    (ev.root / EVIDENCE_PATH).unlink()
    (ev.root / EVIDENCE_PATH).symlink_to(Path("..") / "sentinel.bin")       # an in-root alias of a protected file


def _leaf_symlink_to_valid_evidence(ev):
    (ev.root / "elsewhere.json").write_bytes(ev.data)
    (ev.root / EVIDENCE_PATH).unlink()
    (ev.root / EVIDENCE_PATH).symlink_to(Path("..") / "elsewhere.json")


def _leaf_hard_link_to_sentinel(ev):
    (ev.root / EVIDENCE_PATH).unlink()
    os.link(ev.root / "sentinel.bin", ev.root / EVIDENCE_PATH)


def _ancestor_symlink(ev):
    folder = ev.root / freeze.EXECUTION_EVIDENCE
    folder.rename(ev.root / "real_evidence")
    folder.symlink_to("real_evidence", target_is_directory=True)


def _leaf_fifo(ev):
    (ev.root / EVIDENCE_PATH).unlink()
    os.mkfifo(ev.root / EVIDENCE_PATH)


def _leaf_directory(ev):
    (ev.root / EVIDENCE_PATH).unlink()
    (ev.root / EVIDENCE_PATH).mkdir()


@pytest.mark.skipif(not freeze.LINK_SAFE_OPEN, reason="schema R16 admission runs in the Linux container")
@pytest.mark.parametrize("make", [_leaf_symlink_to_sentinel, _leaf_symlink_to_valid_evidence,
                                  _leaf_hard_link_to_sentinel, _ancestor_symlink, _leaf_fifo, _leaf_directory])
def test_r15_links_aliases_and_other_file_types_refuse_without_opening_the_leaf(evidence_root, make):
    """Schema R16: a leaf symlink (to a protected sentinel or to a valid evidence file), a hard-link alias of the
    sentinel, a symlink as execution_evidence/, a FIFO or a directory refuses with at most a metadata-only pin of the
    leaf: no content open by the leaf's name, no /proc reopen, and no content-capable descriptor on the sentinel."""

    ev = evidence_root
    make(ev)
    with pytest.raises(freeze.NonruleRecordError) as info:
        freeze.read_evidence_file(ev.root, EVIDENCE_PATH.as_posix())
    assert info.value.codes == ("CONTAINER_EVIDENCE_INVALID",)
    assert ev.leaf not in _names(ev, "open")
    assert not any(name.startswith(f"{freeze.PROC_FD}/") for name in _names(ev, "open"))
    assert _no_content_open_of_the_sentinel(ev)
    if make is _ancestor_symlink:
        assert _names(ev, "pin") == []


def _swap_leaf_for_sentinel_alias(ev):
    """Replace the evidence leaf by a hard link to the protected sentinel (an atomic rename over the leaf)."""

    alias = ev.root / "alias.tmp"
    os.link(ev.sentinel, alias)
    os.replace(alias, ev.root / EVIDENCE_PATH)


@pytest.mark.skipif(not freeze.LINK_SAFE_OPEN, reason="schema R16 admission runs in the Linux container")
@pytest.mark.parametrize("schedule", ["before_pin", "after_pin"])
def test_r16_a_hard_link_swap_during_the_admission_refuses_without_opening_the_sentinel(evidence_root, schedule):
    """Schema R16 (Codex R15 finding 1; the O10 acceptance test): the leaf is swapped for a hard link to the sentinel
    just before the O_PATH pin (the pin is the sentinel's inode, link count 2, refused at its fstat) or between the pin
    and the /proc reopen (the reopen reaches the pinned evidence inode, now unlinked, link count 0, refused). Neither
    schedule yields a content-capable descriptor on the sentinel's inode."""

    ev = evidence_root
    ev.swap[schedule] = lambda: _swap_leaf_for_sentinel_alias(ev)
    with pytest.raises(freeze.NonruleRecordError) as info:
        freeze.read_evidence_file(ev.root, EVIDENCE_PATH.as_posix())
    assert info.value.codes == ("CONTAINER_EVIDENCE_INVALID",)
    assert ev.swap == {}                                                  # the swap did run
    assert _no_content_open_of_the_sentinel(ev)
    pins = [e for e in ev.events if e.kind == "pin"]
    assert len(pins) == 1 and (pins[0].inode == ev.sentinel_inode) == (schedule == "before_pin")


def test_r15_a_platform_without_link_safe_opens_refuses(evidence_root, monkeypatch):
    ev = evidence_root
    monkeypatch.setattr(freeze, "LINK_SAFE_OPEN", False)
    with pytest.raises(freeze.NonruleRecordError) as info:
        freeze.read_evidence_file(ev.root, EVIDENCE_PATH.as_posix())
    assert info.value.codes == ("CONTAINER_EVIDENCE_INVALID",) and ev.events == []


@pytest.mark.skipif(not freeze.LINK_SAFE_OPEN, reason="schema R16 admission runs in the Linux container")
def test_r16_no_proc_refuses_without_an_open_by_name(evidence_root, monkeypatch, tmp_path):
    """Schema R16 "Platform": without /proc/self/fd the pinned inode cannot be reopened, so the admission refuses
    before any open and never falls back to opening the leaf by name."""

    ev = evidence_root
    monkeypatch.setattr(freeze, "PROC_FD", str(tmp_path / "no_proc" / "self" / "fd"))
    with pytest.raises(freeze.NonruleRecordError) as info:
        freeze.read_evidence_file(ev.root, EVIDENCE_PATH.as_posix())
    assert info.value.codes == ("CONTAINER_EVIDENCE_INVALID",) and ev.events == []


@pytest.mark.skipif(not freeze.LINK_SAFE_OPEN, reason="schema R16 admission runs in the Linux container")
def test_r15_the_writer_refuses_a_linked_evidence_file(run):
    """The writer uses the same admission: its own evidence path replaced by a symlink to the valid bytes refuses."""

    root = run["root"]
    target = run["inputs"] / "linked_evidence.json"
    target.write_bytes((root / EVIDENCE_PATH).read_bytes())
    with without_record(run), replaced(root / EVIDENCE_PATH, None):
        (root / EVIDENCE_PATH).symlink_to(target)
        try:
            assert write_codes(run) == ("CONTAINER_EVIDENCE_INVALID",)
        finally:
            (root / EVIDENCE_PATH).unlink()


def test_a_dirty_tree_or_a_changed_outcome_input_refuses(run, monkeypatch):
    with without_record(run):
        assert write_codes(run, outcome=(run["outcome"][0], "0" * 64)) == ("NONRULE_OUTCOME_INPUT",)
        monkeypatch.setattr(freeze, "_git", lambda *a: COMMIT if a[0] == "rev-parse" else " M src/x.py\n")
        assert write_codes(run) == ("STALE_EXECUTION",)


@pytest.mark.parametrize(("rel", "content", "code"), [
    (f"etm/{JOINT}/seed{SEED}/attempts/20261112T000000Z.json", b"{}", "EXPOSURE_PRIOR"),
    (f"etm/{ONLY}/seed{SEED}/stage_record.json", b"{}", "EXPOSURE_PRIOR"),
    ("S99/stage_record.json", b'{"inputs": ["contracts/validation_select/reference_geometry_padchest_gr.parquet"]}',
     "EXPOSURE_PRIOR"),
    (f"etm/{JOINT}/seed{SEED}/etm.json.tmp", b"{}", "EXPOSURE_UNKNOWN"),
])
def test_prior_or_unknown_exposure_refuses_the_write(run, rel, content, code):
    """Section 6 item 2: an attempt entry, an S15 stage record, a stage record citing the sealed geometry, or an
    incomplete S15 folder."""

    with without_record(run), added(run["root"], rel, content):
        assert write_codes(run) == (code,)


@pytest.mark.parametrize(("rel", "content", "code"), [
    (f"etm/{JOINT}/seed{SEED}/attempts/20261112T000000Z.json", b"{}", "EXPOSURE_PRIOR"),   # interrupted, no record
    (f"etm/{JOINT}/seed{SEED}/etm.json", b"{}", "EXPOSURE_PRIOR"),
    (f"etm/{JOINT}/seed{SEED}/operators.npz", b"x", "EXPOSURE_PRIOR"),
    (f"etm/{JOINT}/seed{SEED}/etm.json.tmp", b"{}", "EXPOSURE_UNKNOWN"),                   # incomplete folder
    ("etm/cnxt_other/seed42/operators.npz", b"x", "EXPOSURE_PRIOR"),                         # unplanned folder
    ("etm/notes.txt", b"x", "EXPOSURE_UNKNOWN"),                                              # unknown entry
    (f"etm/{JOINT}/seed17x/etm.json", b"{}", "EXPOSURE_UNKNOWN"),                            # unknown entry
])
def test_a_scope_narrowing_never_narrows_the_exposure_audit(run, rel, content, code):
    """Codex INC-1 finding 2: with the scope record that removes the primary cell (the all-full-train-only scope of
    :func:`test_an_all_full_train_only_scope_is_admitted`), exposure at the removed cell, at an unplanned existing S15
    folder or an unknown entry under ``etm/`` still refuses the write."""

    scope_record = {"ref": "SYNTHETIC-TEST-ONLY scope record", "sha256": "5" * 64,
                    "removes": {"cells": [JOINT], "seeds": {}, "heads": []}}
    outcome = put(run["inputs"] / "outcome_all_fto.json",
                  {**OUTCOME, "crossfit_track": "fits_incomplete", "scope_records": [scope_record]})
    with without_record(run), added(run["root"], rel, content):
        assert write_codes(run, outcome=outcome) == (code,)


@pytest.mark.parametrize("rel", ["etm", f"etm/{JOINT}", f"etm/{JOINT}/seed{SEED}",
                                 f"etm/{JOINT}/seed{SEED}/etm.json", f"etm/{JOINT}/seed{SEED}/attempts"])
def test_a_dangling_etm_link_is_unknown_exposure(run, rel):
    """Codex FIX1 fix-check finding 1: a dangling link at the ``etm`` namespace (or at a cell or seed folder, or inside
    a seed folder: reviewer 2 FIX2 note N1) is incomplete exposure evidence (``EXPOSURE_UNKNOWN``), never a clean
    absence; neither publication is written."""

    root = run["root"]
    link = root / rel
    made = [p for p in reversed(link.parents) if not p.exists()]
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(root / "no_such_etm_target", target_is_directory=True)
    try:
        assert not link.exists() and link.is_symlink()
        with without_record(run):
            assert write_codes(run) == ("EXPOSURE_UNKNOWN",)
    finally:
        link.unlink()
        for folder in reversed(made):
            folder.rmdir()


def test_an_unreadable_etm_namespace_is_a_typed_unknown_exposure(run, monkeypatch):
    """Reviewer 2 FIX2 note N2: an ``etm/`` directory that cannot be listed refuses the write as the typed
    ``EXPOSURE_UNKNOWN``, not as an untyped ``OSError``; neither publication is written."""

    base = run["root"] / "etm"
    base.mkdir()
    real = Path.iterdir

    def iterdir(self):
        if self == base:
            raise PermissionError(13, "SYNTHETIC-TEST-ONLY: etm/ cannot be listed", str(self))
        return real(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    try:
        with without_record(run):
            assert write_codes(run) == ("EXPOSURE_UNKNOWN",)
    finally:
        monkeypatch.undo()
        base.rmdir()


def test_a_namespace_metadata_probe_error_is_a_typed_unknown_exposure(run, monkeypatch):
    """Codex INC-2 finding 5: an ``OSError`` from a metadata probe of the ``etm`` namespace itself, before any listing,
    is the typed ``EXPOSURE_UNKNOWN`` too, never an untyped error; neither publication is written."""

    base = run["root"] / "etm"
    real = Path.is_symlink

    def is_symlink(self):
        if self == base:
            raise PermissionError(13, "SYNTHETIC-TEST-ONLY: etm cannot be probed", str(self))
        return real(self)

    monkeypatch.setattr(Path, "is_symlink", is_symlink)
    try:
        with without_record(run):
            assert write_codes(run) == ("EXPOSURE_UNKNOWN",)
    finally:
        monkeypatch.undo()


def test_r20_and_r21_refuse_at_the_writer(run):
    root = run["root"]
    only_receipt = s12_dir(run, ONLY) / fitting.FULL_TRAIN_ONLY_RECEIPT
    joint_receipt = s12_dir(run, JOINT) / "transition_fit.json"
    with without_record(run):
        with replaced(only_receipt, None):
            assert write_codes(run) == ("CROSSFIT_PREREQUISITE_UNMET",)
        track = put(run["inputs"] / "outcome_incomplete.json", {**OUTCOME, "crossfit_track": "fits_incomplete"})
        assert write_codes(run, outcome=track) == ("S12_PATH_INVALID",)
        fold = (s12_dir(run, JOINT) / "fold0" / "transition.npz").read_bytes()
        with added(root, f"transitions/{ONLY}/seed{SEED}/fold0/transition.npz", fold):
            assert write_codes(run) == ("S12_PATH_INVALID",)
        with added(root, f"transitions/{ONLY}/seed{SEED}/transition_fit.json", joint_receipt.read_bytes()):
            assert write_codes(run) == ("S12_PATH_INVALID",)


def test_the_two_run_case_refuses_at_the_writer(run):
    """R10 (Codex R7 finding 1): the evidence was written under RUN_ID; a writer of another run id refuses it."""

    with without_record(run):
        assert write_codes(run, run_id=OTHER_RUN_ID) == ("S13_READ_EVIDENCE_BINDING",)


def test_a_rule_or_bundle_freeze_already_present_refuses_the_write(run):
    """R5 and section 6 item 3; the stage context would refuse these unreadable markers first, so the writer is called
    on a context built before them."""

    with without_record(run):
        ctx = ctx_of(run["root"])
        with added(run["root"], gating.FROZEN_RULES):
            assert write_codes(run, ctx=ctx) == ("R5",)
        with added(run["root"], gating.FROZEN):
            assert write_codes(run, ctx=ctx) == ("R14",)
    with pytest.raises(freeze.FreezeError, match="immutable"):
        write(run)


# --- the reader: R1-R12, R14-R17, R19 ---------------------------------------------------------------------------------

def test_r1_a_missing_record_refuses(run):
    with without_record(run):
        assert codes(run) == ("R1",)


@pytest.mark.parametrize(("change", "code"), [
    (lambda r: r.update(extra=1), "R2"),
    (lambda r: r["not_obtained"]["crossfit_items"][f"{ONLY}/s{SEED}"]["items"].__setitem__(6, "s13_semantic_gate"),
     "R2"),
    (lambda r: r["encoders"].update({"cnxt_grid-17-full": "1" * 64}), "R2"),
    (lambda r: r["encoders"].update({"freeze/encoders_inventory.json": "1" * 64}), "R2"),
    (lambda r: r["encoders"].update({"S06-cnxt_grid-s17-lr<rate>": "1" * 64}), "R2"),
    (lambda r: r["encoders"].update({"S07-rn50_gap_v3ref-s17": "ABC"}), "R2"),
    (lambda r: r["outcome"]["determination"].update(ref="requests/note.md"), "R2"),
    (lambda r: r.update(schema_version="cxr_audit.nonrule_prefreeze/0"), "R3"),
    (lambda r: r["outcome"].update(id="i"), "R4"),
    (lambda r: r["locked"]["products"].update({"../outside.json": next(iter(r["locked"]["products"].values()))}),
     "R15"),
])
def test_the_shape_layer_refuses_before_any_other_check(run, change, code):
    """R2 (the schema), R3, R4 and R15's path part, including section 4.4's refused encoder keys."""

    rec = record(run)
    change(rec)
    assert code in codes(run, rec=rehash(rec))


def test_the_section_4_4_accepted_encoder_keys_pass_the_shape_layer_and_an_s07_alias_is_refused_by_r11(run):
    rec = record(run)
    rec["encoders"] = {"S06-cnxt_grid-s17-lr3e-05": "1" * 64, "S07-rn50_gap_v3ref-s17": "2" * 64,
                       "S08-cnxt_grid-s17-f0": "3" * 64}
    assert freeze._schema_problems(rehash(rec)) == []
    rec = record(run)
    rec["encoders"]["S07-cnxt_grid-s17"] = "1" * 64
    assert freeze._schema_problems(rehash(rec)) == []
    assert "R11" in codes(run, rec=rec)
    rec = record(run)
    key = next(iter(rec["encoders"]))
    rec["encoders"][key] = "0" * 64
    assert "R11" in codes(run, rec=rehash(rec))


def test_r5_a_rule_freeze_beside_the_record_refuses(run):
    ctx = ctx_of(run["root"])
    with added(run["root"], gating.FROZEN_RULES):
        assert "R5" in codes(run, ctx=ctx)
        with pytest.raises(freeze.FreezeError, match="R5"):
            ctx_of(run["root"])
        with pytest.raises(gating.MarkerInvalid):
            freeze.read_chain_marker(run["root"], freeze.NONRULE_PREFREEZE)


@pytest.mark.parametrize(("change", "code"), [
    (lambda r: r.update(parent_sha256="0" * 64), "R6"),
    (lambda r: r["freeze_chain"]["encoder_inventory"].update(sha256="0" * 64), "R6"),
    (lambda r: r["freeze_chain"]["protocol_tag"].update(sha256="0" * 64), "R6"),
    (lambda r: r.update(created_utc="2000-01-01T00:00:00Z"), "R14"),
    (lambda r: r["ordering"]["absent_at_write"].remove(f"etm/{JOINT}/seed17/attempts/"), "R14"),
    (lambda r: r.update(mode="real", synthetic_run_sha256=None), "R12"),
    (lambda r: r["outcome"]["determination"].update(utc="2099-01-01T00:00:00Z"), "R17"),
    (lambda r: r["outcome"]["determination"].update(utc="2026-02-30T00:00:00Z"), "R17"),
    (lambda r: r["outcome"]["decisions"][8].update(sha256="0" * 64), "R19"),
    (lambda r: r["outcome"]["decisions"][5].update(ref="requests/other_FINAL.md"), "R19"),
    (lambda r: r["outcome"]["decisions"][11].update(sha256="0" * 64), "R19"),
    (lambda r: r["scope"]["heads"].pop(), "R9"),
])
def test_record_fields_that_disagree_with_the_run_root_refuse(run, change, code):
    """R6, R9 (scope), R12 (mode), R14 (section 6 history), R17 and R19 (FINAL 2311, FINAL 1951, the DR-9 row)."""

    rec = record(run)
    change(rec)
    assert code in codes(run, rec=rehash(rec))


def test_r7_and_a_replaced_and_rehashed_record(run):
    """R7 is self-consistency only; a replaced record with a recomputed body hash is still refused by the bindings."""

    rec = record(run)
    rel = f"transitions/{JOINT}/seed{SEED}/full/transition.npz"
    rec["locked"]["products"][rel]["sha256"] = "0" * 64
    assert "R7" in codes(run, rec=rec)
    found = codes(run, rec=rehash(rec))
    assert "R7" not in found and {"R8", "R9"} <= set(found)


def test_r12_the_reading_context_needs_the_record_run_id(run):
    """The operating condition (R10): a reader without a run id (--run-root alone) or with another one refuses."""

    assert codes(run, None) == ("R12",)
    assert codes(run, OTHER_RUN_ID) == ("R12",)
    assert freeze.nonrule_record(ctx_of(run["root"]), {"run_id": RUN_ID})["run_id"] == RUN_ID


def test_r14_a_bundle_freeze_must_name_the_record_as_its_parent(run):
    """R14: a ``FROZEN.json`` must name the record as its parent. INC-2 FIX8: the bundle has the outcome-(ii) shape that
    O8 writes and :class:`freeze.NonruleBundleMarker` requires (no certification, ``thresholds`` empty with every unit
    listed absent, the bundle inventory bound in ``other``), so the parent is the one thing this test varies."""

    root = run["root"]
    ctx = ctx_of(root)
    parent = sha256_file(root / freeze.NONRULE_PREFREEZE)
    scope = freeze.read_nonrule_marker(root).record["scope"]
    absent = sorted(ctx.layout.thresholds(cell, int(seed)).relative_to(root).as_posix()
                    for cell, seeds in scope["seeds"].items() for seed in seeds)
    inventory = json.dumps({"outcome": "ii", "record_sha256": parent, "comparator_items": freeze.COMPARATOR_DEFERRED,
                            "scope": scope, "thresholds_absent": absent}).encode()
    bundle = gating.FrozenBundleMarker(thresholds={"x": "1" * 64}, certification={"y": "2" * 64},
                                       parent_sha256="0" * 64).to_dict()
    bundle.update(thresholds={}, certification={},
                  other={freeze.BUNDLE_INVENTORY: hashlib.sha256(inventory).hexdigest()})
    with added(root, freeze.BUNDLE_INVENTORY, inventory):
        with added(root, gating.FROZEN, json.dumps(bundle).encode()):
            assert codes(run, ctx=ctx) == ("R14",)
            with pytest.raises(gating.MarkerInvalid, match="parent hash"):
                freeze.read_chain_marker(root, gating.FROZEN)
        bundle["parent_sha256"] = parent
        with added(root, gating.FROZEN, json.dumps(bundle).encode()):
            assert check(run, ctx=ctx)["run_id"] == RUN_ID
            assert freeze.read_chain_marker(root, gating.FROZEN).parent_sha256 == parent
            # INC-2 FIX13: gating.py (S05b-frozen) never reads an outcome-(ii) bundle. Its FrozenBundleMarker.validate
            # runs before its parent lookup and needs non-empty thresholds and certification, which O8's shape lacks
            with pytest.raises(gating.MarkerInvalid, match="thresholds must be a non-empty mapping"):
                gating.read_marker(root, gating.FROZEN)


def test_r8_a_changed_product_an_unbound_canvas_file_or_the_sealed_digest(run):
    root = run["root"]
    transition = root / f"transitions/{JOINT}/seed{SEED}/full/transition.npz"
    with replaced(transition, transition.read_bytes() + b"x"):
        assert "R8" in codes(run)
    with added(root, "canvases/padchest_gr/etm/train/unbound.bin", b"x"):
        assert "R8" in codes(run)
    rec = record(run)
    rec["locked"]["etm_inputs"]["contracts/validation_select/reference_geometry_padchest_gr.parquet"]["sha256"] = (
        "0" * 64)
    assert "R8" in codes(run, rec=rehash(rec))
    rec = record(run)
    decoders = next(iter(rec["locked"]["decoders"].values()))
    decoders["calibrators_sha256"] = "0" * 64
    assert "R8" in codes(run, rec=rehash(rec))


def test_the_record_side_never_opens_the_sealed_geometry_payload(run):
    """Q1 = A: the writer never opens the sealed validation_select geometry and the reader's checks do not need it;
    with the payload absent the record is still admitted (R8b is the S15 gate's Phase B, INC-2)."""

    geometry = run["root"] / "contracts/validation_select/reference_geometry_padchest_gr.parquet"
    assert geometry.is_file()
    with replaced(geometry, None):
        assert check(run)["run_id"] == RUN_ID


def test_r9_the_bound_set_is_the_derivation(run):
    root = run["root"]
    gate_joint = f"crossfit/{JOINT}/seed{SEED}/semantic_gate.json"
    gate_only = f"crossfit/{ONLY}/seed{SEED}/semantic_gate.json"
    reads_joint = f"crossfit/{JOINT}/seed{SEED}/semantic_gate.reads.json"
    rec = record(run)
    rec["locked"]["products"][gate_joint]["product_class"] = "s13_data_support_report"
    rec["locked"]["products"][gate_joint]["crossfit_dependent"] = False
    assert "R9" in codes(run, rec=rehash(rec))                # a data-support-only report bound for a joint cell
    rec = record(run)
    del rec["locked"]["products"][reads_joint]
    assert "R9" in codes(run, rec=rehash(rec))                # a joint cell in S13 scope without its evidence item
    rec = record(run)
    del rec["locked"]["products"][gate_only]
    assert "R9" in codes(run, rec=rehash(rec))                # a full-train-only cell in S13 scope without its report
    rec = record(run)
    rec["locked"]["products"][f"crossfit/{ONLY}/seed{SEED}/semantic_gate.reads.json"] = dict(
        rec["locked"]["products"][reads_joint])
    assert "R9" in codes(run, rec=rehash(rec))                # an s13_read_evidence item for a full-train-only cell
    ctx = ctx_of(root)
    inventory = root / freeze.NONRULE_INVENTORY
    with replaced(inventory, inventory.read_bytes() + b" "):
        assert "R9" in codes(run, ctx=ctx)
    with added(root, "canvases/padchest_gr/unlisted/identity.json"):
        assert "R9" in codes(run, ctx=ctx)                    # class M is not the marker's projection


@pytest.mark.parametrize("change", [
    lambda r: r["not_obtained"]["crossfit_items"][f"{ONLY}/s{SEED}"]["decision_refs"].__setitem__(
        2, dict(r["outcome"]["decisions"][2])),
    lambda r: r["not_obtained"]["crossfit_items"].clear(),
    lambda r: r["not_obtained"]["cut_points"]["decision_refs"].__setitem__(0, {"ref": "x", "sha256": "1" * 64}),
    lambda r: r["outcome"]["w1_w4_acceptance"][0].update(ref="SYNTHETIC thresholds.json"),
])
def test_r10_the_not_obtained_typing(run, change):
    """R10: crossfit_items decision references exactly FINAL 1923, FINAL 1951 and DR-9; one entry per full-train-only
    unit; the rule objects typed with decision references; thresholds.json nowhere (Q4 = C)."""

    rec = record(run)
    change(rec)
    assert "R10" in codes(run, rec=rehash(rec))


def test_r10_a_not_obtained_item_bound_in_locked_refuses(run):
    rec = record(run)
    ctx = ctx_of(run["root"])
    rel = freeze._rel(ctx, freeze.latent_files(ctx, ONLY, SEED, "fold0", "train")[0])
    rec["locked"]["products"][rel] = {"sha256": sha256_file(run["root"] / rel), "product_class": "oof_decision_input",
                                      "producer": "S11", "crossfit_dependent": True}
    assert "R10" in codes(run, rec=rehash(rec))


def test_r16_a_partial_rule_file_added_changed_or_removed(run):
    root = run["root"]
    partial = f"granules/{JOINT}/seed{SEED}/Y_pcgr_core/cut_points.json"
    with added(root, partial, b"{}"):
        assert "R16" in codes(run)                             # added after the record
    with without_record(run), added(root, partial, b"{}") as path:
        write(run)
        rec = check(run)
        assert rec["rule_files_present"] == {partial: {"sha256": sha256_file(path), "status": "NOT_OBTAINED",
                                                       "in_scope": True, "use": "never"}}
        path.write_bytes(b'{"changed": true}')
        assert "R16" in codes(run)                             # changed
        path.unlink()
        assert "R16" in codes(run)                             # removed


# --- R20, R21, R23 (S12 paths and the full-train-only history) ---------------------------------------------------------

def test_r20_r21_the_s12_paths(run):
    only_receipt = s12_dir(run, ONLY) / fitting.FULL_TRAIN_ONLY_RECEIPT
    with replaced(only_receipt, None):
        assert "CROSSFIT_PREREQUISITE_UNMET" in codes(run)
    rec = record(run)
    rec["s12_paths"][f"{JOINT}/s{SEED}"]["path"] = "full_train_only"
    assert "S12_PATH_INVALID" in codes(run, rec=rehash(rec))
    rec = record(run)
    rec["s12_paths"][f"{ONLY}/s{SEED}"]["path_evidence"]["sha256"] = "0" * 64
    assert "S12_PATH_INVALID" in codes(run, rec=rehash(rec))
    rec = record(run)
    rec["outcome"]["crossfit_track"] = "not_run"
    assert "S12_PATH_INVALID" in codes(run, rec=rehash(rec))   # joint recorded without an accepted cross-fit


def _receipt_change(change):
    def apply(doc):
        change(doc["producer_receipts"])
    return apply


@pytest.mark.parametrize(("change", "code"), [
    (lambda d: d.pop("producer_receipts"), "PRODUCER_RECEIPTS_MISSING"),
    (_receipt_change(lambda p: p.update(producer="transition_fit")), "PRODUCER_RECEIPTS_SCHEMA"),
    (_receipt_change(lambda p: p["reads"][0].update(fit="fold0")), "FULL_ONLY_FOLD_READ"),
    (_receipt_change(lambda p: p["reads"][0].update(a_file="formal/cnxt_gap/seed17/full/A_other.parquet")),
     "PRODUCER_READ_SET_DIFFERS"),
])
def test_r23_the_full_train_only_history_route(run, change, code):
    receipt = s12_dir(run, ONLY) / fitting.FULL_TRAIN_ONLY_RECEIPT
    with replaced(receipt, edited(receipt, change)):
        found = codes(run)
        assert code in found and "S12_PATH_INVALID" in found     # the receipt's bytes are path_evidence


def test_r23_a_full_latent_file_changed_or_missing_after_the_receipt(run):
    ctx = ctx_of(run["root"])
    _, logits, sidecar = freeze.latent_files(ctx, ONLY, SEED, "full", "train")
    with replaced(sidecar, sidecar.read_bytes() + b"\n"):
        assert codes(run) == ("PRODUCER_DIGEST_DIFFERS",)
    with replaced(logits, None):
        assert codes(run) == ("PRODUCER_FILE_MISSING",)


def _first_read(change):
    return _receipt_change(lambda p: change(p["reads"][0]))


@pytest.mark.parametrize(("change", "found"), [
    (_first_read(lambda r: r.update(rows=r["rows"] + 1)), {"PRODUCER_RECEIPT_MISMATCH", "PRODUCER_IDENTITY_DIFFERS"}),
    (_first_read(lambda r: r.update(ordered_id_sha256="0" * 64)),
     {"PRODUCER_RECEIPT_MISMATCH", "PRODUCER_IDENTITY_DIFFERS"}),
    (_first_read(lambda r: r["reader_receipt"].update(cell_id=JOINT)), {"PRODUCER_RECEIPT_MISMATCH"}),
    (_first_read(lambda r: r["reader_receipt"].update(fit_id=r["fit_id"] + "-other")), {"PRODUCER_RECEIPT_MISMATCH"}),
    (_first_read(lambda r: r["reader_receipt"].update(rows=r["rows"] + 1)), {"PRODUCER_RECEIPT_MISMATCH"}),
    (_first_read(lambda r: r.update(checkpoint_sha256="0" * 64)),
     {"PRODUCER_RECEIPT_MISMATCH", "PRODUCER_IDENTITY_DIFFERS"}),
])
def test_r23_the_read_record_and_both_receipts_must_agree(run, change, found):
    """Codex INC-1 finding 1: with every file byte and digest still valid, a changed outer ``rows`` or
    ``ordered_id_sha256``, or an outer and an embedded identity that disagree, refuse at the writer (which binds the
    receipt it reads) and at the reader (R23, beside the path-evidence digest R20 also checks)."""

    receipt = s12_dir(run, ONLY) / fitting.FULL_TRAIN_ONLY_RECEIPT
    with replaced(receipt, edited(receipt, change)):
        with without_record(run):
            assert found <= set(write_codes(run))
        got = set(codes(run))
        assert found <= got and "S12_PATH_INVALID" in got


# --- R22 (the joint unit's read evidence) ----------------------------------------------------------------------------

@pytest.mark.parametrize(("change", "code"), [
    (lambda d: d.pop("run"), "S13_READ_EVIDENCE_CONTENT"),
    (lambda d: d.update(extra=1), "S13_READ_EVIDENCE_CONTENT"),
    (lambda d: d.update(schema="cxr_audit.s13_read_evidence/0"), "S13_READ_EVIDENCE_CONTENT"),
    (lambda d: d.update(producer="semantic_gate_data_support_only"), "S13_READ_EVIDENCE_CONTENT"),
    (lambda d: d.update(cell=ONLY), "S13_READ_EVIDENCE_CONTENT"),
    (lambda d: d["report"].update(file=f"crossfit/{ONLY}/seed{SEED}/semantic_gate.json"), "S13_READ_EVIDENCE_CONTENT"),
    (lambda d: d["report"].update(file="crossfit/none/semantic_gate.json"), "S13_READ_EVIDENCE_CONTENT"),
    (lambda d: d["producer_reads"]["s12_rows"].update(file=f"reconstructed/{JOINT}/seed{SEED}/Bhat_train_mapper_full"
                                                           ".parquet"), "S13_READ_EVIDENCE_CONTENT"),
    (lambda d: d["producer_reads"]["s12_rows"].update(cohort="train_mapper_full"), "S13_READ_EVIDENCE_CONTENT"),
    (lambda d: d["producer_reads"]["b"].update(dataset="rsna"), "S13_READ_EVIDENCE_CONTENT"),
    (lambda d: d["producer_reads"]["b"]["payload"].update(file="Y_padchest_gr.parquet"), "S13_READ_EVIDENCE_CONTENT"),
    (lambda d: d["report"].update(sha256="0" * 64), "S13_READ_EVIDENCE_BINDING"),
    (lambda d: d["run"].update(frozen_encoders_sha256="0" * 64), "S13_READ_EVIDENCE_BINDING"),
    (lambda d: d["run"].update(frozen_encoders_sha256=None), "S13_READ_EVIDENCE_BINDING"),
    (lambda d: d["run"].update(run_id=None), "S13_READ_EVIDENCE_BINDING"),
    (lambda d: d["run"].update(run_id=OTHER_RUN_ID), "S13_READ_EVIDENCE_BINDING"),
    (lambda d: d["producer_reads"]["b"]["payload"].update(sha256="0" * 64), "S13_READ_EVIDENCE_BINDING"),
    (lambda d: d["producer_reads"]["allocations"]["receipts"][0].update(file_sha256="0" * 64),
     "S13_READ_EVIDENCE_BINDING"),
    (lambda d: d["producer_reads"].update(s12_receipt={"file": "x"}), "S13_READ_SET"),
    (lambda d: d["producer_reads"]["s12_rows"].update(sha256="0" * 64), "S13_READ_ROWS"),
    (lambda d: d["producer_reads"]["s12_rows"].update(rows=1), "S13_READ_ROWS"),
    (lambda d: d["producer_reads"]["b"].update(selected_ordered_row_sha256="0" * 64), "S13_READ_ROWS"),
])
def test_r22_the_read_evidence_file(run, change, code):
    evidence = crossfit(run, JOINT) / fitting.S13_READ_EVIDENCE
    with replaced(evidence, edited(evidence, change)):
        assert code in codes(run)


def test_r22_a_missing_evidence_a_rewritten_report_or_a_report_that_names_a_producer(run):
    gate = crossfit(run, JOINT) / "semantic_gate.json"
    with replaced(crossfit(run, JOINT) / fitting.S13_READ_EVIDENCE, None):
        assert "S13_READ_HISTORY_ABSENT" in codes(run)          # a legacy report: no evidence file
    with replaced(gate, gate.read_bytes() + b" "):
        assert "S13_READ_EVIDENCE_BINDING" in codes(run)        # the report changed after its evidence
    with replaced(gate, edited(gate, lambda d: d.update(producer="semantic_gate"))):
        assert "S13_READ_EVIDENCE_CONTENT" in codes(run)
    with replaced(gate, edited(gate, lambda d: d.update(producer_reads={}))):
        assert "S13_READ_EVIDENCE_CONTENT" in codes(run)
    with added(run["root"], f"crossfit/{ONLY}/seed{SEED}/{fitting.S13_READ_EVIDENCE}",
               (crossfit(run, JOINT) / fitting.S13_READ_EVIDENCE).read_bytes()):
        assert "S13_READ_EVIDENCE_PATH" in codes(run)


def test_r22_a_byte_identical_rerun_keeps_admissible_evidence_and_another_run_id_refuses(run):
    """Section 4.6, item 2 with run_id: an S13 re-run that writes byte-identical report bytes under the record's run
    id leaves content-equivalent evidence, which is admitted; one under another --run-id is refused."""

    root = run["root"]
    gate, evidence = crossfit(run, JOINT) / "semantic_gate.json", crossfit(run, JOINT) / fitting.S13_READ_EVIDENCE
    saved = {gate: gate.read_bytes(), evidence: evidence.read_bytes()}
    try:
        assert stage(root, "semantic-gate", *unit(JOINT), "--run-id", RUN_ID) == 0
        assert {gate: gate.read_bytes(), evidence: evidence.read_bytes()} == saved
        assert check(run)["run_id"] == RUN_ID
        assert stage(root, "semantic-gate", *unit(JOINT), "--run-id", OTHER_RUN_ID) == 0
        assert gate.read_bytes() == saved[gate] and evidence.read_bytes() != saved[evidence]
        assert "S13_READ_EVIDENCE_BINDING" in codes(run)
    finally:
        for path, data in saved.items():
            path.write_bytes(data)


def test_r22_the_two_run_case_refuses_at_the_reader(run):
    """Runs A and B with identical Freeze 2 bytes and inputs and different run ids: evidence written in A carries the
    digest B expects but A's run id, so B's record (run_id B, read with run id B) refuses it."""

    rec = record(run)
    rec["run_id"] = OTHER_RUN_ID
    found = codes(run, OTHER_RUN_ID, rec=rehash(rec))
    assert "S13_READ_EVIDENCE_BINDING" in found and "R12" not in found


# --- R24 (the full-train-only unit's data-support-only report) ---------------------------------------------------------

@pytest.mark.parametrize(("change", "code"), [
    (lambda d: d.pop("producer_reads"), "S13_READ_HISTORY_ABSENT"),
    (lambda d: d["producer_reads"]["s12_rows"].update(cohort="train_oof",
                                                      file=f"reconstructed/{ONLY}/seed{SEED}/Bhat_train_oof.parquet"),
     "S13_DATA_SUPPORT_READ_SET"),
    (lambda d: d["producer_reads"].update(fold0={"file": f"formal/{ONLY}/seed{SEED}/fold0/A_train.parquet"}),
     "S13_DATA_SUPPORT_READ_SET"),
    (lambda d: d["producer_reads"].update(s12_receipt={"file": "transition_fit_full_train_only.json"}),
     "S13_DATA_SUPPORT_READ_SET"),
    (lambda d: d["producer_reads"]["s12_rows"].update(file=f"reconstructed/{ONLY}/seed{SEED}/Bhat_test.parquet"),
     "S13_DATA_SUPPORT_READ_SET"),
    (lambda d: d["producer_reads"]["s12_rows"].update(sha256="0" * 64), "S13_DATA_SUPPORT_ROWS"),
    (lambda d: d.update(n_train_rows=1), "S13_DATA_SUPPORT_ROWS"),
    (lambda d: d["producer_reads"]["allocations"].update(selected_ordered_row_sha256="0" * 64),
     "S13_DATA_SUPPORT_ROWS"),
    (lambda d: d.update(s12_path="joint"), "S13_DATA_SUPPORT_CONTENT"),
    (lambda d: d.update(producer="semantic_gate"), "S13_DATA_SUPPORT_CONTENT"),
    (lambda d: d.update(reconstruction=[]), "S13_DATA_SUPPORT_CONTENT"),
    (lambda d: d.update(not_fitted=[]), "S13_DATA_SUPPORT_CONTENT"),
    (lambda d: d.update(eligible_ranked=[]), "S13_DATA_SUPPORT_CONTENT"),
    (lambda d: d["producer_reads"]["b"]["payload"].update(sha256="0" * 64), "S13_DATA_SUPPORT_BINDING"),
    (lambda d: d["producer_reads"]["allocations"]["receipts"][0].update(allocation_manifest_sha256_json="0" * 64),
     "S13_DATA_SUPPORT_BINDING"),
])
def test_r24_the_data_support_only_report(run, change, code):
    gate = crossfit(run, ONLY) / "semantic_gate.json"
    with replaced(gate, edited(gate, change)):
        assert code in codes(run)


def test_r24_a_joint_producer_report_at_a_full_train_only_cell(run):
    joint = json.loads((crossfit(run, JOINT) / "semantic_gate.json").read_text(encoding="utf-8"))
    gate = crossfit(run, ONLY) / "semantic_gate.json"
    with replaced(gate, json.dumps({**joint, "cell": ONLY}).encode()):
        assert {"S13_READ_HISTORY_ABSENT", "S13_DATA_SUPPORT_CONTENT"} <= set(codes(run))


# --- the consumer check, the mode check and the stage graph (O1, O5, O9) -----------------------------------------------

def test_frozen_through_the_record_binds_only_its_locked_files(run):
    root = run["root"]
    ctx = ctx_of(root)
    transition = root / f"transitions/{JOINT}/seed{SEED}/full/transition.npz"
    assert freeze.frozen(ctx, transition, freeze.NONRULE_PREFREEZE) == transition
    manifest = root / "contracts/B_padchest_gr.manifest.json"
    assert freeze.frozen(ctx, manifest, freeze.NONRULE_PREFREEZE) == manifest     # a file_sha256 ETM input
    with pytest.raises(freeze.FreezeError, match="not bound"):
        freeze.frozen(ctx, root / synthetic.MARKER, freeze.NONRULE_PREFREEZE)
    with replaced(transition, transition.read_bytes() + b"x"), pytest.raises(freeze.FreezeError, match="changed"):
        freeze.frozen(ctx, transition, freeze.NONRULE_PREFREEZE)
    assert freeze.recorded_mode(ctx, freeze.NONRULE_PREFREEZE) is True
    inventory = root / freeze.NONRULE_INVENTORY
    with replaced(inventory, inventory.read_bytes() + b" "), pytest.raises(freeze.FreezeError, match="unchanged"):
        ctx_of(root)                                           # every stage context checks the record's mode
    assert freeze.require_outcome_partition_access("validation_select", root, freeze.ETM_GEOMETRY) == \
        freeze.OUTCOME_II_CHAIN[:3]


def test_the_outcome_ii_freeze_entry_and_s15_dependency_keep_the_outcome_i_graph():
    assert stages.NONRULE_PREFREEZE == freeze.NONRULE_PREFREEZE
    assert [(f.id, f.marker, f.kind) for f in stages.OUTCOME_II_FREEZES] == [
        ("FN", "NONRULE_PREFREEZE.json", "automatic")]
    assert stages.outcome_ii_freeze("S15").id == "FN" and stages.outcome_ii_freeze("etm").id == "FN"
    assert stages.outcome_ii_freeze("S14") is None and stages.outcome_ii_freeze("S16") is None
    assert len(stages.FREEZES) == 5 and "FN" not in stages.FREEZE_BY_ID


# --- outcome (i) unchanged: main 482db2d's code as the baseline ----------------------------------------------------------

def _module_at_main(pin) -> types.ModuleType:
    """A file of main ``482db2d`` compiled as its own module after its size and SHA-256 are checked; a missing Git
    object fails the test explicitly."""

    rel, size, digest = pin
    try:
        done = subprocess.run(["git", "show", f"{MAIN}:{rel}"], cwd=repo_root(), capture_output=True, check=False)
    except FileNotFoundError:
        pytest.fail(f"git is not available to load the pinned baseline {MAIN}:{rel}")
    if done.returncode != 0:
        pytest.fail(f"the pinned baseline {MAIN}:{rel} is missing: {done.stderr.decode(errors='replace')}")
    source = done.stdout
    assert (len(source), hashlib.sha256(source).hexdigest()) == (size, digest)
    module = types.ModuleType(f"cxr_audit._main_{Path(rel).stem}")
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, module.__name__, module)
        exec(compile(source, f"{MAIN}:{rel}", "exec"), module.__dict__)  # noqa: S102 - pinned source
    return module


def test_the_stage_graph_equals_mains():
    main = _module_at_main(MAIN_STAGES)
    assert [(f.id, f.marker, f.kind, f.after) for f in main.FREEZES] == [
        (f.id, f.marker, f.kind, f.after) for f in stages.FREEZES]
    assert main.graph_edges() == stages.graph_edges() and main.topological_order() == stages.topological_order()
    assert {s.id: main.required_freezes(s.id) for s in main.STAGES} == {
        s.id: stages.required_freezes(s.id) for s in stages.STAGES}


def _outcome_i_root(root: Path) -> None:
    """A synthetic outcome-(i) chain: PROTOCOL_TAG, FROZEN_ENCODERS and a FROZEN_RULES binding one file, its
    inventory and the synthetic-run marker; no NONRULE_PREFREEZE.json."""

    root.mkdir()
    (root / "a.bin").write_bytes(b"a")
    (root / synthetic.MARKER).write_text("{}", encoding="utf-8")
    (root / "freeze").mkdir()
    inventory = root / freeze.RULES_INVENTORY
    inventory.write_text(json.dumps({"synthetic": True}), encoding="utf-8")
    gating.write_marker(root, gating.ProtocolTagMarker(tag=gating.PROTOCOL_TAG_NAME, tag_commit="c" * 40,
                                                       osf_registration_id="synthetic"))
    gating.write_marker(root, gating.FrozenEncodersMarker(checkpoints={"S07-cnxt_grid-s17": "1" * 64}))
    gating.write_marker(root, gating.FrozenRulesMarker(
        transitions={"a.bin": sha256_file(root / "a.bin")}, cut_points={"c": "2" * 64},
        rulebooks={freeze.RULES_INVENTORY: sha256_file(inventory), synthetic.MARKER: sha256_file(root / synthetic.MARKER)},
        tier_criteria_sha256="3" * 64))


def _same(fn_main, fn_now):
    """Both calls return the same value, or both raise an exception of the same class name and message."""

    results = []
    for fn in (fn_main, fn_now):
        try:
            results.append(("value", fn()))
        except (ValueError, PermissionError) as exc:
            results.append((type(exc).__name__, str(exc)))
    assert results[0] == results[1]
    return results[0]


def test_outcome_i_mode_and_consumer_checks_equal_mains(tmp_path):
    """With no NONRULE_PREFREEZE.json in the run root, ``recorded_mode``, ``require_freeze_mode`` and ``bound_sha``
    behave exactly as main's on an outcome-(i) chain, in both modes, for a bound, an unbound and a changed file."""

    main = _module_at_main(MAIN_FREEZE)
    root = tmp_path / "run"
    _outcome_i_root(root)
    for synthetic_mode in (True, False):
        ctx = types.SimpleNamespace(root=root, synthetic=synthetic_mode)
        for name in (gating.FROZEN_RULES, gating.FROZEN):
            _same(lambda n=name, c=ctx: main.recorded_mode(c, n), lambda n=name, c=ctx: freeze.recorded_mode(c, n))
        _same(lambda c=ctx: main.require_freeze_mode(c), lambda c=ctx: freeze.require_freeze_mode(c))
        for rel in ("a.bin", "b.bin"):
            _same(lambda r=rel, c=ctx: main.bound_sha(c, root / r, gating.FROZEN_RULES),
                  lambda r=rel, c=ctx: freeze.bound_sha(c, root / r, gating.FROZEN_RULES))
    assert _same(lambda: main.recorded_mode(types.SimpleNamespace(root=root, synthetic=True), gating.FROZEN_RULES),
                 lambda: freeze.recorded_mode(types.SimpleNamespace(root=root, synthetic=True),
                                              gating.FROZEN_RULES)) == ("value", True)
    (root / "a.bin").write_bytes(b"changed")
    ctx = types.SimpleNamespace(root=root, synthetic=True)
    assert _same(lambda: main.bound_sha(ctx, root / "a.bin", gating.FROZEN_RULES),
                 lambda: freeze.bound_sha(ctx, root / "a.bin", gating.FROZEN_RULES))[0] == "FreezeError"
    assert freeze.run_outcome(root) == "i"
    assert freeze.require_outcome_partition_access("validation_select", root, freeze.ETM_GEOMETRY) == \
        gating.require_partition_access("validation_select", root, "certification")


def test_an_old_conflicting_mode_call_refuses_with_mains_diagnostic():
    """Codex INC-1 finding 3: every conflicting combination of main's three rule-discovery modes raises main's exact
    exception class and message; only a combination that includes ``--freeze-nonrule`` names the extended choices."""

    main = _module_at_main(MAIN_FITTING)
    old = ("freeze", "seed_stability", "refit_bootstrap")
    combos = [c for n in (2, 3) for c in itertools.combinations(old, n)]
    for combo in combos:
        flags = dict.fromkeys(combo, True)
        kind, message = _same(lambda f=flags: main.rule_discovery_stage(**f),
                              lambda f=flags: fitting.rule_discovery_stage(**f))
        assert kind == "ContractError" and "--freeze-nonrule" not in message
    with pytest.raises(ContractError, match="--freeze-nonrule, not"):
        fitting.rule_discovery_stage(freeze=True, freeze_nonrule=True)


# --- INC-2, O6: the S15 gate under outcome (ii) (schema R16 sections 5.2, 5.3, 6; R8b, R13, R14, R18) -------------------

ADMISSION = ("requests/20000101-0000_SYNTHETIC_TEST_ONLY_admission_record.md", "a" * 64)   # labelled synthetic
GEOMETRY = f"contracts/validation_select/reference_geometry_{DATASET}.parquet"


@pytest.fixture
def s15(run, tmp_path, monkeypatch):
    """A copy of the module's outcome-(ii) root (so S15's attempts and outputs never reach the shared root), the
    admitted digest of its record, and a gate clock that places each S15 run after the record's ``created_utc``."""

    root = tmp_path / "run"
    shutil.copytree(run["root"], root, symlinks=True)
    created = freeze._utc(record(run)["created_utc"])
    minutes = itertools.count(1)
    monkeypatch.setattr(freeze, "_now", lambda: created + datetime.timedelta(minutes=next(minutes)))
    return types.SimpleNamespace(root=root, record_sha=sha256_file(root / freeze.NONRULE_PREFREEZE),
                                 evidence_sha=run["evidence"][1], code=record(run)["code"])


def s15_options(s, cell: str = JOINT, **change) -> dict:
    base = {"cell": cell, "run_root": str(s.root), "run_id": RUN_ID, "nonrule_record_sha256": s.record_sha,
            "nonrule_admission": ADMISSION[0], "nonrule_admission_sha256": ADMISSION[1],
            "image_evidence": EVIDENCE_PATH.as_posix(), "image_evidence_sha256": s.evidence_sha}
    return {**base, **change}


def etm_dir(s, cell: str = JOINT) -> Path:
    return s.root / "etm" / cell / f"seed{SEED}"


def attempts(s, cell: str = JOINT) -> list[Path]:
    folder = etm_dir(s, cell) / "attempts"
    return sorted(folder.glob("*.json")) if folder.is_dir() else []


def s15_codes(s, **change) -> tuple[str, ...]:
    with pytest.raises(freeze.NonruleRecordError) as info:
        evaluation.etm_stage(**s15_options(s, **change))
    return info.value.codes


def test_s15_outcome_ii_reads_through_the_record_and_cites_the_admitted_digest(s15, monkeypatch):
    """O6 and the O7 delta: S15 passes Phase A, writes one attempt entry, runs Phase B, and writes its outputs and a
    stage record that cites the record with the admitted digest and the admission reference, its own evidence and its
    measured identity (equal to ``code`` on the five compared fields). Instrumented: every open is in the closure
    (class E for its own evidence, attributed through the O_PATH pin and the /proc reopen), it writes only O outputs,
    the record's content admission (``check_nonrule_record``) runs before any geometry open (reviewer 2 INC-1 note
    N6), and Phase A opens no ``validation_select`` geometry payload before the attempt entry is written."""

    checked_at: list[int] = []
    box: list[list] = []
    real_check = freeze.check_nonrule_record

    def check_spy(*args, **kwargs):
        checked_at.append(len(box[0]))
        return real_check(*args, **kwargs)

    monkeypatch.setattr(freeze, "check_nonrule_record", check_spy)
    with audit.recorded_opens(s15.root) as events:
        box.append(events)
        result = evaluation.etm_stage(**s15_options(s15))
    assert result["stage"] == "S15"
    out = etm_dir(s15)
    (entry,) = attempts(s15)
    doc = json.loads((out / "stage_record.json").read_text(encoding="utf-8"))
    assert doc["inputs"][0] == {"path": freeze.NONRULE_PREFREEZE, "role": "nonrule_prefreeze_record",
                                "sha256": s15.record_sha, "admission": {"ref": ADMISSION[0], "sha256": ADMISSION[1]}}
    assert doc["inputs"][1] == {"path": EVIDENCE_PATH.as_posix(), "role": "container_evidence",
                                "sha256": s15.evidence_sha}
    assert doc["measured_identity"] == {k: s15.code[k] for k in freeze.CODE_COMPARED}
    assert doc["attempt"] == entry.relative_to(s15.root).as_posix()
    assert doc["outputs"] == {f"etm/{JOINT}/seed{SEED}/{n}": sha256_file(out / n) for n in ("etm.json", "operators.npz")}
    attempt = json.loads(entry.read_text(encoding="utf-8"))
    assert attempt["record_sha256"] == s15.record_sha and attempt["run_id"] == RUN_ID
    reads = audit.opened(events, s15.root)
    # INC-2 FIX9: the S15 cell's own fit, derived outside the recording (the record's section 7 checks also hash the
    # other ETM cell's checkpoint, so the first checkpoint read is not necessarily this cell's)
    from cxr_audit.stageio import selection

    fit_id = selection.resolve_slot(JOINT, SEED, "full", slots=selection.read_bound_selection(s15.root))["fit_id"]
    assert f"checkpoints/{fit_id}/best_weights.pt" in reads
    kwargs = {"run_root": s15.root, "cell": JOINT, "fit_id": fit_id, "synthetic": True, "frozen_present": False,
              "class_m": evaluation.etm_class_m(s15.root), "outcome": "ii", "evidence": EVIDENCE_PATH.as_posix()}
    assert events.windows                                              # Phase A ran the record's section 7 checks
    # INC-2 FIX10: each window carries the set captured when the checks returned the record they verified (R28)
    assert all(granted for _, _, granted in events.windows)
    assert audit.unlisted(events, **kwargs) == []                     # class V admits their reads (schema R27)
    assert audit.unlisted(events, **kwargs, verification=()) != []     # and only class V admits some of them
    assert EVIDENCE_PATH.as_posix() in reads and GEOMETRY in reads
    written = audit.opened(events, s15.root, write=True)
    assert written <= {f"etm/{JOINT}/seed{SEED}/{n}" for n in ("etm.json", "etm.json.tmp", "operators.npz",
                                                               "stage_record.json")} | {doc["attempt"]}
    paths = [p for p, _ in events]
    geometry_opens = [str(s15.root / n) for n in (GEOMETRY, f"canvases/{DATASET}/etm/validation_select")]
    # INC-2 FIX13: before the record checks, synthetic mode's marker verification (context -> verify_marker, before
    # the S15 gate) re-hashes the class-M fixture files, among them the validation_select ETM canvas cache's
    # identity.json and manifest.json. Those metadata files are the only canvas or geometry opens allowed before the
    # checks: no geometry payload, canvas shard, row or receipt file is opened there
    fixtures = {str(s15.root / rel) for rel in kwargs["class_m"]}
    early = [p for p in paths[:checked_at[0]] if any(p.startswith(g) for g in geometry_opens)] if checked_at else None
    assert early is not None and {str(p) for p in early} <= fixtures
    assert not [p for p in early if Path(p).name not in ("identity.json", "manifest.json")]
    first_write = paths.index(str(entry))
    assert str(s15.root / GEOMETRY) not in paths[:first_write]          # Phase A opens no sealed geometry payload
    assert str(s15.root / GEOMETRY) in paths[first_write:]
    assert any(kind == "pin" and path == str(s15.root / EVIDENCE_PATH) for kind, path, _ in events.descriptors)


@pytest.mark.parametrize("change", [{"nonrule_record_sha256": None}, {"nonrule_record_sha256": "0" * 64},
                                    {"nonrule_admission": None}, {"nonrule_admission_sha256": "x"}])
def test_s15_r18_the_admitted_digest_is_required_and_must_match(s15, change):
    assert s15_codes(s15, **change) == ("R18",)
    assert attempts(s15) == []


@pytest.mark.parametrize("key", freeze.CODE_COMPARED)
def test_s15_r13_each_compared_identity_field(s15, monkeypatch, key):
    """R13: a measured identity that differs from ``code`` in any one of the five fields refuses (STALE_EXECUTION)
    before the attempt entry; the measurement itself is the real one with that field changed."""

    real = freeze.measure_code

    def measured(*args, **kwargs):
        out = real(*args, **kwargs)
        return {**out, key: (not out[key]) if key == "dirty" else "0" * len(str(out[key]))}

    monkeypatch.setattr(freeze, "measure_code", measured)
    assert s15_codes(s15) == ("STALE_EXECUTION",)
    assert attempts(s15) == []


def test_s15_r13_a_dirty_tree_refuses(s15, monkeypatch):
    monkeypatch.setattr(freeze, "_git", lambda *a: COMMIT + "\n" if a[0] == "rev-parse" else " M src/x.py\n")
    assert s15_codes(s15) == ("STALE_EXECUTION",)
    assert attempts(s15) == []


@pytest.mark.parametrize("change", ["another_container", "malformed", "wrong_digest", "writer_shape"])
def test_s15_r13_class_e_evidence_refusals(s15, change):
    """S15's own evidence only (class E, R13): a file made for another container (its hostname differs), a malformed
    field, a wrong invocation digest and a path of another shape each refuse before the attempt entry."""

    other = "d" * 64
    doc = {**EVIDENCE, "container_id": other, "inspect_argv": [*ARGV[:4], other]}
    if change == "malformed":
        doc = {**doc, "container_name": None}
    rel = f"{freeze.EXECUTION_EVIDENCE}/{other}.json"
    _, digest = put(s15.root / rel, doc)
    given = {"another_container": (rel, digest), "malformed": (rel, digest),
             "wrong_digest": (EVIDENCE_PATH.as_posix(), digest),
             "writer_shape": (str(s15.root / EVIDENCE_PATH), s15.evidence_sha)}[change]
    assert s15_codes(s15, image_evidence=given[0], image_evidence_sha256=given[1]) == ("CONTAINER_EVIDENCE_INVALID",)
    assert attempts(s15) == []


def _inode_spy(monkeypatch, swap: dict[str, Any]) -> list[tuple[str, tuple[int, int]]]:
    """``os.open`` wrapped beneath the audit's own wrapper: the kind (``pin`` for O_PATH, else ``open``) and the
    ``(st_dev, st_ino)`` of each returned descriptor, and the O5 swap run just before or just after the O_PATH pin."""

    seen: list[tuple[str, tuple[int, int]]] = []
    real_open = os.open
    path_flag = getattr(os, "O_PATH", 0)

    def spy_open(path, flags, *args, **kwargs):
        pin = bool(path_flag and flags & path_flag)
        if pin and "before_pin" in swap:
            swap.pop("before_pin")()
        fd = real_open(path, flags, *args, **kwargs)
        found = os.fstat(fd)
        seen.append(("pin" if pin else "open", (found.st_dev, found.st_ino)))
        if pin and "after_pin" in swap:
            swap.pop("after_pin")()
        return fd

    monkeypatch.setattr(os, "open", spy_open)
    return seen


@pytest.mark.skipif(not freeze.LINK_SAFE_OPEN, reason="schema R16 admission runs in the Linux container")
@pytest.mark.parametrize("case", ["symlink", "hard_link", "fifo", "before_pin", "after_pin"])
def test_s15_instrumented_a_linked_or_swapped_evidence_file_refuses_without_the_sentinel(s15, monkeypatch, case):
    """Reviewer 2 R17 finding 1 (option a), O7's R15 and R16 sentences at S15: with the descriptor-aware audit
    recording, an instrumented outcome-(ii) S15 whose ``--image-evidence`` is a symlink to a protected sentinel, a hard
    link to it, a FIFO, or the evidence swapped for a hard link to it just before or just after the O_PATH pin, refuses
    with the shared admission's ``CONTAINER_EVIDENCE_INVALID``, writes no attempt entry, and makes no content open of
    the sentinel (by inode, under the audit) and no recorded open of the sentinel's path."""

    sentinel = s15.root / "sentinel.bin"
    sentinel.write_bytes(SENTINEL)
    found = os.stat(sentinel)
    leaf = s15.root / EVIDENCE_PATH
    swap: dict[str, Any] = {}

    def alias() -> None:
        tmp = s15.root / "alias.tmp"
        os.link(sentinel, tmp)
        os.replace(tmp, leaf)

    if case in ("before_pin", "after_pin"):
        swap[case] = alias
    else:
        leaf.unlink()
        if case == "symlink":
            leaf.symlink_to(Path("..") / "sentinel.bin")
        elif case == "hard_link":
            os.link(sentinel, leaf)
        else:
            os.mkfifo(leaf)
    seen = _inode_spy(monkeypatch, swap)
    with audit.recorded_opens(s15.root) as events:
        assert s15_codes(s15) == ("CONTAINER_EVIDENCE_INVALID",)
    assert swap == {}                                                     # the swap, if any, did run
    assert attempts(s15) == []
    assert all(inode != (found.st_dev, found.st_ino) for kind, inode in seen if kind == "open")
    assert sentinel.read_bytes() == SENTINEL
    assert str(sentinel) not in [path for path, _ in events]
    assert str(sentinel) not in [target for _, target, _ in events.descriptors]


def test_s15_a_cell_outside_the_record_scope_refuses_before_the_attempt_entry(s15):
    """Reviewer 2 INC-2 note N4: Phase A refuses a cell outside the record's ``etm_cells`` (R15: its S15 would read
    paths the record does not bind) before it writes an attempt entry."""

    cell = "cnxt_other"
    with pytest.raises(freeze.NonruleRecordError) as info:
        freeze.s15_phase_a(ctx_of(s15.root), s15_options(s15, cell), cell)
    assert info.value.codes == ("R15",)
    assert attempts(s15, cell) == [] and not (s15.root / "etm" / cell).exists()


def test_s15_r8b_a_changed_geometry_payload_refuses_after_the_attempt_entry(s15):
    """R8b (Phase B): Phase A checks the sealed geometry only by its manifest digest, so a changed payload passes it;
    the attempt entry is written, then Phase B refuses before the geometry is parsed: no outputs, no stage record."""

    payload = s15.root / GEOMETRY
    payload.write_bytes(payload.read_bytes() + b"x")
    assert s15_codes(s15) == ("GEOMETRY_PAYLOAD_CHANGED",)
    assert len(attempts(s15)) == 1
    assert not (etm_dir(s15) / "etm.json").exists() and not (etm_dir(s15) / "stage_record.json").exists()


def test_s15_a_crash_during_the_phase_b_hash_stays_visible_and_a_rerun_passes(s15, monkeypatch):
    """Section 6 item 2: a crash (a power cut) during the Phase B hash leaves the attempt entry and nothing else; the
    rerun passes Phase A (its R14 accepts the earlier entry, which cites the record and is later than created_utc),
    writes a second entry and completes, its stage record citing the second entry."""

    real = freeze._sha

    def crashing(path):
        if Path(path) == s15.root / GEOMETRY:
            raise KeyboardInterrupt("synthetic power cut during the Phase B hash")
        return real(path)

    monkeypatch.setattr(freeze, "_sha", crashing)
    with pytest.raises(KeyboardInterrupt):
        evaluation.etm_stage(**s15_options(s15))
    first = attempts(s15)
    assert len(first) == 1 and not (etm_dir(s15) / "etm.json").exists()
    monkeypatch.setattr(freeze, "_sha", real)
    evaluation.etm_stage(**s15_options(s15))
    second = attempts(s15)
    assert len(second) == 2 and first[0] in second
    doc = json.loads((etm_dir(s15) / "stage_record.json").read_text(encoding="utf-8"))
    assert doc["attempt"] == (set(second) - set(first)).pop().relative_to(s15.root).as_posix()


def test_s15_r14_a_second_run_or_a_foreign_attempt_entry_refuses(s15):
    """R14 for the cell's S15 artifacts: after a completed run a second run refuses (the selection is made once); an
    attempt entry that cites another record, or is partial, refuses a run."""

    folder = etm_dir(s15) / "attempts"
    folder.mkdir(parents=True)
    foreign = folder / "20000101T000000000000Z.json"
    foreign.write_text(json.dumps({"schema": freeze.S15_ATTEMPT_SCHEMA, "record_sha256": "0" * 64,
                                   "utc": "2999-01-01T00:00:00Z"}), encoding="utf-8")
    assert "R14" in s15_codes(s15)
    foreign.write_text('{"schema": "cxr_audit.s15_att', encoding="utf-8")       # a partial write
    assert "R14" in s15_codes(s15)
    foreign.unlink()
    evaluation.etm_stage(**s15_options(s15))
    assert s15_codes(s15) == ("R14",)


def test_s15_outcome_i_refuses_a_root_that_also_holds_the_record(tmp_path):
    """Outcome (i) stays as at main; a run root holding both FROZEN_RULES.json and NONRULE_PREFREEZE.json refuses
    (R5) before any S15 read."""

    root = tmp_path / "run"
    _outcome_i_root(root)
    (root / freeze.NONRULE_PREFREEZE).write_text("{}", encoding="utf-8")
    assert pytest.raises(gating.MarkerInvalid, freeze.run_outcome, root)
    with pytest.raises((gating.PartitionAccessError, ContractError)):
        evaluation.etm_stage(cell=JOINT, run_root=str(root))
    assert not (root / "etm").exists()


# --- INC-2, O8: the outcome-(ii) FROZEN.json (ruling 20261112-010100Z: option A, readings 1 and 2) --------------------

ETM_CELLS = (JOINT, ONLY)


def s15_all(s) -> None:
    for cell in ETM_CELLS:
        evaluation.etm_stage(**s15_options(s, cell))


def bundle(s, **change) -> dict:
    """The S16 ``--freeze`` entry (``evaluation.freeze_bundle``) on the copied root."""

    return evaluation.freeze_bundle(**{"run_root": str(s.root), "run_id": RUN_ID,
                                       "nonrule_record_sha256": s.record_sha, **change})


def bundle_written(s) -> bool:
    return (s.root / gating.FROZEN).exists() or (s.root / freeze.BUNDLE_INVENTORY).exists()


def write_thresholds(root: Path, cell: str = JOINT) -> Path:
    """A ``thresholds.json`` written as S14 writes it (``fitting.rule_discovery_stage``), with no rule product."""

    ctx = ctx_of(root)
    heads = fitting.heads_in_scope(cell, SEED, fitting.manifest_heads(ctx))
    reads: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    fits = fitting._thresholds(ctx, cell, SEED, heads, receipts=reads, label_receipts=labels)
    path = ctx.layout.thresholds(cell, SEED)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cell": cell, "seed": SEED, "split": "validation_select",
                                "rule": "temperature_log_loss_then_max_f1_ties_larger", "fits": fits,
                                "producer_receipts": freeze.producer_record("thresholds", reads),
                                "label_receipts": freeze.producer_label_record(labels)}), encoding="utf-8")
    return path


def test_o8_the_bundle_with_every_thresholds_absent(s15):
    """O8, option A: parent = the admitted digest, ``certification`` exactly ``{}``, ``thresholds`` empty with every
    in-scope ``thresholds.json`` listed absent, the S15 outputs and stage records in ``other``, the comparator closure
    recorded ``DEFERRED_O19``; the marker reads back through ``read_chain_marker`` and the stage context, while
    gating's own reader still refuses it."""

    s15_all(s15)
    result = bundle(s15)
    assert result["outcome"] == "ii" and result["comparator_items"] == freeze.COMPARATOR_DEFERRED
    marker = freeze.read_chain_marker(s15.root, gating.FROZEN)
    assert isinstance(marker, freeze.NonruleBundleMarker)
    assert marker.parent_sha256 == s15.record_sha and marker.certification == {} and marker.thresholds == {}
    for cell in ETM_CELLS:
        for name in ("etm.json", "operators.npz", "stage_record.json"):
            assert f"etm/{cell}/seed{SEED}/{name}" in marker.other
    inventory = json.loads((s15.root / freeze.BUNDLE_INVENTORY).read_text(encoding="utf-8"))
    assert inventory["outcome"] == "ii" and inventory["record_sha256"] == s15.record_sha
    scope = json.loads((s15.root / freeze.NONRULE_PREFREEZE).read_text(encoding="utf-8"))["scope"]
    assert inventory["comparator_items"] == "DEFERRED_O19" and inventory["scope"] == scope
    assert inventory["thresholds_absent"] == [f"thresholds/{c}/seed{SEED}/thresholds.json" for c in sorted(ETM_CELLS)]
    ctx_of(s15.root)                                        # the stage context's mode check reads the new marker
    with pytest.raises(gating.PartitionAccessError):
        gating.read_marker(s15.root, gating.FROZEN)


def test_o8_a_present_thresholds_json_is_bound_with_its_six_input_tables(s15):
    write_thresholds(s15.root)
    s15_all(s15)
    bundle(s15)
    marker = freeze.read_chain_marker(s15.root, gating.FROZEN)
    ctx = ctx_of(s15.root)
    rel = f"thresholds/{JOINT}/seed{SEED}/thresholds.json"
    inputs = {freeze._rel(ctx, p) for f, part in freeze.THRESHOLD_READS
              for p in freeze.latent_files(ctx, JOINT, SEED, f, part)}
    assert set(marker.thresholds) == {rel} | inputs and len(inputs) == 18
    inventory = json.loads((s15.root / freeze.BUNDLE_INVENTORY).read_text(encoding="utf-8"))
    assert inventory["thresholds_absent"] == [f"thresholds/{ONLY}/seed{SEED}/thresholds.json"]


@pytest.mark.parametrize("change", [{"nonrule_record_sha256": None}, {"nonrule_record_sha256": "0" * 64}])
def test_o8_r18_the_admitted_digest_is_required(s15, change):
    s15_all(s15)
    with pytest.raises(freeze.NonruleRecordError) as info:
        bundle(s15, **change)
    assert info.value.codes == ("R18",) and not bundle_written(s15)


def test_o8_a_rule_freeze_or_an_existing_bundle_refuses(s15):
    s15_all(s15)
    ctx = ctx_of(s15.root)
    options = {"run_id": RUN_ID, "nonrule_record_sha256": s15.record_sha}
    with added(s15.root, gating.FROZEN_RULES, b"{}"):
        with pytest.raises(freeze.NonruleRecordError) as info:
            freeze.freeze_bundle_outcome_ii(ctx, options)
        assert info.value.codes == ("R5",)
    bundle(s15)
    with pytest.raises(freeze.FreezeError, match="immutable"):
        freeze.freeze_bundle_outcome_ii(ctx, options)


def _cite_other_digest(path: Path) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["inputs"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(doc), encoding="utf-8")


@pytest.mark.parametrize("case", ["missing_s15", "other_digest", "stale_output", "out_of_scope"])
def test_o8_every_s15_stage_record_must_cite_the_admitted_digest(s15, case):
    """O8 and reading 2: a scoped cell without S15, a stage record that cites another digest, an S15 output changed
    after its stage record, and a stage record of an S15 folder outside the scope each refuse; nothing is written."""

    if case == "missing_s15":
        evaluation.etm_stage(**s15_options(s15, JOINT))
    else:
        s15_all(s15)
    folder = etm_dir(s15, JOINT)
    if case == "other_digest":
        _cite_other_digest(folder / "stage_record.json")
    elif case == "stale_output":
        (folder / "operators.npz").write_bytes((folder / "operators.npz").read_bytes() + b"x")
    elif case == "out_of_scope":
        other = s15.root / "etm" / "cnxt_other" / f"seed{SEED}"
        other.mkdir(parents=True)
        shutil.copyfile(folder / "stage_record.json", other / "stage_record.json")
    with pytest.raises(freeze.FreezeError):
        bundle(s15)
    assert not bundle_written(s15)


def test_o8_the_marker_rules_refuse_on_read(s15):
    """Option A's rules: a non-empty ``certification``, an empty ``thresholds`` whose inventory does not list every
    in-scope ``thresholds.json`` as absent, an empty ``other`` (R17 section 4; FIX1 item 6), a changed inventory, and a
    re-hashed inventory without ``comparator_items: "DEFERRED_O19"`` (FIX1 item 6) are refused by the outcome-(ii)
    reader."""

    s15_all(s15)
    bundle(s15)
    path = s15.root / gating.FROZEN
    doc = json.loads(path.read_text(encoding="utf-8"))
    some = next(iter(doc["other"].values()))
    certified = json.dumps({**doc, "certification": {"rulebook.json": some}}).encode("utf-8")
    with replaced(path, certified), pytest.raises(gating.MarkerInvalid, match="no rule certification"):
        freeze.read_chain_marker(s15.root, gating.FROZEN)
    inventory = s15.root / freeze.BUNDLE_INVENTORY
    changed = edited(inventory, lambda d: d.update(thresholds_absent=d["thresholds_absent"][:1]))
    other = {**doc["other"], freeze.BUNDLE_INVENTORY: hashlib.sha256(changed).hexdigest()}
    with (replaced(inventory, changed), replaced(path, json.dumps({**doc, "other": other}).encode("utf-8")),
          pytest.raises(gating.MarkerInvalid, match="thresholds_absent")):
        freeze.read_chain_marker(s15.root, gating.FROZEN)
    with (replaced(inventory, edited(inventory, lambda d: d.update(comparator_items=[]))),
          pytest.raises(gating.MarkerInvalid, match=freeze.BUNDLE_INVENTORY)):
        freeze.read_chain_marker(s15.root, gating.FROZEN)
    with (replaced(path, json.dumps({**doc, "other": {}}).encode("utf-8")),
          pytest.raises(gating.MarkerInvalid, match="other must be a non-empty map")):
        freeze.read_chain_marker(s15.root, gating.FROZEN)
    undeferred = edited(inventory, lambda d: d.pop("comparator_items"))
    rehashed = {**doc["other"], freeze.BUNDLE_INVENTORY: hashlib.sha256(undeferred).hexdigest()}
    with (replaced(inventory, undeferred), replaced(path, json.dumps({**doc, "other": rehashed}).encode("utf-8")),
          pytest.raises(gating.MarkerInvalid, match="deferred comparator closure")):
        freeze.read_chain_marker(s15.root, gating.FROZEN)


def test_o8_a_stage_record_with_another_measured_identity_refuses(s15):
    """Section 5.3: the bundle writer checks the S15 stage records' measured identities against the record's code."""

    s15_all(s15)
    path = etm_dir(s15) / "stage_record.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["measured_identity"]["code_commit"] = "b" * 40
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="measured identity"):
        bundle(s15)
    assert not bundle_written(s15)


# --- INC-2, O14-O17: the outcome-(ii) consumers (schema section 9; O10 consumer tests) --------------------------------

class SpyStopError(Exception):
    """Raised by a spy to end a stage at a chosen read, after the read was recorded (a test sentinel)."""


@pytest.fixture
def bundled(s15):
    """The copied outcome-(ii) root after S15 of every ETM cell and the outcome-(ii) FROZEN.json (O8)."""

    s15_all(s15)
    bundle(s15)
    return s15


def consumer_options(s, **change) -> dict:
    return {"run_root": str(s.root), "run_id": RUN_ID, "nonrule_record_sha256": s.record_sha, **change}


# --- INC-2 FIX1: the S15 evidence after the record at the O8 writer and at consumer admission (all typed R14) ---------

def admit(s) -> dict:
    return freeze.nonrule_consumer_admission(ctx_of(s.root), consumer_options(s))


def admission_codes(s) -> tuple[str, ...]:
    with pytest.raises(freeze.NonruleRecordError) as info:
        admit(s)
    return info.value.codes


def bundle_codes(s) -> tuple[str, ...]:
    with pytest.raises(freeze.NonruleRecordError) as info:
        bundle(s)
    assert not bundle_written(s)                    # refused before the inventory and the marker are written
    return info.value.codes


@contextlib.contextmanager
def unlistable(monkeypatch, folder: Path):
    """``folder`` made, and listing it raises ``PermissionError`` for the block (a synthetic unreadable folder)."""

    folder.mkdir(parents=True)
    real = Path.iterdir

    def iterdir(self):
        if self == folder:
            raise PermissionError(13, "SYNTHETIC-TEST-ONLY: cannot be listed", str(self))
        return real(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    try:
        yield folder
    finally:
        monkeypatch.setattr(Path, "iterdir", real)
        folder.rmdir()


def test_fix1_an_unreadable_out_of_scope_etm_folder_refuses_the_bundle_and_the_admission(s15, monkeypatch):
    """Codex INC-2 finding 1 (= reviewer 2 note N1): the unknown count of the broad S15 scan is never discarded. An
    unlistable ``etm/<cell>`` folder outside the scope refuses the O8 writer (nothing published) and, after a valid
    bundle, consumer admission, both as R14."""

    s15_all(s15)
    other = s15.root / "etm" / "cnxt_other"
    with unlistable(monkeypatch, other):
        assert bundle_codes(s15) == ("R14",)
    bundle(s15)
    admit(s15)
    with unlistable(monkeypatch, other):
        assert admission_codes(s15) == ("R14",)


@pytest.mark.parametrize("change", ["deleted", "changed"])
def test_fix1_a_frozen_s15_stage_record_deleted_or_changed_after_the_bundle_refuses_admission(bundled, change):
    """Codex INC-2 finding 2: every scoped stage record (and every one ``FROZEN.json`` binds) is mandatory at
    admission, and its bytes must still hash to the frozen digest before it is parsed: a record removed after the
    bundle, or rewritten with the same content but other bytes, refuses (R14); restored, admission passes."""

    path = etm_dir(bundled, ONLY) / "stage_record.json"
    with replaced(path, None if change == "deleted" else path.read_bytes() + b"\n"):
        assert admission_codes(bundled) == ("R14",)
    admit(bundled)


def _partial_attempt(s) -> None:
    (etm_dir(s) / "attempts" / "20990101T000000000000Z.json").write_text('{"schema": "cxr_audit.s15_att',
                                                                         encoding="utf-8")


def _foreign_attempt(s) -> None:
    doc = json.loads(attempts(s)[0].read_text(encoding="utf-8"))
    doc["record_sha256"] = "0" * 64
    (etm_dir(s) / "attempts" / "20990101T000000000000Z.json").write_text(json.dumps(doc), encoding="utf-8")


def _stage_record_change(change):
    def apply(s) -> None:
        path = etm_dir(s) / "stage_record.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        change(doc)
        path.write_text(json.dumps(doc), encoding="utf-8")
    return apply


def _attempt_change(change):
    """One nested value of the cell's real attempt entry changed, every top-level key kept (Codex FIX1 finding 1)."""

    def apply(s) -> None:
        path = attempts(s)[0]
        doc = json.loads(path.read_text(encoding="utf-8"))
        change(doc)
        path.write_text(json.dumps(doc), encoding="utf-8")
    return apply


HISTORY_CASES = {
    "partial_attempt": _partial_attempt,
    "foreign_attempt": _foreign_attempt,
    "attempt_identity_null": _attempt_change(lambda d: d.update(measured_identity=None)),
    "attempt_identity_other_commit": _attempt_change(lambda d: d["measured_identity"].update(code_commit="b" * 40)),
    "attempt_admission_shape": _attempt_change(lambda d: d.update(admission={"ref": "", "sha256": "x"})),
    "attempt_evidence_shape": _attempt_change(lambda d: d["image_evidence"].pop("sha256")),
    "start_before_record": _stage_record_change(lambda d: d.update(started_utc="2000-01-01T00:00:00Z")),
    "start_missing": _stage_record_change(lambda d: d.pop("started_utc")),
    "end_before_start": _stage_record_change(lambda d: d.update(ended_utc="2000-01-01T00:00:00Z")),
    "other_run_id": _stage_record_change(lambda d: d.update(run_id=OTHER_RUN_ID)),
    "attempt_not_found": _stage_record_change(lambda d: d.update(attempt="etm/none/seed17/attempts/none.json")),
}


@pytest.mark.parametrize("case", sorted(HISTORY_CASES))
def test_fix1_r14_history_is_checked_at_the_bundle_writer(s15, case):
    """Codex INC-2 finding 3: the O8 writer checks R14 at read time for every completed S15 folder: a partial or
    foreign attempt entry, an attempt entry with every key but a null or foreign measured identity or a malformed
    admission or evidence value (Codex FIX1 finding 1), a stage record whose start is missing or not later than the
    record's ``created_utc``, whose end precedes its start, whose run id is another, or whose attempt is not a valid
    entry that started it refuses (R14) before anything is written."""

    s15_all(s15)
    HISTORY_CASES[case](s15)
    assert bundle_codes(s15) == ("R14",)


@pytest.mark.parametrize("case", ["partial_attempt", "foreign_attempt", "attempt_identity_null",
                                  "attempt_identity_other_commit"])
def test_fix1_r14_history_is_checked_at_consumer_admission(bundled, case):
    """Codex INC-2 finding 3 at a consumer: an attempt entry left partial, citing another record, or (Codex FIX1
    finding 1) with every key kept but a null or foreign measured identity after the bundle refuses admission (R14).
    (A changed stage record is refused there by its frozen digest first: finding 2.)"""

    HISTORY_CASES[case](bundled)
    assert admission_codes(bundled) == ("R14",)


def test_fix2_a_restored_attempt_entry_is_admitted_again(bundled):
    """The restoration control for Codex FIX1 finding 1: the real attempt entry with a null measured identity refuses
    admission; its original bytes restored, admission passes."""

    path = attempts(bundled)[0]
    doc = json.loads(path.read_text(encoding="utf-8"))
    with replaced(path, json.dumps({**doc, "measured_identity": None}).encode("utf-8")):
        assert admission_codes(bundled) == ("R14",)
    admit(bundled)


def test_fix2_a_bundle_and_admission_after_a_crash_and_rerun_s15(s15, monkeypatch):
    """Reviewer 2 FIX1 note N3 (optional): S15 of the joint cell crashes during the Phase B hash (a power cut), which
    leaves a complete attempt entry and nothing else; the rerun completes with a second entry. The earlier entry is
    retained, valid history, so the bundle is written and admission passes. (A partial attempt entry has no allowed
    recovery route: it refuses as R14 and goes to review, so it is not part of this positive test.)"""

    real = freeze._sha

    def crashing(path):
        if Path(path) == s15.root / GEOMETRY:
            raise KeyboardInterrupt("synthetic power cut during the Phase B hash")
        return real(path)

    monkeypatch.setattr(freeze, "_sha", crashing)
    with pytest.raises(KeyboardInterrupt):
        evaluation.etm_stage(**s15_options(s15, JOINT))
    monkeypatch.setattr(freeze, "_sha", real)
    s15_all(s15)
    assert len(attempts(s15, JOINT)) == 2
    bundle(s15)
    admit(s15)


def test_fix1_an_out_of_scope_s15_folder_without_a_stage_record_refuses_the_bundle_and_the_admission(s15):
    """Integrator ruling 20261112-013700Z item 10 (Codex R17 fix-check finding 3): every S15 folder found, in or out
    of the scope, needs a completed stage record. An out-of-scope seed folder with content and no ``stage_record.json``
    refuses the O8 writer (nothing published) and, after a valid bundle, consumer admission, both as R14."""

    s15_all(s15)
    rel = f"etm/cnxt_other/seed{SEED}/etm.json"
    with added(s15.root, rel):
        assert bundle_codes(s15) == ("R14",)
    bundle(s15)
    with added(s15.root, rel):
        assert admission_codes(s15) == ("R14",)
    admit(s15)


def test_outcome_ii_sealed_outcomes_open_only_on_the_outcome_ii_chain(s15):
    """The outcome-aware gate (O1's chain) for the sealed partitions: before the outcome-(ii) FROZEN.json, test refuses;
    after it, test opens on PROTOCOL_TAG -> FROZEN_ENCODERS -> NONRULE_PREFREEZE -> FROZEN; validation_gate outcomes
    and certification, which need FROZEN_RULES.json, refuse; validation_select outcomes are gating's unchanged."""

    with pytest.raises(gating.PartitionAccessError):
        freeze.require_outcome_partition_access("test", s15.root, "outcomes")
    s15_all(s15)
    bundle(s15)
    assert freeze.require_outcome_partition_access("test", s15.root, "outcomes") == freeze.OUTCOME_II_CHAIN
    assert freeze.require_outcome_partition_access("test", s15.root, "latents") == \
        gating.require_partition_access("test", s15.root, "latents")
    assert freeze.require_outcome_partition_access("validation_select", s15.root, "outcomes") == (gating.PROTOCOL_TAG,)
    for part, purpose in (("validation_gate", "outcomes"), ("validation_select", "certification")):
        with pytest.raises(gating.PartitionAccessError, match="outcome \\(ii\\)"):
            freeze.require_outcome_partition_access(part, s15.root, purpose)


@pytest.mark.parametrize("change", [{"nonrule_record_sha256": None}, {"nonrule_record_sha256": "0" * 64}])
def test_o14_s17_needs_the_admitted_digest(bundled, change):
    with pytest.raises(freeze.NonruleRecordError) as info:
        evaluation.evaluate_stage(split="test", **consumer_options(bundled, **change))
    assert info.value.codes == ("R18",)
    assert not (bundled.root / "metrics").exists()


def test_o14_s17_refuses_before_the_outcome_ii_bundle(s15):
    s15_all(s15)
    with pytest.raises(gating.PartitionAccessError):
        evaluation.evaluate_stage(split="test", **consumer_options(s15))


def test_o14_s17_reads_each_full_reconstruction_through_the_record(bundled, monkeypatch):
    """O14: after the admission, every ``frozen`` read S17 makes up to its first full ``test`` reconstruction is bound
    to the record, none to FROZEN_RULES; the record refuses a reconstruction it does not bind, and one changed after
    it bound it."""

    calls: list[tuple[str, str]] = []
    real = evaluation.frozen

    def spy(ctx, path, marker):
        calls.append((Path(path).relative_to(bundled.root).as_posix(), marker))
        out = real(ctx, path, marker)
        if Path(path).name == "Bhat_test.parquet":
            raise SpyStopError
        return out

    monkeypatch.setattr(evaluation, "frozen", spy)
    with pytest.raises(SpyStopError):
        evaluation.evaluate_stage(split="test", **consumer_options(bundled))
    assert calls and calls[-1][0].endswith("/seed17/Bhat_test.parquet")
    assert {m for _, m in calls} == {freeze.NONRULE_PREFREEZE}
    ctx = ctx_of(bundled.root)
    with pytest.raises(freeze.FreezeError, match="not bound by"):
        real(ctx, bundled.root / "reconstructed" / JOINT / f"seed{SEED}" / "Bhat_external_rsna.parquet",
             freeze.NONRULE_PREFREEZE)
    recon = bundled.root / "reconstructed" / JOINT / f"seed{SEED}" / "Bhat_test.parquet"
    with replaced(recon, recon.read_bytes() + b"x"), pytest.raises(freeze.FreezeError):
        real(ctx, recon, freeze.NONRULE_PREFREEZE)


def test_o14_a_full_train_only_ensemble_reconstruction_is_never_read(bundled, monkeypatch):
    """O14: a full-train-only cell's ``<split>_ens`` is NOT_OBTAINED (``crossfit_items``): ``_ensemble_frames`` under
    the record skips it without a read, while a joint-path cell's pair is read through the record."""

    ctx = ctx_of(bundled.root)
    rec = freeze.check_nonrule_record(ctx, RUN_ID)
    assert freeze.full_train_only_cells(rec) == {ONLY}
    calls: list[tuple[str, str]] = []
    real = evaluation.frozen

    def spy(ctx, path, marker):
        calls.append((Path(path).relative_to(bundled.root).as_posix(), marker))
        return real(ctx, path, marker)

    monkeypatch.setattr(evaluation, "frozen", spy)
    assert evaluation._ensemble_frames(ctx, [ONLY], "test", freeze.NONRULE_PREFREEZE, {ONLY}) == {}
    assert calls == []
    frames = evaluation._ensemble_frames(ctx, [JOINT, ONLY], "test", freeze.NONRULE_PREFREEZE, {ONLY})
    assert set(frames) == {JOINT}
    assert calls == [(f"reconstructed/{JOINT}/seed{SEED}/Bhat_{n}.parquet", freeze.NONRULE_PREFREEZE)
                     for n in ("test", "test_ens")]


def test_o15_the_results_record_holds_exactly_one_marker_set():
    """O15: the outcome-(ii) marker set with the admitted digest is accepted; both sets, a record digest other than the
    admitted one, or no admitted digest refuse; a set with neither chain marker refuses as at main."""

    from cxr_audit.eval import results_record as rr

    assert rr.NONRULE_PREFREEZE == freeze.NONRULE_PREFREEZE
    base = rr.synthetic_record()
    admitted = "e" * 64
    markers = {m: hashlib.sha256(m.encode()).hexdigest() for m in rr.MARKERS_OUTCOME_II}
    markers[rr.NONRULE_PREFREEZE] = admitted

    def with_markers(m):
        return {**base, "run": {**base["run"], "markers": m}}

    rr.validate(with_markers(markers), allow_synthetic=True, nonrule_record_sha256=admitted)
    for record, digest, match in (
            (with_markers({**markers, "FROZEN_RULES.json": "f" * 64}), admitted, "names both"),
            (with_markers(markers), "0" * 64, "admitted digest"),
            (with_markers(markers), None, "none was given"),
            (with_markers({k: v for k, v in markers.items() if k != rr.NONRULE_PREFREEZE}), None,
             "FROZEN_RULES.json needs its SHA-256")):
        with pytest.raises(rr.RecordError, match=match):
            rr.validate(record, allow_synthetic=True, nonrule_record_sha256=digest)


def test_o16_f2_binds_through_the_record_then_refuses_the_deferred_comparator(bundled):
    """O16 under outcome (ii), the negative cases on the module's two-cell root (one cell per S12 path): F2 binds every
    factorial S13 report through the record, so the first factorial report the record does not bind refuses, before
    any deferral (INC-2 FIX8); a report changed after the record bound it refuses, at the admission's R8 or at the
    record binding. The all-four-bound route to DEFERRED_O19 is
    :func:`test_o16_f2_with_all_four_factorial_reports_bound_refuses_the_deferred_comparator` (INC-2 FIX10), with
    ``results_record.FACTORIAL`` unchanged."""

    import re

    from cxr_audit.eval import results_record
    from cxr_audit.stageio import nonlinear

    options = consumer_options(bundled, cell=JOINT, seed=SEED, eligibility_source="data_support")
    unbuilt = next(c for c in results_record.FACTORIAL if c not in (JOINT, ONLY))
    with pytest.raises(ContractError, match=re.escape(f"crossfit/{unbuilt}/seed{SEED}/semantic_gate.json is not bound "
                                                      f"by {freeze.NONRULE_PREFREEZE}")):
        nonlinear.f2_test_stage(**options)
    report = bundled.root / "crossfit" / JOINT / f"seed{SEED}" / "semantic_gate.json"   # FIX13: a namespace, not a run
    ctx = ctx_of(bundled.root)
    with replaced(report, report.read_bytes() + b" "), pytest.raises(freeze.FreezeError) as info:
        nonlinear._f2_outcome_ii(ctx, options, [report])
    assert freeze.COMPARATOR_DEFERRED not in str(info.value)
    with replaced(report, report.read_bytes() + b" "), pytest.raises(freeze.FreezeError, match="changed after"):
        nonlinear._frozen_sha(ctx, report, freeze.NONRULE_PREFREEZE)


@pytest.fixture(scope="module")
def four(tmp_path_factory):
    """INC-2 FIX10 (Codex fix-check 1 finding 2): a dedicated outcome-(ii) root holding all four factorial cells, built
    and bound once per module, so F2 binds every factorial S13 report with ``results_record.FACTORIAL`` unchanged. The
    primary cell takes the joint S12 path (the only cell it applies to); the other three take the full-train-only
    path with the data-support-only S13 report, so both routes stay. The record is written, S15 runs for each ETM
    cell in its scope, and the outcome-(ii) FROZEN.json is written. No other test uses or changes it.

    Expected cost: about twice the build of the module's ``run`` fixture (latents, S12 and S13 for four cells instead
    of two; the synthetic models are the tiny stand-ins), plus one S15 per ETM cell and one bundle, paid once. It is
    built only when its test runs."""

    from cxr_audit.eval import results_record

    mp = pytest.MonkeyPatch()
    mp.setenv(synthetic.ENV, "1")
    mp.setattr(freeze, "NONRULE_DECISIONS", (*REAL_PINS[:9], *SYNTHETIC_DR))
    mp.setattr(freeze, "_git", fake_git)
    mp.setattr(freeze, "_hostname", lambda: CONTAINER[:12])
    try:
        cells = tuple(results_record.FACTORIAL)
        base = tmp_path_factory.mktemp("nonrule_four")
        root = base / "run"
        synthetic.build_synthetic_run(root, cells=cells, seeds=(SEED,))
        for cell in cells:
            for part in PARTITIONS:
                assert stage(root, "extract-latents", *unit(cell), "--partition", part) == 0
        assert stage(root, "transition-fit", *unit(JOINT)) == 0
        assert stage(root, "semantic-gate", *unit(JOINT), "--run-id", RUN_ID) == 0
        for cell in (c for c in cells if c != JOINT):
            assert stage(root, "transition-fit", *unit(cell), "--full-train-only") == 0
            assert stage(root, "semantic-gate", *unit(cell), "--data-support-only") == 0
        inputs = base / "inputs"
        inputs.mkdir()
        (root / freeze.EXECUTION_EVIDENCE).mkdir()
        state = {"root": root, "inputs": inputs, "outcome": put(inputs / "outcome.json", OUTCOME),
                 "evidence": (EVIDENCE_PATH.as_posix(), put(root / EVIDENCE_PATH, EVIDENCE)[1])}
        write(state)
        rec = record(state)
        s = types.SimpleNamespace(root=root, record_sha=sha256_file(root / freeze.NONRULE_PREFREEZE),
                                  evidence_sha=state["evidence"][1], code=rec["code"], cells=cells, record=rec)
        created = freeze._utc(rec["created_utc"])
        minutes = itertools.count(1)
        with pytest.MonkeyPatch.context() as clock:
            clock.setattr(freeze, "_now", lambda: created + datetime.timedelta(minutes=next(minutes)))
            for cell in rec["scope"]["etm_cells"]:
                evaluation.etm_stage(**s15_options(s, cell))
        bundle(s)
        yield s
    finally:
        mp.undo()


def test_o16_f2_with_all_four_factorial_reports_bound_refuses_the_deferred_comparator(four):
    """O16 under outcome (ii) on the complete four-cell root (INC-2 FIX10, Codex fix-check 1 finding 2): with
    ``results_record.FACTORIAL`` unchanged, the record binds all four factorial S13 reports (both rn50 reports
    included, one cell on the joint S12 path and three on the full-train-only path), F2 binds them through the record
    and refuses DEFERRED_O19; a changed rn50 report refuses before the deferral."""

    from cxr_audit.eval import results_record
    from cxr_audit.stageio import nonlinear

    assert tuple(results_record.FACTORIAL) == four.cells and len(set(four.cells)) == 4
    products = four.record["locked"]["products"]
    reports = {cell: four.root / "crossfit" / cell / f"seed{SEED}" / "semantic_gate.json" for cell in four.cells}
    assert all(f"crossfit/{cell}/seed{SEED}/semantic_gate.json" in products for cell in four.cells)
    assert {four.record["s12_paths"][f"{c}/s{SEED}"]["path"] for c in four.cells} == {freeze.JOINT,
                                                                                      freeze.FULL_TRAIN_ONLY}
    options = consumer_options(four, cell=JOINT, seed=SEED, eligibility_source="data_support")
    with pytest.raises(ContractError, match=freeze.COMPARATOR_DEFERRED):
        nonlinear.f2_test_stage(**options)
    for cell in (c for c in four.cells if c.startswith("rn50")):
        report = reports[cell]
        with replaced(report, report.read_bytes() + b" "), pytest.raises((ContractError, freeze.FreezeError)) as info:
            nonlinear.f2_test_stage(**options)
        assert freeze.COMPARATOR_DEFERRED not in str(info.value)
    with pytest.raises(ContractError, match=freeze.COMPARATOR_DEFERRED):     # restored: the deferral again
        nonlinear.f2_test_stage(**options)


def test_o17_decision_span_reads_through_the_record_by_s12_path(bundled, monkeypatch):
    """O17 ``decision_span``: the transition and either S13 report through the record; the latent tables through
    ``locked.products`` for the joint-path cell and through the section 4.7 route for the full-train-only cell."""

    from cxr_audit.stageio import audit as stage_audit

    for cell in (JOINT, ONLY):
        calls: list[tuple[str, str]] = []
        tables: list[tuple[str, str]] = []
        real, real_table = stage_audit.frozen, freeze.nonrule_latent_table

        def spy(ctx, path, marker, _calls=calls, _real=real):
            _calls.append((Path(path).name, marker))
            out = _real(ctx, path, marker)
            if Path(path).name == "semantic_gate.json":
                raise SpyStopError
            return out

        def table_spy(ctx, cell, seed, partition, _tables=tables, _real=real_table):
            _tables.append((cell, partition))
            return _real(ctx, cell, seed, partition)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(stage_audit, "frozen", spy)
            mp.setattr(freeze, "nonrule_latent_table", table_spy)
            if cell == ONLY:
                mp.setattr(freeze, "frozen_latent_table", audit.Unconsulted("frozen_latent_table"))
            with pytest.raises(SpyStopError):
                stage_audit.decision_span(ctx_of(bundled.root), cell, ["Y_pcgr_core"], split="test", patients={},
                                          draws=None)
        assert calls == [("transition.npz", freeze.NONRULE_PREFREEZE), ("semantic_gate.json", freeze.NONRULE_PREFREEZE)]
        assert tables == [(cell, "train"), (cell, "test")]


def test_o17_flip_diagnostic_types_the_laterality_category_not_obtained(bundled):
    """O17 ``flip_diagnostic``: the transition through the record; the laterality-category agreement NOT_OBTAINED with
    the decision references of FINAL 2037 and FINAL 2108, never NE; a present partial ``cut_points.json`` is never
    opened."""

    from cxr_audit.stageio import audit as stage_audit
    from cxr_audit.stageio.common import CORE_HEAD

    ctx = ctx_of(bundled.root)
    cuts = ctx.layout.granules(JOINT, SEED, CORE_HEAD) / "cut_points.json"
    with (added(bundled.root, cuts.relative_to(bundled.root).as_posix(), b'{"attributes": {}}'),
          audit.recorded_opens(bundled.root) as events):
        report = stage_audit.flip_diagnostic(ctx, JOINT, "test")
    laterality = report["ridge"]["laterality"]
    assert laterality["status"] == "NOT_OBTAINED"
    assert laterality["decision_refs"] == [dict(r) for r in freeze.LATERALITY_NOT_OBTAINED_REFS]
    assert [r["sha256"][:8] for r in laterality["decision_refs"]] == ["8822de41", "4700aee7"]
    assert cuts.relative_to(bundled.root).as_posix() not in audit.opened(events, bundled.root)


def test_outcome_i_consumer_checks_equal_mains(tmp_path):
    """Outcome (i) unchanged (regression against main 482db2d, independent baselines): the results-record validator on
    main's marker set and without FROZEN_RULES.json, and F2's test gate before and after FROZEN.json, raise or return
    exactly as main's. S17, decision_span and flip_diagnostic are compared byte for byte in the e2e graph test."""

    from cxr_audit.eval import results_record as rr
    from cxr_audit.stageio import nonlinear

    main_rr = _module_at_main(MAIN_RESULTS_RECORD)
    record = rr.synthetic_record()
    no_rules = {**record, "run": {**record["run"], "markers": {
        k: v for k, v in record["run"]["markers"].items() if k != "FROZEN_RULES.json"}}}
    for rec in (record, no_rules):
        _same(lambda r=rec: main_rr.validate(r, allow_synthetic=True),
              lambda r=rec: rr.validate(r, allow_synthetic=True))
    main_nl = _module_at_main(MAIN_NONLINEAR)
    root = tmp_path / "run"
    _outcome_i_root(root)
    ctx = types.SimpleNamespace(root=root)
    assert _same(lambda: main_nl._test_gate(ctx), lambda: nonlinear._test_gate(ctx))[0] == "SealedPartition"
    gating.write_marker(root, gating.FrozenBundleMarker(thresholds={"t": "4" * 64}, certification={"c": "5" * 64}))
    assert _same(lambda: main_nl._test_gate(ctx), lambda: nonlinear._test_gate(ctx)) == ("value", None)
