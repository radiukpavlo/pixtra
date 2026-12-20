"""The MIMIC crosswalk snapshot (``cxr_audit.stageio.mimic_crosswalk``; kit K46, integrator Q-XW-14): deterministic
bytes, the producer's refusals, approval of the content, the ``FROZEN.json`` closure item (binding decoupled from
activation; missing, extra, stale and mismatched snapshots; the K46 closure ruling: mandatory once approved while
MIMIC is in the bundle's expected scope, an admitted deferring scope record bound in its place, and review R6: a
valid but unadmitted record never authorizes omission), the marker-digest check, the
run-root and repository-root chains of every entry point (review R3: real and simulated links and reparse points,
lexical aliases and a dangling ``FROZEN.json`` link, each refused before any read or write), the publication's
failure preservation and actual-byte observation (review R4), a malformed binding table at the freeze, the producer
and S18, the S16 ``--crosswalk-snapshot`` step and the ``mimic_nofinding_negatives`` arithmetic, on synthetic run
roots only.

Each fixture repository holds a copy of the checkout's ``configs/v4/mimic_crosswalk.yaml`` (or a YAML re-dump of it,
possibly edited) and a synthetic amendments file whose one row carries the id ``A7-SCI-20261023-K46``. A real
snapshot needs the fixture configuration's SHA-256 in ``stageio.mimic.APPROVED_CROSSWALK_CONFIGS`` and its use needs
``CROSSWALK_BINDING``; both are monkeypatched here (production: empty and ``None``). The S18 side (P3 on every use, the
gate order) is in ``test_s18_mimic.py``.
"""

from __future__ import annotations

import builtins
import errno
import io
import itertools
import json
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import REPO, require_module

xw = require_module("cxr_audit.stageio.mimic_crosswalk")
s18 = require_module("cxr_audit.stageio.mimic")
freeze = require_module("cxr_audit.stageio.freeze")
gating = require_module("cxr_audit.provenance.gating")
hashing = require_module("cxr_audit.provenance.hashing")
layout = require_module("cxr_audit.stageio.layout")
selection = require_module("cxr_audit.stageio.selection")
expected_scope = require_module("cxr_audit.eval.expected_scope")
yaml = pytest.importorskip("yaml")

K46_ROW = ("| 2026-10-23 | protocol-v4.0.0 (pending at Freeze 1) | A7-SCI-20261023-K46; synthetic | Synthetic stand-in "
           "for the crosswalk row | synthetic | synthetic: none | no |")
SYNTHETIC_MARKER = {"schema": "cxr_audit.synthetic_run/1", "synthetic": True, "cells": [], "seeds": []}
REAL, SYNTH = xw.REAL_BINDING[1], xw.SYNTHETIC_BINDING[1]
C9_ROWS = ["XW-R-CM-10", "XW-R-CM-11", "XW-R-CM-12"]


def put(path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashing.sha256_bytes(data)


def repo_at(tmp_path, *, edit=None, rows=(K46_ROW,)):
    """A fixture repository: the checkout's configuration bytes, or (``edit``) a YAML re-dump after ``edit(cfg)``."""

    repo = tmp_path / "repo"
    raw = (REPO / xw.CONFIG).read_bytes()
    if edit is not None:
        cfg = yaml.safe_load(raw.decode("utf-8"))
        edit(cfg)
        raw = yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False).encode()
    put(repo / xw.CONFIG, raw)
    put(repo / freeze.AMENDMENTS, ("| Date | Tag | Section or file | Change | Reason | Unblinded | Post hoc |\n"
                                   "|---|---|---|---|---|---|---|\n" + "".join(r + "\n" for r in rows)).encode())
    return repo


def config_sha(repo) -> str:
    return hashing.sha256_bytes((repo / xw.CONFIG).read_bytes())


def approve(monkeypatch, *digests: str) -> None:
    """The reviewed approval table, monkeypatched (production: empty)."""

    monkeypatch.setattr(s18, "APPROVED_CROSSWALK_CONFIGS", {d: xw.AMENDMENT for d in digests})


PRODUCTION_DEFERRAL_ADMITTED = xw.deferral_admitted


def admit(monkeypatch, *admitted: tuple[Path, str]) -> None:
    """A model of the review-R6 deferral contract, monkeypatched over ``deferral_admitted``: it admits exactly the
    given (run root, scope-record SHA-256) pairs, so an admission is bound to its bundle, not to the record's bytes
    alone. With no pair, the production function itself is in place (nothing is admitted, the hold)."""

    if not admitted:
        monkeypatch.setattr(xw, "deferral_admitted", PRODUCTION_DEFERRAL_ADMITTED)
        return
    pairs = {(os.path.normcase(os.path.abspath(root)), digest) for root, digest in admitted}
    monkeypatch.setattr(xw, "deferral_admitted",
                        lambda root, digest: (os.path.normcase(os.path.abspath(root)), digest) in pairs)


def run_at(tmp_path, *, synthetic: bool, name: str = "run"):
    run = tmp_path / name
    run.mkdir()
    if synthetic:
        put(run / "SYNTHETIC_RUN.json", json.dumps(SYNTHETIC_MARKER).encode())
    return run


def ctx_of(run, synthetic: bool):
    return SimpleNamespace(root=run, layout=layout.Layout(run), synthetic=synthetic)


def resolve(ctx, repo):
    return freeze.resolve(ctx, xw.bundle_items(ctx, repo_root=repo), gating.FROZEN, ("other",))[0]["other"]


def access(run, status: str, *, synthetic: bool = False, decision: str = expected_scope.BLOCKED_DECISION) -> str:
    """The run root's MIMIC access status, the record the S19 expected scope reads (``eval.expected_scope``), under the
    reviewed decision ``results_record.BLOCKED_DECISION`` unless ``decision`` says otherwise."""

    return put(run / expected_scope.ACCESS_PATH, json.dumps({
        "schema": expected_scope.ACCESS_SCHEMA, "synthetic": synthetic, "status": status,
        "decision": decision}).encode())


def files_of(*roots) -> dict[str, bytes]:
    """Every regular file under ``roots`` with its bytes: equal before and after a refusal, nothing was written."""

    return {p.as_posix(): p.read_bytes() for root in roots for p in sorted(Path(root).rglob("*")) if p.is_file()}


@contextmanager
def spy_io(monkeypatch):
    """Every path opened inside the block (``open``/``io.open``, so ``Path.read_bytes`` too, and ``os.open``, so
    ``tempfile.mkstemp``), in order."""

    seen, real_open, real_os_open = [], builtins.open, os.open

    def spy_open(file, *args, **kwargs):
        if not isinstance(file, int):
            seen.append(os.fsdecode(file))
        return real_open(file, *args, **kwargs)

    def spy_os_open(path, *args, **kwargs):
        seen.append(os.fsdecode(path))
        return real_os_open(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(builtins, "open", spy_open)
        m.setattr(io, "open", spy_open)
        m.setattr(os, "open", spy_os_open)
        yield seen


def dir_link(link, target) -> None:
    """A REAL directory symbolic link, or on Windows without the privilege a junction; skipped where neither exists."""

    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        try:
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
        except (ImportError, OSError, AttributeError):
            pytest.skip("this platform can create neither a directory link nor a junction")


def partials(monkeypatch) -> list[tuple[int, Path]]:
    """The descriptor and path of every partial ``tempfile.mkstemp`` creates from here on."""

    made, real = [], tempfile.mkstemp

    def spy(*args, **kwargs):
        fd, name = real(*args, **kwargs)
        made.append((fd, Path(name)))
        return fd, name

    monkeypatch.setattr(tempfile, "mkstemp", spy)
    return made


# --- the configuration authority and the snapshot ---------------------------------------------------------------------

def test_the_checkout_configuration_is_the_authority_and_names_one_amendment_row():
    data, digest = xw.read_config()                                  # this checkout: config and protocol/amendments.md
    assert digest == hashing.sha256_bytes((REPO / xw.CONFIG).read_bytes())
    assert data["authority"]["amendment"] == xw.AMENDMENT == "A7-SCI-20261023-K46"
    assert (data["authority"]["pi_record"]["path"], data["authority"]["pi_record"]["sha256"]) == xw.PI_RECORD
    assert xw.provisional_rows(data) == []                           # C9 decided (Q-XW-13, FINAL section 6 routing)
    assert s18.CROSSWALK_BINDING is None and s18.PENDING_MIMIC_CROSSWALK in s18.HOLD_ORDER   # production: held
    assert s18.APPROVED_CROSSWALK_CONFIGS == {} and not xw.approved(digest)                  # production: unapproved
    assert not xw.deferral_admitted(REPO, "0" * 64)                  # production: nothing admitted (the R6 hold)
    assert s18.SYNTHETIC_CROSSWALK == xw.SYNTHETIC_BINDING == ("other", "mimic/SYNTHETIC_CROSSWALK.json")
    assert xw.REAL_BINDING == ("other", "mimic/MIMIC_CROSSWALK.json")


def test_the_snapshot_serializes_the_whole_configuration_with_its_provenance(tmp_path):
    repo = repo_at(tmp_path)
    raw = xw.snapshot_bytes(synthetic=True, repo_root=repo)
    doc = json.loads(raw)
    assert sorted(doc) == sorted(xw.SNAPSHOT_FIELDS) and doc["schema"] == xw.SNAPSHOT_SCHEMA
    assert doc["synthetic"] is True and doc["binding"] == {"group": "other", "path": SYNTH}
    assert doc["source_config"] == {"path": xw.CONFIG, "sha256": config_sha(repo)}
    assert doc["pi_record"] == {"path": xw.PI_RECORD[0], "sha256": xw.PI_RECORD[1]}
    assert doc["amendment"] == xw.AMENDMENT
    assert doc["crosswalk"] == yaml.safe_load((repo / xw.CONFIG).read_text(encoding="utf-8"))   # every definition
    assert raw == (hashing.canonical_json(doc) + "\n").encode() and raw.endswith(b"}\n") and b"\r" not in raw


def test_rebuilds_write_the_same_bytes(tmp_path):
    repo = repo_at(tmp_path)
    first = run_at(tmp_path, synthetic=True, name="first")
    second = run_at(tmp_path, synthetic=True, name="second")
    one = xw.write_snapshot(first, repo_root=repo)
    assert one["publication"] == "published" and one["path"] == SYNTH and one["synthetic"] is True
    assert xw.write_snapshot(first, repo_root=repo)["publication"] == "reused"           # written once
    xw.write_snapshot(second, repo_root=repo)
    assert (first / SYNTH).read_bytes() == (second / SYNTH).read_bytes() == xw.snapshot_bytes(synthetic=True,
                                                                                           repo_root=repo)
    assert one["sha256"] == hashing.sha256_bytes((first / SYNTH).read_bytes())
    assert sorted(p.name for p in (first / "mimic").iterdir()) == ["SYNTHETIC_CROSSWALK.json"]   # no partial left


def test_the_real_producer_needs_an_approved_configuration_not_activation(tmp_path, monkeypatch):
    run = run_at(tmp_path, synthetic=False)
    with pytest.raises(xw.CrosswalkError, match="PENDING_MIMIC_CROSSWALK: no reviewed amendment approves "
                                                "configs/v4/mimic_crosswalk.yaml SHA-256"):
        xw.write_snapshot(run)                                       # production: APPROVED_CROSSWALK_CONFIGS is empty
    repo = repo_at(tmp_path)
    monkeypatch.setattr(s18, "APPROVED_CROSSWALK_CONFIGS", {config_sha(repo): "A7-SCI-20261023-K43"})
    with pytest.raises(xw.CrosswalkError, match="APPROVED_CROSSWALK_CONFIGS is .*'A7-SCI-20261023-K43'}, not a mapping "
                                                "of configuration SHA-256s to A7-SCI-20261023-K46"):
        xw.write_snapshot(run, repo_root=repo)                       # an approval names the pinned amendment only
    approve(monkeypatch, config_sha(repo))
    with pytest.raises(xw.CrosswalkError, match="holds 0 dated rows with the id A7-SCI-20261023-K46"):
        xw.write_snapshot(run, repo_root=repo_at(tmp_path / "norow", rows=()))   # the amendment row is required too
    assert not (run / "mimic").exists()
    assert s18.CROSSWALK_BINDING is None
    written = xw.write_snapshot(run, repo_root=repo)                 # approved: written although not activated
    assert written["path"] == REAL and written["synthetic"] is False


def test_the_producer_never_overwrites_and_never_writes_after_frozen(tmp_path):
    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=True)
    put(run / SYNTH, b"{}\n")
    with pytest.raises(xw.CrosswalkError, match="already holds a different crosswalk snapshot; it is preserved"):
        xw.write_snapshot(run, repo_root=repo)
    assert (run / SYNTH).read_bytes() == b"{}\n"
    (run / SYNTH).unlink()
    put(run / gating.FROZEN, b"{}")
    with pytest.raises(xw.CrosswalkError, match="FROZEN.json exists, so the crosswalk snapshot is frozen"):
        xw.write_snapshot(run, repo_root=repo)
    assert not (run / SYNTH).exists()


def _class_changed(cfg):
    next(r for r in cfg["rows"] if r["id"] == "XW-R-CM-10")["harmonization"] = "HARMONIZABLE_WEAK"


def _c9_provisional(cfg):
    for row in cfg["rows"]:
        if row["id"] in C9_ROWS:
            row["status"] = "PROVISIONAL"
            del row["decided_by"]


def _c9_condition_dropped(cfg):
    for row in cfg["rows"]:
        if row["id"] in C9_ROWS:
            del row["orientation_condition"]


EDITS = {        # (the edit after approval, the refusal)
    "class_changed": (_class_changed, "no reviewed amendment approves configs/v4/mimic_crosswalk.yaml SHA-256"),
    "c9_condition_dropped": (_c9_condition_dropped, "no reviewed amendment approves configs/v4/mimic_crosswalk.yaml"),
    "c9_provisional": (_c9_provisional, f"still holds the PROVISIONAL rows {C9_ROWS}"),
}


@pytest.mark.parametrize("name", sorted(EDITS))
def test_an_edited_configuration_is_refused_for_real_even_with_the_binding_set(tmp_path, monkeypatch, name):
    """Content, not location (review m1): the approval names the SHA-256 of the original file (a YAML re-dump, so the
    edit is the only difference); after the edit no producer, closure or S18 check accepts a real snapshot, even a
    consistent one built from the edited file, while the binding is set."""

    edit, message = EDITS[name]
    original = repo_at(tmp_path / "original", edit=lambda cfg: None)
    approve(monkeypatch, config_sha(original))
    monkeypatch.setattr(s18, "CROSSWALK_BINDING", xw.REAL_BINDING)
    xw.write_snapshot(run_at(tmp_path, synthetic=False, name="accepted"), repo_root=original)   # the approved bytes
    repo, run = repo_at(tmp_path, edit=edit), run_at(tmp_path, synthetic=False)
    assert config_sha(repo) != config_sha(original)
    with pytest.raises(xw.CrosswalkError, match=re.escape(message)):
        xw.write_snapshot(run, repo_root=repo)
    forged = xw.encode(xw.snapshot(*xw.read_config(repo), synthetic=False))    # consistent with the edited file
    digest = put(run / REAL, forged)
    with pytest.raises(freeze.FreezeError, match="FROZEN.json refused") as err:
        resolve(ctx_of(run, False), repo)
    assert message in str(err.value)
    with pytest.raises(xw.CrosswalkError, match=re.escape(message)):
        xw.verify_bound(run, SimpleNamespace(other={REAL: digest}), synthetic=False, repo_root=repo)


# --- the FROZEN.json closure ----------------------------------------------------------------------------------------

def test_freeze_bundle_items_carry_the_crosswalk_item_in_map_other(tmp_path):
    run = run_at(tmp_path, synthetic=True)
    scope = freeze.Scope("test", {}, (), ())                        # no rulebook unit: only the closure items
    ctx = ctx_of(run, True)
    assert not [it for it in freeze.bundle_items(ctx, scope, {}) if it.rel.startswith("mimic/")]   # no S18 fixture
    xw.write_snapshot(run)                                           # this checkout's configuration
    items = [it for it in freeze.bundle_items(ctx, scope, {}) if it.rel.startswith("mimic/")]
    assert [(it.rel, it.group, it.ne_allowed) for it in items] == [(SYNTH, "other", False)]
    bound = freeze.resolve(ctx, items, gating.FROZEN, ("other",))[0]["other"]
    assert bound == {SYNTH: hashing.sha256_bytes((run / SYNTH).read_bytes())}


def test_an_approved_configuration_makes_the_real_snapshot_mandatory_while_mimic_is_in_scope(tmp_path, monkeypatch):
    """The K46 closure ruling: before any approval entry a missing real snapshot is allowed (production); once the
    reviewed table approves the configuration and MIMIC is in this bundle's expected scope (no access record, or
    ``AVAILABLE``), a missing one refuses the freeze (PENDING_MIMIC_CROSSWALK) although ``CROSSWALK_BINDING`` is None;
    activation makes it mandatory whatever the scope record says, even a deferring record admitted for the bundle."""

    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=False)
    assert xw.bundle_items(ctx_of(run, False), repo_root=repo) == []   # unapproved: FROZEN.json binds none
    approve(monkeypatch, config_sha(repo))
    assert s18.CROSSWALK_BINDING is None                             # approval is not activation
    in_scope = (r"mimic/MIMIC_CROSSWALK.json: the MIMIC crosswalk snapshot has not been written \(S16 "
                r"--crosswalk-snapshot.*: the reviewed table approves configs/v4/mimic_crosswalk.yaml for "
                r"A7-SCI-20261023-K46 and MIMIC is in this audit bundle's expected scope.*PENDING_MIMIC_CROSSWALK")
    with pytest.raises(freeze.FreezeError, match=in_scope):
        resolve(ctx_of(run, False), repo)                            # no scope record: in scope (fail-closed)
    access(run, "AVAILABLE")
    with pytest.raises(freeze.FreezeError, match=in_scope):
        resolve(ctx_of(run, False), repo)
    xw.write_snapshot(run, repo_root=repo)
    digest = hashing.sha256_bytes((run / REAL).read_bytes())
    assert resolve(ctx_of(run, False), repo) == {REAL: digest}       # present and valid: bound before activation
    (run / REAL).unlink()
    admit(monkeypatch, (run, access(run, expected_scope.BLOCKED)))   # a deferring record, admitted (modelled)
    assert xw.bundle_items(ctx_of(run, False), repo_root=repo)[0].rel == expected_scope.ACCESS_PATH
    monkeypatch.setattr(s18, "CROSSWALK_BINDING", xw.REAL_BINDING)
    with pytest.raises(freeze.FreezeError, match="has not been written .*the activated crosswalk is bound by "
                                                 "FROZEN.json before any MIMIC label opens"):
        resolve(ctx_of(run, False), repo)                            # activated: mandatory, admitted deferral or not
    xw.write_snapshot(run, repo_root=repo)
    assert resolve(ctx_of(run, False), repo) == {REAL: digest}


def test_a_configuration_edited_after_approval_never_drops_the_mandatory_item(tmp_path, monkeypatch):
    """Review M1: the reviewed table approves the original bytes and the configuration then changes by one byte (a
    trailing LF, as an editor or a line-ending conversion might add). The snapshot stays mandatory: the freeze refuses,
    typed, naming PENDING_MIMIC_CROSSWALK and both SHA-256s, instead of omitting the item; the producer refuses that
    configuration too. A malformed approval table refuses the freeze outright."""

    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=False)
    original = config_sha(repo)
    approve(monkeypatch, original)
    (repo / xw.CONFIG).write_bytes((repo / xw.CONFIG).read_bytes() + b"\n")
    current = config_sha(repo)
    assert current != original and xw.read_config(repo)[1] == current          # still a valid configuration
    with pytest.raises(freeze.FreezeError, match=re.escape(
            f"PENDING_MIMIC_CROSSWALK: the current configs/v4/mimic_crosswalk.yaml SHA-256 {current} is not the "
            f"approved configuration ['{original}']")):
        resolve(ctx_of(run, False), repo)
    with pytest.raises(xw.CrosswalkError, match="no reviewed amendment approves configs/v4/mimic_crosswalk.yaml"):
        xw.write_snapshot(run, repo_root=repo)
    monkeypatch.setattr(s18, "APPROVED_CROSSWALK_CONFIGS", {original: "A7-SCI-20261023-K43"})
    with pytest.raises(xw.CrosswalkError, match="APPROVED_CROSSWALK_CONFIGS is .* not a mapping of configuration "
                                                "SHA-256s to A7-SCI-20261023-K46"):
        xw.bundle_items(ctx_of(run, False), repo_root=repo)


def test_an_admitted_scope_record_that_defers_mimic_may_omit_the_snapshot_and_binds_that_record(tmp_path,
                                                                                                 monkeypatch):
    """An approved configuration and the run root's own MIMIC access status recording BLOCKED_DATA_ACCESS under the
    reviewed decision ``results_record.BLOCKED_DECISION`` (the S19 expected scope then plans every MIMIC comparison of
    F3 as blocked), admitted for this bundle by a modelled review-R6 contract (``admit``; production admits nothing):
    the snapshot may be omitted and FROZEN.json binds that record in its place, rechecked unchanged and still
    admitted; a present snapshot is still bound and checked; a blocked record under any other decision (review m2), or
    a malformed one, refuses."""

    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=False)
    approve(monkeypatch, config_sha(repo))
    digest, ctx = access(run, expected_scope.BLOCKED), ctx_of(run, False)
    admit(monkeypatch, (run, digest))
    items = xw.bundle_items(ctx, repo_root=repo)
    assert [(it.rel, it.group, it.ne_allowed) for it in items] == [(expected_scope.ACCESS_PATH, "other", False)]
    assert freeze.resolve(ctx, items, gating.FROZEN, ("other",))[0]["other"] == {expected_scope.ACCESS_PATH: digest}
    access(run, "AVAILABLE")                                         # changed after the inventory was built
    with pytest.raises(freeze.FreezeError, match="no longer defers MIMIC as it did when the inventory was built"):
        freeze.resolve(ctx, items, gating.FROZEN, ("other",))
    variant = put(run / expected_scope.ACCESS_PATH, json.dumps({     # still deferring, but other (unadmitted) bytes
        "decision": expected_scope.BLOCKED_DECISION, "status": expected_scope.BLOCKED, "synthetic": False,
        "schema": expected_scope.ACCESS_SCHEMA}, indent=1).encode())
    assert variant != digest
    with pytest.raises(freeze.FreezeError, match="no longer defers MIMIC as it did when the inventory was built"):
        freeze.resolve(ctx, items, gating.FROZEN, ("other",))
    assert access(run, expected_scope.BLOCKED) == digest
    admit(monkeypatch)                                               # the admission withdrawn after the inventory
    with pytest.raises(freeze.FreezeError, match=re.escape(
            f"PENDING_MIMIC_DEFERRAL_ADMISSION: results/MIMIC_ACCESS_STATUS.json (SHA-256 {digest}) is no longer "
            "admitted")):
        freeze.resolve(ctx, items, gating.FROZEN, ("other",))
    admit(monkeypatch, (run, digest))
    xw.write_snapshot(run, repo_root=repo)
    assert resolve(ctx, repo) == {REAL: hashing.sha256_bytes((run / REAL).read_bytes())}
    (run / REAL).unlink()
    for other in ("x", "D46_ACCESS_AFTER_CUTOFF", "MIMIC moved to the follow-up paper (D55)"):
        access(run, expected_scope.BLOCKED, decision=other)          # blocked, but not under the reviewed decision
        with pytest.raises(xw.CrosswalkError, match=re.escape(
                f"records BLOCKED_DATA_ACCESS under the decision {other!r}, not the reviewed A7-SCI-20261020-1521")):
            xw.bundle_items(ctx, repo_root=repo)
    access(run, expected_scope.BLOCKED, synthetic=True)              # a synthetic record in a real run
    with pytest.raises(xw.CrosswalkError, match="the MIMIC scope record: results/MIMIC_ACCESS_STATUS.json: needs "
                                                "schema"):
        xw.bundle_items(ctx, repo_root=repo)


def _deferring_variants() -> list[bytes]:
    """Generated byte variants of one syntactically valid deferring record (a real run's schema and mode, status
    BLOCKED_DATA_ACCESS, the reviewed decision): six key orders, three encodings; distinct bytes, the same content."""

    doc = {"schema": expected_scope.ACCESS_SCHEMA, "synthetic": False, "status": expected_scope.BLOCKED,
           "decision": expected_scope.BLOCKED_DECISION}
    out = [json.dumps({k: doc[k] for k in order}, **kw).encode() + end
           for order in list(itertools.permutations(doc))[::4]
           for kw, end in (({"separators": (",", ":")}, b""), ({}, b""), ({"indent": 2}, b"\n"))]
    assert len(set(out)) == len(out) == 18
    return out


def test_a_valid_but_unadmitted_deferral_record_never_authorizes_omission(tmp_path, monkeypatch):
    """Review R6: each generated, syntactically valid deferring record (the strict reader accepts it as
    BLOCKED_DATA_ACCESS under the reviewed decision) leaves the approved snapshot mandatory unless it is admitted for
    this bundle: not in production (nothing is admitted), not when the modelled contract admits every other variant of
    the same content here, and not when it admits these very bytes for another bundle (the record names no bundle, so
    its bytes alone never carry an admission). The freeze refuses, naming the hold and the record's SHA-256, writes
    nothing and never binds the record. Beside it the positive control: admitted for this bundle, the record is bound
    in place of the snapshot. An unadmitted record next to a present snapshot changes nothing (the snapshot is bound),
    and with a configuration edited after approval the refusal names both holds."""

    repo, run, elsewhere = repo_at(tmp_path), run_at(tmp_path, synthetic=False), run_at(tmp_path, synthetic=False,
                                                                                         name="other_bundle")
    approve(monkeypatch, config_sha(repo))
    ctx, variants = ctx_of(run, False), _deferring_variants()
    digests = [hashing.sha256_bytes(raw) for raw in variants]
    for raw, digest in zip(variants, digests):
        put(run / expected_scope.ACCESS_PATH, raw)
        put(elsewhere / expected_scope.ACCESS_PATH, raw)
        assert expected_scope._access(expected_scope.Capture({"run": run}), False)[0] == expected_scope.BLOCKED
        assert PRODUCTION_DEFERRAL_ADMITTED(run, digest) is False    # the production hold, on a root holding it
        for admitted in ((), [(run, d) for d in digests if d != digest], [(elsewhere, digest)]):
            admit(monkeypatch, *admitted)                            # production; other variants; another bundle
            before = files_of(run, repo)
            items = xw.bundle_items(ctx, repo_root=repo)
            assert [(it.rel, it.group, it.ne_allowed) for it in items] == [(REAL, "other", False)]   # not the record
            with pytest.raises(freeze.FreezeError, match=re.escape(
                    f"PENDING_MIMIC_DEFERRAL_ADMISSION: results/MIMIC_ACCESS_STATUS.json (SHA-256 {digest}) records "
                    "BLOCKED_DATA_ACCESS under A7-SCI-20261020-1521, but no independently reviewed deferral record")):
                freeze.resolve(ctx, items, gating.FROZEN, ("other",))
            assert files_of(run, repo) == before                     # refused; nothing written or removed
        admit(monkeypatch, (run, digest))                            # positive control: admitted for this bundle
        assert resolve(ctx, repo) == {expected_scope.ACCESS_PATH: digest}
    for truthy in ("admitted", 1, {"record": digest}):              # only True admits
        monkeypatch.setattr(xw, "deferral_admitted", lambda root, record, value=truthy: value)
        assert [it.rel for it in xw.bundle_items(ctx, repo_root=repo)] == [REAL]
    admit(monkeypatch)
    xw.write_snapshot(run, repo_root=repo)
    assert resolve(ctx, repo) == {REAL: hashing.sha256_bytes((run / REAL).read_bytes())}
    (run / REAL).unlink()
    (repo / xw.CONFIG).write_bytes((repo / xw.CONFIG).read_bytes() + b"\n")   # edited after approval
    with pytest.raises(freeze.FreezeError, match=r"PENDING_MIMIC_DEFERRAL_ADMISSION: .*; PENDING_MIMIC_CROSSWALK: the "
                                                 r"current configs/v4/mimic_crosswalk.yaml SHA-256"):
        resolve(ctx, repo)


def test_an_invalid_real_snapshot_refuses_the_freeze_before_activation(tmp_path, monkeypatch):
    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=False)
    approve(monkeypatch, config_sha(repo))
    xw.write_snapshot(run, repo_root=repo)
    approve(monkeypatch)                                             # the approval withdrawn: production
    with pytest.raises(freeze.FreezeError, match="FROZEN.json refused") as err:
        resolve(ctx_of(run, False), repo)                            # present but invalid: never silently dropped
    assert "no reviewed amendment approves configs/v4/mimic_crosswalk.yaml SHA-256" in str(err.value)
    put(run / REAL, b"{}\n")
    with pytest.raises(freeze.FreezeError, match="mimic/MIMIC_CROSSWALK.json: the fields"):
        resolve(ctx_of(run, False), repo)


def _rewrite(run, rel, change):
    doc = json.loads((run / rel).read_bytes())
    change(doc)
    put(run / rel, xw.encode(doc))


CLOSURE_DAMAGE = {      # (the snapshot's mode, the change after it was written, the refusal)
    "non_canonical_bytes": (True, lambda repo, run: put(run / SYNTH, json.dumps(json.loads(
        (run / SYNTH).read_bytes()), indent=2).encode()), "is not in its canonical encoding"),
    "stale_config": (True, lambda repo, run: put(repo / xw.CONFIG, (repo / xw.CONFIG).read_bytes()
                                                 + b"# synthetic edit\n"), "is stale: it binds"),
    "source_config_digest": (True, lambda repo, run: _rewrite(run, SYNTH, lambda d: d["source_config"].update(
        sha256="0" * 64)), "is stale: it binds"),
    "source_config_path": (True, lambda repo, run: _rewrite(run, SYNTH, lambda d: d["source_config"].update(
        path="configs/v4/other.yaml")), "source_config needs the path configs/v4/mimic_crosswalk.yaml"),
    "mapping_row": (True, lambda repo, run: _rewrite(run, SYNTH, lambda d: d["crosswalk"]["rows"][5].update(
        harmonization="HARMONIZABLE_NOT_EXACT")), "its crosswalk mapping differs"),
    "mapping_state_map": (True, lambda repo, run: _rewrite(run, SYNTH, lambda d: d["crosswalk"]["state_maps"][
        "SM-E2C"].update(no_finding_backfill=True)), "its crosswalk mapping differs"),
    "amendment_id": (True, lambda repo, run: _rewrite(run, SYNTH, lambda d: d.update(amendment="A7-SCI-20261023-K43")),
                     "the amendment 'A7-SCI-20261023-K43' is not A7-SCI-20261023-K46"),
    "amendment_row_absent": (True, lambda repo, run: put(repo / freeze.AMENDMENTS, b"| Date |\n"),
                             "holds 0 dated rows with the id A7-SCI-20261023-K46"),
    "amendment_row_twice": (True, lambda repo, run: put(repo / freeze.AMENDMENTS, (K46_ROW + "\n" + K46_ROW + "\n")
                                                        .encode()), "holds 2 dated rows"),
    "pi_record": (True, lambda repo, run: _rewrite(run, SYNTH, lambda d: d["pi_record"].update(sha256="1" * 64)),
                  "the PI record is not"),
    "schema": (True, lambda repo, run: _rewrite(run, SYNTH, lambda d: d.update(
        schema="cxr_audit.mimic_crosswalk_snapshot/2")), "is not cxr_audit.mimic_crosswalk_snapshot/1"),
    "binding": (True, lambda repo, run: _rewrite(run, SYNTH, lambda d: d["binding"].update(group="certification")),
                ("mimic/SYNTHETIC_CROSSWALK.json: binding {'group': 'certification', 'path': "
                 "'mimic/SYNTHETIC_CROSSWALK.json'} is not other:mimic/SYNTHETIC_CROSSWALK.json")),
    "missing_field": (True, lambda repo, run: _rewrite(run, SYNTH, lambda d: d.pop("amendment")), "are not exactly"),
    "extra_field": (True, lambda repo, run: _rewrite(run, SYNTH, lambda d: d.update(latest=True)), "are not exactly"),
    "repeated_key": (True, lambda repo, run: put(run / SYNTH, b'{"schema":"x",' + (run / SYNTH).read_bytes()[1:]),
                     "repeated key"),
    "real_path_in_synthetic_run": (True, lambda repo, run: put(run / REAL, (run / SYNTH).read_bytes()),
                                   "extra: mimic/MIMIC_CROSSWALK.json is a real crosswalk location in a synthetic run"),
    "synthetic_path_in_real_run": (False, lambda repo, run: put(run / SYNTH, b"{}\n"),
                                   "extra: mimic/SYNTHETIC_CROSSWALK.json is a synthetic crosswalk location in a real"),
    "synthetic_snapshot_offered_for_real": (False, lambda repo, run: put(run / REAL, json.dumps(
        {**json.loads(xw.snapshot_bytes(synthetic=True, repo_root=repo)), "binding": {"group": "other", "path": REAL}},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode() + b"\n"),
        "a synthetic snapshot in a real run; a synthetic snapshot never satisfies real membership"),
    "real_row_provisional": (False, lambda repo, run: (_rewrite(run, REAL, lambda d: d["crosswalk"]["rows"][0].update(
        status="PROVISIONAL", why="synthetic")), put(repo / xw.CONFIG, yaml.safe_dump(
            json.loads((run / REAL).read_bytes())["crosswalk"], allow_unicode=True, sort_keys=False).encode()),
        _rewrite(run, REAL, lambda d: d["source_config"].update(sha256=hashing.sha256_bytes(
            (repo / xw.CONFIG).read_bytes())))), "still holds the PROVISIONAL rows ['XW-M-CX-01']"),
}


@pytest.mark.parametrize("damage", sorted(CLOSURE_DAMAGE))
def test_the_closure_item_refuses_extra_stale_and_mismatched_snapshots(tmp_path, monkeypatch, damage):
    synthetic, change, message = CLOSURE_DAMAGE[damage]
    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=synthetic)
    approve(monkeypatch, config_sha(repo))                           # a real snapshot needs approval, not activation
    xw.write_snapshot(run, repo_root=repo)
    resolve(ctx_of(run, synthetic), repo)                            # the untouched snapshot is bound
    change(repo, run)
    with pytest.raises(freeze.FreezeError, match="FROZEN.json refused") as err:
        resolve(ctx_of(run, synthetic), repo)
    assert message in str(err.value)


# --- S18: the exact path and hash against the completed marker -----------------------------------------------------

def test_verify_bound_checks_the_marker_digest_of_the_bytes_it_reads(tmp_path):
    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=True)
    xw.write_snapshot(run, repo_root=repo)
    digest = hashing.sha256_bytes((run / SYNTH).read_bytes())
    marker = SimpleNamespace(other={SYNTH: digest})
    assert xw.verify_bound(run, marker, synthetic=True, repo_root=repo) == {"group": "other", "path": SYNTH,
                                                                            "sha256": digest}
    with pytest.raises(xw.CrosswalkError, match="changed after FROZEN.json"):
        xw.verify_bound(run, SimpleNamespace(other={SYNTH: "0" * 64}), synthetic=True, repo_root=repo)
    with pytest.raises(xw.CrosswalkError, match="FROZEN.json binds no crosswalk at other:mimic/SYNTHETIC"):
        xw.verify_bound(run, SimpleNamespace(other={}), synthetic=True, repo_root=repo)


def test_a_bound_real_snapshot_is_used_only_after_activation(tmp_path, monkeypatch):
    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=False)
    approve(monkeypatch, config_sha(repo))
    xw.write_snapshot(run, repo_root=repo)                           # written and bindable before activation
    digest = hashing.sha256_bytes((run / REAL).read_bytes())
    marker = SimpleNamespace(other={REAL: digest})
    with pytest.raises(xw.CrosswalkError, match="PENDING_MIMIC_CROSSWALK: no reviewed amendment activates"):
        xw.verify_bound(run, marker, synthetic=False, repo_root=repo)   # production: CROSSWALK_BINDING is None
    monkeypatch.setattr(s18, "CROSSWALK_BINDING", xw.REAL_BINDING)
    assert xw.verify_bound(run, marker, synthetic=False, repo_root=repo) == {"group": "other", "path": REAL,
                                                                             "sha256": digest}
    with pytest.raises(xw.CrosswalkError, match="FROZEN.json binds no crosswalk at other:mimic/MIMIC_CROSSWALK"):
        xw.verify_bound(run, SimpleNamespace(other={}), synthetic=False, repo_root=repo)   # a freeze that bound none


# --- the run-root and repository-root chains (review R3) ------------------------------------------------------------

def _snapshot_run(tmp_path):
    """A synthetic run root at ``real/run`` holding its snapshot, the fixture repository at ``checkout/repo`` (so
    neither root is an ancestor of the other) and a marker map binding the snapshot."""

    repo = repo_at(tmp_path / "checkout")
    (tmp_path / "real").mkdir()
    run = run_at(tmp_path / "real", synthetic=True)
    xw.write_snapshot(run, repo_root=repo)
    return repo, run, SimpleNamespace(other={SYNTH: hashing.sha256_bytes((run / SYNTH).read_bytes())})


def entry_points(run, repo, marker, *, config: bool = False) -> dict:
    """Every standalone entry point that reads the run root or the repository root (``config``: ``read_config`` too)."""

    calls = {"write_snapshot": lambda: xw.write_snapshot(run, repo_root=repo),
             "check_snapshot": lambda: xw.check_snapshot(run, SYNTH, synthetic=True, repo_root=repo),
             "verify_bound": lambda: xw.verify_bound(run, marker, synthetic=True, repo_root=repo),
             "bundle_items": lambda: xw.bundle_items(ctx_of(Path(run), True), repo_root=repo)}
    if config:
        calls["read_config"] = lambda: xw.read_config(repo)
    return calls


def _refused_unread(monkeypatch, calls, match, *roots):
    before = files_of(*roots)
    for name, call in calls.items():
        with spy_io(monkeypatch) as seen, pytest.raises(xw.CrosswalkError, match=match):
            call()
        assert seen == [], f"{name} opened {seen} before refusing"
    assert files_of(*roots) == before                                # nothing written, nothing replaced


@pytest.mark.parametrize("where", ["root", "ancestor"])
def test_a_linked_run_root_or_ancestor_is_refused_before_any_read_or_write(tmp_path, monkeypatch, where):
    """A REAL directory link (a symbolic link, or on Windows without the privilege a junction; skipped where neither
    exists) as the run root or as an ancestor of it: every entry point refuses with the chain's reason, opens no file
    and writes nothing; the link is never resolved into acceptance."""

    repo, run, marker = _snapshot_run(tmp_path)
    if where == "root":
        linked = tmp_path / "link"
        dir_link(linked, run)
    else:
        dir_link(tmp_path / "alias", run.parent)
        linked = tmp_path / "alias" / run.name
    _refused_unread(monkeypatch, entry_points(linked, repo, marker),
                    "^run root chain: .*is a symbolic link, junction or reparse point", run, repo)


@pytest.mark.parametrize("where", ["root", "ancestor"])
def test_a_linked_repository_root_or_ancestor_is_refused_before_the_configuration_is_read(tmp_path, monkeypatch,
                                                                                         where):
    """The same REAL link controls for the repository root: ``read_config`` and every entry point refuse before the
    configuration, the amendments, the marker, the mode or the snapshot is opened."""

    repo, run, marker = _snapshot_run(tmp_path)
    if where == "root":
        linked = tmp_path / "repolink"
        dir_link(linked, repo)
    else:
        dir_link(tmp_path / "repoalias", repo.parent)
        linked = tmp_path / "repoalias" / repo.name
    _refused_unread(monkeypatch, entry_points(run, linked, marker, config=True),
                    "^repository root chain: .*is a symbolic link, junction or reparse point", run, repo)


@pytest.mark.parametrize("flag", ["run root", "run ancestor", "repository root", "repository ancestor"])
def test_a_simulated_reparse_point_in_either_chain_refuses_before_any_read_or_write(tmp_path, monkeypatch, flag):
    """SIMULATED Windows reparse point (nothing is created): ``selection._reparse`` reports the root or one ancestor of
    its absolute path as a reparse point, and every entry point refuses with that chain's reason before it opens a
    file; nothing is written."""

    repo, run, marker = _snapshot_run(tmp_path)
    flagged = {"run root": run, "run ancestor": run.parent, "repository root": repo,
               "repository ancestor": repo.parent}[flag]
    what = "run root" if flag.startswith("run") else "repository root"
    real_reparse = selection._reparse
    monkeypatch.setattr(selection, "_reparse", lambda path: Path(path) == flagged or real_reparse(path))
    _refused_unread(monkeypatch, entry_points(run, repo, marker, config=what == "repository root"),
                    f"^{what} chain: .*is a symbolic link, junction or reparse point", run, repo)


def test_a_lexical_alias_of_either_root_is_refused_never_normalised(tmp_path, monkeypatch):
    repo, run, marker = _snapshot_run(tmp_path)
    (run.parent / "x").mkdir()
    (repo.parent / "y").mkdir()
    _refused_unread(monkeypatch, entry_points(run.parent / "x" / ".." / run.name, repo, marker),
                    r"^run root chain: .*is an alias \('\.\.' in its path\); it is never normalised", run, repo)
    _refused_unread(monkeypatch, entry_points(run, repo.parent / "y" / ".." / repo.name, marker, config=True),
                    r"^repository root chain: .*is an alias \('\.\.' in its path\)", run, repo)


def test_a_linked_directory_inside_the_run_root_is_never_written_through(tmp_path):
    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    dir_link(run / "mimic", outside)
    reason = "mimic/SYNTHETIC_CROSSWALK.json: mimic in the run root is a symbolic link, junction or reparse point"
    with pytest.raises(xw.CrosswalkError, match=reason):
        xw.write_snapshot(run, repo_root=repo)
    with pytest.raises(xw.CrosswalkError, match=reason):
        xw.bundle_items(ctx_of(run, True), repo_root=repo)
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_a_dangling_frozen_marker_link_refuses_the_producer_and_is_left_unchanged(tmp_path, monkeypatch, kind):
    """``exists`` follows a link and calls a dangling one absent. A REAL dangling link at ``FROZEN.json``'s path (a file
    symbolic link, skipped without the privilege, or a Windows junction to a removed directory, skipped where
    junctions do not exist) refuses the producer, which opens and writes nothing and leaves the link as it was."""

    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=True)
    marker, gone = run / gating.FROZEN, tmp_path / "gone"
    if kind == "symlink":
        try:
            os.symlink(gone / gating.FROZEN, marker)
        except (OSError, NotImplementedError):
            pytest.skip("this platform cannot create a symbolic link without privileges")
    else:
        winapi = pytest.importorskip("_winapi")
        if not hasattr(winapi, "CreateJunction"):
            pytest.skip("directory junctions are not available here")
        gone.mkdir()
        winapi.CreateJunction(str(gone), str(marker))
        gone.rmdir()
    assert not marker.exists() and os.path.lexists(marker)          # dangling: exists() alone would call it absent
    target = os.readlink(marker)
    _refused_unread(monkeypatch, {"write_snapshot": lambda: xw.write_snapshot(run, repo_root=repo)},
                    r"FROZEN.json exists, so the crosswalk snapshot is frozen \(a link at its path counts too", run,
                    repo)
    assert os.path.lexists(marker) and not marker.exists() and os.readlink(marker) == target
    assert not (run / "mimic").exists()


@pytest.mark.parametrize("where", ["ancestor", "below"])
def test_the_default_repository_root_is_the_unresolved_import_location(tmp_path, monkeypatch, where):
    """With no ``repo_root`` and no ``$CXR_AUDIT_REPO`` the repository root is the checkout this module was imported
    from, at its unresolved path (the module's ``__file__`` is pointed into a generated checkout). A REAL link
    (symbolic link, or junction on Windows; skipped where neither exists) above the checkout refuses with the chain's
    reason; one below it (``src/``) refuses because the module's own path no longer resolves to itself (review L6).
    Nothing is opened either way."""

    checkout = tmp_path / "checkout"
    if where == "ancestor":
        (checkout / "src" / "cxr_audit" / "stageio").mkdir(parents=True)
        dir_link(tmp_path / "alias", checkout)
        module = tmp_path / "alias" / "src" / "cxr_audit" / "stageio" / "mimic_crosswalk.py"
        match = "^repository root chain: repository root .*alias is a symbolic link, junction or reparse point"
    else:
        (tmp_path / "elsewhere" / "cxr_audit" / "stageio").mkdir(parents=True)
        checkout.mkdir()
        dir_link(checkout / "src", tmp_path / "elsewhere")
        module = checkout / "src" / "cxr_audit" / "stageio" / "mimic_crosswalk.py"
        match = "^repository root chain: this module .* resolves to .*; a link or alias below the repository root"
    monkeypatch.delenv(require_module("cxr_audit.config").REPO_ENV, raising=False)
    monkeypatch.setattr(xw, "__file__", str(module))
    _refused_unread(monkeypatch, {"read_config": xw.read_config,
                                  "snapshot_bytes": lambda: xw.snapshot_bytes(synthetic=True)}, match, checkout)


@pytest.mark.parametrize("kind", ["link", "alias"])
def test_the_repository_root_from_the_environment_is_chain_checked_too(tmp_path, monkeypatch, kind):
    """K46 re-review MINOR: with no ``repo_root`` argument, ``$CXR_AUDIT_REPO`` gets the same chain check as an
    explicit root. A REAL directory link to the generated checkout (symbolic link, or junction on Windows; skipped
    where neither exists) and a lexical alias (``y/../repo``) each refuse ``read_config`` and every entry point, typed,
    before any file is opened; nothing is written."""

    repo, run, marker = _snapshot_run(tmp_path)
    if kind == "link":
        linked = tmp_path / "repolink"
        dir_link(linked, repo)
        match = "^repository root chain: .*repolink is a symbolic link, junction or reparse point"
    else:
        (repo.parent / "y").mkdir()
        linked = repo.parent / "y" / ".." / repo.name
        match = r"^repository root chain: .*is an alias \('\.\.' in its path\); it is never normalised"
    monkeypatch.setenv(require_module("cxr_audit.config").REPO_ENV, str(linked))
    _refused_unread(monkeypatch, entry_points(run, None, marker, config=True), match, run, repo)


# --- publication: failure preservation and the observed bytes (review R4) -------------------------------------------

@pytest.mark.parametrize("fault", ["write", "fsync", "link"])
def test_a_failed_write_fsync_or_link_keeps_the_partial_and_its_error(tmp_path, monkeypatch, fault):
    """Generated failure controls on the partial's own descriptor or link only: ENOSPC after 10 written bytes, EIO at
    the fsync, EPERM at the link. The partial is kept with exactly the bytes it holds, the output is never created or
    repaired, and the error names the step, the partial and the original error, which it chains."""

    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=True)
    data, made, real = xw.snapshot_bytes(synthetic=True, repo_root=repo), partials(monkeypatch), getattr(os, fault)
    code = {"write": errno.ENOSPC, "fsync": errno.EIO, "link": errno.EPERM}[fault]
    raised = OSError(code, f"synthetic {fault} failure")

    def failing(*args, **kwargs):
        if fault == "link" or (made and args[0] == made[-1][0]):
            if fault == "write":
                real(args[0], bytes(args[1][:10]))
            raise raised
        return real(*args, **kwargs)

    monkeypatch.setattr(os, fault, failing)
    with pytest.raises(xw.CrosswalkError, match=f"publication failed at the {fault} ") as err:
        xw.write_snapshot(run, repo_root=repo)
    monkeypatch.setattr(os, fault, real)
    (_, partial), = made
    assert err.value.__cause__ is raised and str(raised) in str(err.value) and partial.name in str(err.value)
    assert partial.read_bytes() == (data[:10] if fault == "write" else data)      # the retained failure bytes
    assert not os.path.lexists(run / SYNTH)
    assert sorted(p.name for p in (run / "mimic").iterdir()) == [partial.name]


@pytest.mark.parametrize("other", ["conflicting", "identical"])
def test_an_output_another_writer_creates_during_publication_is_never_replaced(tmp_path, monkeypatch, other):
    """Another writer creates the output between the producer's check and its link (simulated inside ``os.link``): a
    conflicting output is preserved byte for byte and the partial kept with the whole snapshot; an identical one is
    ``reused`` once read back, and only then is the partial removed."""

    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=True)
    data, made, real = xw.snapshot_bytes(synthetic=True, repo_root=repo), partials(monkeypatch), os.link
    foreign = b'{"synthetic":"another writer"}\n' if other == "conflicting" else data

    def racing(src, dst, *args, **kwargs):
        Path(dst).write_bytes(foreign)
        return real(src, dst, *args, **kwargs)                        # FileExistsError: never replaced

    monkeypatch.setattr(os, "link", racing)
    if other == "identical":
        result = xw.write_snapshot(run, repo_root=repo)
        assert result["publication"] == "reused" and result["sha256"] == hashing.sha256_bytes(data)
        assert sorted(p.name for p in (run / "mimic").iterdir()) == ["SYNTHETIC_CROSSWALK.json"]
        return
    with pytest.raises(xw.CrosswalkError, match="publication failed at the published read-back") as err:
        xw.write_snapshot(run, repo_root=repo)
    (_, partial), = made
    assert "another writer created it; it is preserved, never replaced" in str(err.value)
    assert (run / SYNTH).read_bytes() == foreign and partial.read_bytes() == data


def test_the_reported_digest_is_of_the_bytes_read_back_from_the_staged_file(tmp_path, monkeypatch):
    """Actual-byte observation: a successful publication reports the SHA-256 of the bytes read back through a
    descriptor on the output anchored to the staged file. Bytes changed through the shared file after the link, or an
    output that is a copy rather than the staged file, refuse, and neither the output nor the partial is repaired."""

    repo = repo_at(tmp_path)
    data, observed = xw.snapshot_bytes(synthetic=True, repo_root=repo), []
    real_link, real_observe = os.link, xw._observe

    def spy(path, rel, staged=None):
        observed.append((rel, staged is not None, real_observe(path, rel, staged)))
        return observed[-1][2]

    monkeypatch.setattr(xw, "_observe", spy)
    result = xw.write_snapshot(run_at(tmp_path, synthetic=True, name="published"), repo_root=repo)
    assert observed == [(SYNTH, True, data)] and result["sha256"] == hashing.sha256_bytes(observed[0][2])

    def tampering(src, dst, *args, **kwargs):
        real_link(src, dst, *args, **kwargs)
        with open(dst, "ab") as handle:                               # through the output: the staged file changes
            handle.write(b" ")

    def copying(src, dst, *args, **kwargs):
        Path(dst).write_bytes(Path(src).read_bytes())                 # the same bytes, but not the staged file

    for name, fake, message, kept in (("tampered", tampering, "holds other bytes than the snapshot", data + b" "),
                                      ("copied", copying, "is not the staged file it was linked from", data)):
        made, run = partials(monkeypatch), run_at(tmp_path, synthetic=True, name=name)
        monkeypatch.setattr(os, "link", fake)
        with pytest.raises(xw.CrosswalkError, match="publication failed at the published read-back") as err:
            xw.write_snapshot(run, repo_root=repo)
        monkeypatch.setattr(os, "link", real_link)
        (_, partial), = made
        assert message in str(err.value)
        assert (run / SYNTH).read_bytes() == kept and partial.read_bytes() == kept     # nothing repaired


def test_an_output_replaced_between_its_check_and_its_read_is_refused(tmp_path, monkeypatch):
    """Generated control for the identity check in ``_observe``: between ``lstat`` and ``open`` the existing output is
    swapped for a twin with the same bytes (simulated inside ``os.open``); the descriptor's file is not the one checked,
    so the read refuses, and the twin is preserved, never replaced."""

    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=True)
    xw.write_snapshot(run, repo_root=repo)
    out, real_open, swapped = run / SYNTH, os.open, []
    data = out.read_bytes()

    def swapping(path, *args, **kwargs):
        if not swapped and Path(os.fsdecode(path)) == out:
            swapped.append(True)
            twin = out.with_name("twin")
            twin.write_bytes(data)
            os.replace(twin, out)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", swapping)
    with pytest.raises(xw.CrosswalkError, match="mimic/SYNTHETIC_CROSSWALK.json was replaced between its check and its "
                                                "read"):
        xw.write_snapshot(run, repo_root=repo)
    monkeypatch.setattr(os, "open", real_open)
    assert swapped and out.read_bytes() == data
    assert sorted(p.name for p in (run / "mimic").iterdir()) == ["SYNTHETIC_CROSSWALK.json"]


def test_staged_bytes_that_differ_from_the_snapshot_are_never_linked(tmp_path, monkeypatch):
    """Generated control for the staged read-back: the partial's write reports every byte written but stores five
    fewer (a lying device, simulated in ``os.write`` on the partial's descriptor only). The read-back through the held
    descriptor refuses before the link, so no output exists and the partial keeps the short bytes."""

    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=True)
    data, made, real = xw.snapshot_bytes(synthetic=True, repo_root=repo), partials(monkeypatch), os.write

    def lying(fd, buffer):
        if made and fd == made[-1][0]:
            real(fd, bytes(buffer[:-5]))
            return len(buffer)
        return real(fd, buffer)

    monkeypatch.setattr(os, "write", lying)
    with pytest.raises(xw.CrosswalkError, match="publication failed at the staged read-back .*the staged bytes differ "
                                                "from the snapshot"):
        xw.write_snapshot(run, repo_root=repo)
    monkeypatch.setattr(os, "write", real)
    (_, partial), = made
    assert partial.read_bytes() == data[:-5] and not os.path.lexists(run / SYNTH)


def test_a_partial_name_that_no_longer_names_the_staged_file_is_left_alone(tmp_path, monkeypatch):
    """Generated control for the cleanup guard (SIMULATED: after the published read-back ``os.lstat`` of the partial's
    name reports another file, as if another process had replaced that name): the publication stands, verified, and
    the producer removes only its own partial, so the name is left in place."""

    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=True)
    made, real_lstat, other = partials(monkeypatch), os.lstat, tmp_path / "other"
    other.write_bytes(b"another process's file\n")

    def replaced(path, *args, **kwargs):
        if made and Path(os.fsdecode(path)) == made[-1][1]:
            return real_lstat(other, *args, **kwargs)
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", replaced)
    result = xw.write_snapshot(run, repo_root=repo)
    monkeypatch.setattr(os, "lstat", real_lstat)
    (_, partial), = made
    assert result["publication"] == "published" and partial.is_file()
    assert partial.read_bytes() == (run / SYNTH).read_bytes() == xw.snapshot_bytes(synthetic=True, repo_root=repo)


def test_a_partial_no_longer_found_after_verified_publication_says_the_output_is_published(tmp_path, monkeypatch):
    """K46 re-review LOW 2 (SIMULATED: after the published read-back ``os.lstat`` of the partial's name raises
    FileNotFoundError, as if another process had removed it): the error says the output is already published and
    verified, with its digest, and that the partial is no longer found; it never claims the partial is kept or the
    output unrepaired. The output holds the snapshot and nothing is removed."""

    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=True)
    made, real_lstat = partials(monkeypatch), os.lstat
    data = xw.snapshot_bytes(synthetic=True, repo_root=repo)

    def gone(path, *args, **kwargs):
        if made and Path(os.fsdecode(path)) == made[-1][1]:
            raise FileNotFoundError(errno.ENOENT, "simulated: removed by another process", os.fsdecode(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", gone)
    with pytest.raises(xw.CrosswalkError, match=re.escape(
            f"{SYNTH} is already published and verified (SHA-256 {hashing.sha256_bytes(data)}), but at the partial "
            "identity check its partial .")) as caught:
        xw.write_snapshot(run, repo_root=repo)
    monkeypatch.setattr(os, "lstat", real_lstat)
    text = str(caught.value)
    assert "is no longer found under its name (FileNotFoundError" in text and text.endswith("nothing is removed")
    assert "kept" not in text and "neither repaired nor replaced" not in text
    assert isinstance(caught.value.__cause__, FileNotFoundError)
    (_, partial), = made
    assert (run / SYNTH).read_bytes() == data and partial.read_bytes() == data      # nothing removed or rewritten


def test_a_file_without_identity_refuses_the_anchor_check():
    """Review L3: an inode of 0 (no file identity available) never counts as the same file."""

    known = os.stat_result((0o100644, 7, 1, 1, 0, 0, 0, 0, 0, 0))
    unknown = os.stat_result((0o100644, 0, 1, 1, 0, 0, 0, 0, 0, 0))
    assert xw._same_file(known, known)
    for a, b in ((unknown, known), (known, unknown), (unknown, unknown)):
        with pytest.raises(xw.CrosswalkError, match=r"no file identity \(inode 0\) is available here"):
            xw._same_file(a, b)


# --- the malformed binding table and the explicit producer step -----------------------------------------------------

MALFORMED = {"elsewhere": ("other", "mimic/LATEST_CROSSWALK.json"), "list": list(xw.REAL_BINDING),
             "string": "other:mimic/MIMIC_CROSSWALK.json", "number": 5, "short": ("other",)}


@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
@pytest.mark.parametrize("name", sorted(MALFORMED))
def test_a_malformed_binding_table_refuses_the_freeze_the_producer_and_s18(tmp_path, monkeypatch, name, synthetic):
    """The freeze-level control beside the producer and consumer ones: with ``CROSSWALK_BINDING`` malformed (another
    location, a list, a string, a number, a short tuple), ``freeze_bundle`` itself refuses before it writes
    ``FROZEN.json`` or its inventory, in either mode and with a valid snapshot present; so do the producer and S18's
    ``verify_bound``. The FROZEN_RULES marker, the planned scope and the comparator items are stand-ins (no rulebook
    unit), so only the crosswalk closure is exercised."""

    repo, run = repo_at(tmp_path), run_at(tmp_path, synthetic=synthetic)
    approve(monkeypatch, config_sha(repo))
    xw.write_snapshot(run, repo_root=repo)                           # valid, written before the table is damaged
    rel = SYNTH if synthetic else REAL
    digest = hashing.sha256_bytes((run / rel).read_bytes())
    monkeypatch.setattr(s18, "CROSSWALK_BINDING", MALFORMED[name])
    monkeypatch.setattr(gating, "read_marker", lambda root, marker: SimpleNamespace(thresholds={}, certification={},
                                                                                    other={}))
    monkeypatch.setattr(freeze, "planned_scope", lambda ctx: freeze.Scope("test", {}, (), ()))
    monkeypatch.setattr(freeze, "nonlinear_comparator_items", lambda ctx, scope: [])
    message = re.escape(f"stageio.mimic.CROSSWALK_BINDING is {MALFORMED[name]!r}, not the reserved location")
    with pytest.raises(xw.CrosswalkError, match=message):
        freeze.freeze_bundle(ctx_of(run, synthetic))
    assert not (run / gating.FROZEN).exists() and not (run / freeze.BUNDLE_INVENTORY).exists()
    with pytest.raises(xw.CrosswalkError, match=message):
        xw.write_snapshot(run, repo_root=repo)
    with pytest.raises(xw.CrosswalkError, match=message):
        xw.verify_bound(run, SimpleNamespace(other={rel: digest}), synthetic=synthetic, repo_root=repo)


def test_s16_runs_the_crosswalk_snapshot_as_its_own_explicit_step(tmp_path, monkeypatch):
    """``S16 --crosswalk-snapshot`` (the documented producer step before ``--freeze``): one mode per call; a real run is
    held at the S16 hold before it writes anything; a synthetic run writes the snapshot once."""

    evaluation = require_module("cxr_audit.stageio.evaluation")
    contract = require_module("cxr_audit.stageio.contract")
    synthetic_env = require_module("cxr_audit.stageio.synthetic").ENV
    stages = require_module("cxr_audit.stages")
    assert "crosswalk-snapshot" in [o.name for o in stages.get_stage("S16").options]
    run = run_at(tmp_path, synthetic=False)
    monkeypatch.delenv(synthetic_env, raising=False)
    with pytest.raises(contract.ContractError, match=f"^{evaluation.S16_SENSITIVITY_HOLD}: "):
        evaluation.certify_stage(run_root=str(run), crosswalk_snapshot=True)
    with pytest.raises(contract.ContractError, match="rule-certify runs one of --freeze, --crosswalk-snapshot"):
        evaluation.certify_stage(run_root=str(run), crosswalk_snapshot=True, freeze=True)
    assert not any(run.iterdir())
    synth = run_at(tmp_path, synthetic=True, name="synthetic")
    monkeypatch.setattr(evaluation, "context", lambda options: SimpleNamespace(synthetic=True, root=synth))
    out = evaluation.certify_stage(run_root=str(synth), crosswalk_snapshot=True)
    assert out["stage"] == "S16" and out["crosswalk"]["publication"] == "published"
    assert (synth / SYNTH).read_bytes() == xw.snapshot_bytes(synthetic=True)
    assert out["crosswalk"]["sha256"] == hashing.sha256_bytes((synth / SYNTH).read_bytes())


# --- mimic_nofinding_negatives (FINAL 4.3) --------------------------------------------------------------------------

E2C = ("opacity_core", "atelectasis", "cardiomegaly", "consolidation", "edema", "fracture", "nodule",
       "pleural_effusion", "pleural_thickening", "pneumothorax", "support_devices_any")
VALUES = (1.0, 0.0, -1.0, None)


def test_the_sensitivity_fills_the_e2c_cells_and_the_report_opacity_endpoint_only():
    data, _ = xw.read_config()
    assert set(xw.nofinding_targets(data)) == {*E2C, "Y_mimic_report_opacity"} and len(xw.nofinding_targets(data)) == 12
    with pytest.raises(xw.CrosswalkError, match=r"not \['Y_mimic_radiologist_opacity'\]"):
        xw.nofinding_negatives(1.0, {"Y_mimic_radiologist_opacity": xw.chexpert_cell(None)}, xw.nofinding_targets(data))


@pytest.mark.parametrize("no_finding", VALUES)
@pytest.mark.parametrize("raw", VALUES)
def test_the_nofinding_negatives_truth_table(no_finding, raw):
    targets = (*E2C, "Y_mimic_report_opacity")
    primary = xw.chexpert_cell(raw)                                  # the primary contract: never backfilled
    assert primary == {1.0: xw.Cell("OBSERVED", 1), 0.0: xw.Cell("OBSERVED", 0), -1.0: xw.Cell("UNCERTAIN", None),
                       None: xw.Cell("NOT_MENTIONED", None)}[raw]
    out = xw.nofinding_negatives(no_finding, {name: primary for name in targets}, targets)
    expected = xw.Cell("OBSERVED", 0) if no_finding == 1.0 and raw is None else primary
    assert out == {name: expected for name in targets}                # Y: a blank becomes an unmasked observed 0
    assert xw.chexpert_cell(raw) == primary                           # the input cells are unchanged (pure)


@pytest.mark.parametrize("bad", [2.0, 0.5, True, "1.0", float("nan")])
def test_only_chexpert_values_and_typed_cells_are_accepted(bad):
    with pytest.raises(xw.CrosswalkError, match="a CheXpert value is 1.0, 0.0, -1.0 or blank"):
        xw.chexpert_cell(bad)
    with pytest.raises(xw.CrosswalkError):
        xw.nofinding_negatives(bad, {}, E2C)
    with pytest.raises(xw.CrosswalkError, match="is not a typed cell"):
        xw.nofinding_negatives(1.0, {"edema": xw.Cell("OBSERVED", None)}, E2C)
