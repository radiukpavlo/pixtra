"""Shared fixtures for the CXR-TRANS-AUDIT acceptance tests (SPECIFICATION.md §15.2; ADR-0004 annex).

Tests that need a ``cxr_audit`` module skip cleanly until it exists (``require_module``). A test that reaches a
skeleton function raising :class:`cxr_audit._stub.NotImplementedStage` is reported as *skipped* with the stage id
(``pytest_runtest_makereport`` below), so the v3 skeleton tests stay green until their stage is implemented.
Synthetic fixtures here are algorithm controls and must never be presented as cohort results.
"""
from __future__ import annotations

import copy
import os
import pathlib
import shutil
import stat

import pytest

try:
    from cxr_audit._stub import NotImplementedStage
except ImportError:  # the package is not importable: require_module skips instead
    NotImplementedStage = None

REPO = pathlib.Path(__file__).resolve().parents[1]
SEED_SYNTHETIC = 20260924  # configs/study_v3.yaml seeds.synthetic_controls


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    excinfo = call.excinfo
    if NotImplementedStage is not None and excinfo is not None and excinfo.errisinstance(NotImplementedStage):
        exc = excinfo.value
        path, lineno, _ = item.reportinfo()
        report.outcome = "skipped"
        report.longrepr = (str(path), (lineno or 0) + 1, f"NotImplementedStage {exc.stage_id}: {exc}")
    _release_owned_roots(item, report)                        # a no-op unless the test opted in


# --- pass-only release of a test's own scratch roots (opt-in: register_owned_root) ---------------------------------

OWNED_ROOTS = pytest.StashKey[list]()
PHASE_REPORTS = pytest.StashKey[dict]()
_REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def register_owned_root(node, path=None, base=None) -> None:
    """Opt the test ``node`` in (``path`` None, called at setup), or register ``path``: a fresh directory the test
    just created directly below the session basetemp ``base`` (``tmp_path_factory.mktemp``), exclusively its own, with
    the identity seen now. :func:`_release_owned_roots` removes it only once setup, call and teardown have all passed;
    a failed, skipped, xfailed or interrupted test keeps it with its bytes. No other test, module or retention policy is
    affected."""

    roots = node.stash.setdefault(OWNED_ROOTS, [])
    if path is not None:
        path, base = pathlib.Path(path), pathlib.Path(base)
        seen = os.lstat(path)
        roots.append((path, base, (seen.st_dev, seen.st_ino)))


def _check_owned(path: pathlib.Path, base: pathlib.Path, ident: tuple[int, int]) -> None:
    """Refuses unless ``path`` is still the directory registered: a real directory (not a symbolic link, junction or
    other reparse point; never followed), the same device and inode (not replaced; inode 0 cannot be pinned), and
    directly inside ``base`` both as spelled and resolved (not escaped)."""

    seen = os.lstat(path)
    if (not stat.S_ISDIR(seen.st_mode) or getattr(seen, "st_file_attributes", 0) & _REPARSE or seen.st_ino == 0
            or (seen.st_dev, seen.st_ino) != ident):
        raise OSError("it is not the directory this test created (replaced, a link or a reparse point)")
    if path.parent != base or os.path.realpath(path) != os.path.join(os.path.realpath(base), path.name):
        raise OSError(f"it is not directly inside the session basetemp {base}")


def _release_owned_roots(item, report) -> None:
    """At the end of an opted-in test's teardown: when its setup, call and teardown reports all passed (no xfail),
    remove each registered root after :func:`_check_owned`; any refusal or removal error turns the teardown report into
    a visible failure naming it, and whatever remains is kept. Otherwise every registered root is kept."""

    if OWNED_ROOTS not in item.stash:
        return
    phases = item.stash.setdefault(PHASE_REPORTS, {})
    phases[report.when] = report
    if report.when != "teardown":
        return
    if not all(w in phases and phases[w].passed and not hasattr(phases[w], "wasxfail")
               for w in ("setup", "call", "teardown")):
        return
    problems = []
    for path, base, ident in item.stash[OWNED_ROOTS]:
        try:
            _check_owned(path, base, ident)
            shutil.rmtree(path)
        except OSError as exc:
            problems.append(f"{path}: {exc}")
    if problems:
        report.outcome = "failed"
        report.longrepr = "owned test roots not released, kept: " + "; ".join(problems)


@pytest.fixture(scope="session")
def repo_root() -> pathlib.Path:
    return REPO


@pytest.fixture()
def real_input_admitted(monkeypatch):
    """Test-only: lift the real-input hold (``stageio.contract.require_real_input_acceptance``) in memory, so that a test
    can reach the structural checks behind it on synthetic files. Production code never lifts it; the hold's own
    negatives (``test_*_real_input_hold_*``) run without this fixture."""

    from cxr_audit.stageio import contract

    monkeypatch.setattr(contract, "require_real_input_acceptance", lambda what: None)


DETERMINISTIC_ENTRIES = ((False, False), (True, False), (False, True), (True, True))   # (enabled, warn_only)


def deterministic_state():
    """torch's deterministic-algorithms switch and its warn-only flag, as ``(enabled, warn_only)``."""

    import torch

    return torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()


@pytest.fixture(params=DETERMINISTIC_ENTRIES, ids=["off", "on", "off_warn_only", "on_warn_only"])
def deterministic_entry(request):
    """Run the test once for each entry state of torch's deterministic-algorithms switch and its warn-only flag, and
    yield that ``(enabled, warn_only)`` state. An extraction runs strict inside (enabled, not warn-only) and must hand
    back exactly the state it was given: earlier tests in the same process (detector training) may have left the
    switch on and a caller may use warn-only, so neither is assumed (Codex finding 1525 and its warn-only addendum).
    Afterwards the switch, the flag and the CPU random state are put back as the test found them, whatever it did."""

    torch = pytest.importorskip("torch")
    saved = (*deterministic_state(), torch.get_rng_state())
    torch.use_deterministic_algorithms(request.param[0], warn_only=request.param[1])
    try:
        yield request.param
    finally:
        torch.use_deterministic_algorithms(saved[0], warn_only=saved[1])
        torch.set_rng_state(saved[2])


@pytest.fixture(scope="session")
def registry():
    yaml = pytest.importorskip("yaml", reason="pyyaml required to read registry/semantic_registry.yaml")
    with (REPO / "registry" / "semantic_registry.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="session")
def reason_codes():
    yaml = pytest.importorskip("yaml")
    with (REPO / "registry" / "reason_codes.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def require_module(name: str):
    """Import an implementation module or skip the test with a uniform message."""
    return pytest.importorskip(name, reason=f"{name} not implemented yet (SPECIFICATION.md Section 14.1)")


MIMIC_TARGETS = ("box_union_fraction", "box_centroid_x")


def blocked_mimic_f3(record, p_values=(0.01, 0.03)):
    """A synthetic F3 under the PI decision A7-SCI-20261020-1521, added to ``record``: the two available RSNA
    comparisons of cnxt_grid with ``p_values`` and the two planned MIMIC comparisons ``BLOCKED_DATA_ACCESS``, listed in
    the blocked MIMIC component, with the BH entry from ``bh_family`` (F3-RSNA and F3-MIMIC adjusted separately,
    SPEC §13.3). Returns the (available, blocked) ids. The values are synthetic draws of the fixture, never results."""

    rr = require_module("cxr_audit.eval.results_record")
    record["eligible_targets"]["by_cell"]["cnxt_grid"] = list(MIMIC_TARGETS)
    base = record["estimates"]["per_feature.mae.cnxt_grid.s17.all.test.box_union_fraction"]
    ids = {}
    for part in ("external_rsna", "external_mimic"):
        ids[part] = []
        for target, p in zip(MIMIC_TARGETS, p_values, strict=True):
            eid = f"per_feature.external_transport.cnxt_grid.s17.all.{part}.{target}"
            est = {**copy.deepcopy(base), "estimand": "per_feature.external_transport", "family": "F3",
                   "partition": part, "feature": target, "p_value": p, "p_value_status": "PROPOSED"}
            if part == "external_mimic":
                est.update(status=rr.BLOCKED, value=None, ci=None, p_value=None, p_value_status=None,
                           reason="synthetic: MIMIC data access unavailable")
            record["estimates"][eid] = est
            ids[part].append(eid)
    record["components"]["mimic"]["estimates"].extend(ids["external_mimic"])
    members = ids["external_rsna"] + ids["external_mimic"]
    adjusted, rejected = rr.bh_family(record, "F3", members)
    record["multiplicity"]["F3"] = {"q": rr.BH_Q, "members": members, "ne_rule": rr.NE_RULE,
                                    "blocked_rule": rr.BLOCKED_RULE, "adjusted": adjusted, "rejected": rejected}
    return ids["external_rsna"], ids["external_mimic"]


SCOPE_TARGETS = ("box_union_fraction", "box_centroid_x", "box_band_top_fraction")


def scope_definition(*, synthetic=True, eligibility_source="reconstruction_gate"):
    """A family-scope definition for S19 tests. Its axes are fixture choices standing in for the open PI decisions
    D-F3a to D-F12, never those decisions: F1 and F2 over every factorial cell's eligible targets, F3 over the RSNA and
    MIMIC comparisons of cnxt_grid for the two ``MIMIC_TARGETS`` (as ``blocked_mimic_f3`` builds them), and F4 and F5
    over named synthetic placeholders."""

    rr = require_module("cxr_audit.eval.results_record")
    per_feature = {"cells": list(rr.FACTORIAL), "seeds": [17], "partitions": ["test"], "heads": None,
                   "targets": "eligible", "alternatives": None, "metrics": None}
    placeholder = {"cells": ["cnxt_grid"], "seeds": [17], "partitions": ["test"], "heads": ["Y_pcgr_core"],
                   "targets": None, "metrics": ["synthetic_metric"]}
    return {"schema": "cxr_audit.family_scope_definition/1", "synthetic": synthetic,
            "eligibility_source": eligibility_source,
            "families": {
                "F1": {"estimand": rr.DERIVED_FAMILIES["F1"], **per_feature},
                "F2": {"estimand": rr.DERIVED_FAMILIES["F2"], **per_feature},
                "F3": {"estimand": rr.DERIVED_FAMILIES["F3"], "cells": ["cnxt_grid"], "seeds": [17],
                       "partitions": ["external_rsna", "external_mimic"], "heads": None,
                       "targets": list(MIMIC_TARGETS), "alternatives": None, "metrics": None},
                "F4": {"estimand": rr.DERIVED_FAMILIES["F4"], **placeholder,
                       "alternatives": ["synthetic_comparator_1", "synthetic_comparator_2"]},
                "F5": {"estimand": rr.DERIVED_FAMILIES["F5"], **placeholder,
                       "alternatives": ["synthetic_sensitivity_1"]}}}


def scope_roots(tmp_path, *, definition=None, synthetic=True, access=None, support=None, ranked=None):
    """A repository root (copies of ``configs/``, ``registry/`` and ``SPECIFICATION.md``, with ``definition`` as the
    family-scope definition and, for a real run, a fixture ``heads.frozen.yaml``) and a run root (a test protocol tag
    marker with a zero commit, ``SYNTHETIC_RUN.json`` when synthetic, the seed-17 S13 gate report of each factorial
    cell and the MIMIC access status) for the S19 producer. ``support`` maps targets to their data-support verdict and
    ``ranked`` lists the reconstruction-gate targets; every value is a fixture draw."""

    import json
    import shutil

    import yaml

    gating = require_module("cxr_audit.provenance.gating")
    rr = require_module("cxr_audit.eval.results_record")
    es = require_module("cxr_audit.eval.expected_scope")
    repo, run = tmp_path / "repo", tmp_path / "run"
    shutil.copytree(REPO / "configs", repo / "configs")
    shutil.copytree(REPO / "registry", repo / "registry")
    shutil.copyfile(REPO / es.SPECIFICATION, repo / es.SPECIFICATION)
    definition = scope_definition(synthetic=synthetic) if definition is None else definition
    (repo / es.DEFINITION_PATH).write_bytes(yaml.safe_dump(definition, sort_keys=False).encode())
    heads = {"schema": es.HEADS_SCHEMA, "heads_status": es.HEADS_STATUS_FROZEN,
             "head_order": [es.CORE_HEAD, "Y_synthetic_auxiliary"]}
    run.mkdir()
    gating.write_marker(run, gating.ProtocolTagMarker(tag=gating.PROTOCOL_TAG_NAME, tag_commit="0" * 40,
                                                      osf_registration_id="synthetic-test"))
    if synthetic:
        marker = {"schema": es.MARKER_SCHEMA, "synthetic": True, "seed": SEED_SYNTHETIC, "cells": list(rr.FACTORIAL),
                  "seeds": [17], "fixtures": {}, es.MARKER_HEADS: heads}
        (run / es.SYNTHETIC_MARKER).write_bytes(json.dumps(marker).encode())
    else:
        (repo / es.HEADS_FROZEN).write_bytes(yaml.safe_dump(heads).encode())
    support = {t: True for t in SCOPE_TARGETS} if support is None else support
    ranked = list(SCOPE_TARGETS[:2]) if ranked is None else ranked
    for cell in rr.FACTORIAL:
        gate = {"stage": "S13", "cell": cell, "seed": 17, "n_train_rows": 100, "not_fitted": [], "reconstruction": [],
                "support": [{"target": t, "passed": p, "reasons": [], "counts": {}} for t, p in support.items()],
                "eligible_ranked": list(ranked)}
        path = run / es.GATE_PATH.format(cell=cell, seed=17)
        path.parent.mkdir(parents=True)
        path.write_bytes(json.dumps(gate, indent=2, sort_keys=True).encode())
    access = rr.BLOCKED if access is None else access
    status = {"schema": es.ACCESS_SCHEMA, "synthetic": synthetic, "status": access,
              "decision": rr.BLOCKED_DECISION if access == rr.BLOCKED else "synthetic-test: access available"}
    (run / es.ACCESS_PATH).parent.mkdir(parents=True)
    (run / es.ACCESS_PATH).write_bytes(json.dumps(status).encode())
    return repo, run


def simulate_scope_authority(monkeypatch, repo, source="reconstruction_gate"):
    """Test-only: enter this temporary definition and an eligibility source in the expected-scope authority tables,
    standing in for a PI decision and an amendment that do not exist. Never an approval."""

    import hashlib

    es = require_module("cxr_audit.eval.expected_scope")
    sha = hashlib.sha256((repo / es.DEFINITION_PATH).read_bytes()).hexdigest()
    monkeypatch.setattr(es, "APPROVED_DEFINITIONS", {sha: "test-only stand-in, not an amendment"})
    monkeypatch.setattr(es, "ELIGIBILITY_DECISION", (source, "test-only stand-in, not decision D-F12"))


def account_for_scope(record, doc, families=None):
    """Give every planned identity of ``families`` (default: each F1-F5 family the record leaves without members) a
    typed row, ``NE`` or, where the scope plans it so, ``BLOCKED_DATA_ACCESS``, with the family's BH publication: a
    fixture for a family that is not estimated here. With a bound expected scope a planned family is never absent as a
    whole (Codex review of 73d153a, finding F3)."""

    import copy

    rr = require_module("cxr_audit.eval.results_record")
    base = record["estimates"]["per_feature.mae.cnxt_grid.s17.all.test.box_union_fraction"]
    if families is None:
        families = [fam for fam in rr.DERIVED_FAMILIES if not (record["multiplicity"].get(fam) or {}).get("members")]
    for fam in families:
        members = []
        for m in doc["families"][fam]:
            blocked = m["planned_status"] == rr.BLOCKED
            eid = ".".join([m["estimand"], m["cell"], f"s{m['seed']}", m["partition"],
                            *(m[k] for k in ("head", "target", "alternative", "metric") if m[k] is not None)])
            record["estimates"][eid] = {
                **copy.deepcopy(base), "estimand": m["estimand"], "family": fam, "cell": m["cell"], "seed": m["seed"],
                "partition": m["partition"], "head": m["head"], "feature": m["target"],
                "alternative": m["alternative"], "metric": m["metric"], "status": rr.BLOCKED if blocked else "NE",
                "value": None, "ci": None, "p_value": None, "p_value_status": None,
                "reason": "synthetic: MIMIC data access unavailable" if blocked else
                "synthetic fixture: this planned comparison is not estimated here"}
            if blocked:
                record["components"]["mimic"]["estimates"].append(eid)
            members.append(eid)
        adjusted, rejected = rr.bh_family(record, fam, members)
        record["multiplicity"][fam] = {"q": rr.BH_Q, "members": members, "ne_rule": rr.NE_RULE,
                                       "blocked_rule": rr.BLOCKED_RULE, "adjusted": adjusted, "rejected": rejected}
    return record


def bind_scope(record, doc):
    """Bind the expected scope ``doc`` to ``record``: its SHA-256 in the run block, its file as an aggregate S19
    artifact, so the results freeze inventories it, and the protocol tag marker it was derived under in the record's
    markers (in a production root the record's markers are those files' hashes already, so this changes nothing)."""

    es = require_module("cxr_audit.eval.expected_scope")
    sha = es.scope_sha256(doc)
    record["run"]["expected_scope_sha256"] = sha
    record["artifacts"]["expected_scope"] = {"path": es.SCOPE_PATH, "sha256": sha, "class": "aggregate", "stage": "S19"}
    record["run"]["markers"][es.PROTOCOL_TAG] = doc["inputs"]["protocol"]["sha256"]
    return record
