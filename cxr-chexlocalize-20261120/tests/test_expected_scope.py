"""S19 expected scope (``cxr_audit.expected_scope/1``) and its record consumer, on synthetic fixtures only.

Every definition, gate report, access status and record here is a fixture: the family-scope axes stand in for the open
PI decisions D-F3a to D-F12 and the record values are random draws, never results. A real definition stays held
(``PENDING_A7_FAMILY_SCOPE``, ``PENDING_D_F12``).
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
from types import SimpleNamespace

import pytest
from conftest import (
    MIMIC_TARGETS,
    SCOPE_TARGETS,
    account_for_scope,
    bind_scope,
    blocked_mimic_f3,
    require_module,
    scope_definition,
    scope_roots,
)

rr = require_module("cxr_audit.eval.results_record")
es = require_module("cxr_audit.eval.expected_scope")
yaml = pytest.importorskip("yaml")

RSNA = "per_feature.external_transport.cnxt_grid.s17.all.external_rsna.box_centroid_x"
MIMIC = "per_feature.external_transport.cnxt_grid.s17.all.external_mimic.box_centroid_x"


def produce(tmp_path, **kwargs):
    repo, run = scope_roots(tmp_path, **kwargs)
    summary = es.write_expected_scope(run, repo_root=repo)
    return repo, run, es.read_expected_scope(run / es.SCOPE_PATH), summary


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refused(run, repo):
    with pytest.raises(rr.RecordError) as err:
        es.write_expected_scope(run, repo_root=repo)
    assert not (run / es.SCOPE_PATH).exists()
    return str(err.value)


# --- producer ------------------------------------------------------------------------------------------------------

def test_the_producer_derives_typed_members_from_its_bound_inputs(tmp_path):
    repo, run, doc, summary = produce(tmp_path)
    assert summary["publication"] == "published" and summary["sha256"] == sha(run / es.SCOPE_PATH)
    assert summary["members"] == {"F1": 8, "F2": 8, "F3": 4, "F4": 2, "F5": 1, "F6": 5, "F7": 4, "F8": 4}
    f3 = {(m["partition"], m["target"]): m["planned_status"] for m in doc["families"]["F3"]}
    assert f3 == {(part, t): rr.BLOCKED if part == "external_mimic" else es.PLANNED
                  for part in ("external_rsna", "external_mimic") for t in MIMIC_TARGETS}
    assert {(m["cell"], m["target"]) for m in doc["families"]["F1"]} == {(c, t) for c in rr.FACTORIAL
                                                                        for t in SCOPE_TARGETS[:2]}
    assert {m["alternative"] for m in doc["families"]["F4"]} == {"synthetic_comparator_1", "synthetic_comparator_2"}
    assert all(doc["families"][fam] == es.fixed_members()[fam] for fam in ("F6", "F7", "F8"))
    inputs = doc["inputs"]
    assert inputs["definition"] == {"root": "repo", "path": es.DEFINITION_PATH, "sha256": sha(repo / es.DEFINITION_PATH)}
    assert inputs["heads"] == {"root": "run", "path": es.SYNTHETIC_MARKER, "sha256": sha(run / es.SYNTHETIC_MARKER)}
    assert inputs["access"]["sha256"] == sha(run / es.ACCESS_PATH)
    assert all(ref["sha256"] == sha(run / ref["path"]) for ref in inputs["eligibility"].values())
    closure = [ref["path"] for ref in inputs["config"]]
    assert closure == sorted(closure) and es.STUDY_CONFIG in closure
    assert {"configs/study_v3.yaml", "configs/runtime.env", "configs/v4/rules.yaml"} <= set(closure)
    assert es.DEFINITION_PATH not in closure
    assert inputs["protocol"] == {"root": "run", "path": es.PROTOCOL_TAG, "sha256": sha(run / es.PROTOCOL_TAG),
                                  "tag": "protocol-v4.0.0", "tag_commit": "0" * 40}
    assert inputs["specification"] == {"root": "repo", "path": es.SPECIFICATION,
                                       "sha256": sha(repo / es.SPECIFICATION)}
    registry = [ref["path"] for ref in inputs["registry"]]
    # rule_policy.yaml's reason_codes_file and pattern_templates_file are followed as references
    assert registry == sorted(registry) and {*es.REGISTRIES, "registry/reason_codes.yaml",
                                             "registry/pattern_templates.yaml"} <= set(registry)
    assert all(ref["sha256"] == sha(repo / ref["path"]) for ref in inputs["config"] + inputs["registry"])
    # referenced by classifier.yaml and detector.yaml, absent in this checkout: listed, and must stay absent
    assert {es.HEADS_FROZEN, "configs/detector.resolved.yaml"} <= set(inputs["absent_references"])
    assert es.write_expected_scope(run, repo_root=repo)["publication"] == "reused"


@pytest.mark.parametrize(("source", "targets"), [("data_support", SCOPE_TARGETS),
                                                 ("reconstruction_gate", SCOPE_TARGETS[:2])])
def test_both_candidate_eligibility_sources_derive_without_either_being_chosen(tmp_path, source, targets):
    """Decision D-F12 is open: the data-support targets (three here) and the reconstruction-gate targets (two) both
    derive F1 and F2, and a target that failed the data-support gates is in neither."""

    support = {**{t: True for t in SCOPE_TARGETS}, "box_band_count": False}
    _, _, doc, _ = produce(tmp_path, definition=scope_definition(eligibility_source=source), support=support)
    assert doc["eligibility_source"] == source
    for fam in ("F1", "F2"):
        assert sorted((m["cell"], m["target"]) for m in doc["families"][fam]) == sorted(
            (c, t) for c in rr.FACTORIAL for t in targets)


def data_support_only_reports(run, cells, support, **changes):
    """PI FINAL 20261111-1951 item 2: the data-support-only S13 report of each of ``cells`` (fixture draws), in place
    of the joint report: it names its producer and its reconstruction-gate items are NOT_OBTAINED. ``changes``
    overrides fields, to build a malformed report."""

    for cell in cells:
        gate = {"stage": "S13", "producer": es.DATA_SUPPORT_ONLY_PRODUCER, "cell": cell, "seed": 17,
                "n_train_rows": 100,
                "support": [{"target": t, "passed": p, "reasons": [], "counts": {}} for t, p in support.items()],
                **dict.fromkeys(es.S13_RECONSTRUCTION_ITEMS, es.NOT_OBTAINED), **changes}
        path = run / es.GATE_PATH.format(cell=cell, seed=17)
        path.write_bytes(json.dumps(gate, indent=2, sort_keys=True).encode())


@pytest.mark.parametrize("cells", [rr.FACTORIAL, rr.FACTORIAL[1:]], ids=["all_four", "three_beside_a_joint_cell"])
def test_data_support_takes_every_cells_members_from_either_s13_report(tmp_path, cells):
    """D-F12 = data_support (FINAL 1951 item 2): a data-support-only report is accepted and all four cells get F1 and
    F2 members from ``support``; a target that failed the data-support gates is in neither."""

    support = {**{t: True for t in SCOPE_TARGETS}, "box_band_count": False}
    repo, run = scope_roots(tmp_path, definition=scope_definition(eligibility_source="data_support"), support=support)
    data_support_only_reports(run, cells, support)
    es.write_expected_scope(run, repo_root=repo)
    doc = es.read_expected_scope(run / es.SCOPE_PATH)
    for fam in ("F1", "F2"):
        assert sorted((m["cell"], m["target"]) for m in doc["families"][fam]) == sorted(
            (c, t) for c in rr.FACTORIAL for t in SCOPE_TARGETS)


def test_the_reconstruction_gate_setting_is_unchanged_and_refuses_a_data_support_only_report(tmp_path):
    """D-F12 = reconstruction_gate keeps the behaviour of 482db2d: a cell whose report has no eligible_ranked list is
    refused for the whole document, as before (PI FINAL 20261111-2027 item 3, Q8 = (d): S19 keeps this refusal under
    reconstruction_gate; PI FINAL 20261111-2108 decided D-F12 = data_support, so this setting is not the bound one)."""

    support = {t: True for t in SCOPE_TARGETS}
    definition = scope_definition(eligibility_source="reconstruction_gate")
    repo, run = scope_roots(tmp_path, definition=definition, support=support)
    data_support_only_reports(run, rr.FACTORIAL[:1], support)
    assert "eligible_ranked must list distinct targets that passed the data-support gates" in refused(run, repo)


MALFORMED = {"filled_eligible_ranked": ({"eligible_ranked": [SCOPE_TARGETS[0]]}, "stay NOT_OBTAINED"),
             "unknown_producer": ({"producer": "another_s13_producer"}, "names an unknown producer")}


@pytest.mark.parametrize("source", es.ELIGIBILITY_SOURCES)
@pytest.mark.parametrize("change", list(MALFORMED))
def test_s19_refuses_a_malformed_or_unknown_producer_report_under_both_settings(tmp_path, source, change):
    """Commit B's retained finding 2: a report that names a producer is discriminated first; a malformed
    data-support-only report or an unknown producer is refused, never read as a joint report."""

    support = {t: True for t in SCOPE_TARGETS}
    repo, run = scope_roots(tmp_path, definition=scope_definition(eligibility_source=source), support=support)
    fields, message = MALFORMED[change]
    data_support_only_reports(run, rr.FACTORIAL[:1], support, **fields)
    assert message in refused(run, repo)


@pytest.mark.parametrize("source", es.ELIGIBILITY_SOURCES)
@pytest.mark.parametrize("kind", ["joint", "data_support_only"])
def test_f2_reads_both_report_kinds_exactly_as_at_main(tmp_path, source, kind):
    """Commit B's retained finding 1 and PI FINAL 20261111-2027 item 2: F2's eligibility reader keeps the default of
    main. A joint report gives the data-support or the reconstruction-gate targets; a data-support-only report is
    refused under both settings, with main's message."""

    nl = require_module("cxr_audit.stageio.nonlinear")
    contract = require_module("cxr_audit.stageio.contract")
    support = {**{t: True for t in SCOPE_TARGETS}, "box_band_count": False}
    _, run = scope_roots(tmp_path, support=support)
    ctx = SimpleNamespace(root=run)
    if kind == "joint":
        targets, refs = nl.f2_eligible_targets(ctx, "cnxt_grid", source)
        assert targets == list(SCOPE_TARGETS if source == "data_support" else SCOPE_TARGETS[:2])
        assert set(refs) == set(rr.FACTORIAL)
    else:
        data_support_only_reports(run, rr.FACTORIAL[:1], support)
        with pytest.raises(contract.ContractError, match="eligible_ranked must list distinct targets"):
            nl.f2_eligible_targets(ctx, "cnxt_grid", source)


def test_the_access_status_sets_the_planned_status_of_the_mimic_members_only(tmp_path):
    _, _, doc, _ = produce(tmp_path, access="AVAILABLE")
    assert {m["planned_status"] for fam in rr.FAMILIES for m in doc["families"][fam]} == {es.PLANNED}


def test_a_real_definition_stops_at_the_family_scope_and_eligibility_holds(tmp_path):
    repo, run = scope_roots(tmp_path, synthetic=False)
    out = refused(run, repo)
    assert es.PENDING_A7_FAMILY_SCOPE in out and es.PENDING_D_F12 in out
    for producer in (es.build_expected_scope, es.write_expected_scope):      # no caller flag can promote a scope
        assert list(inspect.signature(producer).parameters) == ["run_root", "repo_root"]


@pytest.mark.parametrize(("mismatch", "message"), [
    ("real_run", "the run root has no SYNTHETIC_RUN.json"),
    ("real_definition", "says synthetic False, but the run root holds"),
    ("real_access", "MIMIC_ACCESS_STATUS.json: needs schema"),
])
def test_synthetic_truth_comes_from_the_inputs_and_must_agree(tmp_path, mismatch, message):
    repo, run = scope_roots(tmp_path)
    if mismatch == "real_run":
        (run / es.SYNTHETIC_MARKER).unlink()
    elif mismatch == "real_definition":
        (repo / es.DEFINITION_PATH).write_bytes(yaml.safe_dump(scope_definition(synthetic=False)).encode())
    else:
        status = json.loads((run / es.ACCESS_PATH).read_text(encoding="utf-8"))
        (run / es.ACCESS_PATH).write_bytes(json.dumps({**status, "synthetic": False}).encode())
    assert message in refused(run, repo)


DEFINITION_PROBES = {
    "self_declared_approval": (lambda d: d.update(approved=True), "are not exactly"),
    "fixed_family": (lambda d: d["families"].update(F6=copy.deepcopy(d["families"]["F5"])), "F6-F8 are the fixed"),
    "missing_family": (lambda d: d["families"].pop("F4"), "families must be exactly"),
    "unknown_axis": (lambda d: d["families"]["F4"].update(statistic="synthetic"), "are not exactly"),
    "estimand": (lambda d: d["families"]["F4"].update(estimand="rho"), "estimand 'rho' is not"),
    "f1_declared_targets": (lambda d: d["families"]["F1"].update(targets=["box_union_fraction"]),
                            "F1 and F2 compare every eligible target"),
    "f3_null_targets": (lambda d: d["families"]["F3"].update(targets=None), "compares one target per member"),
    "seed_23": (lambda d: d["families"]["F2"].update(seeds=[17, 23]), "seeds must be [17]"),
    "float_seed": (lambda d: d["families"]["F2"].update(seeds=[17.0]), "seeds must be [17]"),
    "f2_three_units": (lambda d: d["families"]["F2"].update(cells=["cnxt_grid", "cnxt_gap", "rn50_grid"]),
                       "units ['cnxt_gap', 'cnxt_grid', 'rn50_gap', 'rn50_grid'] at seed 17 (PI decision Q18"),
    "partition": (lambda d: d["families"]["F4"].update(partitions=["external_rsna"]), "partitions must be"),
    "reference_cell": (lambda d: d["families"]["F5"].update(cells=["rn50_gap_v3ref"]), "cells must be"),
    "repeated_alternative": (lambda d: d["families"]["F4"].update(alternatives=["a", "a"]), "alternatives must be"),
    "unfrozen_head": (lambda d: d["families"]["F5"].update(heads=["Y_not_frozen"]), "are not all frozen heads"),
    "eligibility": (lambda d: d.update(eligibility_source="both"), "decision D-F12"),
    "schema": (lambda d: d.update(schema="cxr_audit.family_scope_definition/2"), "is not cxr_audit.family_scope"),
}


@pytest.mark.parametrize("probe", sorted(DEFINITION_PROBES))
def test_a_malformed_or_self_authorising_definition_is_refused(tmp_path, probe):
    edit, message = DEFINITION_PROBES[probe]
    definition = scope_definition()
    edit(definition)
    repo, run = scope_roots(tmp_path, definition=definition)
    assert message in refused(run, repo)


def test_yaml_merge_keys_are_read_but_a_repeated_explicit_key_is_not():
    merged = es.strict_yaml(b"base: &b {x: 1, y: 2}\nitem:\n  <<: *b\n  y: 3\n", "synthetic.yaml")
    assert merged["item"] == {"x": 1, "y": 3}
    with pytest.raises(es.ScopeError, match="repeated key 'y'"):
        es.strict_yaml(b"base: &b {x: 1}\nitem:\n  <<: *b\n  y: 3\n  y: 4\n", "synthetic.yaml")


@pytest.mark.parametrize("damage", ["definition_repeated_key", "definition_nan", "gate_repeated_key", "gate_nan",
                                    "gate_overflow", "access_repeated_key"])
def test_repeated_keys_and_non_finite_values_are_refused_in_every_input(tmp_path, damage):
    repo, run = scope_roots(tmp_path)
    definition, gate = repo / es.DEFINITION_PATH, run / es.GATE_PATH.format(cell="rn50_gap", seed=17)
    access = run / es.ACCESS_PATH
    if damage.startswith("definition"):
        definition.write_bytes(definition.read_bytes() + (b"synthetic: true\n" if damage.endswith("key")
                                                          else b"extra: .nan\n"))
    elif damage.startswith("gate"):
        text = gate.read_text(encoding="utf-8")
        text = {"gate_repeated_key": text.replace('"stage": "S13"', '"stage": "S13", "stage": "S13"'),
                "gate_nan": text.replace('"n_train_rows": 100', '"n_train_rows": NaN'),
                "gate_overflow": text.replace('"n_train_rows": 100', '"n_train_rows": 1e999')}[damage]
        gate.write_bytes(text.encode())
    else:
        access.write_bytes(access.read_bytes().replace(b'"status": ', b'"status": "AVAILABLE", "status": ', 1))
    out = refused(run, repo)
    assert ("repeated key" if damage.endswith("key") else "non-finite number") in out


CHANGES = {
    "gate": lambda repo, run: run / es.GATE_PATH.format(cell="cnxt_gap", seed=17),
    "access_removed": lambda repo, run: run / es.ACCESS_PATH,
    "config": lambda repo, run: repo / "configs" / "v4" / "rules.yaml",
    "referenced_config": lambda repo, run: repo / "configs" / "bootstrap.yaml",
    "protocol": lambda repo, run: run / es.PROTOCOL_TAG,
    "specification": lambda repo, run: repo / es.SPECIFICATION,
    "registry": lambda repo, run: repo / "registry" / "semantic_registry.yaml",
    "referenced_registry": lambda repo, run: repo / "registry" / "reason_codes.yaml",
    "absent_reference_appeared": lambda repo, run: repo / "configs" / "detector.resolved.yaml",
    "v4_listing": lambda repo, run: repo / "configs" / "v4" / "synthetic_new.yaml",
}


def _change(path, change):
    if change == "access_removed":
        path.unlink()
    elif change in ("absent_reference_appeared", "v4_listing"):
        path.write_bytes(b"synthetic: true\n")
    else:
        path.write_bytes(path.read_bytes() + b"\n")


@pytest.mark.parametrize("change", sorted(CHANGES))
def test_an_input_changed_after_it_was_read_publishes_nothing(tmp_path, change):
    repo, run = scope_roots(tmp_path)
    doc, cap = es.build_expected_scope(run, repo_root=repo)
    _change(CHANGES[change](repo, run), change)
    with pytest.raises(es.ScopeError, match="changed after they were read"):
        es.publish_expected_scope(run, doc, cap)
    assert not (run / es.SCOPE_PATH).exists()


def partials(run):
    return sorted((run / es.SCOPE_PATH).parent.glob(f".{(run / es.SCOPE_PATH).name}.partial-*"))


@pytest.mark.parametrize("change", ["gate", "protocol", "registry", "absent_reference_appeared"])
def test_an_input_changed_while_the_scope_is_written_publishes_nothing(tmp_path, monkeypatch, change):
    """Codex review of 73d153a, finding F1: the inputs are rechecked after the partial is written and fsynced,
    immediately before the link, so a change during the write publishes no scope and leaves no partial."""

    repo, run = scope_roots(tmp_path)
    doc, cap = es.build_expected_scope(run, repo_root=repo)
    fsync = os.fsync

    def drift(fd):
        _change(CHANGES[change](repo, run), change)
        fsync(fd)

    monkeypatch.setattr(os, "fsync", drift)
    with pytest.raises(es.ScopeError, match="changed after they were read"):
        es.publish_expected_scope(run, doc, cap)
    assert not (run / es.SCOPE_PATH).exists() and partials(run) == []


def test_a_scope_created_by_another_writer_during_publication_is_preserved(tmp_path, monkeypatch):
    """Codex review of 73d153a, finding F1: a different scope created after the last existence check and recheck, at
    the moment of publication, is never replaced; the competing partial is kept beside it as evidence."""

    repo, run = scope_roots(tmp_path)
    doc, cap = es.build_expected_scope(run, repo_root=repo)
    other = es.scope_bytes({**doc, "eligibility_source": "data_support"})
    link = os.link

    def race(src, dst, *args, **kwargs):
        with open(dst, "xb") as handle:                     # the competing writer wins the race
            handle.write(other)
        return link(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "link", race)
    with pytest.raises(es.ScopeError, match="created by another writer during publication; it is preserved"):
        es.publish_expected_scope(run, doc, cap)
    assert (run / es.SCOPE_PATH).read_bytes() == other
    assert [p.read_bytes() for p in partials(run)] == [es.scope_bytes(doc)]


def test_an_identical_scope_published_concurrently_is_reused(tmp_path, monkeypatch):
    repo, run = scope_roots(tmp_path)
    doc, cap = es.build_expected_scope(run, repo_root=repo)
    link = os.link

    def race(src, dst, *args, **kwargs):
        with open(dst, "xb") as handle:
            handle.write(es.scope_bytes(doc))
        return link(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "link", race)
    assert es.publish_expected_scope(run, doc, cap) == "reused"
    assert (run / es.SCOPE_PATH).read_bytes() == es.scope_bytes(doc) and partials(run) == []


@pytest.mark.parametrize(("omit", "message"), [
    ("specification", "repo:SPECIFICATION.md is missing"),
    ("semantic_registry", "repo:registry/semantic_registry.yaml is missing"),
    ("partition_registry", "repo:registry/estimator_partition_registry.csv is missing"),
    ("named_base_config", "repo:configs/bootstrap.yaml is missing"),
    ("protocol", "run:PROTOCOL_TAG.json is missing"),
    ("protocol_tag", "PROTOCOL_TAG.json: not a protocol tag marker"),
    ("protocol_commit", "PROTOCOL_TAG.json: not a protocol tag marker"),
    ("protocol_field", "PROTOCOL_TAG.json: not a protocol tag marker"),
])
def test_a_missing_or_malformed_required_source_is_refused(tmp_path, omit, message):
    """Codex review of 73d153a, finding F2: the protocol tag marker, SPECIFICATION.md, both registries and every file
    of the declared configuration closure are required sources."""

    repo, run = scope_roots(tmp_path)
    marker = run / es.PROTOCOL_TAG
    data = json.loads(marker.read_text(encoding="utf-8"))
    if omit == "protocol_tag":
        marker.write_bytes(json.dumps({**data, "tag": "protocol-v4.0.1"}).encode())
    elif omit == "protocol_commit":
        marker.write_bytes(json.dumps({**data, "tag_commit": "0" * 39}).encode())
    elif omit == "protocol_field":
        marker.write_bytes(json.dumps({**data, "approved": True}).encode())
    else:
        {"specification": repo / es.SPECIFICATION, "semantic_registry": repo / "registry" / "semantic_registry.yaml",
         "partition_registry": repo / "registry" / "estimator_partition_registry.csv",
         "named_base_config": repo / "configs" / "bootstrap.yaml", "protocol": marker}[omit].unlink()
    assert message in refused(run, repo)


def test_the_closure_follows_path_valued_references_never_comments_or_free_text(tmp_path):
    """Codex review of 73d153a, finding F2: a ``configs/v4`` file that ``study_v4.yaml`` does not name is bound; a
    path-valued scalar is followed transitively (here to a configuration and from it to a registry file, or listed as
    absent); a comment and free text that only mention a path are not dependencies."""

    repo, run = scope_roots(tmp_path)
    (repo / "configs" / "v4" / "synthetic_extra.yaml").write_bytes(
        b"# configs/synthetic_comment_only.yaml is mentioned in a comment\n"
        b"note: see configs/synthetic_free_text.yaml for details\n"
        b"extra_file: configs/synthetic_referenced.yaml\n"
        b"missing_file: configs/synthetic_absent.yaml\n")
    (repo / "configs" / "synthetic_referenced.yaml").write_bytes(b"codes: [registry/synthetic_codes.csv]\n")
    (repo / "registry" / "synthetic_codes.csv").write_bytes(b"code\nsynthetic\n")
    es.write_expected_scope(run, repo_root=repo)
    inputs = es.read_expected_scope(run / es.SCOPE_PATH)["inputs"]
    bound = {ref["path"] for ref in inputs["config"] + inputs["registry"]}
    assert {"configs/v4/synthetic_extra.yaml", "configs/synthetic_referenced.yaml",
            "registry/synthetic_codes.csv"} <= bound
    assert "configs/synthetic_absent.yaml" in inputs["absent_references"]
    mentioned = {"configs/synthetic_comment_only.yaml", "configs/synthetic_free_text.yaml"}
    assert not mentioned & (bound | set(inputs["absent_references"]))


def test_a_different_existing_scope_is_preserved_never_replaced(tmp_path):
    repo, run, _, _ = produce(tmp_path)
    before = (run / es.SCOPE_PATH).read_bytes()
    status = json.loads((run / es.ACCESS_PATH).read_text(encoding="utf-8"))
    (run / es.ACCESS_PATH).write_bytes(json.dumps({**status, "status": "AVAILABLE", "decision": "synthetic"}).encode())
    with pytest.raises(es.ScopeError, match="preserved, never replaced"):
        es.write_expected_scope(run, repo_root=repo)
    assert (run / es.SCOPE_PATH).read_bytes() == before


def test_a_symbolic_link_among_the_inputs_is_never_followed(tmp_path):
    repo, run = scope_roots(tmp_path)
    gate = run / es.GATE_PATH.format(cell="cnxt_gap", seed=17)
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_bytes(gate.read_bytes())
    gate.unlink()
    try:
        os.symlink(elsewhere, gate)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are unavailable here")
    assert "never followed" in refused(run, repo)


def test_the_fixed_paths_and_names_are_the_stage_io_ones(tmp_path):
    synthetic = require_module("cxr_audit.stageio.synthetic")
    freeze = require_module("cxr_audit.stageio.freeze")
    fitting = require_module("cxr_audit.stageio.fitting")
    contract = require_module("cxr_audit.stageio.contract")
    layout = require_module("cxr_audit.stageio.layout")
    assert (es.SYNTHETIC_MARKER, es.MARKER_SCHEMA, es.MARKER_HEADS) == (synthetic.MARKER, synthetic.MARKER_SCHEMA,
                                                                       synthetic.HEADS_KEY)
    assert (es.HEADS_FROZEN, es.HEADS_SCHEMA, es.HEADS_STATUS_FROZEN, es.CORE_HEAD) == (
        freeze.HEADS_FROZEN, contract.HEADS_SCHEMA, fitting.HEADS_STATUS_FROZEN, fitting.CORE_HEAD)
    gate = layout.Layout(tmp_path).crossfit("cnxt_grid", 17) / "semantic_gate.json"
    assert gate.relative_to(tmp_path).as_posix() == es.GATE_PATH.format(cell="cnxt_grid", seed=17)


# --- reader --------------------------------------------------------------------------------------------------------

READER_PROBES = {
    "unknown_field": (lambda d: d.update(approved_by="synthetic"), "are not exactly"),
    "missing_rules": (lambda d: d.pop("rules"), "are not exactly"),
    "rules": (lambda d: d["rules"].update(q=0.1), "rules must be exactly"),
    "member_field": (lambda d: d["families"]["F4"][0].update(statistic="synthetic"), "the fields must be exactly"),
    "repeated_identity": (lambda d: d["families"]["F3"].insert(0, {**d["families"]["F3"][0],
                                                                   "planned_status": es.PLANNED}), "listed twice"),
    "order": (lambda d: d["families"]["F1"].reverse(), "not in identity order"),
    "float_seed": (lambda d: d["families"]["F2"][0].update(seed=17.0), "seed must be the integer 17"),
    "status": (lambda d: d["families"]["F3"][0].update(planned_status="DEFERRED"), "planned_status 'DEFERRED'"),
    "blocked_outside_mimic": (lambda d: d["families"]["F1"][0].update(planned_status=rr.BLOCKED),
                              "only a planned MIMIC comparison of F3"),
    "fixed_family": (lambda d: d["families"]["F7"].pop(), "fixed SPEC §13.3 membership"),
    "null_target": (lambda d: d["families"]["F3"][0].update(target=None), "target cannot be null"),
    "partition": (lambda d: d["families"]["F4"][0].update(partition="external_rsna"), "a partition of"),
    "input_escape": (lambda d: d["inputs"]["access"].update(path="../MIMIC_ACCESS_STATUS.json"), "inputs/access"),
    "heads_root": (lambda d: d["inputs"]["heads"].update(root="repo"), "inputs/heads"),
    "inputs_narrowed": (lambda d: d["inputs"].pop("registry"), "inputs: the fields must be exactly"),
    "protocol_tag": (lambda d: d["inputs"]["protocol"].update(tag="protocol-v4.0.1"), "inputs/protocol"),
    "protocol_commit": (lambda d: d["inputs"]["protocol"].update(tag_commit="A" * 40), "inputs/protocol"),
    "protocol_unbound": (lambda d: d["inputs"]["protocol"].pop("sha256"), "inputs/protocol"),
    "specification": (lambda d: d["inputs"]["specification"].update(path="SPECIFICATION_v3.md"),
                      "inputs/specification"),
    "registry_omitted": (lambda d: d["inputs"]["registry"].__delitem__(
        [r["path"] for r in d["inputs"]["registry"]].index("registry/semantic_registry.yaml")), "inputs/registry"),
    "config_outside": (lambda d: d["inputs"]["config"].append({**d["inputs"]["registry"][0]}), "inputs/config"),
    "absent_bound": (lambda d: d["inputs"]["absent_references"].append("registry/semantic_registry.yaml"),
                     "inputs/absent_references"),
}


@pytest.mark.parametrize("probe", sorted(READER_PROBES))
def test_the_reader_refuses_any_malformed_scope(tmp_path, probe):
    _, run, doc, _ = produce(tmp_path)
    edit, message = READER_PROBES[probe]
    edit(doc)
    (run / es.SCOPE_PATH).write_bytes(es.scope_bytes(doc))
    with pytest.raises(es.ScopeError) as err:
        es.read_expected_scope(run / es.SCOPE_PATH)
    assert message in str(err.value)


@pytest.mark.parametrize(("damage", "message"), [("pretty", "canonical encoding"),
                                                 ("trailing_space", "canonical encoding"),
                                                 ("repeated_key", "repeated key"), ("nan", "non-finite number")])
def test_the_reader_accepts_only_the_canonical_strict_encoding(tmp_path, damage, message):
    _, run, doc, _ = produce(tmp_path)
    path = run / es.SCOPE_PATH
    raw = path.read_bytes()
    path.write_bytes({"pretty": json.dumps(doc, indent=2, sort_keys=True).encode() + b"\n",
                      "trailing_space": raw[:-1] + b" \n",
                      "repeated_key": raw.replace(b'{"eligibility_source"',
                                                  b'{"eligibility_source":"data_support","eligibility_source"', 1),
                      "nan": raw.replace(b'"q":0.05', b'"q":NaN', 1)}[damage])
    with pytest.raises(es.ScopeError, match=message):
        es.read_expected_scope(path)


def test_a_scope_marked_real_cannot_declare_its_own_authority(tmp_path):
    _, run, doc, _ = produce(tmp_path)
    doc["synthetic"] = False
    doc["inputs"]["heads"] = {"root": "repo", "path": es.HEADS_FROZEN, "sha256": "0" * 64}
    (run / es.SCOPE_PATH).write_bytes(es.scope_bytes(doc))
    with pytest.raises(es.ScopeError) as err:
        es.read_expected_scope(run / es.SCOPE_PATH)
    assert es.PENDING_A7_FAMILY_SCOPE in str(err.value) and es.PENDING_D_F12 in str(err.value)


# --- consumer: results_record --------------------------------------------------------------------------------------

@pytest.fixture()
def bound(tmp_path):
    """The synthetic record bound to a synthetic expected scope whose F3 is ``blocked_mimic_f3``'s; F1, F2, F4 and F5
    hold a typed row for each planned identity (``account_for_scope``)."""

    _, run, doc, _ = produce(tmp_path)
    return bind_scope(account_for_scope(rr.synthetic_record(), doc, ("F1", "F2", "F4", "F5")), doc), doc, run


def problems(record, scope):
    with pytest.raises(rr.RecordError) as err:
        rr.validate(record, allow_synthetic=True, scope=scope)
    return str(err.value)


def rebh(record, fam):
    adjusted, rejected = rr.bh_family(record, fam, record["multiplicity"][fam]["members"])
    record["multiplicity"][fam].update(adjusted=adjusted, rejected=rejected)


def complete_f1(record, targets=SCOPE_TARGETS[:2]):
    base = record["estimates"]["per_feature.mae.cnxt_grid.s17.all.test.box_union_fraction"]
    members = []
    for cell in rr.FACTORIAL:
        for target in targets:
            eid = f"per_feature.ridge_vs_mean.{cell}.s17.all.test.{target}"
            record["estimates"][eid] = {**copy.deepcopy(base), "estimand": "per_feature.ridge_vs_mean", "family": "F1",
                                        "cell": cell, "feature": target, "p_value": 0.01, "p_value_status": "PROPOSED"}
            members.append(eid)
    record["multiplicity"]["F1"] = {"q": rr.BH_Q, "members": members, "ne_rule": rr.NE_RULE,
                                    "blocked_rule": rr.BLOCKED_RULE}
    rebh(record, "F1")
    return members


def test_a_bound_record_lifts_the_f3_hold_only_with_its_scope(bound):
    record, doc, _ = bound
    blocked_mimic_f3(record)
    rr.validate(record, allow_synthetic=True, scope=doc)
    assert rr.required_members(record, doc)["F3"] == sorted(record["multiplicity"]["F3"]["members"])
    out = problems(record, None)
    assert "binds an S19 expected scope, so it is validated only with that scope" in out
    assert f"multiplicity/F3: {rr.PENDING_EXPECTED_SCOPE}" in out


def test_a_missing_planned_member_is_refused_even_with_bh_recomputed(bound):
    record, doc, _ = bound
    blocked_mimic_f3(record)
    record["estimates"].pop(RSNA)
    record["multiplicity"]["F3"]["members"].remove(RSNA)
    rebh(record, "F3")
    assert "multiplicity/F3: 1 planned identity of the bound expected scope has no estimate" in problems(record, doc)


def test_two_estimates_at_one_planned_identity_are_refused(bound):
    record, doc, _ = bound
    blocked_mimic_f3(record)
    record["estimates"][f"{RSNA}.twin"] = copy.deepcopy(record["estimates"][RSNA])
    record["multiplicity"]["F3"]["members"].append(f"{RSNA}.twin")
    rebh(record, "F3")
    assert f"{RSNA} and {RSNA}.twin hold the same planned identity (repeated)" in problems(record, doc)


def test_an_estimate_outside_the_scope_is_refused_where_it_declares_the_family(bound):
    record, doc, _ = bound
    blocked_mimic_f3(record)
    extra = RSNA.replace("cnxt_grid", "cnxt_gap")
    record["estimates"][extra] = {**copy.deepcopy(record["estimates"][RSNA]), "cell": "cnxt_gap"}
    record["multiplicity"]["F3"]["members"].append(extra)
    rebh(record, "F3")
    assert f"estimates/{extra}: declares family F3 outside the planned identities of the bound expected scope " \
           "(extraneous)" in problems(record, doc)


@pytest.mark.parametrize("fam", ["F1", "F2", "F3", "F4", "F5"])
def test_a_planned_family_deleted_as_a_whole_is_refused(bound, fam):
    """Codex review of 73d153a, finding F3: deleting every estimate and the membership of a planned family and
    restating it as a typed absence, with the other families' BH unchanged and valid, is refused: the empty-set
    counterpart of the missing member. A family the scope plans no member of may still be a typed absence."""

    record, doc, _ = bound
    blocked_mimic_f3(record)
    rr.validate(record, allow_synthetic=True, scope=doc)
    gone = set(record["multiplicity"][fam]["members"])
    for eid in gone:
        record["estimates"].pop(eid)
    record["components"]["mimic"]["estimates"] = [e for e in record["components"]["mimic"]["estimates"]
                                                  if e not in gone]
    record["multiplicity"][fam] = {"status": "DEFERRED", "reason": "synthetic fixture: no producer output",
                                   "members": []}
    n = len(doc["families"][fam])
    out = problems(record, doc)
    count = f"{n} planned identit{'y' if n == 1 else 'ies'} of the bound expected scope {'has' if n == 1 else 'have'}"
    assert f"multiplicity/{fam}: {count} no estimate" in out and "a planned family is never absent as a whole" in out
    doc = copy.deepcopy(doc)
    doc["families"][fam] = []                                   # a family planned with no member
    bind_scope(record, doc)
    rr.validate(record, allow_synthetic=True, scope=doc)


def test_a_planned_blocked_member_published_otherwise_is_refused(bound):
    record, doc, _ = bound
    blocked_mimic_f3(record)
    record["estimates"][MIMIC].update(status="NE", reason="synthetic: not estimable")
    rebh(record, "F3")
    assert f"{MIMIC} is planned BLOCKED_DATA_ACCESS but published 'NE' (status)" in problems(record, doc)


def test_a_member_planned_available_is_never_published_blocked(tmp_path):
    _, _, doc, _ = produce(tmp_path, access="AVAILABLE")
    record = bind_scope(account_for_scope(rr.synthetic_record(), doc, ("F1", "F2", "F4", "F5")), doc)
    blocked_mimic_f3(record)
    assert f"{MIMIC} is planned PLANNED but published 'BLOCKED_DATA_ACCESS' (status)" in problems(record, doc)


@pytest.mark.parametrize(("source", "complete"), [("reconstruction_gate", True), ("data_support", False)])
def test_one_f1_completes_either_candidate_scope_only_as_that_scope_derives(tmp_path, source, complete):
    """The same eight-member F1 (the two reconstruction-gate targets in every cell) completes the reconstruction-gate
    scope and misses the four data-support-only comparisons of the other; neither source is chosen here."""

    _, _, doc, _ = produce(tmp_path, definition=scope_definition(eligibility_source=source))
    record = bind_scope(rr.synthetic_record(), doc)
    complete_f1(record)
    account_for_scope(record, doc)                              # typed rows for F2-F5
    if complete:
        rr.validate(record, allow_synthetic=True, scope=doc)
    else:
        assert "multiplicity/F1: 4 planned identities of the bound expected scope have no estimate" in problems(record,
                                                                                                               doc)


BINDING_PROBES = {
    "hash": (lambda r, d: r["run"].update(expected_scope_sha256="0" * 64), "is not the SHA-256"),
    "unlisted": (lambda r, d: r["artifacts"].pop("expected_scope"), f"must be listed once at {es.SCOPE_PATH}"),
    "restricted": (lambda r, d: r["artifacts"]["expected_scope"].update({"class": "restricted"}), "listed once"),
    "real_record": (lambda r, d: r.update(synthetic=False), "a synthetic scope binds only a synthetic record"),
    "declared_list": (lambda r, d: r["multiplicity"]["F4"].update(expected={"members": []}),
                      "come from the bound expected scope, not from a declared list"),
    "malformed_scope": (lambda r, d: d["families"]["F8"].pop(), "expected scope: "),
    # Codex early review of e988c23, finding F4: the record binds a different (valid-form) protocol tag marker
    "other_protocol": (lambda r, d: r["run"]["markers"].update({es.PROTOCOL_TAG: "1" * 64}),
                       f"run/markers/{es.PROTOCOL_TAG}: the expected scope was derived under the protocol tag marker"),
}


@pytest.mark.parametrize("probe", sorted(BINDING_PROBES))
def test_the_record_binds_exactly_its_scope(bound, probe):
    record, doc, _ = bound
    edit, message = BINDING_PROBES[probe]
    edit(record, doc)
    assert message in problems(record, doc)


def test_a_real_f1_without_a_bound_scope_waits_for_decision_d_f12():
    record = rr.synthetic_record()
    record["eligible_targets"]["by_cell"] = {cell: list(SCOPE_TARGETS[:2]) for cell in rr.FACTORIAL}
    complete_f1(record)
    rr.validate(record, allow_synthetic=True)                   # the synthetic path keeps eligible_targets
    record["synthetic"] = False
    with pytest.raises(rr.RecordError) as err:
        rr.validate(record)
    assert f"multiplicity/F1: {rr.PENDING_EXPECTED_SCOPE}: a real F1 is checked only against the bound S19 " \
           "expected scope" in str(err.value)


def test_load_reads_the_bound_scope_from_the_run_root(bound):
    record, doc, run = bound
    blocked_mimic_f3(record)
    path = run / "results" / "RESULTS_RECORD.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert rr.load(path, allow_synthetic=True, run_root=run)["run"]["expected_scope_sha256"] == es.scope_sha256(doc)
    with pytest.raises(rr.RecordError, match="validated only with that scope"):
        rr.load(path, allow_synthetic=True)
