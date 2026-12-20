"""S20 manuscript tables and figures (SPECIFICATION.md §16; SOP-07 §3, §5, §6, §10, §11), on the synthetic record only.

The record is ``results_record.synthetic_record()`` (``"synthetic": true``): random draws for testing the generators,
never results.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os

import pytest
from conftest import (
    account_for_scope,
    bind_scope,
    blocked_mimic_f3,
    require_module,
    scope_roots,
    simulate_scope_authority,
)

rr = require_module("cxr_audit.eval.results_record")
ms = require_module("cxr_audit.eval.manuscript")
es = require_module("cxr_audit.eval.expected_scope")
pytest.importorskip("matplotlib")

TABLES = ("table4", "table5", "table7", "table8", "table9", "table11")
FIGURES = ("figure6.svg", "figure7.svg", "figure10.svg")
EXPECTED = {*(f"{t}.{ext}" for t in TABLES for ext in ("tex", "md")), *FIGURES, "number_provenance.json",
            "number_provenance.csv", "missing.txt"}
BOOK = "cnxt_grid.Y_pcgr_core.s17.d_model"


@pytest.fixture()
def record():
    return rr.synthetic_record()


def run(root, record, **kwargs):
    path = root / "results" / "RESULTS_RECORD.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    summary = ms.manuscript_bundle(root, allow_synthetic=True, **kwargs)
    return kwargs.get("out_dir", root / "manuscript_bundle"), summary


def files_of(out):
    return {p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}


def provenance(out):
    return json.loads((out / "number_provenance.json").read_text(encoding="utf-8"))


def test_all_assets_are_written_and_hashed(tmp_path, record):
    out, summary = run(tmp_path, record)
    assets = json.loads((out / "assets.json").read_text(encoding="utf-8"))
    assert EXPECTED <= set(assets["assets"])
    assert assets["record_sha256"] == summary["record_sha256"] == rr.record_sha256(record)
    for name, sha in assets["assets"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == sha
    assert summary["assets"]["assets.json"] == hashlib.sha256((out / "assets.json").read_bytes()).hexdigest()
    for name in [*(f"{t}.{ext}" for t in TABLES for ext in ("tex", "md")), *FIGURES]:
        text = (out / name).read_text(encoding="utf-8")
        assert "SYNTHETIC" in text and "\r" not in text
    for name in FIGURES:                                                    # pixel-free charts
        assert "<image" not in (out / name).read_text(encoding="utf-8")
    assert r"\toprule" in (out / "table7.tex").read_text(encoding="utf-8")


def test_every_provenance_entry_resolves_and_prints_as_the_api_does(tmp_path, record):
    out, summary = run(tmp_path, record)
    doc = provenance(out)
    assert doc["record_sha256"] == summary["record_sha256"] and doc["entries"]
    assets = {e["asset"] for e in doc["entries"]}
    assert {*TABLES, "figure6", "figure7", "figure10"} <= assets
    for entry in doc["entries"]:
        assert entry["record_sha256"] == summary["record_sha256"]
        value = rr.resolve(record, entry["pointer"])
        assert value is not rr.MISSING, entry
        if entry["via"] == "display":
            assert entry["printed"] == rr.display(record, entry["pointer"], entry["format"] or ms.FMT), entry
        elif entry["via"] == "display_p":
            assert entry["printed"] == rr.display_p(record, entry["pointer"].split("/")[2]), entry
        elif entry["via"] == "dash_if_null":
            assert value is None and entry["printed"] == ms.DASH, entry
        else:
            assert entry["via"] == "text" and entry["printed"] == (ms.DASH if value is None else str(value)), entry
    csv_rows = (out / "number_provenance.csv").read_text(encoding="utf-8").splitlines()
    assert len(csv_rows) >= len(doc["entries"]) + 1                       # header + one row each (quoted fields)
    missing = (out / "missing.txt").read_text(encoding="utf-8").splitlines()
    assert missing == sorted(set(missing)) == summary["missing"]
    assert all(rr.resolve(record, ptr) is rr.MISSING for ptr in missing)
    assert {m["pointer"] for m in doc["missing"]} == set(missing)
    assert any("_seed_mean." in ptr for ptr in missing)                  # five-seed summaries are not in the record


def test_a_deleted_estimate_prints_missing_in_its_table_and_in_missing_txt(tmp_path, record):
    eid = "per_feature.mae.cnxt_grid.s17.all.test.box_centroid_x"
    ptr = rr.pointer("estimates", eid, "value")
    out, _ = run(tmp_path / "full", record)
    assert ptr not in (out / "missing.txt").read_text(encoding="utf-8").splitlines()
    del record["estimates"][eid]
    gap_rho = "rho.cnxt_gap.s17.all.test"
    families = ("union", "centroid", "band")
    dependents = ["presence_reference.rho.cnxt_gap.s17.all.test",
                  *(f"presence_reference.rho_family.cnxt_gap.s17.all.test.{fam}" for fam in families)]
    bound = sorted(k for k, est in record["estimates"].items() if est.get("reference_for") == gap_rho)
    assert bound == sorted(dependents) and len(dependents) == 4      # exactly its four generated dependents
    for k in (gap_rho, *dependents):
        del record["estimates"][k]
    out, summary = run(tmp_path / "cut", record)
    assert f"[MISSING: {ptr}]" in (out / "table4.md").read_text(encoding="utf-8")
    assert ptr in (out / "missing.txt").read_text(encoding="utf-8").splitlines() and ptr in summary["missing"]
    gap = "[MISSING: /estimates/rho.cnxt_gap.s17.all.test/value]"
    assert gap in (out / "table5.md").read_text(encoding="utf-8")
    assert "MISSING" in (out / "figure6.svg").read_text(encoding="utf-8")


def test_a_null_estimate_prints_its_status(tmp_path, record):
    eid = "rho_family.cnxt_gap.s17.all.test.band"
    record["estimates"][eid].update(status="NE", value=None, reason="synthetic_not_estimable")
    record["estimates"][eid]["ci"].update(lower=None, upper=None)
    out, _ = run(tmp_path, record)
    printed = {e["printed"] for e in provenance(out)["entries"]
               if e["asset"] == "table5" and e["pointer"] == rr.pointer("estimates", eid, "value")}
    assert printed == {"NE"}
    assert "| cnxt_gap | ρ band family | NE | NE |" in (out / "table5.md").read_text(encoding="utf-8")
    table11 = (out / "table11.md").read_text(encoding="utf-8")
    assert f"| {eid} | test | NE | synthetic_not_estimable |" in table11
    table9 = (out / "table9.md").read_text(encoding="utf-8")
    assert "BLOCKED_DATA_ACCESS" in table9
    assert "| rho.cnxt_grid.s17.all.external_rsna | rho | cnxt_grid | NE |" in table9


def test_p_zero_prints_as_below_one_over_b(tmp_path, record):
    assert record["estimates"]["rho.cnxt_grid.s17.all.test"]["p_value"] == 0
    out, _ = run(tmp_path, record)
    for name in ("table4.md", "table5.md"):
        assert "p < 1/2000" in (out / name).read_text(encoding="utf-8")
    assert r"p \textless{} 1/2000" in (out / "table4.tex").read_text(encoding="utf-8")


def test_rerun_is_byte_identical(tmp_path, record):
    first, _ = run(tmp_path / "a", record)
    second, _ = run(tmp_path / "b", record, out_dir=tmp_path / "b" / "elsewhere")
    assert files_of(first) == files_of(second)
    assert not (tmp_path / "b" / "manuscript_bundle").exists()


def test_synthetic_record_is_refused_without_permission(tmp_path, record):
    root = tmp_path / "run"
    run(root, record)
    with pytest.raises(rr.RecordError, match="synthetic"):
        ms.manuscript_bundle(root)


def test_no_generated_text_says_validated(tmp_path, record):
    out, _ = run(tmp_path, record)
    for name, data in files_of(out).items():
        assert "validated" not in data.decode("utf-8").lower(), name


def test_restricted_artifacts_are_never_copied(tmp_path, record):
    root = tmp_path / "run"
    public = b'{"rulebook": "synthetic public file"}\n'
    restricted = b"SYNTHETIC-RESTRICTED-ROUTE-LOG"
    for aid, data in (("primary_rulebook_public", public), ("route_log_test", restricted)):
        path = root / record["artifacts"][aid]["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        record["artifacts"][aid]["sha256"] = hashlib.sha256(data).hexdigest()
    out, summary = run(root, record)
    copied = files_of(out)
    assert copied[f"rulebooks/{BOOK}.public.json"] == public and summary["not_copied"] == []
    assert not any(restricted in data or "routes_test" in name for name, data in copied.items())

    record["rulebooks"][BOOK]["public_file"] = "route_log_test"         # a restricted file offered as public
    out, summary = run(root, record, out_dir=tmp_path / "again")
    assert summary["not_copied"] == [{"rulebook": BOOK, "artifact": "route_log_test",
                                      "reason": "class restricted: never copied into the bundle"}]
    assert not (out / "rulebooks").exists()
    assert not any(restricted in data for data in files_of(out).values())

    record["rulebooks"][BOOK]["public_file"] = "primary_rulebook_public"
    (root / record["artifacts"]["primary_rulebook_public"]["path"]).write_bytes(b"tampered")
    with pytest.raises(rr.RecordError, match="SHA-256"):
        run(root, record)


# --- Codex review of 8eb71c6, findings 5 and 7 -----------------------------------------------------------------------

def write_downstream_markers(root):
    """The three freeze markers after ``PROTOCOL_TAG.json``, each linked to its predecessor; placeholder hash maps."""

    from cxr_audit.provenance import gating

    zero = "0" * 64
    gating.write_marker(root, gating.FrozenEncodersMarker(checkpoints={"S07-test": zero}))
    gating.write_marker(root, gating.FrozenRulesMarker(transitions={"t": zero}, cut_points={"c": zero},
                                                       rulebooks={"r": zero}, tier_criteria_sha256=zero))
    gating.write_marker(root, gating.FrozenBundleMarker(thresholds={"t": zero}, certification={"c": zero}))


def production_root(tmp_path, record, monkeypatch):
    """A record with ``synthetic`` false, bound by a complete results freeze in a temporary root. A mechanism test: the
    markers hash placeholder maps, the evidence slot holds a labelled test file, not an approval, and the real
    expected scope comes from a fixture definition entered in the authority tables by the test-only stand-in
    ``simulate_scope_authority``, not from a PI decision. Each F1-F5 family the record leaves without members gets a
    typed row for every planned identity (``account_for_scope``), since a bound scope never accepts a family absent as
    a whole."""

    repo, root = scope_roots(tmp_path / "scope", synthetic=False)    # writes the test PROTOCOL_TAG.json
    simulate_scope_authority(monkeypatch, repo)
    es.write_expected_scope(root, repo_root=repo)
    write_downstream_markers(root)
    record = copy.deepcopy(record)
    record["synthetic"] = False
    record["run"]["markers"] = {m: hashlib.sha256((root / m).read_bytes()).hexdigest() for m in rr.MARKERS}
    for aid, art in record["artifacts"].items():
        data = f"synthetic test artifact {aid}\n".encode()
        (root / art["path"]).parent.mkdir(parents=True, exist_ok=True)
        (root / art["path"]).write_bytes(data)
        art["sha256"] = hashlib.sha256(data).hexdigest()
    doc = es.read_expected_scope(root / es.SCOPE_PATH)
    bind_scope(account_for_scope(record, doc), doc)
    (root / "results" / "RESULTS_RECORD.json").write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    evidence = b"synthetic test fixture for the evidence slot; not an approval\n"
    (root / "results" / "hg13_evidence.txt").write_bytes(evidence)
    freeze = {"schema": ms.FREEZE_SCHEMA, "record_path": "results/RESULTS_RECORD.json",
              "record_sha256": rr.record_sha256(record), "markers": dict(record["run"]["markers"]),
              "artifacts": {aid: art["sha256"] for aid, art in record["artifacts"].items()},
              "expected_scope": {"path": es.SCOPE_PATH, "sha256": record["run"]["expected_scope_sha256"]},
              "approval": {"gate": "HG-13", "approved_by": "synthetic-test", "date": "2026-10-19",
                           "evidence": {"path": "results/hg13_evidence.txt",
                                        "sha256": hashlib.sha256(evidence).hexdigest()}}}
    (root / ms.FREEZE_PATH).write_text(json.dumps(freeze), encoding="utf-8")
    return root, record, freeze


def test_an_unfrozen_record_is_refused_as_production_input(tmp_path, record):
    """Codex's probe: the synthetic flag set to false and no RESULTS_FREEZE.json."""

    record["synthetic"] = False
    path = tmp_path / "results" / "RESULTS_RECORD.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(rr.RecordError, match="RESULTS_FREEZE.json is missing"):
        ms.manuscript_bundle(tmp_path)
    assert not (tmp_path / "manuscript_bundle").exists()


def test_a_complete_results_freeze_renders_in_production_mode(tmp_path, record, monkeypatch):
    root, _, _ = production_root(tmp_path, record, monkeypatch)
    summary = ms.manuscript_bundle(root)
    assert summary["mode"] == "production" and summary["results_freeze"]["approval_date"] == "2026-10-19"
    assets = json.loads((root / "manuscript_bundle" / "assets.json").read_text(encoding="utf-8"))
    assert assets["mode"] == "production" and assets["results_freeze"]["sha256"]


def test_a_real_expected_scope_stays_held_without_the_pi_definition(tmp_path, record, monkeypatch):
    root, _, _ = production_root(tmp_path, record, monkeypatch)
    monkeypatch.undo()                          # the authority tables are empty again, as they are in fact
    with pytest.raises(rr.RecordError, match=es.PENDING_A7_FAMILY_SCOPE):
        ms.manuscript_bundle(root)
    assert not (root / "manuscript_bundle").exists()


@pytest.mark.parametrize("misstated", [None, False])
def test_blocked_mimic_members_reach_s20_only_through_a_bound_expected_scope(tmp_path, record, misstated,
                                                                             monkeypatch):
    """PI decision A7-SCI-20261020-1521 through the S19 freeze to S20: without a bound expected scope, an F3 holding
    blocked MIMIC members is refused before anything is rendered (``PENDING_EXPECTED_SCOPE``); with the bound scope
    it renders when no blocked member publishes a decision, and a blocked member published with one is refused."""

    _, blocked = blocked_mimic_f3(record)
    record["multiplicity"]["F3"]["rejected"][blocked[0]] = misstated
    with pytest.raises(rr.RecordError) as err:
        run(tmp_path / "synthetic", copy.deepcopy(record))
    assert f"multiplicity/F3: {rr.PENDING_EXPECTED_SCOPE}" in str(err.value)
    assert not (tmp_path / "synthetic" / "manuscript_bundle").exists()
    root, _, _ = production_root(tmp_path, record, monkeypatch)
    if misstated is None:
        assert ms.manuscript_bundle(root)["mode"] == "production"
        return
    with pytest.raises(rr.RecordError, match="has no rejection decision: null, never False"):
        ms.manuscript_bundle(root)
    assert not (root / "manuscript_bundle").exists()


@pytest.mark.parametrize("change", ["scope_file", "unbound"])
def test_a_changed_or_unbound_expected_scope_is_refused(tmp_path, record, monkeypatch, change):
    root, rec, freeze = production_root(tmp_path, record, monkeypatch)
    if change == "scope_file":
        path = root / es.SCOPE_PATH
        path.write_bytes(path.read_bytes()[:-1] + b" \n")
        message = "canonical encoding"
    else:
        for fam in rr.DERIVED_FAMILIES:         # without a scope the families return to their typed absences
            for eid in rec["multiplicity"][fam]["members"]:
                rec["estimates"].pop(eid)
            rec["multiplicity"][fam] = copy.deepcopy(record["multiplicity"][fam])
        rec["components"]["mimic"]["estimates"] = copy.deepcopy(record["components"]["mimic"]["estimates"])
        rec["run"].pop("expected_scope_sha256")
        rec["artifacts"].pop("expected_scope")
        (root / "results" / "RESULTS_RECORD.json").write_text(json.dumps(rec), encoding="utf-8")
        freeze.pop("expected_scope")
        freeze.update(record_sha256=rr.record_sha256(rec), artifacts={a: v["sha256"] for a, v in rec["artifacts"].items()})
        (root / ms.FREEZE_PATH).write_text(json.dumps(freeze), encoding="utf-8")
        message = "must both bind the S19 expected scope"
    with pytest.raises(rr.RecordError, match=message):
        ms.manuscript_bundle(root)
    assert not (root / "manuscript_bundle").exists()


@pytest.mark.parametrize("fam", ["F1", "F3", "F4"])
def test_a_planned_family_deleted_as_a_whole_never_renders_in_production(tmp_path, record, monkeypatch, fam):
    """Codex review of 73d153a, finding F3: every estimate and the membership of a planned family are deleted, the
    family is restated as a typed absence, and the record hash and the freeze are refreshed. Production S20 still
    refuses, since a bound expected scope accepts no family absent as a whole."""

    root, rec, freeze = production_root(tmp_path, record, monkeypatch)
    gone = set(rec["multiplicity"][fam]["members"])
    for eid in gone:
        rec["estimates"].pop(eid)
    rec["components"]["mimic"]["estimates"] = [e for e in rec["components"]["mimic"]["estimates"] if e not in gone]
    rec["multiplicity"][fam] = {"status": "DEFERRED", "reason": "synthetic fixture: no producer output", "members": []}
    (root / "results" / "RESULTS_RECORD.json").write_text(json.dumps(rec, sort_keys=True), encoding="utf-8")
    freeze["record_sha256"] = rr.record_sha256(rec)
    (root / ms.FREEZE_PATH).write_text(json.dumps(freeze), encoding="utf-8")
    with pytest.raises(rr.RecordError, match=f"multiplicity/{fam}: .* never absent as a whole"):
        ms.manuscript_bundle(root)
    assert not (root / "manuscript_bundle").exists()


@pytest.mark.parametrize("record_marker", ["follows_the_current_marker", "keeps_the_scope_marker"])
def test_a_scope_derived_under_another_protocol_marker_never_renders(tmp_path, record, monkeypatch, record_marker):
    """Codex early review of e988c23, finding F4: the whole marker chain is rewritten from a distinct valid
    ``PROTOCOL_TAG.json`` (another commit), the record and the freeze are refreshed consistently, and the original
    expected scope stays unchanged. Production S20 refuses before rendering, whether the record binds the new marker
    (refused when the record is validated against the scope) or keeps the scope's (refused at the results freeze)."""

    from cxr_audit.provenance import gating

    root, rec, freeze = production_root(tmp_path, record, monkeypatch)
    scope = (root / es.SCOPE_PATH).read_bytes()
    original = rec["run"]["markers"][es.PROTOCOL_TAG]
    for name in reversed(rr.MARKERS):
        (root / name).unlink()
    gating.write_marker(root, gating.ProtocolTagMarker(tag=gating.PROTOCOL_TAG_NAME, tag_commit="1" * 40,
                                                       osf_registration_id="synthetic-test"))
    write_downstream_markers(root)
    current = {m: hashlib.sha256((root / m).read_bytes()).hexdigest() for m in rr.MARKERS}
    assert current[es.PROTOCOL_TAG] != original
    rec["run"]["markers"] = dict(current)
    if record_marker == "keeps_the_scope_marker":
        rec["run"]["markers"][es.PROTOCOL_TAG] = original
    (root / "results" / "RESULTS_RECORD.json").write_text(json.dumps(rec, sort_keys=True), encoding="utf-8")
    freeze.update(record_sha256=rr.record_sha256(rec), markers=dict(current))
    (root / ms.FREEZE_PATH).write_text(json.dumps(freeze), encoding="utf-8")
    assert (root / es.SCOPE_PATH).read_bytes() == scope
    with pytest.raises(rr.RecordError, match="the expected scope was derived under the protocol tag marker"):
        ms.manuscript_bundle(root)
    assert not (root / "manuscript_bundle").exists()


@pytest.mark.parametrize("change", ["record", "artifact", "evidence", "marker", "approval", "inventory",
                                    "scope_binding"])
def test_a_change_after_the_results_freeze_is_refused(tmp_path, record, change, monkeypatch):
    root, rec, freeze = production_root(tmp_path, record, monkeypatch)
    if change == "record":
        rec["estimates"]["rho.cnxt_gap.s17.all.test"]["value"] += 0.001
        (root / "results" / "RESULTS_RECORD.json").write_text(json.dumps(rec), encoding="utf-8")
    elif change == "artifact":
        (root / rec["artifacts"]["route_log_test"]["path"]).write_bytes(b"changed")
    elif change == "evidence":
        (root / "results" / "hg13_evidence.txt").write_bytes(b"changed")
    elif change == "marker":
        (root / "FROZEN.json").write_text((root / "FROZEN.json").read_text(encoding="utf-8") + " ", encoding="utf-8")
    elif change == "approval":
        freeze["approval"]["gate"] = "HG-12"
        (root / ms.FREEZE_PATH).write_text(json.dumps(freeze), encoding="utf-8")
    elif change == "scope_binding":
        freeze["expected_scope"]["sha256"] = "0" * 64
        (root / ms.FREEZE_PATH).write_text(json.dumps(freeze), encoding="utf-8")
    else:
        freeze["artifacts"].pop("route_log_test")
        (root / ms.FREEZE_PATH).write_text(json.dumps(freeze), encoding="utf-8")
    with pytest.raises(rr.RecordError, match="S20 refused"):
        ms.manuscript_bundle(root)


def test_a_symlinked_public_file_never_leaves_the_run_root(tmp_path, record):
    """Codex's probe: an in-root path symlinked to an outside file with the record carrying its hash."""

    root = tmp_path / "run"
    outside = tmp_path / "outside.json"
    outside.write_bytes(b'{"secret": "outside the run root"}')
    link = root / record["artifacts"]["primary_rulebook_public"]["path"]
    link.parent.mkdir(parents=True)
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available here")
    record["artifacts"]["primary_rulebook_public"]["sha256"] = hashlib.sha256(outside.read_bytes()).hexdigest()
    with pytest.raises(rr.RecordError, match="symbolic link"):
        run(root, record)
    assert not (root / "manuscript_bundle").exists()


def test_a_symlinked_folder_on_the_path_is_refused(tmp_path, record):
    root = tmp_path / "run"
    elsewhere = tmp_path / "elsewhere"
    target = elsewhere / "cnxt_grid" / "Y_pcgr_core" / "s17" / "rulebook.public.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"{}")
    root.mkdir()
    try:
        os.symlink(elsewhere, root / "rules", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available here")
    record["artifacts"]["primary_rulebook_public"]["sha256"] = hashlib.sha256(b"{}").hexdigest()
    with pytest.raises(rr.RecordError, match="symbolic link"):
        run(root, record)


def test_a_restricted_source_folder_is_never_public(tmp_path, record):
    root = tmp_path / "run"
    data = b'{"synthetic": "per-image table offered as public"}'
    record["artifacts"]["primary_rulebook_public"]["path"] = "contracts/test/B.public.json"
    record["artifacts"]["primary_rulebook_public"]["sha256"] = hashlib.sha256(data).hexdigest()
    (root / "contracts" / "test").mkdir(parents=True)
    (root / "contracts" / "test" / "B.public.json").write_bytes(data)
    out, summary = run(root, record)
    assert summary["not_copied"][0]["reason"].startswith("path 'contracts/test/B.public.json' is not a public")
    assert not any(data in blob for blob in files_of(out).values())


# --- Codex review of 435d1c6, finding 5: atomic publication under power cuts ---------------------------------------

def _fail_fsync_after(monkeypatch, n):
    real, calls = os.fsync, {"n": 0}

    def fsync(fd):
        calls["n"] += 1
        if calls["n"] > n:
            raise OSError("synthetic power cut")
        return real(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    return calls


def _partials(root):
    return sorted(p for p in root.iterdir() if p.name.startswith(".manuscript_bundle.partial-"))


def test_an_interrupted_first_publication_never_exposes_an_inventory(tmp_path, record, monkeypatch):
    _fail_fsync_after(monkeypatch, 5)                       # five payloads written, then the power goes
    with pytest.raises(OSError, match="synthetic power cut"):
        run(tmp_path, record)
    monkeypatch.undo()
    assert not (tmp_path / "manuscript_bundle").exists()   # no final folder, so no advertised bundle
    [partial] = _partials(tmp_path)                         # the failed attempt stays as evidence
    assert not (partial / "assets.json").exists() and len(files_of(partial)) == 6
    out, summary = run(tmp_path, record)                    # a later attempt publishes completely
    assert summary["publication"] == "published" and (out / "assets.json").is_file()
    assert len(_partials(tmp_path)) == 1


def test_a_power_cut_right_after_the_inventory_is_written_leaves_no_bundle(tmp_path, record, monkeypatch):
    """Codex's probe: the failure immediately after ``assets.json`` is written. The inventory now exists only inside
    the preserved partial attempt, never at the published path."""

    n_files = len(files_of(run(tmp_path / "reference", record)[0]))
    _fail_fsync_after(monkeypatch, n_files - 1)              # every payload synced; assets.json written, not synced
    with pytest.raises(OSError, match="synthetic power cut"):
        run(tmp_path / "run", record)
    monkeypatch.undo()
    assert not (tmp_path / "run" / "manuscript_bundle").exists()
    [partial] = _partials(tmp_path / "run")
    assert (partial / "assets.json").is_file() and len(files_of(partial)) == n_files


def test_an_interrupted_rerun_preserves_the_existing_bundle(tmp_path, record, monkeypatch):
    out, _ = run(tmp_path, record)
    before = files_of(out)
    changed = copy.deepcopy(record)
    changed["estimates"]["rho.cnxt_gap.s17.all.test"]["value"] = 0.2
    with pytest.raises(rr.RecordError, match="already holds a different or incomplete bundle"):
        run(tmp_path, changed)                              # never rewritten in place
    assert files_of(out) == before and not _partials(tmp_path)
    _fail_fsync_after(monkeypatch, 0)
    with pytest.raises(rr.RecordError, match="already holds a different"):
        run(tmp_path, changed)                              # refused before any write, power cut or not
    monkeypatch.undo()
    assert files_of(out) == before
    other, summary = run(tmp_path, changed, out_dir=tmp_path / "bundle-2")
    assert summary["publication"] == "published" and files_of(other) != before


def test_an_identical_rerun_verifies_and_reuses_the_bundle(tmp_path, record, monkeypatch):
    out, first = run(tmp_path, record)
    stamps = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()}
    _fail_fsync_after(monkeypatch, 0)                       # nothing is written, so nothing needs a sync
    _, second = run(tmp_path, record)
    monkeypatch.undo()
    assert second["publication"] == "reused" and second["assets"] == first["assets"]
    assert {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()} == stamps


@pytest.mark.parametrize("damage", ["delete_payload", "edit_payload", "extra_file", "no_inventory"])
def test_a_damaged_or_incomplete_bundle_is_refused_and_preserved(tmp_path, record, damage):
    out, _ = run(tmp_path, record)
    if damage == "delete_payload":
        (out / "table7.md").unlink()
    elif damage == "edit_payload":
        (out / "table7.md").write_bytes(b"edited\n")
    elif damage == "extra_file":
        (out / "stray.txt").write_bytes(b"left over\n")
    else:
        (out / "assets.json").unlink()
    before = files_of(out)
    with pytest.raises(rr.RecordError, match="different or incomplete bundle"):
        run(tmp_path, record)
    assert files_of(out) == before


def test_the_presence_reference_prints_beside_rho_from_the_record_only(tmp_path, record):
    eid = "presence_reference.rho.cnxt_grid.s17.all.test"
    value = record["estimates"][eid]["value"]
    out, _ = run(tmp_path / "ok", record)
    table4 = (out / "table4.md").read_text(encoding="utf-8")
    assert "Panel D. Descriptive reduction against the decision-conditioned presence reference (not a test)" in table4
    assert f"| aggregate | {value:.3f} |" in table4 and "imperfect proxy for presence" in table4
    ridge = "presence_reference.mae_ridge.cnxt_grid.s17.all.test.box_union_fraction"
    printed = {e["pointer"] for e in provenance(out)["entries"] if e["asset"] == "table4"}
    assert {rr.pointer("estimates", eid, "value"), rr.pointer("estimates", ridge, "value")} <= printed
    record["estimates"][eid].update(status="NE", value=None, ci=None, reason="synthetic_not_estimable")
    out, _ = run(tmp_path / "ne", record)
    assert "| aggregate | NE | — | NE | synthetic_not_estimable |" in (out / "table4.md").read_text(encoding="utf-8")
    del record["estimates"][ridge]
    out, _ = run(tmp_path / "cut", record)
    assert f"[MISSING: {rr.pointer('estimates', ridge, 'value')}]" in (out / "table4.md").read_text(encoding="utf-8")


# --- C23 P8: Table 7 Panel E, the semantic-support diagnostic of the primary rulebook only (root 0729 D-2) ------------

def panel_e(out):
    text = (out / "table7.md").read_text(encoding="utf-8")
    starts = [text.index(f"Panel {p}.") for p in "ABCDE"]
    assert starts == sorted(starts)                                   # Panels A-D keep their order; E follows
    return text[starts[-1]:].partition("\nNote. ")[0]


def test_panel_e_prints_every_antecedent_of_the_primary_rulebook_from_its_pointers(tmp_path, record):
    out, _ = run(tmp_path, record)
    panel = panel_e(out)
    assert "Panel E. Semantic support (diagnostic)" in panel and "no antecedents (default rule)" in panel
    logged = {e["pointer"]: e["printed"] for e in provenance(out)["entries"] if e["asset"] == "table7"}
    keys = ("n_comparable", "k_agree", "agreement", "wilson_lb", "wilson_ub", "flag_agreement_below_0_70",
            "flag_wilson_lb_below_0_50", "status", "reason")
    rules = record["rulebooks"][BOOK]["rules"]
    for k, rule in enumerate(rules[:-1]):
        for feature, f in rule["semantic_support"].items():
            for key in ("n_decided", "n_observed_reference", "reference_availability"):
                ptr = rr.pointer("rulebooks", BOOK, "rules", k, "semantic_support", feature, key)
                assert logged[ptr] == rr.display(record, ptr)
            for name in f["antecedents"]:
                assert name in panel
                for key in keys[:-2]:
                    ptr = rr.pointer("rulebooks", BOOK, "rules", k, "semantic_support", feature, "antecedents", name,
                                     key)
                    assert logged[ptr] == rr.display(record, ptr) and logged[ptr] in panel
    assert "Panel E (SPEC §11.8) is a descriptive diagnostic of the primary rulebook only" in (
        out / "table7.md").read_text(encoding="utf-8")


def test_panel_e_prints_a_typed_ne_with_its_reason_never_a_number(tmp_path, record):
    rule = record["rulebooks"][BOOK]["rules"][1]                    # 24 decided rows, one antecedent
    f = rule["semantic_support"]["box_union_fraction"]
    n = f["n_decided"]
    f.update(n_observed_reference=0, n_reference_not_observed=n, reference_states_not_observed={"NOT_APPLICABLE": n},
             reference_availability=0.0)
    f["antecedents"]["box_union_fraction > 0.12"].update(
        n_comparable=0, k_agree=0, agreement=None, wilson_lb=None, wilson_ub=None, flag_agreement_below_0_70=None,
        flag_wilson_lb_below_0_50=None, status="NE", reason="NO_COMPARABLE_REFERENCE")
    rr.validate(record, allow_synthetic=True)                        # a coherent NE entry (C23 P7)
    out, _ = run(tmp_path, record)
    row = next(line for line in panel_e(out).splitlines() if "box_union_fraction > 0.12" in line)
    assert "NE (NO_COMPARABLE_REFERENCE)" in row and "| 0 | 0 | NE | NE |" in row
    assert "None" not in row and "nan" not in row.lower()


def test_panel_e_is_primary_only_and_other_books_never_change_table7(tmp_path, record):
    from cxr_audit.semtra.production_rules import ANTECEDENTS_ARE_THE_REFERENCE

    out, _ = run(tmp_path / "one", record)
    oracle = copy.deepcopy(record["rulebooks"][BOOK])
    oracle.update(kind="oracle_d_model", role="oracle")
    for rule in oracle["rules"][:-1]:
        rule["semantic_support"] = {
            f: {"status": "NOT_APPLICABLE", "reason": ANTECEDENTS_ARE_THE_REFERENCE,
                "n_decided": rule["validation"]["matched"], "n_observed_reference": e["n_observed_reference"]}
            for f, e in rule["semantic_support"].items()}
    record["rulebooks"]["cnxt_grid.Y_pcgr_core.s17.oracle_d_model"] = oracle
    out2, _ = run(tmp_path / "two", record)
    body = [(o / "table7.md").read_text(encoding="utf-8").partition("\n")[2] for o in (out, out2)]
    assert body[0] == body[1]                                          # all but the record-hash header line
    assert "NOT_APPLICABLE" not in panel_e(out2)                      # no oracle primary is fabricated
