"""The comparator-closure exclusion of PI FINAL 20261111-2027 item 1 (Q9 = b): a real FROZEN.json binds the comparator
receipt and mapper of every PI unit that has them, and omits a PI unit only through an explicit, reviewed binding to
an entered, non-pending amendment row (DR-9), as NOT_OBTAINED with that row and the unit's S12 full-train-only
receipt. DR-9 is not entered yet, so every row and registry entry here is a synthetic fixture. The present units'
comparator files are placeholders whose own checks are replaced by no-ops: the real-run comparator checks are covered
in test_nonlinear_comparator.py, and this file tests only the closure around them."""
from __future__ import annotations

import json

import pytest
from conftest import require_module

pytest.importorskip("numpy", reason="numpy required for the nonlinear comparator module")

EXC = "DR9-H4F2-COMPARATOR-NOT-OBTAINED"
QUOTE = "DR-9 fixture: H4/F2 NOT_OBTAINED without a cross-fit"
DATE = "2026-11-12"


@pytest.fixture(scope="module")
def freeze():
    return require_module("cxr_audit.stageio.freeze")


@pytest.fixture(scope="module")
def stage():
    return require_module("cxr_audit.stageio.nonlinear")


def _row(units, *, tag="protocol-v4.0.0", quote=QUOTE) -> str:
    named = ", ".join(f"{cell} seed {seed}" for cell, seed in units)
    return (f"| {DATE} | {tag} | SPECIFICATION.md section 9.4 | {quote}: the comparator units {named} have no "
            "cross-fit | PI FINAL 20261111-1951 | none | no |")


def _entry(units, **changes):
    entry = {"id": EXC, "kind": "comparator_closure_exclusion", "status": "APPROVED", "statuses": ["NOT_OBTAINED"],
             "amendment": QUOTE, "units": [{"cell": c, "seed": s} for c, s in units]}
    entry.update(changes)
    return entry


@pytest.fixture
def run(freeze, stage, tmp_path, monkeypatch):
    """A real run root: the first PI unit fully run (placeholder files, checks replaced by no-ops), the other three
    with only their S12 full-train-only receipt; a registry entry and an entered row naming those three."""

    from cxr_audit.stageio.common import Context
    from cxr_audit.stageio.layout import Layout, write_json

    for name in ("check_report", "check_mapper", "_check_artifact_bound"):
        monkeypatch.setattr(stage, name, lambda *a, **k: None)
    layout = Layout(tmp_path)
    ctx = Context(layout, False, None)
    units = stage.closure_units(tmp_path, False, {})
    kept, omitted = units[0], units[1:]
    state = {"rows": [_row(omitted)], "entries": [_entry(omitted)]}
    monkeypatch.setattr(freeze, "_amendment_rows", lambda: list(state["rows"]))
    monkeypatch.setattr(freeze, "_approved_exceptions", lambda: list(state["entries"]))

    def comparator(cell, seed):
        for p in freeze._comparator_files(ctx, cell, seed):
            write_json(p, {"placeholder": p.name, "cell": cell, "seed": seed})

    def s12(cell, seed, **changes):
        doc = {"stage": "S12", "s12_path": "full_train_only", "cell": cell, "seed": seed,
               "not_obtained": {k: "NOT_OBTAINED" for k in ("decoders", "crossfit_transitions",
                                                            "mapper_transitions")}}
        doc.update(changes)
        return write_json(freeze._s12_dir(ctx, cell, seed) / freeze.S12_FULL_TRAIN_ONLY_RECEIPT, doc)

    comparator(*kept)
    for unit in omitted:
        s12(*unit)
    scope = type("Scope", (), {"seeds": {cell: (seed,) for cell, seed in units}})()
    return {"ctx": ctx, "root": tmp_path, "units": units, "kept": kept, "omitted": omitted, "state": state,
            "comparator": comparator, "s12": s12, "scope": scope}


def _bind(freeze, run, ctx=None):
    ctx = ctx or run["ctx"]
    return freeze.resolve(ctx, freeze.nonlinear_comparator_items(ctx, run["scope"]), "FROZEN.json", ["other"])


def _refused(freeze, run, says, ctx=None):
    with pytest.raises(freeze.FreezeError, match=says):
        _bind(freeze, run, ctx)


def _record_path(freeze, run, unit):
    return run["ctx"].layout.crossfit(*unit) / freeze.COMPARATOR_EXCLUSION


def _write_records(freeze, run):
    return {unit: freeze.write_comparator_exclusion(run["ctx"], *unit, EXC) for unit in run["omitted"]}


def test_a_fully_run_four_unit_closure_binds_exactly_as_at_main(freeze, stage, run):
    """No record anywhere: the items are the closure's own, one by one, and bind the same files to the same hashes."""

    from cxr_audit.provenance.hashing import sha256_file

    for unit in run["omitted"]:
        run["comparator"](*unit)
    ctx, root = run["ctx"], run["root"]
    items = freeze.nonlinear_comparator_items(ctx, run["scope"])
    main = stage.closure_items(root, False, run["scope"].seeds)        # what main 482db2d turned into Items
    assert [(it.rel, it.group, it.missing, it.ne_allowed, it.deep) for it in items] == \
        [(rel, "other", missing, False, None) for rel, _, missing in main]
    main_items = [freeze.Item(rel, "other", check, missing=missing) for rel, check, missing in main]
    bound, receipts = _bind(freeze, run)
    assert (bound, receipts) == freeze.resolve(ctx, main_items, "FROZEN.json", ["other"])
    files = [p for unit in run["units"] for p in freeze._comparator_files(ctx, *unit)]
    assert bound["other"] == {p.relative_to(root).as_posix(): sha256_file(p) for p in files} and len(files) == 12
    assert not any(it.ne_allowed for it in items)                       # no comparator Item opts into the NE route


def test_an_omitted_unit_without_the_binding_refuses(freeze, run):
    """The S12 full-train-only receipts alone, an entered row and an approved entry bind nothing: without a record
    the omitted units refuse exactly as at main."""

    cell, seed = run["omitted"][0]
    _refused(freeze, run, f"the .* comparator of {cell} seed {seed} has not been run")


def test_an_omitted_unit_with_the_binding_is_not_obtained_with_its_row_and_receipt(freeze, run):
    from cxr_audit.provenance.hashing import sha256_file, sha256_text

    records = _write_records(freeze, run)
    ctx, root = run["ctx"], run["root"]
    bound = _bind(freeze, run)[0]["other"]
    kept = {p.relative_to(root).as_posix(): sha256_file(p) for p in freeze._comparator_files(ctx, *run["kept"])}
    recs = {_record_path(freeze, run, u).relative_to(root).as_posix(): sha256_file(_record_path(freeze, run, u))
            for u in run["omitted"]}
    assert bound == {**kept, **recs}
    for (cell, seed), record in records.items():
        receipt = freeze._s12_dir(ctx, cell, seed) / freeze.S12_FULL_TRAIN_ONLY_RECEIPT
        assert record == {"schema": freeze.COMPARATOR_EXCLUSION_SCHEMA, "cell": cell, "seed": seed,
                          "status": "NOT_OBTAINED", "exception": EXC, "amendment": QUOTE,
                          "amendment_row_sha256": sha256_text(run["state"]["rows"][0]),
                          "evidence": {receipt.relative_to(root).as_posix(): sha256_file(receipt)}}
        assert json.loads(_record_path(freeze, run, (cell, seed)).read_text(encoding="utf-8")) == record


@pytest.mark.parametrize("change, says", [
    ("unentered", "must identify exactly one dated row"),
    ("pending_tag", "pending, proposed or editorial"),
    ("pending_change", "pending, proposed or editorial"),
    ("row_edited", "does not bind the current text of its amendment row"),
    ("row_names_no_seed", "does not name"),
    ("entry_absent", "names no single entry"),
    ("entry_not_approved", "is not APPROVED"),
    ("entry_other_status", "is not APPROVED for NOT_OBTAINED alone"),
    ("entry_other_kind", "is not a comparator_closure_exclusion"),
    ("entry_omits_unit", "does not name"),
    ("entry_repeats_unit", "repeats a unit"),
])
def test_the_binding_refuses_without_an_entered_row_or_an_explicit_entry(freeze, run, change, says):
    _write_records(freeze, run)
    state, omitted = run["state"], run["omitted"]
    if change == "unentered":
        state["rows"] = []
    elif change == "pending_tag":
        state["rows"] = [_row(omitted, tag="protocol-v4.0.0 (pending at Freeze 1)")]
    elif change == "pending_change":
        state["rows"] = [_row(omitted, quote=QUOTE + " [PENDING: the review verdict]")]
    elif change == "row_edited":
        state["rows"] = [_row(omitted) + " edited"]
    elif change == "row_names_no_seed":
        state["rows"] = [_row(omitted).replace(" seed ", " fit ")]
    elif change == "entry_absent":
        state["entries"] = []
    elif change == "entry_not_approved":
        state["entries"] = [_entry(omitted, status="PROPOSED")]
    elif change == "entry_other_status":
        state["entries"] = [_entry(omitted, statuses=["NE"])]
    elif change == "entry_other_kind":
        state["entries"] = [_entry(omitted, kind="ne_exception")]
    elif change == "entry_omits_unit":
        state["entries"] = [_entry(omitted[1:])]
    else:
        state["entries"] = [_entry([*omitted, omitted[0]])]
    _refused(freeze, run, says)


@pytest.mark.parametrize("change, says", [
    ("record_status", "with status NOT_OBTAINED"),
    ("record_extra_field", "must hold exactly the fields"),
    ("record_other_unit", "of this unit"),
    ("record_not_a_file", "is not a regular file"),
    ("s12_changed", "must bind exactly the unit's unchanged S12 receipt"),
    ("s12_missing", "must bind exactly the unit's unchanged S12 receipt"),
    ("s12_not_full_train_only", "is not this unit's full-train-only S12 receipt"),
    ("joint_s12_receipt", "cross-fit S12 products exist"),
    ("fold_transition", "cross-fit S12 products exist"),
    ("mapper_fold_transition", "cross-fit S12 products exist"),
    ("comparator_beside_record", "an excluded unit holds none"),
    ("record_outside_units", "applies only to a planned PI unit"),
    ("extra_comparator_file", "outside the planned comparator units"),
    ("kept_unit_file_missing", "has not been run"),
])
def test_every_other_missing_extra_or_wrong_file_refuses(freeze, stage, run, change, says):
    from cxr_audit.stageio.layout import write_json

    _write_records(freeze, run)
    ctx, unit = run["ctx"], run["omitted"][0]
    record = _record_path(freeze, run, unit)
    doc = json.loads(record.read_text(encoding="utf-8"))
    if change == "record_status":
        write_json(record, {**doc, "status": "NE"})
    elif change == "record_extra_field":
        write_json(record, {**doc, "note": "x"})
    elif change == "record_other_unit":
        write_json(record, {**doc, "seed": doc["seed"] + 1})
    elif change == "record_not_a_file":
        record.unlink()
        record.mkdir()
    elif change == "s12_changed":
        run["s12"](*unit, n_train_rows=1)
    elif change == "s12_missing":
        (freeze._s12_dir(ctx, *unit) / freeze.S12_FULL_TRAIN_ONLY_RECEIPT).unlink()
    elif change == "s12_not_full_train_only":
        run["s12"](*unit, s12_path="joint")
        receipt = freeze._s12_dir(ctx, *unit) / freeze.S12_FULL_TRAIN_ONLY_RECEIPT
        write_json(record, {**doc, "evidence": {receipt.relative_to(run["root"]).as_posix(): freeze._sha(receipt)}})
    elif change == "joint_s12_receipt":
        write_json(freeze._s12_dir(ctx, *unit) / "transition_fit.json", {"stage": "S12"})
    elif change in ("fold_transition", "mapper_fold_transition"):
        path = ctx.layout.transition(*unit, "fold1" if change == "fold_transition" else "mapper_fold0")
        path.parent.mkdir(parents=True)
        path.write_bytes(b"a cross-fit transition")
    elif change == "comparator_beside_record":
        write_json(stage.mapper_path(ctx.layout, *unit), {"placeholder": True})
    elif change == "record_outside_units":
        cell, seed = run["kept"]
        write_json(ctx.layout.crossfit(cell, seed + 6) / freeze.COMPARATOR_EXCLUSION, {**doc, "seed": seed + 6})
    elif change == "extra_comparator_file":
        cell, seed = run["kept"]
        write_json(stage.comparator_path(ctx.layout, cell, seed + 6), {"placeholder": True})
    else:
        freeze._comparator_files(ctx, *run["kept"])[1].unlink()
    _refused(freeze, run, says)


def test_a_record_never_binds_in_a_synthetic_run(freeze, stage, run):
    """In a synthetic run the planned units come from SYNTHETIC_RUN.json; an exclusion record is always refused, and
    the closure's own items are unchanged."""

    from cxr_audit.stageio.common import Context
    from cxr_audit.stageio.layout import write_json
    from cxr_audit.stageio.synthetic import MARKER

    _write_records(freeze, run)
    synthetic = Context(run["ctx"].layout, True, None)
    write_json(run["root"] / MARKER, {stage.SYNTHETIC_UNITS_KEY: [list(run["kept"])]})
    items = freeze.nonlinear_comparator_items(synthetic, run["scope"])
    main = stage.closure_items(run["root"], True, run["scope"].seeds)
    assert [it.rel for it in items][:len(main)] == [rel for rel, _, _ in main]
    _refused(freeze, run, "applies only to a planned PI unit of a real run", synthetic)
    with pytest.raises(freeze.FreezeError, match="only to a real run"):
        freeze.write_comparator_exclusion(synthetic, *run["omitted"][0], EXC)


def test_the_writer_checks_before_writing_and_never_replaces(freeze, run):
    unit = run["omitted"][0]
    run["state"]["rows"] = []
    with pytest.raises(freeze.FreezeError, match="exactly one dated row"):
        freeze.write_comparator_exclusion(run["ctx"], *unit, EXC)
    assert not _record_path(freeze, run, unit).exists()                 # nothing written on a refusal
    run["state"]["rows"] = [_row(run["omitted"])]
    freeze.write_comparator_exclusion(run["ctx"], *unit, EXC)
    with pytest.raises(freeze.FreezeError, match="is never replaced"):
        freeze.write_comparator_exclusion(run["ctx"], *unit, EXC)
    cell, seed = run["kept"]
    with pytest.raises(freeze.FreezeError, match="not a planned PI comparator unit"):
        freeze.write_comparator_exclusion(run["ctx"], cell, seed + 6, EXC)


@pytest.mark.parametrize("fit", ["mapper_fold0", "mapper_fold4"])
def test_the_writer_refuses_a_unit_with_a_mapper_fold_transition(freeze, run, fit):
    """Codex review of a3f9aaf8, finding 1: with an otherwise valid binding and receipt, a mapper-fold transition of
    the unit refuses the writer (nothing written); a3f9aaf8 checked only the joint receipt and the fold<k> fits."""

    ctx, unit = run["ctx"], run["omitted"][0]
    path = ctx.layout.transition(*unit, fit)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"a mapper-fold transition")
    with pytest.raises(freeze.FreezeError, match=f"cross-fit S12 products exist .*{fit}"):
        freeze.write_comparator_exclusion(ctx, *unit, EXC)
    assert not _lexists(_record_path(freeze, run, unit))


def _lexists(path) -> bool:
    return path.exists() or path.is_symlink()


def test_a_record_published_after_the_absence_check_is_never_replaced(freeze, run, monkeypatch):
    """Codex review of a3f9aaf8, finding 2: another record appears after the writer's absence check and validation,
    just before publication. The exclusive publication refuses and the first bytes stay; no temporary file is left.
    a3f9aaf8's write_json (os.replace) silently replaced the first record."""

    ctx, unit = run["ctx"], run["omitted"][0]
    target = _record_path(freeze, run, unit)
    first = b'{"published": "first"}\n'
    validate = freeze._comparator_exclusion

    def racing(*args):
        validate(*args)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(first)                       # published between validation and publication

    monkeypatch.setattr(freeze, "_comparator_exclusion", racing)
    with pytest.raises(freeze.FreezeError, match="is never replaced"):
        freeze.write_comparator_exclusion(ctx, *unit, EXC)
    assert target.read_bytes() == first
    assert [p.name for p in target.parent.iterdir()] == [target.name]


def test_a_filesystem_without_hard_links_publishes_nothing(freeze, run, monkeypatch):
    """The exclusive publication needs a hard link; where the link fails for another reason, nothing is published
    (fail closed) and the temporary file is removed."""

    import errno
    import os

    def unsupported(src, dst, **kwargs):
        raise OSError(errno.EPERM, "hard links are not supported here")

    monkeypatch.setattr(os, "link", unsupported)
    ctx, unit = run["ctx"], run["omitted"][0]
    target = _record_path(freeze, run, unit)
    with pytest.raises(freeze.FreezeError, match="exclusive publication failed .*nothing is published"):
        freeze.write_comparator_exclusion(ctx, *unit, EXC)
    assert not _lexists(target) and list(target.parent.iterdir()) == []


def test_the_exclusion_entry_never_authorizes_an_ne_receipt(freeze, run):
    """Nothing else in the bundle freeze changes: an NE receipt that names the exclusion entry is refused by the NE
    route, which accepts only its own statuses."""

    from cxr_audit.stageio.layout import write_json

    ctx, unit = run["ctx"], run["omitted"][0]
    rel = freeze._comparator_files(ctx, *unit)[0].relative_to(run["root"]).as_posix()
    receipt = write_json(run["root"] / (rel + freeze.NE_SUFFIX), {"artifact": rel, "status": "NE", "exception": EXC,
                                                                 "reason": "no cross-fit", "evidence": {}})
    with pytest.raises(freeze.FreezeError, match="does not cover"):
        freeze._check_ne(ctx, receipt, rel)
