"""Freeze inventories (``cxr_audit.stageio.freeze``): planned scope, typed NE admissibility, certification equality,
the §11.7 stability outputs and refusal of partial sets.

Synthetic temporary run roots only; the end-to-end refusals (each artifact class, cell, seed, head and companion
omitted, thresholds changed after FROZEN_RULES) are in ``test_stageio_e2e.py``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.stageio import freeze
from cxr_audit.stageio.layout import Layout

GENERIC = "protocol-v4.0.0 (pending at Freeze 1)"            # the generic pending-tag phrase of Codex's reproduction
EFFECTIVE = "| 2026-11-02 | protocol-v4.0.1 | protocol/approved_exceptions.yaml | Approved exception EX-1 for b.json " \
            "(synthetic) | access refused | none | no |"
PENDING_ROW = "| 2026-10-18 | protocol-v4.0.0 (pending) | SPECIFICATION.md §15 | Exception EX-1 for b.json | x | none | no |"
EDITORIAL = "| 2026-11-03 | protocol-v4.0.1 | SPECIFICATION.md §0 | Editorial: exception wording for b.json | x | none | no |"


def ctx_at(root, *, synthetic=True):
    return SimpleNamespace(root=root, layout=Layout(root), synthetic=synthetic)


def receipt(root, rel, **fields):
    path = root / (rel + freeze.NE_SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"artifact": rel, "status": "NE", "reason": "inputs do not exist",
                                "authority": GENERIC, **fields}), encoding="utf-8")
    return path


def resolve(ctx, items, marker="FROZEN_RULES.json"):
    return freeze.resolve(ctx, items, marker, ("rulebooks",))


def open_latents_gates(monkeypatch, calls=None):
    """G1-a: these tests are not about the latents authority, so each fresh gate call is recorded and passed (the real
    gate is exercised on a built run root with its markers in ``tests/test_stageio_e2e.py``). Returns the record."""

    calls = [] if calls is None else calls
    monkeypatch.setattr(freeze, "latents_gate", lambda ctx, part, boundary: calls.append((boundary, part)) or ())
    return calls


# --- finding 1: omission needs an applicable approved exception -----------------------------------------------------

def test_a_mandatory_artifact_is_never_replaced_by_a_receipt(tmp_path, monkeypatch):
    ctx = ctx_at(tmp_path, synthetic=False)
    open_latents_gates(monkeypatch)                                   # G1-a: rules_items gates at construction
    (tmp_path / "a.json").write_text("{}", encoding="utf-8")
    items = [freeze.Item("a.json", "rulebooks"), freeze.Item("b.json", "rulebooks")]
    receipt(tmp_path, "b.json")                                       # the generic pending phrase as "authority"
    with pytest.raises(freeze.FreezeError, match="b.json: missing .*mandatory"):
        resolve(ctx, items)
    scope = freeze.Scope("test", {"cnxt_grid": (17,)}, ("Y_pcgr_core",), ("cnxt_grid",))
    ops = [it for it in freeze.bundle_items(ctx, scope, {}) if it.rel.endswith("operators.npz")]
    assert len(ops) == 1 and not ops[0].ne_allowed
    receipt(tmp_path, ops[0].rel, reason="implementation missing")    # Codex's reproduction of 01:58
    with pytest.raises(freeze.FreezeError, match="operators.npz: missing"):
        freeze.resolve(ctx, ops, "FROZEN.json", ("other",))
    assert all(not it.ne_allowed for it in freeze.rules_items(ctx, scope) + freeze.bundle_items(ctx, scope, {}))


@pytest.fixture()
def exception_registry(tmp_path, monkeypatch):
    registry = [{"id": "EX-1", "status": "APPROVED", "artifacts": ["b.json"], "statuses": ["BLOCKED_DATA_ACCESS"],
                 "amendment": "Approved exception EX-1 for b.json"}]
    monkeypatch.setattr(freeze, "_approved_exceptions", lambda: registry)
    monkeypatch.setattr(freeze, "_amendment_rows", lambda: [EFFECTIVE, PENDING_ROW, EDITORIAL])
    evidence = tmp_path / "access" / "refusal.json"
    evidence.parent.mkdir()
    evidence.write_text('{"access": "refused"}', encoding="utf-8")
    fields = {"status": "BLOCKED_DATA_ACCESS", "reason": "credentialed access was refused", "exception": "EX-1",
              "evidence": {"access/refusal.json": sha256_file(evidence)}}
    return registry, fields


def test_an_applicable_approved_exception_with_evidence_stands_in(tmp_path, exception_registry):
    _, fields = exception_registry
    receipt(tmp_path, "b.json", **fields)
    bound, receipts = resolve(ctx_at(tmp_path, synthetic=False), [freeze.Item("b.json", "rulebooks", ne_allowed=True)])
    assert set(bound["rulebooks"]) == {"b.json.NE.json"} and receipts["b.json"]["exception"] == "EX-1"


@pytest.mark.parametrize(("edit", "message"), [
    (lambda reg, f: f.pop("exception"), "names no approved exception"),                      # generic text only
    (lambda reg, f: f.update(exception="EX-404"), "names no approved exception"),            # invented id
    (lambda reg, f: f.update(authority=EFFECTIVE, exception=None), "names no approved exception"),   # a quoted row
    (lambda reg, f: reg[0].update(status="PENDING"), "not APPROVED"),                         # pending exception
    (lambda reg, f: reg[0].update(artifacts=["other.json"]), "does not cover"),               # wrong scope
    (lambda reg, f: f.update(status="NE"), "does not allow NE"),                              # wrong status
    (lambda reg, f: reg[0].update(amendment="EX-1 for b.json"), "exactly one dated row"),   # ambiguous
    (lambda reg, f: reg[0].update(amendment="| 2026-10-18 | protocol-v4.0.0 (pending)"), "pending"),
    (lambda reg, f: reg[0].update(amendment="Editorial: exception wording"), "editorial"),
    (lambda reg, f: reg[0].update(amendment="an unrelated amendment"), "exactly one dated row"),
    (lambda reg, f: f.update(reason="implementation missing"), "missing implementation"),
    (lambda reg, f: f.update(reason="PENDING_ETM_RENDERER: no cache"), "missing implementation"),
    (lambda reg, f: f.update(evidence={}), "no producer or access evidence"),
    (lambda reg, f: f.update(evidence={"access/refusal.json": "0" * 64}), "missing or changed"),
    (lambda reg, f: f.update(artifact="other.json"), "needs artifact"),
])
def test_an_ne_receipt_without_applicable_authority_or_evidence_is_refused(tmp_path, exception_registry, edit,
                                                                          message):
    registry, fields = exception_registry
    edit(registry, fields)
    receipt(tmp_path, "b.json", **fields)
    with pytest.raises(freeze.FreezeError, match=message):
        resolve(ctx_at(tmp_path, synthetic=False), [freeze.Item("b.json", "rulebooks", ne_allowed=True)])


# --- finding 2: a certified rulebook or baseline set equals its frozen counterpart -----------------------------------

def certified_pair(tmp_path):
    import pandas as pd

    from cxr_audit.semtra import production_rules as pr

    P, R = pr.Predicate, pr.Rule
    rules = (R((P("a", ">", 0.25),), 1, "L1"), R((P("b", "==", "present"),), 1, "L2"), R((), 0, None, is_default=True))
    book = pr.Rulebook(head="Y_pcgr_core", consequent_kind="d_model", rules=rules,
                       class_labels={0: "negative", 1: "positive"}, policy=pr.DEFAULT_POLICY,
                       discovery=tuple({"matched": m, "correct": m - 1} for m in (30, 20, 50)), n_discovery_rows=100,
                       exclusions=("opacity_core",))
    rdir = tmp_path / "rules" / "c" / "seed17" / "Y_pcgr_core"
    (rdir / "certified").mkdir(parents=True)
    (rdir / "rulebook.json").write_text(pr.render_json(book), encoding="utf-8", newline="\n")
    data = pd.DataFrame({"a": [0.1 * k for k in range(40)], "b": ["present" if k % 3 else "absent" for k in range(40)]})
    y = [int(k > 2 or k % 3 != 0) for k in range(40)]
    cand = rdir / "certified" / "rulebook.json"
    cand.write_text(pr.render_json(pr.certify(book, data, y)), encoding="utf-8", newline="\n")
    rel = (rdir / "rulebook.json").relative_to(tmp_path).as_posix()
    return freeze.Item(cand.relative_to(tmp_path).as_posix(), "certification",
                       freeze._check_certified(ctx_at(tmp_path), {rel: sha256_file(rdir / "rulebook.json")}, rel)), cand


def test_an_unmodified_certification_of_the_frozen_rulebook_is_accepted(tmp_path):
    item, _ = certified_pair(tmp_path)
    assert item.rel in freeze.resolve(ctx_at(tmp_path), [item], "FROZEN.json", ("certification",))[0]["certification"]


def _swap(d):
    d["rules"][0], d["rules"][1] = d["rules"][1], d["rules"][0]


@pytest.mark.parametrize("edit", [
    lambda d: d.update(head="Y_aux_effusion"),                                                    # head
    lambda d: d["rules"][0]["predicates"][0].update(value=0.3),                                   # cut-point
    lambda d: d["rules"][1]["predicates"][0].update(feature="c"),                                 # predicate
    lambda d: d["rules"][0].update(consequent=0),                                                 # consequent
    _swap,                                                                                        # order
    lambda d: d["rules"][-1].update(consequent=1),                                                # default
    lambda d: d["policy"].update({next(iter(d["policy"])): "changed"}),                           # policy
    lambda d: d.update(exclusions=[]),                                                            # exclusions
    lambda d: d["rules"][0]["discovery"].update(matched=31),                                      # discovery evidence
    lambda d: d["rules"][0]["certification"].update(tier="CERTIFIED" if
                                                    d["rules"][0]["certification"]["tier"] != "CERTIFIED" else
                                                    "UNCERTIFIED"),                               # tier vs counts
    lambda d: d["rules"].pop(1),                                                                  # a dropped rule
])
def test_a_certified_rulebook_that_changes_the_frozen_book_is_refused(tmp_path, edit):
    item, cand = certified_pair(tmp_path)
    d = json.loads(cand.read_text(encoding="utf-8"))
    edit(d)
    cand.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="certified"):
        freeze.resolve(ctx_at(tmp_path), [item], "FROZEN.json", ("certification",))


def test_certified_baselines_keep_their_frozen_leaves(tmp_path):
    from cxr_audit.semtra.baselines import NAMES

    rdir = tmp_path / "rules" / "c" / "seed17" / "Y_pcgr_core"
    (rdir / "certified").mkdir(parents=True)
    leaf = {"index": 0, "predicates": [{"feature": "a", "op": ">", "value": 0.5}], "consequent": 1,
            "discovery": {"matched": 30, "correct": 27}}
    frozen_b = {"cell": "c", "seed": 17, "head": "Y_pcgr_core", "substrate": "s", "consequent": "d_model",
                "baselines": {n: {"name": n, "status": "OK", "leaves": [{**leaf, "certification": None}]} for n in NAMES}}
    (rdir / "baselines.json").write_text(json.dumps(frozen_b), encoding="utf-8")
    cert = {"matched": 10, "correct": 2, "tier": "UNCERTIFIED"}
    good = {"cell": "c", "seed": 17, "head": "Y_pcgr_core", "split": "pooled_validation",
            "baselines": {n: {"name": n, "status": "OK", "leaves": [{**leaf, "certification": cert}]} for n in NAMES}}
    rel = (rdir / "baselines.json").relative_to(tmp_path).as_posix()
    check = freeze._check_certified_baselines(ctx_at(tmp_path), {rel: sha256_file(rdir / "baselines.json")}, rel, "c",
                                              "Y_pcgr_core")
    path = rdir / "certified" / "baselines.json"
    path.write_text(json.dumps(good), encoding="utf-8")
    check(path)
    bad = json.loads(json.dumps(good))
    bad["baselines"]["cart"]["leaves"][0]["predicates"][0]["value"] = 0.4             # a re-snapped leaf
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="changes its frozen leaves"):
        check(path)
    bad = json.loads(json.dumps(good))
    bad["baselines"]["one_r"]["leaves"][0]["certification"]["tier"] = "CERTIFIED"     # a tier its counts deny
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="tier disagrees"):
        check(path)


# --- finding 6 (and 435d1c6 finding 2): the §11.7 stability outputs -----------------------------------------------

def test_every_rule_freeze_needs_seed_stability_and_the_200_replicate_refit_bootstrap(tmp_path, monkeypatch):
    ctx = ctx_at(tmp_path, synthetic=False)
    open_latents_gates(monkeypatch)                                   # G1-a: rules_items gates at construction
    scope = freeze.Scope("test", {"cnxt_grid": (17, 23, 42, 101, 202), "cnxt_gap": (17,)}, ("Y_pcgr_core",),
                         ("cnxt_grid", "cnxt_gap"))
    items = freeze.stability_items(ctx, scope)
    rels = {it.rel for it in items}
    assert rels == {"rules/cnxt_grid/seed17/Y_pcgr_core/seed_stability.json",
                    "rules/cnxt_grid/seed17/Y_pcgr_core/refit_bootstrap.json"}
    assert rels <= {it.rel for it in freeze.rules_items(ctx, scope)}
    assert rels <= {it.rel for it in freeze.rules_items(ctx_at(tmp_path), scope)}       # synthetic: bound as well
    with pytest.raises(freeze.FreezeError, match="seed-stability comparison has not been run.*200-replicate refit "
                                                 "bootstrap has not been run"):
        resolve(ctx, items)
    boot_item = [it for it in items if it.rel.endswith("refit_bootstrap.json")]
    rdir = tmp_path / "rules" / "cnxt_grid" / "seed17" / "Y_pcgr_core"
    rdir.mkdir(parents=True)
    (rdir / "rulebook.json").write_text("{}", encoding="utf-8")
    boot = {"stage": "S14", "analysis": "refit_bootstrap", "cell": "cnxt_grid", "head": "Y_pcgr_core", "seed": 17,
            "rulebook": "rules/cnxt_grid/seed17/Y_pcgr_core/rulebook.json",
            "rulebook_sha256": sha256_file(rdir / "rulebook.json"), "replicates": 100, "status": "OK"}
    (rdir / "refit_bootstrap.json").write_text(json.dumps(boot), encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="100-replicate reduction"):
        resolve(ctx, boot_item)
    # a metadata-only receipt (status OK, 200 declared, the right rulebook hash) is not evidence of 200 refits
    for empty, message in (({**boot, "replicates": 200}, "bootstrap seed"),
                           ({**boot, "replicates": 200, "bootstrap_seed": 20260906}, "run S11-S14"),
                           ({**boot, "replicates": 200, "rulebook_sha256": "0" * 64}, "not of the frozen rulebook")):
        (rdir / "refit_bootstrap.json").write_text(json.dumps(empty), encoding="utf-8")
        with pytest.raises(freeze.FreezeError, match=message):
            resolve(ctx, boot_item)


# --- scope and consumers --------------------------------------------------------------------------------------------

def test_the_inventory_covers_every_planned_cell_seed_head_and_companion(tmp_path, monkeypatch):
    open_latents_gates(monkeypatch)                                   # G1-a: rules_items gates at construction
    scope = freeze.Scope("test", {"cnxt_grid": (17, 23), "cnxt_gap": (17,)}, ("Y_pcgr_core", "Y_aux_effusion"),
                         ("cnxt_grid", "cnxt_gap"))
    rels = {it.rel for it in freeze.rules_items(ctx_at(tmp_path), scope)}
    for cell, seed in (("cnxt_grid", 17), ("cnxt_grid", 23), ("cnxt_gap", 17)):
        base = f"{cell}/seed{seed}"
        assert {f"transitions/{base}/{f}/transition.npz" for f in (*freeze.FITS, *freeze.MAPPER_FITS)} <= rels
        assert {f"transitions/{base}/transition_fit.json", f"crossfit/{base}/semantic_gate.json",
                f"thresholds/{base}/thresholds.json", f"rules/{base}/Y_pcgr_core/rulebook.json",
                f"rules/{base}/Y_pcgr_core/baselines.json", f"granules/{base}/Y_pcgr_core/cut_points.json",
                f"granules/{base}/Y_pcgr_core/{freeze.OBJECT_STABILITY}"} <= rels
    assert "rules/cnxt_grid/seed17/Y_aux_effusion/discovery.json" in rels
    assert not any("seed23/Y_aux_effusion" in r or "seed23/Y_pcgr_core/companion" in r for r in rels)
    assert not any("cnxt_gap/seed17/Y_aux_effusion" in r for r in rels)    # auxiliary heads: cnxt_grid only
    for kind in ("companion_label", "measured_b_oracle_d_model", "measured_b_oracle_label"):
        assert f"rules/cnxt_grid/seed17/Y_pcgr_core/{kind}/rulebook.json" in rels
        assert f"rules/cnxt_grid/seed17/Y_pcgr_core/{kind}/baselines.json" not in rels
    units = scope.to_dict()["rulebooks"]
    assert sum(u["seed"] == 23 for u in units) == 1 and len(units) == 1 + 1 + 3 + 1 + 1


def test_a_real_freeze_needs_the_frozen_d14_head_list(tmp_path, monkeypatch):
    from cxr_audit.config import repo_root
    from cxr_audit.stageio import fitting

    if (repo_root() / freeze.HEADS_FROZEN).exists():
        pytest.skip("the frozen D14 head list exists; this test covers its absence")
    monkeypatch.setattr(fitting, "manifest_heads", lambda ctx: ["Y_pcgr_core"])
    with pytest.raises(freeze.FreezeError, match="heads.frozen.yaml"):
        freeze.planned_scope(ctx_at(tmp_path, synthetic=False))


def test_a_consumer_refuses_an_unbound_or_changed_file(tmp_path, monkeypatch):
    from cxr_audit.provenance import gating

    path = tmp_path / "thresholds" / "c" / "seed17" / "thresholds.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}", encoding="utf-8")
    marker = gating.FrozenRulesMarker(transitions={"t": "0" * 64}, cut_points={path.relative_to(tmp_path).as_posix():
                                                                               sha256_file(path)},
                                      rulebooks={"r": "0" * 64}, tier_criteria_sha256="0" * 64)
    monkeypatch.setattr(gating, "read_marker", lambda root, name: marker)
    ctx = ctx_at(tmp_path)
    assert freeze.frozen(ctx, path, gating.FROZEN_RULES) == path
    path.write_text('{"threshold": 0.5}', encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="changed after"):
        freeze.frozen(ctx, path, gating.FROZEN_RULES)
    with pytest.raises(freeze.FreezeError, match="not bound"):
        freeze.frozen(ctx, tmp_path / "other.json", gating.FROZEN_RULES)


# --- decision inputs (PI FINALs 1500 and 1639; ruling c48cd7aa; desk F1 and F2 on 0474b80) ------------------------

CELL, HEAD = "cnxt_grid", "Y_pcgr_core"
SLOT = "S06-cnxt_grid-s17-lr1e-04"                           # a stand-in slot id for the cheap, stubbed-authority tests


def write_table(root, fit, part, *, seed=17, ids=("r0", "r1", "r2"), logits=(-1.0, 0.5, 2.0), fit_id=SLOT,
                cell_id=CELL, partition=None, checkpoint="1" * 64, heads=(HEAD,)):
    """One latent table (``A``, logits companion, sidecar) written by the real ``LatentTable.to_parquet``; every head
    gets the same logit column."""

    np = pytest.importorskip("numpy")
    pytest.importorskip("pyarrow")
    from cxr_audit.extract.latents import LatentTable

    column = np.asarray(logits, dtype=np.float32)[:, None]
    table = LatentTable(cell_id=cell_id, fit_id=fit_id, partition=partition or part, checkpoint_sha256=checkpoint,
                        sample_ids=tuple(ids), A=np.arange(2 * len(ids), dtype=np.float32).reshape(-1, 2),
                        logits=np.repeat(column, len(heads), axis=1), heads=tuple(heads))
    return table.to_parquet(Layout(root).latent(CELL, seed, fit, part))


def write_s12(root, parts):
    path = Layout(root).transition(CELL, 17, "full").parent.parent / "transition_fit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"reconstructed_partitions": {p: 3 for p in parts}}), encoding="utf-8")
    return path


def stub_authority(monkeypatch, seen=None):
    """Stand-in slot, head and encoder authority for the tests of the other predicates; the real authority is
    controlled on a built run root below."""

    monkeypatch.setattr(freeze, "_expected_slot", lambda ctx, cell, seed, fit: SLOT)
    monkeypatch.setattr(freeze, "_expected_heads", lambda ctx: (HEAD,))
    monkeypatch.setattr(freeze, "_frozen_encoder",
                        lambda ctx, fid, sha: seen.append((fid, sha)) if seen is not None else None)


def all_tables(root, parts=("validation_gate", "test")):
    """Every decision table of seed 17 (G1-a: all six fits of each of ``parts``, in planned order); returns ``parts``,
    the construction set ``rules_items`` would derive from their presence."""

    for k in range(5):
        write_table(root, f"fold{k}", "train")
    write_table(root, "full", "train")
    for part in parts:
        for fit in freeze.FITS:
            write_table(root, fit, part)
    write_s12(root, parts)
    return parts


def bind(monkeypatch, root, rels):
    """A FROZEN_RULES marker binding ``rels``; every other marker is read as before."""

    from cxr_audit.provenance import gating

    marker = gating.FrozenRulesMarker(transitions={r: sha256_file(root / r) for r in rels}, cut_points={"c": "0" * 64},
                                      rulebooks={"r": "0" * 64}, tier_criteria_sha256="0" * 64)
    real = gating.read_marker
    monkeypatch.setattr(gating, "read_marker", lambda r, name: marker if name == gating.FROZEN_RULES else real(r, name))
    return gating.FROZEN_RULES


def test_the_inventory_binds_each_decision_tables_a_logits_and_sidecar_of_every_present_planned_partition(
        tmp_path, monkeypatch):
    from cxr_audit.stageio import fitting

    ctx = ctx_at(tmp_path)
    parts = ("validation_gate", "test")                              # G1-a: the construction set, in planned order
    rels = [it.rel for it in freeze.decision_input_items(ctx, CELL, 17, parts)]
    base = f"formal/{CELL}/seed17"
    tables = [*((f"fold{k}", "train") for k in range(5)), ("full", "train"),
              *((fit, part) for part in parts for fit in freeze.FITS)]   # G1-a: all six fits of each partition
    expected = [f"{base}/{fit}/{name}_{part}.{ext}" for fit, part in tables
                for name, ext in (("A", "parquet"), ("logits", "parquet"), ("A", "json"))]
    assert rels == expected
    assert not any("external_mimic" in r or "validation_select" in r for r in rels)
    calls = open_latents_gates(monkeypatch)
    write_s12(tmp_path, ("validation_select",))                       # a receipt never declares the set (G1-a)
    for part in parts:
        write_table(tmp_path, "full", part)                           # presence of the full tables decides it
    scope = freeze.Scope("test", {CELL: (17, 23)}, (HEAD,), (CELL,))
    every = {it.rel for it in freeze.rules_items(ctx, scope)}
    assert set(expected) <= every
    assert {f"formal/{CELL}/seed23/{f}/A_train.parquet" for f in freeze.FITS} <= every   # G1-a: full train, every seed
    assert not any(f"formal/{CELL}/seed23/" in r and ("_validation_gate." in r or "_test." in r) for r in every)
    assert calls == [("freeze_construction", p) for _seed in (17, 23) for p in fitting.LATENT_PARTITIONS]
    items = freeze.decision_input_items(ctx, CELL, 17, parts)
    assert all(it.group == "transitions" and not it.ne_allowed for it in items)
    assert [it.rel for it in freeze.decision_input_items(ctx, CELL, 17, ())] == expected[:18]


def test_complete_decision_inputs_are_bound_with_one_authority_lookup_per_slot(tmp_path, monkeypatch):
    ctx = ctx_at(tmp_path)
    parts = all_tables(tmp_path)
    gates = open_latents_gates(monkeypatch)
    seen, slots = [], []
    stub_authority(monkeypatch, seen)
    monkeypatch.setattr(freeze, "_expected_slot", lambda ctx, cell, seed, fit: slots.append(fit) or SLOT)
    items = freeze.decision_input_items(ctx, CELL, 17, parts)
    bound, _ = freeze.resolve(ctx, items, "FROZEN_RULES.json", ("transitions",))
    assert set(bound["transitions"]) == {it.rel for it in items}
    assert slots == [*(f"fold{k}" for k in range(5)), "full"] and seen == [(SLOT, "1" * 64)] * 18   # 6 + 2 x 6 A
    assert gates == [("freeze_item", "train")] * 18 + [
        ("freeze_item", p) for p in parts for _fit in freeze.FITS for _file in range(3)]


@pytest.mark.parametrize(("fit", "part", "kwargs", "message"), [
    ("full", "test", {"partition": "validation_select"}, "holds cnxt_grid/validation_select, not cnxt_grid/test"),
    ("fold2", "train", {"cell_id": "cnxt_gap"}, "holds cnxt_gap/train"),
    ("fold2", "train", {"ids": ("r0", "r0", "r1")}, "repeats a sample_id"),
    ("fold2", "train", {"fit_id": "S08-cnxt_grid-s17-f1"}, "comes from fit S08-cnxt_grid-s17-f1, not S06-"),
])
def test_a_wrong_partition_cell_id_set_or_fit_is_refused_at_the_freeze(tmp_path, monkeypatch, fit, part, kwargs,
                                                                       message):
    ctx = ctx_at(tmp_path)
    parts = all_tables(tmp_path)
    open_latents_gates(monkeypatch)
    write_table(tmp_path, fit, part, **kwargs)
    stub_authority(monkeypatch)
    with pytest.raises(freeze.FreezeError, match=message):
        freeze.resolve(ctx, freeze.decision_input_items(ctx, CELL, 17, parts), "FROZEN_RULES.json", ("transitions",))


def test_an_unfrozen_encoder_or_a_missing_or_stale_companion_is_refused_at_the_freeze(tmp_path, monkeypatch):
    ctx = ctx_at(tmp_path)
    parts = all_tables(tmp_path)
    open_latents_gates(monkeypatch)
    items = freeze.decision_input_items(ctx, CELL, 17, parts)
    stub_authority(monkeypatch)

    def unfrozen(ctx, fid, sha):
        raise freeze.FreezeError(f"{fid} is not listed in FROZEN_ENCODERS.json")

    monkeypatch.setattr(freeze, "_frozen_encoder", unfrozen)
    with pytest.raises(freeze.FreezeError, match="not listed in FROZEN_ENCODERS"):
        freeze.resolve(ctx, items, "FROZEN_RULES.json", ("transitions",))
    stub_authority(monkeypatch)
    logits = tmp_path / f"formal/{CELL}/seed17/fold3/logits_train.parquet"
    logits.unlink()
    with pytest.raises(freeze.FreezeError, match="fold3 train decision input .* is missing"):
        freeze.resolve(ctx, items, "FROZEN_RULES.json", ("transitions",))
    write_table(tmp_path, "fold3", "train")
    sidecar = tmp_path / f"formal/{CELL}/seed17/fold3/A_train.json"
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    meta["logits_sha256"] = "0" * 64                                    # a companion the sidecar no longer matches
    sidecar.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="changed after it was written"):
        freeze.resolve(ctx, items, "FROZEN_RULES.json", ("transitions",))


def test_rehashed_logits_with_an_unchanged_a_are_refused_by_the_consumer(tmp_path, monkeypatch):
    """The ruling's counterexample: ``A`` (so every reconstruction from it) unchanged, a core logit moved across its
    threshold and the sidecar's logits hash updated, so the table is self-consistent and loads; only the frozen hash
    of the logits companion and sidecar catches it."""

    from cxr_audit.extract.latents import read_latent_table

    ctx = ctx_at(tmp_path)
    stub_authority(monkeypatch)
    write_table(tmp_path, "fold0", "train")
    files = freeze.latent_files(ctx, CELL, 17, "fold0", "train")
    marker = bind(monkeypatch, tmp_path, [f.relative_to(tmp_path).as_posix() for f in files])
    before = freeze.frozen_latent_table(ctx, CELL, 17, "fold0", "train", marker)
    a_sha = sha256_file(files[0])
    write_table(tmp_path, "fold0", "train", logits=(1.0, 0.5, 2.0))       # row r0 crosses the threshold
    assert sha256_file(files[0]) == a_sha                                  # A, and so T(A), is byte-identical
    after = read_latent_table(files[0])                                    # self-consistent: the live check passes
    assert (after.A == before.A).all() and after.logits[0, 0] != before.logits[0, 0]
    with pytest.raises(freeze.FreezeError, match="logits_train.parquet changed after FROZEN_RULES"):
        freeze.frozen_latent_table(ctx, CELL, 17, "fold0", "train", marker)


def test_the_consumer_needs_all_three_files_bound_for_the_requested_fit_and_partition(tmp_path, monkeypatch):
    ctx = ctx_at(tmp_path)
    stub_authority(monkeypatch)
    for fit in ("fold0", "fold1"):
        write_table(tmp_path, fit, "train")
    files = freeze.latent_files(ctx, CELL, 17, "fold0", "train")
    a, logits, sidecar = (f.relative_to(tmp_path).as_posix() for f in files)
    cases = (([a, logits], "A_train.json is not bound"), ([a, sidecar], "logits_train.parquet is not bound"),
             ([logits, sidecar], "A_train.parquet is not bound"))
    for rels, message in cases:
        marker = bind(monkeypatch, tmp_path, rels)
        with pytest.raises(freeze.FreezeError, match=message):
            freeze.frozen_latent_table(ctx, CELL, 17, "fold0", "train", marker)
    marker = bind(monkeypatch, tmp_path, [a, logits, sidecar])
    assert freeze.frozen_latent_table(ctx, CELL, 17, "fold0", "train", marker).sample_ids == ("r0", "r1", "r2")
    with pytest.raises(freeze.FreezeError, match="fold1/A_train.parquet is not bound"):        # wrong fit
        freeze.frozen_latent_table(ctx, CELL, 17, "fold1", "train", marker)
    with pytest.raises(freeze.FreezeError, match="A_test.parquet is not bound"):              # wrong partition
        freeze.frozen_latent_table(ctx, CELL, 17, "fold0", "test", marker)


# --- F1 and F2 on a built run root: the real slot, encoder and head authority, never stubbed ----------------------

@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A synthetic S01-S10 run root of ``cnxt_grid`` at seeds 17 and 23: the marker-bound selected S06 fit fills the
    seed-17 full slot, seed 23's full slot is its S07 fit, and FROZEN_ENCODERS records every fit."""

    import shutil

    pytest.importorskip("torch")
    from cxr_audit.stageio import synthetic

    root = tmp_path_factory.mktemp("decision_inputs") / "run"
    synthetic.build_synthetic_run(root, cells=[CELL], seeds=[17, 23], seed=5)
    yield root
    shutil.rmtree(root.parent)


def built_ctx(built, monkeypatch):
    from cxr_audit.stageio import synthetic
    from cxr_audit.stageio.common import context

    monkeypatch.setenv(synthetic.ENV, "1")
    return context({"run_root": str(built)})


def frozen_ids(built):
    return json.loads((built / "FROZEN_ENCODERS.json").read_text(encoding="utf-8"))["checkpoints"]


def identify(ctx, seed, fit, part):
    return freeze._latent_table(ctx, CELL, seed, fit, part, freeze._decision_identity(ctx, CELL, seed, fit))


def test_the_authenticated_full_slots_and_frozen_heads_are_accepted(built, monkeypatch):
    from cxr_audit.stageio import selection, synthetic

    ctx = built_ctx(built, monkeypatch)
    checkpoints = frozen_ids(built)
    selected = freeze._expected_slot(ctx, CELL, 17, "full")
    assert selected == synthetic.fixture_fit_id(CELL, 17, "full") and selected.startswith("S06-")
    ordinary = freeze._expected_slot(ctx, CELL, 23, "full")
    assert ordinary == selection.formula_fit_id(CELL, 23, "full") == f"S07-{CELL}-s23"
    heads = freeze._expected_heads(ctx)
    assert heads == tuple(synthetic.HEADS)
    for seed, fid in ((17, selected), (23, ordinary)):
        write_table(built, "full", "test", seed=seed, fit_id=fid, checkpoint=checkpoints[fid], heads=heads)
        assert identify(ctx, seed, "full", "test").fit_id == fid
    fold = selection.formula_fit_id(CELL, 17, "fold2")
    write_table(built, "fold2", "train", fit_id=fold, checkpoint=checkpoints[fold], heads=heads)
    assert identify(ctx, 17, "fold2", "train").fit_id == fold


@pytest.mark.parametrize("wrong", [
    "S08-cnxt_grid-s17-f0",                                  # the cell's own frozen fold encoder
    "S07-cnxt_grid-s23",                                     # another seed's frozen full encoder
    "S07-cnxt_grid-s17",                                     # the unselected formula alias of the selection slot
])
def test_a_consistently_wrong_full_identity_is_refused_on_every_partition(built, monkeypatch, wrong):
    from cxr_audit.stageio import synthetic

    ctx = built_ctx(built, monkeypatch)
    checkpoints = frozen_ids(built)
    selected = freeze._expected_slot(ctx, CELL, 17, "full")
    for part in ("train", "test", "validation_gate"):         # the same wrong encoder everywhere: no disagreement
        write_table(built, "full", part, fit_id=wrong, checkpoint=checkpoints.get(wrong, "2" * 64),
                    heads=synthetic.HEADS)
        with pytest.raises(freeze.FreezeError, match=f"comes from fit {wrong}, not {selected}"):
            identify(ctx, 17, "full", part)


def test_the_slot_fit_with_another_frozen_checkpoint_is_refused(built, monkeypatch):
    from cxr_audit.stageio import synthetic

    ctx = built_ctx(built, monkeypatch)
    checkpoints = frozen_ids(built)
    selected = freeze._expected_slot(ctx, CELL, 17, "full")
    other = checkpoints["S08-cnxt_grid-s17-f0"]
    write_table(built, "full", "test", fit_id=selected, checkpoint=other, heads=synthetic.HEADS)
    with pytest.raises(freeze.FreezeError, match="differs from the frozen"):
        identify(ctx, 17, "full", "test")


@pytest.mark.parametrize("heads", [
    ("Y_pcgr_core",),                                        # a required head missing
    ("Y_pcgr_core", "Y_aux_effusion", "Y_aux_extra"),        # an extra head
    ("Y_pcgr_core", "Y_aux_other"),                          # a wrong head
    ("Y_aux_effusion", "Y_pcgr_core"),                       # the frozen heads reordered
])
def test_a_self_consistent_table_with_another_head_schema_is_refused(built, monkeypatch, heads):
    from cxr_audit.extract.latents import read_latent_table

    ctx = built_ctx(built, monkeypatch)
    checkpoints = frozen_ids(built)
    selected = freeze._expected_slot(ctx, CELL, 17, "full")
    path = write_table(built, "full", "test", fit_id=selected, checkpoint=checkpoints[selected], heads=heads)
    assert read_latent_table(path).heads == heads            # the loader's own agreement checks pass
    with pytest.raises(freeze.FreezeError, match="not the frozen head order"):
        identify(ctx, 17, "full", "test")


# --- C23 L3: the binding port and the S16 decision identity (authored, not run) -------------------------------------

def counted(monkeypatch):
    """Every ``bound_sha`` check and every latent-table read, in call order."""

    from cxr_audit.extract import latents

    events = []
    real_bound, real_read = freeze.bound_sha, latents.read_latent_table

    def bound_sha(ctx, path, marker):
        events.append(("bound_sha", path.relative_to(ctx.root).as_posix()))
        return real_bound(ctx, path, marker)

    def read_latent_table(path):
        events.append(("read", path.name))
        return real_read(path)

    monkeypatch.setattr(freeze, "bound_sha", bound_sha)
    monkeypatch.setattr(latents, "read_latent_table", read_latent_table)
    return events


def bound_table(tmp_path, monkeypatch, fit="fold0", part="train", **kwargs):
    stub_authority(monkeypatch)
    write_table(tmp_path, fit, part, **kwargs)
    files = freeze.latent_files(ctx_at(tmp_path), CELL, 17, fit, part)
    rels = [f.relative_to(tmp_path).as_posix() for f in files]
    return rels, bind(monkeypatch, tmp_path, rels)


def test_the_binding_port_returns_the_three_checked_digests_with_one_read(tmp_path, monkeypatch):
    import dataclasses

    ctx = ctx_at(tmp_path)
    rels, marker = bound_table(tmp_path, monkeypatch)
    events = counted(monkeypatch)
    table, binding = freeze.frozen_latent_table_with_binding(ctx, CELL, 17, "fold0", "train", marker)
    assert events == [*(("bound_sha", r) for r in rels), ("read", "A_train.parquet")]   # three checks, then one read
    digests = [sha256_file(tmp_path / r) for r in rels]                                  # independent recomputation
    assert binding == freeze.FrozenLatentBinding(
        marker=marker, cell=CELL, seed=17, fit="fold0", partition="train", a_file=rels[0], a_sha256=digests[0],
        logits_file=rels[1], logits_sha256=digests[1], sidecar_file=rels[2], sidecar_sha256=digests[2],
        digest_source="marker_entry_returned_by_bound_sha", fit_id=SLOT, checkpoint_sha256="1" * 64, heads=(HEAD,),
        atomicity="BOUND_HASH_THEN_PARSE_THEN_RAW_HASH_SEPARATE_READS")
    with pytest.raises(dataclasses.FrozenInstanceError):
        binding.a_sha256 = "0" * 64
    out = binding.to_dict()
    assert json.loads(json.dumps(out)) == out and out["heads"] == [HEAD]
    out["heads"].append("Y_extra")
    assert binding.heads == (HEAD,)
    # the same table as the ordinary consumer, whose own sequence is unchanged
    del events[:]
    ordinary = freeze.frozen_latent_table(ctx, CELL, 17, "fold0", "train", marker)
    assert events == [*(("bound_sha", r) for r in rels), ("read", "A_train.parquet")]
    assert ordinary.sample_ids == table.sample_ids == ("r0", "r1", "r2") and ordinary.heads == table.heads
    assert (ordinary.A == table.A).all() and (ordinary.logits == table.logits).all()
    assert ordinary.receipt == table.receipt and table.receipt.a_sha256 == binding.a_sha256
    assert table.receipt.logits_sha256 == binding.logits_sha256


@pytest.mark.parametrize(("case", "message"), [
    ("unbound sidecar", "A_train.json is not bound"),
    ("changed logits", "logits_train.parquet changed after FROZEN_RULES"),
    ("wrong fit", "comes from fit S08-cnxt_grid-s17-f1, not S06-"),
    ("wrong partition", "A_test.parquet is not bound"),
])
def test_the_binding_port_refuses_exactly_as_the_ordinary_consumer(tmp_path, monkeypatch, case, message):
    ctx = ctx_at(tmp_path)
    rels, marker = bound_table(tmp_path, monkeypatch)
    part = "train"
    if case == "unbound sidecar":
        marker = bind(monkeypatch, tmp_path, rels[:2])
    elif case == "changed logits":
        write_table(tmp_path, "fold0", "train", logits=(1.0, 0.5, 2.0))
    elif case == "wrong fit":
        write_table(tmp_path, "fold0", "train", fit_id="S08-cnxt_grid-s17-f1")
        marker = bind(monkeypatch, tmp_path, rels)
    else:
        part = "test"
    for consumer in (freeze.frozen_latent_table, freeze.frozen_latent_table_with_binding):
        with pytest.raises(freeze.FreezeError, match=message):
            consumer(ctx, CELL, 17, "fold0", part, marker)


TH = {"temperature": 1.0, "threshold": 0.5}


def test_the_s16_decision_identity_keeps_the_ordinary_decisions_with_one_checked_read(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    from cxr_audit.provenance.hashing import hash_ids, sha256_json
    from cxr_audit.stageio import evaluation

    ctx = ctx_at(tmp_path)
    rels, _ = bound_table(tmp_path, monkeypatch, fit="full", part="validation_gate")
    ids = ["r2", "r0"]                                                 # a reordered subset of the table's rows
    ordinary = evaluation._decisions(ctx, CELL, "validation_gate", HEAD, ids, TH)
    events = counted(monkeypatch)
    d, identity = evaluation._decisions_with_identity(ctx, CELL, "validation_gate", HEAD, ids, TH)
    assert events == [*(("bound_sha", r) for r in rels), ("read", "A_validation_gate.parquet")]
    assert np.array_equal(d, ordinary) and d.tolist() == [1, 0]        # sigmoid(2) >= 0.5 > sigmoid(-1)
    digests = [sha256_file(tmp_path / r) for r in rels]
    assert identity["schema"] == "cxr_audit.s16_decision_identity/1"
    assert {k: identity[k] for k in ("cell", "seed", "fit", "partition", "head")} == {
        "cell": CELL, "seed": 17, "fit": "full", "partition": "validation_gate", "head": HEAD}
    latent = identity["latent"]
    assert [latent["a_sha256"], latent["logits_sha256"], latent["sidecar_sha256"]] == digests
    assert [latent["a_file"], latent["logits_file"], latent["sidecar_file"]] == rels
    assert (latent["fit_id"], latent["checkpoint_sha256"], latent["heads"]) == (SLOT, "1" * 64, [HEAD])
    receipt = identity["reader_receipt"]
    assert (receipt["a_sha256"], receipt["logits_sha256"]) == tuple(digests[:2])
    assert receipt["ordered_id_sha256"] == hash_ids(["r0", "r1", "r2"]) and receipt["rows"] == 3
    assert identity["selection"] == {"n": 2, "ordered_sample_ids_sha256": hash_ids(ids), "table_rows": 3}
    assert identity["calibration"] == {"temperature": 1.0, "threshold": 0.5}
    assert identity["decisions"] == {"n": 2, "n_positive": 1, "sha256": sha256_json([1, 0]),
                                     "encoding": "sha256_json_int_list"}
    assert identity["seams"] == list(evaluation.S16_IDENTITY_SEAMS)
    assert "THRESHOLD_TO_FIT_PROVENANCE_OPEN" in identity["seams"]
    assert json.loads(json.dumps(identity)) == identity                # owned plain JSON values
    identity["latent"]["heads"].append("Y_extra")
    assert evaluation._decisions_with_identity(ctx, CELL, "validation_gate", HEAD, ids, TH)[1]["latent"]["heads"] == [
        HEAD]


def receipt_variant(monkeypatch, change):
    """The real binding port with ``change(table, binding)`` applied to its result (in-process tampering)."""

    real = freeze.frozen_latent_table_with_binding
    monkeypatch.setattr(freeze, "frozen_latent_table_with_binding", lambda *a, **k: change(*real(*a, **k)))


@pytest.mark.parametrize(("case", "message"), [
    ("no receipt", "carries no L1 reader receipt"),
    ("A digest", "receipt's a_sha256 disagrees with the frozen binding"),
    ("logits digest", "receipt's logits_sha256 disagrees with the frozen binding"),
    ("receipt fit", "receipt's fit_id disagrees with the frozen binding"),
    ("receipt checkpoint", "receipt's checkpoint_sha256 disagrees with the frozen binding"),
    ("receipt heads", "receipt's heads disagrees with the frozen binding"),
    ("receipt schema", "receipt's schema disagrees with the frozen binding"),
    ("receipt partition", "receipt's partition disagrees with the frozen binding"),
    ("table rows", "receipt's ordered_id_sha256 disagrees with the table"),
    ("table fit", "receipt's fit_id disagrees with the table"),
])
def test_the_s16_decision_identity_refuses_a_missing_or_mismatching_receipt(tmp_path, monkeypatch, case, message):
    import dataclasses

    from cxr_audit.stageio import evaluation
    from cxr_audit.stageio.contract import ContractError

    ctx = ctx_at(tmp_path)
    bound_table(tmp_path, monkeypatch, fit="full", part="validation_gate")
    r = dataclasses.replace
    changes = {
        "no receipt": lambda t, b: (r(t, receipt=None), b),
        "A digest": lambda t, b: (t, r(b, a_sha256="0" * 64)),
        "logits digest": lambda t, b: (t, r(b, logits_sha256="0" * 64)),
        "receipt fit": lambda t, b: (r(t, receipt=r(t.receipt, fit_id="S07-cnxt_grid-s17")), b),
        "receipt checkpoint": lambda t, b: (r(t, receipt=r(t.receipt, checkpoint_sha256="2" * 64)), b),
        "receipt heads": lambda t, b: (r(t, receipt=r(t.receipt, heads=("Y_aux_effusion",))), b),
        "receipt schema": lambda t, b: (r(t, receipt=r(t.receipt, schema="cxr_audit.latent_reader_receipt/0")), b),
        "receipt partition": lambda t, b: (r(t, receipt=r(t.receipt, partition="validation_select")), b),
        "table rows": lambda t, b: (r(t, sample_ids=("r0", "r2", "r1")), b),
        "table fit": lambda t, b: (r(t, fit_id="S07-cnxt_grid-s17"), b),
    }
    receipt_variant(monkeypatch, changes[case])
    with pytest.raises(ContractError, match=message):
        evaluation._decisions_with_identity(ctx, CELL, "validation_gate", HEAD, ["r0", "r1"], TH)


def test_the_s16_decision_identity_refuses_a_wrong_slot_head_or_selection(tmp_path, monkeypatch):
    from cxr_audit.stageio import evaluation
    from cxr_audit.stageio.contract import ContractError

    ctx = ctx_at(tmp_path)
    bound_table(tmp_path, monkeypatch, fit="full", part="validation_gate")
    with pytest.raises(ContractError, match="Y_aux_other is not among the frozen heads"):
        evaluation._decisions_with_identity(ctx, CELL, "validation_gate", "Y_aux_other", ["r0"], TH)
    events = counted(monkeypatch)
    with pytest.raises(ContractError, match="repeat a row"):
        evaluation._decisions_with_identity(ctx, CELL, "validation_gate", HEAD, ["r0", "r0"], TH)
    assert events == []                                                # refused before any check or read
    with pytest.raises(ContractError, match="1 row"):
        evaluation._decisions_with_identity(ctx, CELL, "validation_gate", HEAD, ["r0", "r9"], TH)
    with pytest.raises(freeze.FreezeError, match="A_test.parquet is not bound"):     # wrong partition
        evaluation._decisions_with_identity(ctx, CELL, "test", HEAD, ["r0"], TH)
    monkeypatch.setattr(freeze, "_expected_slot", lambda ctx, cell, seed, fit: "S07-cnxt_grid-s17")
    with pytest.raises(freeze.FreezeError, match="comes from fit S06-cnxt_grid-s17-lr1e-04, not S07-"):   # wrong slot
        evaluation._decisions_with_identity(ctx, CELL, "validation_gate", HEAD, ["r0"], TH)


# --- root ruling 2 of review 1611: S16's calibration bound to its producer (EV) ------------------------------------

def calibrated_root(tmp_path, monkeypatch):
    """Full-fit tables on both pooled partitions, bound by FROZEN_RULES, and an S16 bundle of the calibration ``TH``
    whose ``threshold_history`` holds the full ``validation_select`` read as S14 records it (``freeze.producer_read``
    on the real reader's table). Returns the context and the bundle."""

    from cxr_audit.extract.latents import read_latent_table

    ctx = ctx_at(tmp_path)
    stub_authority(monkeypatch)
    rels = []
    for part in ("validation_select", "validation_gate"):
        write_table(tmp_path, "full", part)
        rels += [f.relative_to(tmp_path).as_posix() for f in freeze.latent_files(ctx, CELL, 17, "full", part)]
    bind(monkeypatch, tmp_path, rels)
    a = freeze.latent_files(ctx, CELL, 17, "full", "validation_select")[0]
    read = freeze.producer_read(ctx, CELL, 17, "full", "validation_select", read_latent_table(a))
    rel = ctx.layout.thresholds(CELL, 17).relative_to(tmp_path).as_posix()
    return ctx, {"thresholds": dict(TH), "inputs": {rel: "c" * 64},
                 "threshold_history": freeze.producer_record("thresholds", [read])}


def test_the_bound_calibration_keeps_the_decisions_and_discloses_the_caller_source_seam(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    from cxr_audit.stageio import evaluation

    ctx, bundle = calibrated_root(tmp_path, monkeypatch)
    cal = evaluation._bound_calibration(ctx, CELL, HEAD, bundle)
    a, logits, sidecar = freeze.latent_files(ctx, CELL, 17, "full", "validation_select")
    assert {k: cal[k] for k in ("schema", "cell", "seed", "fit", "head", "thresholds_file", "thresholds_sha256",
                                "temperature", "threshold")} == {
        "schema": "cxr_audit.s16_calibration_source/1", "cell": CELL, "seed": 17, "fit": "full", "head": HEAD,
        "thresholds_file": f"thresholds/{CELL}/seed17/thresholds.json", "thresholds_sha256": "c" * 64,
        "temperature": 1.0, "threshold": 0.5}
    assert [cal["producer_read"][f"{k}_sha256"] for k in ("a", "logits", "sidecar")] == [
        sha256_file(f) for f in (a, logits, sidecar)]
    assert (cal["producer_read"]["fit_id"], cal["producer_read"]["heads"]) == (SLOT, [HEAD])
    ids = {"validation_select": ["r2", "r0"], "validation_gate": ["r1", "r2"]}
    for p, sel in ids.items():
        d, identity = evaluation._decisions_with_identity(ctx, CELL, p, HEAD, sel, TH, calibration=cal)
        assert np.array_equal(d, evaluation._decisions(ctx, CELL, p, HEAD, sel, TH))
        assert identity["calibration_source"] == cal and identity["calibration"] == TH
        assert identity["seams"] == list(evaluation.S16_BOUND_IDENTITY_SEAMS) == [
            "CALIBRATION_SOURCE_SUPPLIED_BY_THE_CALLER_NOT_CHECKED_HERE", "SEQUENTIAL_REOPENS_NOT_ATOMIC"]
        assert json.loads(json.dumps(identity)) == identity
    unbound = evaluation._decisions_with_identity(ctx, CELL, "validation_gate", HEAD, ["r0"], TH)[1]
    assert unbound["calibration_source"] is None and unbound["seams"] == list(evaluation.S16_IDENTITY_SEAMS)
    bhat = pd.DataFrame({"sample_id": [*ids["validation_select"], *ids["validation_gate"]],
                         "_partition": ["validation_select"] * 2 + ["validation_gate"] * 2})
    ordinary = np.concatenate([evaluation._decisions(ctx, CELL, p, HEAD, sel, TH) for p, sel in ids.items()])
    assert np.array_equal(evaluation._bound_decisions(ctx, CELL, HEAD, bhat, bundle), ordinary)


@pytest.mark.parametrize(("part", "change", "message"), [
    ("validation_select", {"threshold": 0.6}, r"\['threshold'\]"),
    ("validation_gate", {"temperature": 2.0}, r"\['temperature'\]"),
    ("validation_gate", {"cell": "cnxt_gap"}, r"\['cell'\]"),
    ("validation_gate", {"head": "Y_aux_other"}, r"\['head'\]"),
    ("validation_gate", {"schema": "x"}, "not an S16 calibration binding"),
    ("validation_gate", {"fit_id": "S08-cnxt_grid-s17-f0"}, r"producer_read\.fit_id"),
    ("validation_gate", {"checkpoint_sha256": "2" * 64}, r"producer_read\.checkpoint_sha256"),
    ("validation_gate", {"heads": [HEAD, "Y_aux_other"]}, r"producer_read\.heads"),
    ("validation_select", {"a_sha256": "0" * 64}, r"producer_read\.a_sha256"),
    ("validation_select", {"logits_sha256": "0" * 64}, r"producer_read\.logits_sha256"),
    ("validation_select", {"sidecar_sha256": "0" * 64}, r"producer_read\.sidecar_sha256"),
    ("validation_select", {"a_file": "formal/x/A_validation_select.parquet"}, r"producer_read\.a_file"),
])
def test_a_calibration_that_does_not_belong_to_the_decision_is_refused(tmp_path, monkeypatch, part, change, message):
    from cxr_audit.stageio import evaluation
    from cxr_audit.stageio.contract import ContractError

    ctx, bundle = calibrated_root(tmp_path, monkeypatch)
    cal = evaluation._bound_calibration(ctx, CELL, HEAD, bundle)
    th = {**TH, **{k: v for k, v in change.items() if k in TH}}
    read = {k: v for k, v in change.items() if k in cal["producer_read"]}
    cal = {**cal, **{k: v for k, v in change.items() if k not in TH and k not in read},
           "producer_read": {**cal["producer_read"], **read}}
    with pytest.raises(ContractError, match=message):
        evaluation._decisions_with_identity(ctx, CELL, part, HEAD, ["r0"], th, calibration=cal)


def test_on_validation_gate_only_the_fit_identity_of_the_producer_read_is_compared(tmp_path, monkeypatch):
    from cxr_audit.stageio import evaluation

    ctx, bundle = calibrated_root(tmp_path, monkeypatch)
    cal = evaluation._bound_calibration(ctx, CELL, HEAD, bundle)
    other = {**cal, "producer_read": {**cal["producer_read"], "a_sha256": "0" * 64}}   # the producer never read it
    assert evaluation._decisions_with_identity(ctx, CELL, "validation_gate", HEAD, ["r0"], TH,
                                               calibration=other)[1]["calibration_source"] == other
    moved = {**cal, "thresholds_file": "thresholds/x/seed23/thresholds.json", "thresholds_sha256": "d" * 64,
             "seed": 23, "fit": "fold0"}                    # the helper checks no source field: the seam it discloses
    identity = evaluation._decisions_with_identity(ctx, CELL, "validation_select", HEAD, ["r0"], TH,
                                                   calibration=moved)[1]
    assert identity["calibration_source"] == moved
    assert "CALIBRATION_SOURCE_SUPPLIED_BY_THE_CALLER_NOT_CHECKED_HERE" in identity["seams"]


def _no_history(b):
    b["threshold_history"] = None


def _other_producer(b):
    b["threshold_history"]["producer"] = "out_of_fold_decisions"


def _history_schema(b):
    b["threshold_history"]["schema"] = "x"


def _no_full_read(b):
    b["threshold_history"]["reads"][0]["fit"] = "fold0"


def _two_full_reads(b):
    b["threshold_history"]["reads"].append(dict(b["threshold_history"]["reads"][0]))


def _read_schema(b):
    b["threshold_history"]["reads"][0]["schema"] = "x"


def _incomplete_read(b):
    b["threshold_history"]["reads"][0].pop("checkpoint_sha256")


def _unbound_thresholds(b):
    b["inputs"] = {}


@pytest.mark.parametrize(("edit", "message"), [
    (_no_history, "no threshold producer read history"), (_other_producer, "no threshold producer read history"),
    (_history_schema, "no threshold producer read history"), (_no_full_read, "holds 0 full validation_select reads"),
    (_two_full_reads, "holds 2 full validation_select reads"),
    (_read_schema, "its full validation_select producer read is not a cxr_audit.producer_latent_read/1 record"),
    (_incomplete_read, "incomplete"), (_unbound_thresholds, "incomplete")])
def test_a_calibration_without_its_producer_read_is_refused_before_any_decision(tmp_path, monkeypatch, edit,
                                                                               message):
    from cxr_audit.stageio import evaluation
    from cxr_audit.stageio.contract import ContractError

    ctx, bundle = calibrated_root(tmp_path, monkeypatch)
    edit(bundle)
    events = counted(monkeypatch)
    with pytest.raises(ContractError, match=message):
        evaluation._bound_decisions(ctx, CELL, HEAD, None, bundle)
    assert events == []                                                # refused before any check or read


def test_the_persisted_s16_record_holds_exactly_the_identities_s16_decided_with(tmp_path, monkeypatch):
    """D3: the ``s16_decisions`` record is built from the very identities of the decisions it returns (the bound
    calibration, then one identity per pooled partition in ``POOLED`` order) and is owned plain JSON."""

    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    from cxr_audit.provenance.hashing import sha256_json
    from cxr_audit.stageio import evaluation

    ctx, bundle = calibrated_root(tmp_path, monkeypatch)
    ids = {"validation_select": ["r2", "r0"], "validation_gate": ["r1", "r2"]}
    bhat = pd.DataFrame({"sample_id": [*ids["validation_select"], *ids["validation_gate"]],
                         "_partition": ["validation_select"] * 2 + ["validation_gate"] * 2})
    d, record = evaluation._bound_decisions_with_record(ctx, CELL, HEAD, bhat, bundle)
    cal = evaluation._bound_calibration(ctx, CELL, HEAD, bundle)
    parts = [evaluation._decisions_with_identity(ctx, CELL, p, HEAD, sel, TH, calibration=cal)
             for p, sel in ids.items()]
    assert np.array_equal(d, np.concatenate([x[0] for x in parts]))
    assert np.array_equal(evaluation._bound_decisions(ctx, CELL, HEAD, bhat, bundle), d)
    assert record == {"schema": "cxr_audit.s16_certification_decisions/1", "cell": CELL, "seed": 17, "head": HEAD,
                      "consequent": "d_model", "calibration_source": cal, "partitions": [x[1] for x in parts],
                      "decisions": {"order": ["validation_select", "validation_gate"], "n": 4,
                                    "n_positive": int(d.sum()), "sha256": sha256_json([int(x) for x in d]),
                                    "encoding": "sha256_json_int_list"},
                      "labels": "NOT_USED"}
    assert [p["partition"] for p in record["partitions"]] == list(evaluation.POOLED)
    assert json.loads(json.dumps(record)) == record


def test_a_label_book_records_its_y_receipt_and_no_invented_decisions():
    from cxr_audit.stageio import evaluation

    labels = {"receipts": [{"source": "Y"}], "head": HEAD, "n_observed": 3}
    record = evaluation._label_decision_record(CELL, HEAD, labels)
    na = evaluation.S16_LABEL_CONSEQUENT_INAPPLICABLE
    assert na == "NOT_APPLICABLE_LABEL_CONSEQUENT"
    assert record == {"schema": evaluation.S16_CERTIFICATION_DECISIONS, "cell": CELL, "seed": 17, "head": HEAD,
                      "consequent": "label", "calibration_source": na, "partitions": na, "decisions": na,
                      "labels": labels}
    labels["n_observed"] = 4
    assert record["labels"]["n_observed"] == 3                         # an owned copy


# --- C23 P5/P6: the §11.8 semantic-support diagnostic at Freeze 3 (checks 1-4; check 5 gates) -------------------------

def support_root(tmp_path):
    """A frozen toy discovery rulebook (two ordinary rules and the default) with its FROZEN_RULES-bound cut records,
    and its certified rulebook and ``certification.json`` carrying the diagnostic exactly as S16 writes them, on the
    P1 boundary fixture (14 of 20 references agree: agreement exactly 0.70, so not flagged). Returns the context, the
    book, the check of checks 1-4 and the two certified paths."""

    import dataclasses

    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    from cxr_audit.semtra import production_rules as pr
    from cxr_audit.semtra import wedd
    from cxr_audit.stageio.evaluation import SEMANTIC_SUPPORT_INPUTS
    from cxr_audit.stageio.layout import write_json

    eff, size = pr.Predicate("eff", "==", "present"), pr.Predicate("size", ">", 0.05)
    records = {"eff": {"kind": "bool", "lower": 0.3, "upper": 0.7, "decoder": {"rule": "logistic", "a": 2.0, "b": 10.0},
                       "predicates": [p.to_dict() for p in wedd.level_predicates("eff")]},
               "size": {"kind": "fraction", "snapped_cuts": [0.01, 0.05],
                        "predicates": [p.to_dict() for p in wedd.bin_predicates("size", (0.01, 0.05))]}}
    specs = {"eff": {"kind": "bool", "dtype": "bool", "unit": "none"},
             "size": {"kind": "fraction", "dtype": "float64", "unit": "fraction"}}
    rules = (pr.Rule((eff,), 1, "L1"), pr.Rule((size,), 1, "L1"), pr.Rule((), 0, None, is_default=True))
    discovery = {"matched": 0, "correct": 0, "precision": None, "wilson_lb": 0.0, "wilson_ub": 1.0}
    frozen = pr.Rulebook(head=HEAD, consequent_kind="d_model", rules=rules, class_labels={0: "negative", 1: "positive"},
                         policy=pr.RulePolicy(), discovery=tuple(discovery for _ in rules), n_discovery_rows=0,
                         exclusions=())
    obs0, obs1, na = ("OBSERVED", 0.0), ("OBSERVED", 1.0), ("NOT_APPLICABLE", float("nan"))
    rows = ([("present", 0.5, r, ("OBSERVED", 0.5)) for r in [obs1] * 14 + [obs0] * 6]
            + [("absent", 0.5, obs0, ("OBSERVED", 0.5))] * 3 + [("absent", 0.0, na, na)] * 2)
    ids = [f"s{i:03d}" for i in range(len(rows))]
    data = pd.DataFrame({"eff": [r[0] for r in rows], "size": [r[1] for r in rows]})
    ref = pr.MeasuredReference(tuple(ids), ("eff", "size"), np.array([[r[2][1], r[3][1]] for r in rows], dtype=float),
                               np.array([[r[2][0], r[3][0]] for r in rows], dtype=object))
    cert = pr.certify(frozen, data, np.array([1] * 20 + [1, 1, 0] + [0, 0]))
    out = pr.semantic_support(cert, data, ids, ref, records, specs, certified_ids=ids)
    cert = dataclasses.replace(cert, certification=tuple(
        {**c, "semantic_support_by_feature": s["semantic_support_by_feature"],
         "decided_ids_sha256": s["decided_ids_sha256"]}
        for c, s in zip(cert.certification, out["rules"], strict=True)))
    features = [SimpleNamespace(name=n, **s) for n, s in specs.items()]
    ctx = SimpleNamespace(root=tmp_path, layout=Layout(tmp_path), synthetic=True,
                          registry=SimpleNamespace(sha256="5" * 64, version="toy", features=features))
    book = freeze._support_book(ctx, CELL, HEAD, None)
    book.rdir.mkdir(parents=True)
    (book.rdir / "rulebook.json").write_text(pr.render_json(frozen), encoding="utf-8", newline="\n")
    write_json(book.gdir / "cut_points.json", {"attributes": records})
    entries = {p.relative_to(tmp_path).as_posix(): sha256_file(p)
               for p in (book.rdir / "rulebook.json", book.gdir / "cut_points.json")}
    cdir = book.rdir / "certified"
    cdir.mkdir()
    (cdir / "rulebook.json").write_text(pr.render_json(cert), encoding="utf-8", newline="\n")
    inputs, recon = {"transitions/x/transition.npz": "1" * 64}, {"reconstructed/x/Bhat.parquet": "2" * 64}
    write_json(cdir / "certification.json", {
        "cell": CELL, "seed": 17, "head": HEAD, "split": "pooled_validation", "records": list(cert.certification),
        "semantic_support_inputs": {
            "schema": SEMANTIC_SUPPORT_INPUTS, "spec": pr.SEMANTIC_SUPPORT_SPEC, "cell": CELL, "seed": 17, "head": HEAD,
            "rulebook": "primary", "consequent": "d_model", "consequent_kind": "d_model", "substrate": "reconstructed",
            "population": {"n": len(ids)}, "decision_frame": {"projection": "projected", "decoder": "frozen",
                                                              "inputs": inputs},
            "decisions": {"inputs": inputs}, "registry": {"sha256": "5" * 64, "encoding": "toy", "version": "toy"},
            "sources": {"reconstruction": recon, "measured_b": {}, "allocation": {}, "labels": "NOT_USED"}}})
    check = freeze._check_semantic_support(ctx, entries, book, inputs, inputs, recon)
    return ctx, book, check, cdir / "certification.json", cdir / "rulebook.json"


def edit_json(path, edit):
    data = json.loads(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _antecedent(data, rule=0, feature="eff"):
    ants = data["records"][rule]["semantic_support_by_feature"][feature]["antecedents"]
    return ants[next(iter(ants))]


def _set(keys, value):
    def edit(data):
        target = data
        for k in keys[:-1]:
            target = target[k]
        target[keys[-1]] = value
    return edit


@pytest.mark.parametrize(("edit", "code"), [
    (lambda d: d["records"][1].pop("decided_ids_sha256"), "SEMANTIC_SUPPORT_MISSING"),
    (lambda d: d.pop("semantic_support_inputs"), "SEMANTIC_SUPPORT_MISSING"),
    (lambda d: d["records"].pop(), "SEMANTIC_SUPPORT_MISSING"),
    (_set(("records", 2, "semantic_support_by_feature"), {"eff": {}}), "SEMANTIC_SUPPORT_KEYS"),
    (_set(("records", 0, "semantic_support_by_feature", "size"), {}), "SEMANTIC_SUPPORT_KEYS"),
    (lambda d: d["records"][0]["semantic_support_by_feature"]["eff"]["antecedents"].update(extra={}),
     "SEMANTIC_SUPPORT_KEYS"),
    (_set(("records", 1, "decided_ids_sha256"), "not-a-digest"), "SEMANTIC_SUPPORT_KEYS"),
    (lambda d: _antecedent(d).update(frozen_symbol={"level": "absent"}), "SEMANTIC_SUPPORT_BINDING"),
    (lambda d: _antecedent(d)["predicate"].update(value="absent"), "SEMANTIC_SUPPORT_BINDING"),
    (_set(("records", 1, "semantic_support_by_feature", "size", "unit"), "mm"), "SEMANTIC_SUPPORT_BINDING"),
    (lambda d: _antecedent(d).update(k_agree=_antecedent(d)["k_agree"] - 1), "SEMANTIC_SUPPORT_ARITHMETIC"),
    (lambda d: _antecedent(d).update(flag_agreement_below_0_70=True), "SEMANTIC_SUPPORT_ARITHMETIC"),   # 14/20
    (lambda d: _antecedent(d).update(n_comparable=True), "SEMANTIC_SUPPORT_ARITHMETIC"),               # bool count
    (lambda d: _antecedent(d).update(agreement=0.7000001), "SEMANTIC_SUPPORT_ARITHMETIC"),
    (_set(("records", 0, "semantic_support_by_feature", "eff", "n_observed_reference"), 21),
     "SEMANTIC_SUPPORT_ARITHMETIC"),
    (_set(("semantic_support_inputs", "registry", "version"), "other"), "SEMANTIC_SUPPORT_INPUTS"),
    (_set(("semantic_support_inputs", "decisions"), None), "SEMANTIC_SUPPORT_INPUTS"),
    (_set(("semantic_support_inputs", "sources", "labels"), {"receipts": []}), "SEMANTIC_SUPPORT_INPUTS"),
    (_set(("semantic_support_inputs", "sources", "reconstruction"), {}), "SEMANTIC_SUPPORT_INPUTS"),
    (_set(("semantic_support_inputs", "rulebook"), "companion_label"), "SEMANTIC_SUPPORT_INPUTS"),
])
def test_each_changed_certification_diagnostic_is_refused_with_its_named_code(tmp_path, edit, code):
    _, _, check, cert_path, _ = support_root(tmp_path)
    check(cert_path)                                            # the record as S16 writes it passes checks 1-4
    edit_json(cert_path, edit)
    with pytest.raises(freeze.SemanticSupportFreezeError) as exc:
        check(cert_path)
    assert exc.value.code == code and str(exc.value).startswith(code)
    assert code in freeze.SEMANTIC_SUPPORT_REFUSALS and isinstance(exc.value, freeze.FreezeError)


def test_the_certified_rulebook_copy_must_be_the_plain_certification_copy(tmp_path):
    _, _, check, cert_path, rb_path = support_root(tmp_path)
    for edit in (lambda d: d["rules"][0]["certification"].update(decided_ids_sha256="0" * 64),
                 lambda d: d["rules"][0]["certification"]["semantic_support_by_feature"]["eff"].update(
                     reference_availability=0.70000001)):
        original = rb_path.read_bytes()
        edit_json(rb_path, edit)
        with pytest.raises(freeze.SemanticSupportFreezeError) as exc:
            check(cert_path)
        assert exc.value.code == "SEMANTIC_SUPPORT_COPY"
        rb_path.write_bytes(original)
    check(cert_path)


def test_a_coherent_record_with_an_altered_entry_passes_checks_1_to_4_so_only_recomputation_can_refuse_it(tmp_path):
    """The discriminating case of root 0729: both copies agree, every count, ratio, flag and binding is coherent and
    the digests are well formed, yet the decided-row and population digests are not the ones the population yields.
    Checks 1-4 accept it by construction; the e2e run shows check 5 (``SEMANTIC_SUPPORT_RECOMPUTE``) refusing it."""

    _, _, check, cert_path, rb_path = support_root(tmp_path)
    edit_json(cert_path, _set(("records", 1, "decided_ids_sha256"), "f" * 64))
    edit_json(rb_path, lambda d: d["rules"][1]["certification"].update(decided_ids_sha256="f" * 64))
    edit_json(cert_path, _set(("semantic_support_inputs", "population", "ordered_sample_ids_sha256"), "e" * 64))
    check(cert_path)


def test_the_recomputation_reapplies_the_s16_hold_and_the_certification_gate_before_any_read(tmp_path, monkeypatch):
    from cxr_audit.provenance import gating
    from cxr_audit.stageio import evaluation

    ctx, book, _, cert_path, _ = support_root(tmp_path)
    reads = []
    monkeypatch.setattr(evaluation, "_pooled", lambda *a, **k: reads.append("pooled"))
    monkeypatch.setattr(evaluation, "_measured_b", lambda *a, **k: reads.append("B"))
    with pytest.raises(gating.PartitionAccessError):            # a synthetic root without the certification markers
        freeze._recompute_semantic_support(ctx, {}, book, {})(cert_path)
    real = SimpleNamespace(**{**vars(ctx), "synthetic": False})
    gate = []
    monkeypatch.setattr(gating, "require_partition_access", lambda *a, **k: gate.append(a))
    with pytest.raises(freeze.ContractError, match=evaluation.S16_SENSITIVITY_HOLD):    # held before the gate
        freeze._recompute_semantic_support(real, {}, book, {})(cert_path)
    assert reads == [] and gate == []


def test_the_s16_decision_recomputation_reapplies_the_hold_and_the_gate_before_any_read(tmp_path, monkeypatch):
    from cxr_audit.provenance import gating
    from cxr_audit.stageio import evaluation, fitting

    ctx, book, _, cert_path, _ = support_root(tmp_path)
    reads = []
    monkeypatch.setattr(evaluation, "_pooled", lambda *a, **k: reads.append("pooled"))
    monkeypatch.setattr(evaluation, "_measured_b", lambda *a, **k: reads.append("B"))
    monkeypatch.setattr(fitting, "full_bundle", lambda *a, **k: reads.append("bundle"))
    with pytest.raises(gating.PartitionAccessError):            # a synthetic root without the certification markers
        freeze._recompute_s16_decisions(ctx, {}, book, {})(cert_path)
    real = SimpleNamespace(**{**vars(ctx), "synthetic": False})
    gate = []
    monkeypatch.setattr(gating, "require_partition_access", lambda *a, **k: gate.append(a))
    with pytest.raises(freeze.ContractError, match=evaluation.S16_SENSITIVITY_HOLD):    # held before the gate
        freeze._recompute_s16_decisions(real, {}, book, {})(cert_path)
    assert reads == [] and gate == []
    with pytest.raises(freeze.S16DecisionFreezeError) as exc:   # gates passed: no s16_decisions, refused before reads
        freeze._recompute_s16_decisions(ctx, {}, book, {})(cert_path)
    assert exc.value.code == "S16_DECISIONS_MISSING" and reads == [] and len(gate) == 2


def _cached_d4(tmp_path, monkeypatch, kind, recorded):
    """A ``certification.json`` holding ``recorded`` as ``s16_decisions`` and a per-cell cache already filled by the
    reads of check 5 (and, for ``d_model``, by an earlier book of the same head): D4 compares without any read."""

    from cxr_audit.provenance import gating
    from cxr_audit.stageio import evaluation, fitting
    from cxr_audit.stageio.layout import write_json

    ctx = ctx_at(tmp_path)
    monkeypatch.setattr(gating, "require_partition_access", lambda *a, **k: None)
    reads = []
    monkeypatch.setattr(evaluation, "_pooled", lambda *a, **k: reads.append("pooled"))
    monkeypatch.setattr(fitting, "full_bundle", lambda *a, **k: reads.append("bundle"))
    monkeypatch.setattr(fitting, "label_target_with_receipt", lambda *a, **k: reads.append("Y"))
    book = freeze._support_book(ctx, CELL, HEAD, kind)
    labels = {"receipts": [{"source": "Y", "partition": "validation_select"}], "head": HEAD, "n_observed": 2}
    d_model = {"schema": evaluation.S16_CERTIFICATION_DECISIONS, "cell": CELL, "seed": 17, "head": HEAD,
               "consequent": "d_model", "calibration_source": {"thresholds_sha256": "c" * 64},
               "partitions": [{"partition": p} for p in evaluation.POOLED],
               "decisions": {"n": 4, "n_positive": 1}, "labels": "NOT_USED"}
    cache = {CELL: (None, ["r0", "r1"], None, None, None, None), ("labels", CELL, HEAD, kind): (None, labels),
             ("s16_decisions", CELL, HEAD): d_model}
    path = book.rdir / "certified" / "certification.json"
    write_json(path, {"cell": CELL, "seed": 17, "head": HEAD,
                      "s16_decisions": recorded(evaluation._label_decision_record(CELL, HEAD, labels), d_model)})
    return lambda: freeze._recompute_s16_decisions(ctx, {}, book, cache)(path), reads


@pytest.mark.parametrize(("kind", "recorded", "code"), [
    ("companion_label", lambda label, d: label, None),
    ("measured_b_oracle_d_model", lambda label, d: d, None),
    (None, lambda label, d: d, None),
    ("companion_label", lambda label, d: {**label, "labels": {**label["labels"], "n_observed": 3}},
     "S16_DECISIONS_RECOMPUTE"),                                                   # not the genuine Y receipt
    ("companion_label", lambda label, d: {**label, "decisions": d["decisions"]}, "S16_DECISIONS_RECOMPUTE"),
    ("companion_label", lambda label, d: d, "S16_DECISIONS_MISSING"),              # encoder decisions for a label book
    (None, lambda label, d: {**d, "calibration_source": {"thresholds_sha256": "e" * 64}}, "S16_DECISIONS_RECOMPUTE"),
    (None, lambda label, d: {**d, "head": "Y_aux_effusion"}, "S16_DECISIONS_MISSING"),
    (None, lambda label, d: {**d, "seed": 17.0}, "S16_DECISIONS_RECOMPUTE"),
    (None, lambda label, d: {**d, "decisions": {**d["decisions"], "n": 4.0}}, "S16_DECISIONS_RECOMPUTE"),
    (None, lambda label, d: {**d, "decisions": {**d["decisions"], "n_positive": True}}, "S16_DECISIONS_RECOMPUTE"),
])
def test_d4_compares_the_recorded_identities_with_the_cached_rederivation(tmp_path, monkeypatch, kind, recorded,
                                                                         code):
    check, reads = _cached_d4(tmp_path, monkeypatch, kind, recorded)
    if code is None:
        check()
    else:
        with pytest.raises(freeze.S16DecisionFreezeError) as exc:
            check()
        assert exc.value.code == code and isinstance(exc.value, freeze.FreezeError)
    assert reads == []                                          # one per-cell cache: nothing is read again
    assert len(set(freeze.S16_DECISION_REFUSALS)) == len(freeze.S16_DECISION_REFUSALS) == 3
    assert not set(freeze.S16_DECISION_REFUSALS) & set(freeze.SEMANTIC_SUPPORT_REFUSALS)


def test_every_certification_receipt_carries_the_deep_recomputation_and_nothing_is_read_to_build_it(tmp_path):
    ctx = ctx_at(tmp_path)
    scope = freeze.Scope("test", {CELL: (17, 23)}, (HEAD,), (CELL,))
    items = freeze.bundle_items(ctx, scope, {})
    deep = [it.rel for it in items if it.deep is not None]
    assert deep and all(r.endswith("/certified/certification.json") for r in deep)
    assert {it.rel for it in items if it.rel.endswith("/certified/certification.json")} == set(deep)
    assert not any("/seed23/" in r for r in deep)                 # stability rebuilds are never certified (§11.7)
    assert len(set(freeze.SEMANTIC_SUPPORT_REFUSALS)) == len(freeze.SEMANTIC_SUPPORT_REFUSALS) == 7


# --- G1-a: the planned partitions, the presence predicate and the S12 receipt cross-check (allocation 1939) ----------

def test_the_planned_latent_partitions_come_from_configuration_only(tmp_path):
    from cxr_audit.stageio import fitting

    ctx = ctx_at(tmp_path)
    assert freeze.planned_latent_partitions(ctx, CELL) == tuple(fitting.LATENT_PARTITIONS)   # a factorial cell: all
    # the reference cell of study_v4.yaml: partitions_evaluated [pooled_validation, test] (pooled = select U gate)
    assert freeze.planned_latent_partitions(ctx, "rn50_gap_v3ref") == ("validation_select", "validation_gate", "test")
    Layout(tmp_path).latent("rn50_gap_v3ref", 17, "full", "external_rsna").parent.mkdir(parents=True)
    Layout(tmp_path).latent("rn50_gap_v3ref", 17, "full", "external_rsna").write_bytes(b"x")
    assert freeze.planned_latent_partitions(ctx, "rn50_gap_v3ref") == ("validation_select", "validation_gate", "test")
    assert freeze.unplanned_latent_partitions(ctx, "rn50_gap_v3ref", 17) == ("external_rsna",)   # detected, not added
    assert freeze.unplanned_latent_partitions(ctx, CELL, 17) == ()


def test_presence_detects_a_regular_file_and_refuses_anything_else(tmp_path):
    path = Layout(tmp_path).latent(CELL, 17, "full", "test")
    assert freeze.latent_present(path) is False
    path.mkdir(parents=True)                                           # a directory where a table belongs
    with pytest.raises(freeze.FreezeError, match="not a regular file"):
        freeze.latent_present(path)
    path.rmdir()
    write_table(tmp_path, "full", "test")
    assert freeze.latent_present(path) is True


def test_an_unknown_gate_boundary_is_refused_before_any_marker_is_read(tmp_path):
    with pytest.raises(ValueError, match="unknown latents gate boundary"):
        freeze.latents_gate(ctx_at(tmp_path), "train", "anywhere")
    assert freeze.latents_gate(ctx_at(tmp_path), "train", "freeze_item") == ()      # train needs no marker


def s12_receipt(root, declared):
    """An S12 receipt whose transitions and mapper files are this cell's; ``declared`` is its reconstructed set."""

    L = Layout(root)
    path = write_s12(root, ())
    path.write_text(json.dumps({
        "stage": "S12", "cell": CELL, "seed": 17,
        "files": {f: L.transition(CELL, 17, f).relative_to(root).as_posix() for f in freeze.FITS},
        "mapper_files": {f: L.transition(CELL, 17, f).relative_to(root).as_posix() for f in freeze.MAPPER_FITS},
        "reconstructed_partitions": {p: 3 for p in declared}}), encoding="utf-8")
    return path


def test_the_s12_receipt_cannot_declare_a_present_planned_partition_away(tmp_path, monkeypatch):
    from cxr_audit.stageio import fitting

    ctx = ctx_at(tmp_path)
    calls = open_latents_gates(monkeypatch)
    monkeypatch.setattr(freeze, "_check_decoders_s12", lambda ctx, r: None)   # the decoder checks are tested elsewhere
    for part in ("validation_select", "test"):
        write_table(tmp_path, "full", part)
    check = freeze._check_s12(ctx, CELL, 17)
    check(s12_receipt(tmp_path, ("validation_select", "test")))       # exactly the re-derived set
    assert calls == [("freeze_s12_check", p) for p in fitting.LATENT_PARTITIONS]     # a fresh gate per probe
    for declared in (("validation_select",), ("validation_select", "validation_gate", "test"), ()):
        with pytest.raises(freeze.FreezeError, match="a receipt cannot declare a read away"):
            check(s12_receipt(tmp_path, declared))


@pytest.mark.parametrize("builder", ["decision", "threshold"])
def test_a_denied_table_gate_prevents_all_three_inventory_payload_reads(tmp_path, monkeypatch, builder):
    from cxr_audit.provenance.gating import PartitionAccessError

    ctx, part = ctx_at(tmp_path), "validation_select"
    paths = freeze.latent_files(ctx, CELL, 17, "full", part)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic gate sentinel, never parsed")
    rels = {p.relative_to(tmp_path).as_posix() for p in paths}
    items = (freeze.decision_input_items(ctx, CELL, 17, (part,)) if builder == "decision"
             else freeze.threshold_input_items(ctx, CELL, 17))
    items = [it for it in items if it.rel in rels]
    assert len(items) == 3
    gates, reads = [], []

    def refuse(ctx, partition, boundary):
        gates.append((boundary, partition))
        raise PartitionAccessError("injected denied latent triple")

    def forbidden(*args, **kwargs):
        reads.append(True)
        raise AssertionError("a denied item reached a payload parse or digest")

    monkeypatch.setattr(freeze, "latents_gate", refuse)
    monkeypatch.setattr(freeze, "_latent_table", forbidden)
    monkeypatch.setattr(freeze, "_sha", forbidden)
    with pytest.raises(freeze.FreezeError, match="injected denied latent triple"):
        freeze.resolve(ctx, items, "FROZEN_RULES.json", ("transitions",))
    assert gates == [("freeze_item", part)] * 3 and reads == []


def test_every_gate_boundary_uses_the_latents_purpose_without_a_permission_memo(tmp_path, monkeypatch):
    from cxr_audit.provenance import gating

    ctx, calls = ctx_at(tmp_path), []

    def required(partition, root, *, purpose):
        calls.append((partition, root, purpose))
        return ()

    monkeypatch.setattr(gating, "require_partition_access", required)
    for boundary in freeze.LATENTS_GATE_BOUNDARIES:
        assert freeze.latents_gate(ctx, "validation_gate", boundary) == ()
    assert calls == [("validation_gate", tmp_path, "latents")] * len(freeze.LATENTS_GATE_BOUNDARIES)
