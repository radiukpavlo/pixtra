"""The §11.7 stability producers and their freeze checks (``cxr_audit.stageio.stability``; Codex review of 435d1c6,
finding 2): the seed comparison is recomputed from the bound rulebooks, and the refit-bootstrap statistics are
recomputed from the stored replicate rules, so malformed values, stale hashes, absent summaries and partial or
duplicate replicate inventories are refused. Toy rulebooks and synthetic entries only; the producers run end to end on
the synthetic fixture in ``test_stageio_e2e.py``."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cxr_audit.semtra import production_rules as pr
from cxr_audit.stageio import freeze, stability
from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.layout import Layout, write_json

P, R = pr.Predicate, pr.Rule
CELL = "cnxt_grid"


def toy(seed: int):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, 300)
    y = (x > 0.5).astype(int)
    flip = rng.choice(300, 30, replace=False)
    y[flip] = 1 - y[flip]
    return pd.DataFrame({"x": x}), y


def book(seed: int, cut: float = 0.5):
    data, y = toy(seed)
    cands = [R((P("x", ">", cut),), 1, "L1"), R((P("x", "<=", cut),), 0, "L2")]
    return pr.learn_rulebook(cands, data, y, head="Y_pcgr_core", exclusions=())


def run_root(tmp_path, seeds=(17, 23, 42)):
    ctx = SimpleNamespace(root=tmp_path, layout=Layout(tmp_path), synthetic=True)
    for s in seeds:
        path = stability._core_rulebook_path(ctx, CELL, s)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(pr.render_json(book(s, 0.5 if s != 42 else 0.3)), encoding="utf-8", newline="\n")
    return ctx


def seed_item(ctx, seeds=(23, 42)):
    scope = freeze.Scope("test", {CELL: (17, *seeds)}, ("Y_pcgr_core",), (CELL,))
    return [it for it in freeze.stability_items(ctx, scope) if it.rel.endswith(stability.SEED_STABILITY)]


def resolve(ctx, items):
    return freeze.resolve(ctx, items, "FROZEN_RULES.json", ("rulebooks",))


def test_the_seed_comparison_measures_jaccard_rule_count_and_ladder_against_seed_17(tmp_path):
    ctx = run_root(tmp_path)
    rec = stability.compare_seeds(ctx, CELL, [23, 42])
    assert rec["reference_seed"] == 17 and rec["seeds"] == [23, 42] and set(rec["comparisons"]) == {"23", "42"}
    same, moved = rec["comparisons"]["23"], rec["comparisons"]["42"]
    assert same["jaccard_exact"] == 1.0 and same["status"] == "OK"         # the same rules at the same cut
    assert moved["jaccard_exact"] == 0.0 < moved["jaccard_relaxed"]       # another cut: overlapping intervals only
    assert same["n_rules"] == sum(same["ladder_levels"].values()) and set(same["ladder_levels"]) == {"L1", "L2", "L3"}
    assert same["rulebook_sha256"] == freeze._sha(stability._core_rulebook_path(ctx, CELL, 23))
    with pytest.raises(ContractError, match="seed101"):
        stability.compare_seeds(ctx, CELL, [101])                         # a stability rebuild that was never run


@pytest.mark.parametrize("edit, message", [
    (lambda r: r["comparisons"]["23"].update(jaccard_exact=None), "Jaccard"),             # OK without a value
    (lambda r: r["comparisons"]["23"].update(jaccard_relaxed="not computed"), "Jaccard"),
    (lambda r: r["comparisons"]["23"].update(jaccard_exact=1.5, jaccard_relaxed=1.5), "Jaccard"),
    (lambda r: r["comparisons"]["42"].update(jaccard_exact=1.0, jaccard_relaxed=0.5), "Jaccard"),   # exact > relaxed
    (lambda r: r["comparisons"]["23"].update(n_rules=-1), "rule count"),
    (lambda r: r["comparisons"]["23"].update(ladder_levels={}), "ladder composition"),
    (lambda r: r["comparisons"]["23"].update(rulebook_sha256="0" * 63), "bound by its hash"),
    (lambda r: r["comparisons"]["23"].update(status="NE", jaccard_exact=None, jaccard_relaxed=None, reason=""),
     "reasoned NE"),
    (lambda r: r["comparisons"].pop("42"), "seed stability compares"),                    # a seed left out
    (lambda r: r["comparisons"].update({"x": {}}), "seed stability compares"),
    (lambda r: r["comparisons"]["42"].update(jaccard_exact=0.0, jaccard_relaxed=0.123), "recomputation"),
    (lambda r: r.pop("summary"), "recomputation"),                                         # an absent summary
    (lambda r: r.update(analysis="other"), "seed-stability record"),
    (lambda r: r.update(cell="cnxt_gap"), "cell"),
])
def test_a_malformed_or_edited_seed_comparison_is_refused(tmp_path, edit, message):
    ctx = run_root(tmp_path)
    item = seed_item(ctx)
    with pytest.raises(freeze.FreezeError, match="seed-stability comparison has not been run"):
        resolve(ctx, item)
    rec = stability.normalized(stability.compare_seeds(ctx, CELL, [23, 42]))
    path = write_json(tmp_path / item[0].rel, rec)
    assert len(resolve(ctx, item)[0]["rulebooks"]) == 1                  # the producer's record binds
    edit(rec)
    path.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match=message):
        resolve(ctx, item)


def test_a_comparison_of_a_changed_rulebook_is_stale(tmp_path):
    ctx = run_root(tmp_path)
    item = seed_item(ctx)
    write_json(tmp_path / item[0].rel, stability.compare_seeds(ctx, CELL, [23, 42]))
    for seed, message in ((23, "seed 23: its rulebook changed"), (17, "seed-17 rulebook changed")):
        path = stability._core_rulebook_path(ctx, CELL, seed)
        original = path.read_bytes()
        path.write_text(pr.render_json(book(seed, 0.4)), encoding="utf-8", newline="\n")
        try:
            with pytest.raises(freeze.FreezeError, match=message):
                resolve(ctx, item)
        finally:
            path.write_bytes(original)
    assert resolve(ctx, item)


# --- refit bootstrap: statistics from the stored replicate rules --------------------------------------------------

def entry(b, rules=None, *, status="OK", error=None):
    e = {"replicate": b, "status": status, "n_patients": 10, "n_rows": 12, "n_anchors": 10}
    return {**e, "error": error} if status == "FAILED" else {**e, "rules": rules}


def test_bootstrap_statistics_come_from_the_stored_replicate_rules():
    final = book(17)
    same, other = stability.rule_records(final), stability.rule_records(book(17, 0.3))
    entries = [entry(0, same), entry(1, same), entry(2, other), entry(3, status="FAILED", error="ValueError: x")]
    stats = stability.summarize(final, entries, 4)
    assert stats["n_valid"] == 3 and stats["n_failed"] == 1 and stats["status"] == "NE"   # 3 of 4 < 95 %
    assert "only 3 of 4" in stats["reason"]
    assert stats["jaccard_to_final"]["exact"]["n"] == 3
    assert stats["jaccard_to_final"]["exact"]["mean"] == pytest.approx(2 / 3)
    assert [r["n_exact"] for r in stats["rules"]] == [2] * (len(final.rules) - 1)
    positive = next(r for r in stats["rules"] if r["consequent"] == 1)
    assert positive["n_relaxed"] == 3 and positive["recurrence_relaxed"] == 1.0   # the moved cut still overlaps
    assert [e["replicate"] for e in stats["per_replicate"]] == [0, 1, 2, 3]
    assert stability.summarize(final, entries[:3] + [entry(3, same)], 4)["status"] == "OK"
    assert stats == stability.summarize(final, [stability._raw(e) for e in stats["per_replicate"]], 4)


@pytest.mark.parametrize("entries, message", [
    (lambda s: [entry(0, s), entry(1, s)], "exactly one entry per replicate"),                      # partial
    (lambda s: [entry(0, s), entry(1, s), entry(1, s)], "exactly one entry per replicate"),         # duplicate
    (lambda s: [entry(0, s), entry(1, s), entry(True, s)], "exactly one entry per replicate"),      # not an id
    (lambda s: [entry(0, s), entry(1, s), entry(2, status="FAILED", error=" ")], "OK with its rules"),
    (lambda s: [entry(0, s), entry(1, s), entry(2, status="UNKNOWN")], "OK with its rules"),
    (lambda s: [entry(0, s), entry(1, s), entry(2, [])], "default rule"),                           # no rules
    (lambda s: [entry(0, s), entry(1, s), entry(2, s[:-1])], "default rule"),                       # no default
])
def test_an_incomplete_or_malformed_replicate_inventory_is_refused(entries, message):
    final = book(17)
    with pytest.raises(ContractError, match=message):
        stability.summarize(final, entries(stability.rule_records(final)), 3)


def test_the_audit_replicate_follows_the_fingerprint():
    fp = stability.fingerprint_of({"a": "1"}, 200, 20260906, ["x"])
    assert stability.audit_replicate(fp, 200) == int(fp[:12], 16) % 200
    assert fp != stability.fingerprint_of({"a": "2"}, 200, 20260906, ["x"])
    assert fp != stability.fingerprint_of({"a": "1"}, 100, 20260906, ["x"])


# --- Codex review of e766f86, finding 3: stale, invalid and partial attempts survive byte for byte --------------------
# A two-replicate storage unit with the heavy refit kernels stubbed (as Codex's probe): never a freeze or a reduction of
# the 200 required replicates.

def cheap_bootstrap(monkeypatch, ctx, version="1"):
    from cxr_audit.eval.bootstrap import SEED

    path = stability._core_rulebook_path(ctx, CELL, 17)
    bound = {path.relative_to(ctx.root).as_posix(): "1" * 64, "synthetic_input.txt": version * 64}
    inp = SimpleNamespace(n=2, specs=(), anchors=np.array([True, True]),
                          patients=np.array(["synthetic-a", "synthetic-b"]))
    monkeypatch.setattr(stability, "bootstrap_inputs", lambda ctx, cell: bound)
    monkeypatch.setattr(stability, "refit_inputs", lambda ctx, cell, *a, **k: inp)
    monkeypatch.setattr(stability, "refit_rulebook", lambda inp, idx: book(17))
    return stability.fingerprint_of(bound, 2, SEED, [])


def tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_a_stale_attempt_keeps_its_bytes_and_a_new_attempt_gets_its_own_directory(tmp_path, monkeypatch):
    ctx = run_root(tmp_path, seeds=(17,))
    rdir = stability._core_rulebook_path(ctx, CELL, 17).parent
    legacy = rdir / stability.PARTS / "rep-0000.json"                  # Codex's probe: a flat part of other inputs
    legacy.parent.mkdir(parents=True)
    write_json(legacy, {"replicate": 0, "fingerprint": "f" * 64, "status": "OK",
                        "rules": stability.rule_records(book(17))})
    first_fp = cheap_bootstrap(monkeypatch, ctx, "1")
    assert stability.refit_bootstrap(ctx, replicates=2)["reused_parts"] == 0
    before = tree(rdir)
    assert {f"{stability.PARTS}/{first_fp}/rep-0000.json", f"{stability.PARTS}/{first_fp}/rep-0001.json"} <= set(before)
    second_fp = cheap_bootstrap(monkeypatch, ctx, "2")                 # the inputs changed
    stability.refit_bootstrap(ctx, replicates=2)
    after = tree(rdir)
    kept = {k: v for k, v in before.items() if k != stability.REFIT_BOOTSTRAP}
    assert all(after[k] == v for k, v in kept.items())               # the old attempt and the flat part, untouched
    assert f"{stability.PARTS}/{second_fp}/rep-0001.json" in after
    superseded = [k for k in after if k.startswith(f"{stability.PARTS}/{stability.SUPERSEDED}/")]
    assert [after[k] for k in superseded] == [before[stability.REFIT_BOOTSTRAP]]   # the old summary, byte for byte
    assert json.loads(after[stability.REFIT_BOOTSTRAP])["fingerprint"] == second_fp
    again = stability.refit_bootstrap(ctx, replicates=2)               # a rerun reuses its own verified parts
    assert again["reused_parts"] == 2 and tree(rdir)[f"{stability.PARTS}/{second_fp}/rep-0000.json"] == \
        after[f"{stability.PARTS}/{second_fp}/rep-0000.json"]


@pytest.mark.parametrize("damage", [
    lambda d, fp: write_json(d / "rep-0001.json", {**json.loads((d / "rep-0001.json").read_text("utf-8")),
                                                   "fingerprint": "0" * 64}),           # a part of other inputs
    lambda d, fp: (d / "rep-0001.json").write_bytes((d / "rep-0001.json").read_bytes()[:40]),   # truncated
    lambda d, fp: write_json(d / "rep-0001.json", {**json.loads((d / "rep-0001.json").read_text("utf-8")),
                                                   "replicate": 0}),                    # index differs from its name
    lambda d, fp: write_json(d / "rep-0001.json", {**json.loads((d / "rep-0001.json").read_text("utf-8")),
                                                   "rules": []}),                       # OK without rules
    lambda d, fp: write_json(d / "rep-0002.json", json.loads((d / "rep-0001.json").read_text("utf-8"))),  # out of range
    lambda d, fp: (d / "notes.txt").write_text("foreign", encoding="utf-8"),           # an unknown file
    lambda d, fp: write_json(d / "rep-0001.json", {**json.loads((d / "rep-0001.json").read_text("utf-8")),
                                                   "rules": [{}]}),                     # Codex 4ce663c: [{}]
    lambda d, fp: write_json(d / "rep-0001.json", {**json.loads((d / "rep-0001.json").read_text("utf-8")),
                                                   "replicate": 1.0}),                  # a float index
    lambda d, fp: write_json(d / "rep-0001.json", {**json.loads((d / "rep-0001.json").read_text("utf-8")),
                                                   "replicate": True}),                 # a Boolean index
    lambda d, fp: write_json(d / "rep-0001.json", {**json.loads((d / "rep-0001.json").read_text("utf-8")),
                                                   "n_rows": -1}),                      # a negative count
    lambda d, fp: write_json(d / "rep-0001.json", {k: v for k, v in json.loads(
        (d / "rep-0001.json").read_text("utf-8")).items() if k != "n_anchors"}),       # a missing count
    lambda d, fp: _rewrite(d, lambda p: {**p, "rules": p["rules"][::-1]}),            # default rule not last
    lambda d, fp: _rewrite(d, lambda p: {**p, "rules": [{**r, "consequent": str(r["consequent"])}
                                                        for r in p["rules"]]}),          # a string consequent
    lambda d, fp: write_json(d / "rep-0001.json", {**json.loads((d / "rep-0001.json").read_text("utf-8")),
                                                   "status": "FAILED", "error": ""}),   # FAILED without its error
])
def test_an_invalid_or_partial_part_of_the_attempt_stops_the_rerun_and_survives(tmp_path, monkeypatch, damage):
    ctx = run_root(tmp_path, seeds=(17,))
    rdir = stability._core_rulebook_path(ctx, CELL, 17).parent
    fp = cheap_bootstrap(monkeypatch, ctx)
    stability.refit_bootstrap(ctx, replicates=2)
    attempt = rdir / stability.PARTS / fp
    (attempt / "rep-0000.json").unlink()                               # one replicate left to refit
    damage(attempt, fp)
    (attempt / ".rep-0000.json.0123.partial").write_bytes(b'{"replicate": 0, "trunc')   # an interrupted write
    before = tree(rdir)
    with pytest.raises(ContractError, match="is not a verified replicate part of this refit bootstrap attempt"):
        stability.refit_bootstrap(ctx, replicates=2)
    assert tree(rdir) == before                                        # nothing written, nothing overwritten


def test_a_write_interrupted_by_a_power_cut_is_resumed(tmp_path, monkeypatch):
    ctx = run_root(tmp_path, seeds=(17,))
    rdir = stability._core_rulebook_path(ctx, CELL, 17).parent
    fp = cheap_bootstrap(monkeypatch, ctx)
    first = stability.refit_bootstrap(ctx, replicates=2)
    attempt = rdir / stability.PARTS / fp
    kept = (attempt / "rep-0000.json").read_bytes()
    partial = (attempt / "rep-0001.json").read_bytes()[:506]            # Codex 4ce663c: a 506-byte partial write
    (attempt / "rep-0001.json").unlink()
    (attempt / "rep-0001.json.tmp").write_bytes(partial)
    (attempt / ".rep-0001.json.4567.partial").write_bytes(partial)
    again = stability.refit_bootstrap(ctx, replicates=2)
    assert again["reused_parts"] == 1 and (attempt / "rep-0000.json").read_bytes() == kept
    assert {**again, "reused_parts": 0} == first
    # the interrupted bytes survive the successful resume exactly, beside the newly published part
    assert (attempt / "rep-0001.json.tmp").read_bytes() == partial
    assert (attempt / ".rep-0001.json.4567.partial").read_bytes() == partial
    assert stability.check_entry(json.loads((attempt / "rep-0001.json").read_text("utf-8")), 2) is not None
    assert not [p for p in rdir.rglob("*.partial") if p.name != ".rep-0001.json.4567.partial"]   # none of ours left


def _rewrite(attempt, change):
    """Rewrite ``rep-0001.json`` of an attempt directory through ``change`` (a damage case above)."""

    path = attempt / "rep-0001.json"
    write_json(path, change(json.loads(path.read_text(encoding="utf-8"))))
