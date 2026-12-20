"""Synthetic controls for the ISIC case-figure selection (PI FINAL 1655 item 15; isic2017.case_figure and
scripts/case_licence_table.py): the pinned rule, the salted order with its tie rule, the TP/FN/FP/TN strata, the
outcome-blind licence table (every id, in order, with its evidence; the A.8 query code), its validator, the
selection (first eligible; unreachable first -> no image; empty; no substitution) and its validator, and the
create-only writes. No ISIC data and no real network. Exploratory, post hoc."""
from __future__ import annotations

import copy
import hashlib
import json
import socket
import sys
import urllib.request
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
for _p in (str(ISIC), str(ISIC / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import case_licence_table as CLT
import numpy as np
import pytest
import yaml
from isic2017 import case_figure as CF
from isic2017 import figure_select as FS

CFG_PATH = ISIC / "configs" / "isic2017.yaml"
BASE = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
P3 = BASE["data"]["files"]["train"]["part3"]["name"]
SALT = "isic2017-case-figure|" + "ab" * 16 + "|"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a real network call in a test")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)


def iid(k: int) -> str:
    return f"ISIC_{k:07d}"


def rule(salt: str = SALT) -> dict:
    return {"schema": CF.RULE_SCHEMA, "cell": {"cell": "cnxt_grid", "seed": 1},
            "decision": {"stratum_order": list(CF.STRATA)}, "order": {"salt": salt},
            "selection": {"per_stratum": 1}}


def rule_file(tmp_path: Path, r: dict | None = None) -> tuple[Path, str]:
    p = tmp_path / "CASE_FIGURE_RULE.json"
    data = CF.record_bytes(r or rule())
    p.write_bytes(data)
    return p, hashlib.sha256(data).hexdigest()


def by_hash(ids, salt=SALT):
    return sorted(ids, key=lambda i: (hashlib.sha256((salt + i).encode("utf-8")).hexdigest(), i))


class Stub:
    """A JSON image record per id; ``over`` maps id -> dict(lic=, att=) or a FetchResult."""

    def __init__(self, over=None):
        self.over, self.calls = over or {}, []

    def __call__(self, url, *, user_agent, timeout):
        self.calls.append(url)
        i = url.rstrip("/").rsplit("/", 1)[-1]
        o = self.over.get(i, {})
        if isinstance(o, FS.FetchResult):
            return o
        rec = {"isic_id": i, "copyright_license": o.get("lic", "CC-BY"), "attribution": o.get("att", "Contributor")}
        return FS.FetchResult(200, json.dumps(rec).encode("utf-8"), "application/json")


def table_for(ids, over=None, r=None, sha="0" * 64):
    r = r or rule()
    q = FS._Querier(CF.URL_TEMPLATE, Stub(over), 0.0, lambda s: None, lambda: 0.0, lambda: "2026-11-20T00:00:00Z",
                    None)
    return CF.build_table(ids, r, sha, q.query, FS.assess, lambda: "2026-11-20T00:00:01Z")


IDS = [iid(k) for k in range(40)]


# ------------------------------------------------------------------------------------------------- the rule
def test_rule_pin_and_shape(tmp_path):
    p, sha = rule_file(tmp_path)
    r, got = CF.load_rule(p, sha)
    assert got == sha and CF.salt_of(r) == SALT
    with pytest.raises(CF.CaseFigureError, match="differs from the pin"):
        CF.load_rule(p, "f" * 64)
    for bad in ({"cell": {"cell": "rn50_grid", "seed": 1}}, {"cell": {"cell": "cnxt_grid", "seed": 2}},
                {"decision": {"stratum_order": ["TN", "FP", "FN", "TP"]}}, {"order": {"salt": "x"}},
                {"selection": {"per_stratum": 2}}, {"schema": "other"}):
        with pytest.raises(CF.CaseFigureError):
            CF.check_rule({**rule(), **bad})


def test_the_real_rule_record_passes_the_checks_when_present():
    p = Path("__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/evidence/20261120-151243Z_ISIC_CASE_FIGURE_SELECTION_RULE/"
             "CASE_FIGURE_RULE.json")
    if not p.is_file():
        pytest.skip("the rule record is not on this machine")
    r, _ = CF.load_rule(p, "7ef5dbc5546dd290fe025ee743fe0749ea151234754255b6ae95971d3b4723bd")
    assert CF.SALT.fullmatch(CF.salt_of(r))


# ------------------------------------------------------------------------------------------ order and strata
def test_salted_order_and_ties(monkeypatch):
    assert CF.salted_order(IDS, SALT) == by_hash(IDS)
    assert CF.salted_order(IDS, SALT) != CF.salted_order(IDS, "isic2017-case-figure|" + "cd" * 16 + "|")
    monkeypatch.setattr(CF, "order_key", lambda salt, i: ("same", i))
    assert CF.salted_order([iid(5), iid(2), iid(9)], SALT) == [iid(2), iid(5), iid(9)]
    with pytest.raises(CF.CaseFigureError, match="duplicated"):
        CF.salted_order([iid(1), iid(1)], SALT)
    with pytest.raises(CF.CaseFigureError, match="malformed"):
        CF.salted_order(["ISIC_1"], SALT)


def test_stratify_maps_truth_and_decision_and_refuses_gaps():
    ids = [iid(k) for k in range(6)]
    t = np.array([1, 1, 0, 0, 1.0, 0])
    d = np.array([1, 0, 1, 0, 1, 0])
    s = CF.stratify(ids, t, d)
    assert s == {"TP": [iid(0), iid(4)], "FN": [iid(1)], "FP": [iid(2)], "TN": [iid(3), iid(5)]}
    for bad_d in (np.array([1, 0, 1, 0, -1, 0]), np.array([1, 0, 1, 0, np.nan, 0])):
        with pytest.raises(CF.CaseFigureError, match="0/1"):
            CF.stratify(ids, t, bad_d)
    with pytest.raises(CF.CaseFigureError, match="aligned"):
        CF.stratify(ids[:5], t, d)


# ---------------------------------------------------------------------------------------- the licence table
def test_table_covers_every_id_in_order_and_validates():
    over = {IDS[3]: {"lic": "CC-BY-NC"}, IDS[4]: {"att": ""}, IDS[5]: FS.FetchResult(503, b"busy"),
            IDS[6]: FS.FetchResult(200, b"<html>", "text/html"), IDS[7]: {"lic": "CC-0"}}
    t = table_for(IDS, over)
    assert [e["isic_id"] for e in t["entries"]] == by_hash(IDS)
    out = {e["isic_id"]: e["outcome"] for e in t["entries"]}
    assert out[IDS[3]] == out[IDS[4]] == "skipped"
    assert out[IDS[5]] == out[IDS[6]] == "unreachable"
    assert out[IDS[7]] == "eligible" and t["counts"] == {"eligible": 36, "skipped": 2, "unreachable": 2}
    by_id = CF.validate_table(t, rule(), "0" * 64, IDS)
    assert set(by_id) == set(IDS)


@pytest.mark.parametrize("tamper", ["outcome", "order", "rule", "missing", "count", "url", "extra_key"])
def test_table_tampering_is_refused(tamper):
    t = table_for(IDS, {IDS[3]: {"lic": "CC-BY-NC"}})
    bad = copy.deepcopy(t)
    if tamper == "outcome":
        e = next(e for e in bad["entries"] if e["isic_id"] == IDS[3])
        e["outcome"] = "eligible"
    elif tamper == "order":
        bad["entries"][0], bad["entries"][1] = bad["entries"][1], bad["entries"][0]
    elif tamper == "rule":
        bad["rule_sha256"] = "1" * 64
    elif tamper == "missing":
        bad["entries"].pop()
    elif tamper == "count":
        bad["counts"]["eligible"] += 1
    elif tamper == "url":
        bad["entries"][0]["url"] = "https://example.org/x/"
    else:
        bad["entries"][0]["diagnosis"] = "never stored"
    with pytest.raises(CF.CaseFigureError):
        CF.validate_table(bad, rule(), "0" * 64, IDS)


def test_table_entries_never_carry_the_body_or_a_diagnosis():
    t = table_for(IDS[:3])
    for e in t["entries"]:
        assert set(e) == CF.ENTRY_KEYS


# --------------------------------------------------------------------------------------------- the selection
def strata_of(ids):
    return {"TP": ids[0:10], "FN": ids[10:20], "FP": ids[20:30], "TN": ids[30:40]}


def test_first_eligible_per_stratum_in_salted_order():
    s = strata_of(IDS)
    t = table_for(IDS)
    by_id = CF.validate_table(t, rule(), "0" * 64, IDS)
    sel = CF.select(s, by_id, SALT)
    for name, ids in s.items():
        assert sel[name]["disposition"] == "selected"
        assert sel[name]["selected"]["isic_id"] == by_hash(ids)[0] and sel[name]["n_walked"] == 1
    CF.validate_selection(sel, s, by_id, SALT)


def test_skipped_then_eligible_walks_on():
    s = strata_of(IDS)
    first = by_hash(s["TP"])
    by_id = CF.validate_table(table_for(IDS, {first[0]: {"lic": "CC-BY-NC"}, first[1]: {"att": " "}}), rule(),
                              "0" * 64, IDS)
    sel = CF.select(s, by_id, SALT)
    assert sel["TP"]["selected"]["isic_id"] == first[2] and sel["TP"]["n_walked"] == 3


def test_unreachable_before_eligible_stops_only_that_stratum():
    s = strata_of(IDS)
    fn = by_hash(s["FN"])
    by_id = CF.validate_table(table_for(IDS, {fn[0]: {"lic": "CC-BY-NC"}, fn[1]: FS.FetchResult(None, b"", None,
                                                                                                  "timeout")}),
                              rule(), "0" * 64, IDS)
    sel = CF.select(s, by_id, SALT)
    assert sel["FN"]["disposition"] == "unreachable" and sel["FN"]["selected"] is None and sel["FN"]["n_walked"] == 2
    assert all(sel[k]["disposition"] == "selected" for k in ("TP", "FP", "TN"))


def test_empty_and_no_candidate_strata_never_substitute():
    s = {"TP": IDS[0:10], "FN": [], "FP": IDS[10:20], "TN": IDS[20:40]}
    by_id = CF.validate_table(table_for(IDS, {i: {"lic": "CC-BY-NC"} for i in IDS[0:10]}), rule(), "0" * 64, IDS)
    sel = CF.select(s, by_id, SALT)
    assert sel["TP"]["disposition"] == "empty" and sel["TP"]["n_walked"] == 10 and sel["TP"]["selected"] is None
    assert sel["FN"]["disposition"] == "no_candidates" and sel["FN"]["selected"] is None
    chosen = [v["selected"]["isic_id"] for v in sel.values() if v["selected"]]
    assert all(c in s[k] for k, v in sel.items() if v["selected"] for c in [v["selected"]["isic_id"]])
    assert len(chosen) == 2


def test_selection_refusals_and_tampering():
    s = strata_of(IDS)
    by_id = CF.validate_table(table_for(IDS), rule(), "0" * 64, IDS)
    with pytest.raises(CF.CaseFigureError, match="not in the licence table"):
        CF.select(s, {k: v for k, v in by_id.items() if k != IDS[0]}, SALT)
    with pytest.raises(CF.CaseFigureError, match="two strata"):
        CF.select({**s, "FN": s["FN"] + [IDS[0]]}, by_id, SALT)
    with pytest.raises(CF.CaseFigureError, match="four strata|exactly"):
        CF.select({k: v for k, v in s.items() if k != "TN"}, by_id, SALT)
    sel = CF.select(s, by_id, SALT)
    bad = copy.deepcopy(sel)
    other = by_hash(s["TP"])[1]
    bad["TP"]["selected"] = {k: by_id[other][k] for k in sorted(CF.SELECTED_KEYS)}
    with pytest.raises(CF.CaseFigureError, match="recomputation"):
        CF.validate_selection(bad, s, by_id, SALT)


# ------------------------------------------------------------------------------------------- the CLI (P1)
def build_raw(tmp_path: Path, ids):
    raw = tmp_path / "raw"
    raw.mkdir()
    lines = ["image_id,melanoma,seborrheic_keratosis"] + [f"{i},{float(k % 3 == 0)},0.0" for k, i in enumerate(ids)]
    (raw / P3).write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    cfg = copy.deepcopy(BASE)
    data = (raw / P3).read_bytes()
    cfg["data"]["files"]["train"]["part3"].update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    cfg["data"]["expected_images"]["train"] = len(ids)
    cp = tmp_path / "cfg.yaml"
    cp.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    return cp, raw, out


def test_cli_writes_the_table_once_and_prints_counts_only(tmp_path, capsys):
    cp, raw, out = build_raw(tmp_path, IDS)
    rp, sha = rule_file(tmp_path)
    stub = Stub({IDS[2]: {"lic": "CC-BY-NC"}})
    args = ["--config", str(cp), "--raw", str(raw), "--rule", str(rp), "--expect-rule-sha256", sha,
            "--out", str(out / "CASE_LICENCE_TABLE.json"), "--log", str(out / "q.jsonl"), "--records-root",
            str(tmp_path)]
    assert CLT.main(args, fetch=stub, sleep=lambda s: None) == 0
    text = capsys.readouterr().out
    assert "CASE_LICENCE_TABLE_OK" in text and "ISIC_" not in text
    assert stub.calls == [CF.URL_TEMPLATE.replace(CF.PLACEHOLDER, i) for i in by_hash(IDS)]
    t = json.loads((out / "CASE_LICENCE_TABLE.json").read_bytes())
    CF.validate_table(t, rule(), sha, IDS)
    assert len((out / "q.jsonl").read_text(encoding="ascii").splitlines()) == len(IDS)
    before = (out / "CASE_LICENCE_TABLE.json").read_bytes()
    assert CLT.main(args, fetch=Stub(), sleep=lambda s: None) == 2          # never overwritten
    assert "exists" in capsys.readouterr().out
    assert (out / "CASE_LICENCE_TABLE.json").read_bytes() == before


def test_cli_refuses_a_wrong_rule_pin_or_count_or_interval(tmp_path, capsys):
    cp, raw, out = build_raw(tmp_path, IDS)
    rp, sha = rule_file(tmp_path)
    base = ["--config", str(cp), "--raw", str(raw), "--rule", str(rp), "--out", str(out / "t.json"), "--records-root",
            str(tmp_path)]
    stub = Stub()
    assert CLT.main([*base, "--expect-rule-sha256", "f" * 64], fetch=stub, sleep=lambda s: None) == 2
    assert CLT.main([*base, "--expect-rule-sha256", sha, "--interval", "0.5"], fetch=stub, sleep=lambda s: None) == 2
    cfg = yaml.safe_load(cp.read_text(encoding="utf-8"))
    cfg["data"]["expected_images"]["train"] = len(IDS) + 1
    cp.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert CLT.main([*base, "--expect-rule-sha256", sha], fetch=stub, sleep=lambda s: None) == 2
    assert stub.calls == [] and not (out / "t.json").exists()
    assert capsys.readouterr().out.count("CASE_LICENCE_TABLE_STOP") == 3


@pytest.mark.parametrize("case", ["records_root_itself", "outside", "log_outside", "clone"])
def test_cli_refuses_a_table_or_log_outside_a_folder_under_the_records_root(tmp_path, capsys, case):
    """LOW-1 (integrator 161430Z): P1 writes only into a folder strictly under the records root, never the clone."""
    cp, raw, out = build_raw(tmp_path, IDS)
    rp, sha = rule_file(tmp_path)
    table, log, root = out / "t.json", out / "q.jsonl", tmp_path
    if case == "records_root_itself":
        table = tmp_path / "t.json"
    elif case == "outside":
        root = tmp_path / "raw"
    elif case == "log_outside":
        log = tmp_path / "q.jsonl"
    else:
        root = CLT.REPO.parent
        table = CLT.REPO / "isic" / "tests" / "case_licence_table_guard_never_written.json"
    stub = Stub()
    args = ["--config", str(cp), "--raw", str(raw), "--rule", str(rp), "--expect-rule-sha256", sha, "--out",
            str(table), "--log", str(log), "--records-root", str(root)]
    assert CLT.main(args, fetch=stub, sleep=lambda s: None) == 2
    text = capsys.readouterr().out
    assert text.startswith("CASE_LICENCE_TABLE_STOP CaseFigureError") and "under the records root" in text
    assert stub.calls == [] and not table.exists() and not log.exists()
