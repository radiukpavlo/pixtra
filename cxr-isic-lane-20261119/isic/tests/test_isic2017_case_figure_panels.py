"""Synthetic controls for step P2 of the ISIC case figure (isic/steps/case_figure_panels.py; PI FINAL 1655 item 15)
on a tiny complete synthetic study (inc3_study): the pinned rule, table and receipt; the recomputation checked against
the recorded fold hashes, rank and lambdas; strata that cover every train image once with the true melanoma labels;
the first eligible image per stratum; panels of the selected rows only; words-only output; create-only writes in a
new folder under <root>/records/ and nowhere else; determinism. Exploratory, post hoc."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
for _p in (str(ISIC), str(ISIC / "steps"), str(ISIC / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import case_figure_panels as CP
import fit as FIT
import inc3_study as ST
import numpy as np
import pytest
from isic2017 import case_figure as CF
from isic2017 import figure_select as FS
from isic2017 import train as T

SALT = "isic2017-case-figure|" + "5a" * 16 + "|"
WORDS = re.compile(r"^(ADMITTED [a-z_ ]+|STRATUM (TP|FN|FP|TN) [a-z_]+|CASE_FIGURE_OK selected [0-4] of 4 "
                   r"selection_sha256 [0-9a-f]{64}|CASE_FIGURE_(REFUSED|STOP) .*)$")


def _rule() -> dict:
    return {"schema": CF.RULE_SCHEMA, "cell": {"cell": "cnxt_grid", "seed": 1},
            "decision": {"stratum_order": list(CF.STRATA)}, "order": {"salt": SALT}, "selection": {"per_stratum": 1}}


class _Stub:
    def __init__(self, skip=()):
        self.skip = set(skip)

    def __call__(self, url, *, user_agent, timeout):
        i = url.rstrip("/").rsplit("/", 1)[-1]
        lic = "CC-BY-NC" if i in self.skip else "CC-0"
        body = json.dumps({"isic_id": i, "copyright_license": lic, "attribution": "Contributor"}).encode("utf-8")
        return FS.FetchResult(200, body, "application/json")


def _files(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(T, "build_isic_cell", ST.tiny_builder)
    s = ST.make_study(tmp_path_factory.mktemp("case"), 40, 12, 12)
    ST.analyse(s)
    cfg = FIT.load_all(str(s["cfg_path"]), str(s["run_path"]))
    root = Path(cfg["paths"]["root"])
    pins = tmp_path_factory.mktemp("case_pins")
    rdata = CF.record_bytes(_rule())
    (pins / "rule.json").write_bytes(rdata)
    rsha = hashlib.sha256(rdata).hexdigest()
    ids = sorted(ST.train_diagnosis(40))
    q = FS._Querier(CF.URL_TEMPLATE, _Stub(), 0.0, lambda x: None, lambda: 0.0, lambda: "2026-11-20T00:00:00Z", None)
    table = CF.build_table(ids, _rule(), rsha, q.query, FS.assess, lambda: "2026-11-20T00:00:01Z")
    tdata = CF.record_bytes(table)
    (pins / "table.json").write_bytes(tdata)
    receipt = Path(cfg["paths"]["results"]) / "train_analysis" / "ANALYZE_TRAIN_RECEIPT.json"
    s.update(cfg=cfg, root=root, pins=pins, rsha=rsha, tsha=hashlib.sha256(tdata).hexdigest(),
             receipt_sha=hashlib.sha256(receipt.read_bytes()).hexdigest(), ids=ids, n_out=0)
    yield s
    mp.undo()


def _out(s, make=True) -> Path:
    s["n_out"] += 1
    d = s["root"] / "records" / f"case{s['n_out']}"
    if make:
        d.mkdir(parents=True)
    return d


def _argv(s, out: Path, **over) -> list[str]:
    v = {"rule": s["pins"] / "rule.json", "rsha": s["rsha"], "table": s["pins"] / "table.json", "tsha": s["tsha"],
         "rec": s["receipt_sha"], **over}
    return ["--config", str(s["cfg_path"]), "--run-config", str(s["run_path"]), "--rule", str(v["rule"]),
            "--expect-rule-sha256", v["rsha"], "--table", str(v["table"]), "--expect-table-sha256", v["tsha"],
            "--expect-receipt-sha256", v["rec"], "--out-dir", str(out), "--fit-device", "cpu"]


def _run(argv) -> tuple[int, list[str]]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = CP.main(argv)
    return rc, buf.getvalue().splitlines()


@pytest.fixture(scope="module")
def good(study):
    before = _files(study["tmp"])
    out = _out(study)
    rc, lines = _run(_argv(study, out))
    after = _files(study["tmp"])
    return {"rc": rc, "lines": lines, "out": out, "before": before, "after": after}


def test_the_selection_is_written_and_follows_the_rule(study, good):
    assert good["rc"] == 0, good["lines"]
    rec = json.loads((good["out"] / CP.SELECTION).read_bytes())
    assert rec["rule_sha256"] == study["rsha"] and rec["licence_table_sha256"] == study["tsha"]
    strata = rec["strata"]
    assert sum(v["n_candidates"] for v in strata.values()) == 40
    diag = ST.train_diagnosis(40)
    n_mel = sum(1 for d in diag.values() if d == "melanoma")
    assert strata["TP"]["n_candidates"] + strata["FN"]["n_candidates"] == n_mel
    for s, v in strata.items():
        if v["n_candidates"]:
            assert v["disposition"] == "selected" and v["n_walked"] == 1      # every licence is eligible here
            iid = v["selected"]["isic_id"]
            assert (diag[iid] == "melanoma") == (s in ("TP", "FN"))
            case = rec["cases"][s]
            assert case["truth"] == int(s in ("TP", "FN")) and case["decision"] == int(s in ("TP", "FP"))
            assert case["fired"]["gate_tier"] in ("CERTIFIED", "UNCERTIFIED", "PROVISIONAL")
        else:
            assert v["disposition"] == "no_candidates" and s not in rec["cases"]


def test_panels_hold_the_selected_rows_only(good):
    rec = json.loads((good["out"] / CP.SELECTION).read_bytes())
    pf = good["out"] / CP.PANELS
    assert hashlib.sha256(pf.read_bytes()).hexdigest() == rec["panels_sha256"]
    with np.load(pf) as z:
        names = set(z.files)
        want = {f"{s}_{k}" for s in rec["cases"] for k in
                ("canvas", "lesion64", "pattern64", "gradcam16", "grid4", "features", "symbols")}
        assert names == want
        for s in rec["cases"]:
            assert z[f"{s}_gradcam16"].shape == (16, 16) and z[f"{s}_grid4"].shape == (4, 4)
            assert z[f"{s}_canvas"].shape[:2] == (512, 512)


def test_words_only_output(good):
    assert good["lines"] and all(WORDS.fullmatch(x) for x in good["lines"]), good["lines"]
    assert not any("ISIC_" in x for x in good["lines"])


def test_writes_only_the_two_files_in_the_new_folder(good):
    new = {k for k in good["after"] if k not in good["before"]}
    changed = {k for k in good["before"] if good["after"].get(k) != good["before"][k]}
    assert changed == set()
    assert {str(Path(k).parent / "x") for k in new} == {str(Path(next(iter(new))).parent / "x")}
    assert {Path(k).name for k in new} == {CP.SELECTION, CP.PANELS}
    assert all(Path(k).parent.name == good["out"].name and Path(k).parent.parent.name == "records" for k in new)


def test_the_run_is_deterministic(study, good):
    out = _out(study)
    rc, _ = _run(_argv(study, out))
    a = json.loads((good["out"] / CP.SELECTION).read_bytes())
    b = json.loads((out / CP.SELECTION).read_bytes())
    for r in (a, b):
        r.pop("created_utc")
    assert rc == 0 and a == b


def test_skipped_licences_move_the_walk_on(study, tmp_path):
    rec0 = json.loads(next((study["root"] / "records").glob("case1/" + CP.SELECTION)).read_bytes())
    tp = rec0["strata"]["TP"]["selected"]
    if tp is None:
        pytest.skip("no TP in this synthetic study")
    q = FS._Querier(CF.URL_TEMPLATE, _Stub(skip={tp["isic_id"]}), 0.0, lambda x: None, lambda: 0.0,
                    lambda: "2026-11-20T00:00:00Z", None)
    table = CF.build_table(study["ids"], _rule(), study["rsha"], q.query, FS.assess, lambda: "2026-11-20T00:00:01Z")
    tdata = CF.record_bytes(table)
    (tmp_path / "t2.json").write_bytes(tdata)
    out = _out(study)
    rc, _ = _run(_argv(study, out, table=tmp_path / "t2.json", tsha=hashlib.sha256(tdata).hexdigest()))
    rec = json.loads((out / CP.SELECTION).read_bytes())
    assert rc == 0 and rec["strata"]["TP"]["selected"]["isic_id"] != tp["isic_id"]
    if rec["strata"]["TP"]["n_candidates"] > 1:
        assert rec["strata"]["TP"]["n_walked"] == 2


@pytest.mark.parametrize("which", ["rule", "table", "receipt"])
def test_a_wrong_pin_is_refused_and_nothing_is_written(study, which):
    out = _out(study)
    over = {"rule": {"rsha": "f" * 64}, "table": {"tsha": "f" * 64}, "receipt": {"rec": "f" * 64}}[which]
    rc, lines = _run(_argv(study, out, **over))
    assert rc == 2 and lines in (["CASE_FIGURE_REFUSED Refused"], ["CASE_FIGURE_REFUSED CaseFigureError"])
    assert not any(out.iterdir())


@pytest.mark.parametrize("case", ["records_itself", "outside", "cache", "not_empty", "missing"])
def test_bad_output_folders_are_refused(study, tmp_path, case):
    if case == "records_itself":
        out = study["root"] / "records"
    elif case == "outside":
        out = tmp_path
    elif case == "cache":
        out = Path(study["cfg"]["paths"]["cache"])
    elif case == "not_empty":
        out = _out(study)
        (out / "x.txt").write_text("x", encoding="ascii")
    else:
        out = _out(study, make=False)
    before = _files(study["tmp"])
    rc, lines = _run(_argv(study, out))
    assert rc == 2 and lines == ["CASE_FIGURE_REFUSED Refused"]
    assert _files(study["tmp"]) == before


def test_a_changed_rulebook_stops_before_any_write(study):
    rb = Path(study["cfg"]["paths"]["artifacts"]) / "analysis" / "cnxt_grid" / "fold2" / "rulebook.json"
    orig = rb.read_bytes()
    out = _out(study)
    try:
        rb.write_bytes(orig + b" ")
        rc, lines = _run(_argv(study, out))
    finally:
        rb.write_bytes(orig)
    assert rc == 1 and lines[-1].startswith("CASE_FIGURE_STOP fold 2")
    assert not any(out.iterdir())


def test_the_new_files_are_not_frozen_code():
    import validation_pass as VP
    for name in ("case_figure_panels", "case_licence_table", "case_figure"):
        assert not any(name in f for f in VP.FROZEN_CODE_FILES)


def test_the_selection_binds_the_stored_held_out_map_arrays_it_read(study, good):
    rec = json.loads((good["out"] / CP.SELECTION).read_bytes())
    assert rec["maps_source"] == "A" and len(rec["fold_complete_receipts_sha256"]) == 5
    for k in range(5):
        fdir, _ = FIT.fit_dirs(study["cfg"], "cnxt_grid", str(k), False)
        for name, h in rec["map_inputs_sha256"][f"fold{k}"].items():
            assert hashlib.sha256((fdir / name).read_bytes()).hexdigest() == h


def test_an_incomplete_fold_stops_with_its_class_only_and_writes_nothing(study):
    """N6 (integrator 161430Z): fit.fold_records refuses a fold without its verified complete receipt; P2 prints the
    exception class only (no message, no path) and writes nothing."""
    fdir, _ = FIT.fit_dirs(study["cfg"], "cnxt_grid", "3", False)
    rec, moved = fdir / "stage_complete.json", fdir / "stage_complete.json.n6"
    out = _out(study)
    before = _files(study["tmp"])
    rec.rename(moved)
    try:
        rc, lines = _run(_argv(study, out))
    finally:
        moved.rename(rec)
    assert rc == 1 and lines == ["CASE_FIGURE_STOP RuntimeError"]
    assert not any(out.iterdir()) and _files(study["tmp"]) == before


def test_a_map_array_changed_after_loading_stops_before_any_write(study, monkeypatch):
    """N6 (integrator 161430Z): the map arrays are re-hashed after the fold arrays are loaded; a change is a STOP."""
    fdir, _ = FIT.fit_dirs(study["cfg"], "cnxt_grid", "1", False)
    arr = fdir / "gradcam_heldout.npy"
    orig = arr.read_bytes()
    real = CP.ATR.load_fold

    def load_then_change(cfg, cell, k, *rest):
        res = real(cfg, cell, k, *rest)
        if int(k) == 1:
            arr.write_bytes(orig + b"\0")
        return res

    monkeypatch.setattr(CP.ATR, "load_fold", load_then_change)
    out = _out(study)
    try:
        rc, lines = _run(_argv(study, out))
    finally:
        arr.write_bytes(orig)
    assert rc == 1 and lines == ["CASE_FIGURE_STOP fold 1: a map array changed while it was read"]
    assert not any(out.iterdir())
