"""Synthetic controls for Supplement Figure S4 (PI FINALs 20261120-1931, 20261122-1120 section 4 and 20261122-1130):
the frozen A.8 selection record as the selection input of the reviewed case-figure code. The record loader and the
ruled row order (per stratum main 1-2, then supplement 1-2); step P2 ``--a8`` on a tiny complete synthetic study
(the pinned record that the admission witness binds, all four cells at seed 1, the stored held-out maps bound by
hash, each cell's out-of-fold decision, panels of the record's rows only, words-only output, create-only writes);
step P3 ``--figure a8`` (bound inputs, exactly three release files in a <stamp>_RESULTS_RELEASE_ISIC_a8_figure folder,
a record binding every hash, deterministic bytes, the RELEASE.json mode). The case-figure mode is unchanged (its own
tests). The rendered figure is never inspected for content. Pre-specified, outcome-independent (plan A.8)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
for _p in (str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts"), str(ISIC / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import case_figure_panels as CP
import case_figure_render as CR
import fit as FIT
import inc3_study as ST
import numpy as np
import pytest
from isic2017 import adapter as AD
from isic2017 import case_figure as CF
from isic2017 import fit_admission as FA
from isic2017 import sealing as SE
from isic2017 import train as T

P2_WORDS = re.compile(r"^(ADMITTED [a-z_ ]+|A8_ROW (melanoma|seborrheic_keratosis|nevus) (main|supplement)[12] ok|"
                      r"A8_FIGURE_OK rows ([1-9]|1[0-2]) of 12 selection_sha256 [0-9a-f]{64}|"
                      r"CASE_FIGURE_(REFUSED|STOP) .*)$")
ROW = "protocol/amendments.md:L143:0000000000000000000000000000000000000000"
PLAN = "requests/20261122-092620Z_ISIC_lane_to_Claude_main_FIGURE_S4_A8_SELECTION_PLAN.md (sha256 " + "b" * 64 + ")"
NOTE = "requests/20261123-090000Z_Claude_main_RELEASE_CHECK_PASS_ISIC_a8_figure.md (sha256 " + "a" * 64 + ")"
RELEASE = "20261123-090000Z_RESULTS_RELEASE_ISIC_a8_figure"


# ------------------------------------------------------------------------------- the record and the row order
def _img(i: int, lic: str = "CC-0", att: str = "") -> dict:
    return {"isic_id": f"ISIC_{i:07d}", "copyright_license": lic, "attribution": att,
            "retrieved_utc": "2026-11-19T00:00:00Z", "http_status": 200, "response_sha256": "ab" * 32}


def _a8(n_main: int = 2, n_sup: int = 2) -> dict:
    k = iter(range(1000))
    strata = {s: {"main": [_img(next(k)) for _ in range(n_main)], "supplement": [_img(next(k)) for _ in range(n_sup)],
                  "disposition": "complete", "n_eligible": n_main + n_sup, "n_candidates": 10,
                  "candidates_sha256": "c" * 64, "walk_end": "four_eligible"} for s in CF.A8_STRATA}
    return {"schema": CF.A8_RECORD_SCHEMA, "created_utc": "2026-11-19T00:00:00Z", "label": "exploratory",
            "rule": {"pool": CF.A8_POOL, "maps": CF.A8_MAPS, "strata": list(CF.A8_STRATA),
                     "per_stratum": {"main": 2, "supplement": 2}, "eligible_licences": ["CC-0", "CC-BY"]},
            "sources": {}, "strata": strata, "queried": []}


def _w(p: Path, data: bytes) -> str:
    p.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_the_rows_follow_the_ruled_order_and_their_keys_carry_no_id():
    rows = CF.a8_rows(_a8())
    assert len(rows) == CF.A8_MAX_ROWS == 12
    want = [f"{s}_{slot}{r}" for s in CF.A8_STRATA for slot in CF.A8_SLOTS for r in (1, 2)]
    assert [x["key"] for x in rows] == want
    assert not any("ISIC_" in x["key"] for x in rows)
    assert [x["image"]["isic_id"] for x in rows] == [f"ISIC_{i:07d}" for i in range(12)]


def test_the_record_loads_only_at_its_pin(tmp_path):
    sha = _w(tmp_path / "a8.json", CF.record_bytes(_a8()))
    rec, got = CF.load_a8_record(tmp_path / "a8.json", sha)
    assert got == sha and rec["schema"] == CF.A8_RECORD_SCHEMA
    with pytest.raises(CF.CaseFigureError):
        CF.load_a8_record(tmp_path / "a8.json", "f" * 64)


def _mut(name: str):
    def m(r: dict) -> None:
        mel = r["strata"]["melanoma"]
        if name == "schema":
            r["schema"] = "isic2017.figure_selection/1"
        elif name == "maps":
            r["rule"]["maps"] = "own_outer_fold_heldout_cnxt_grid"
        elif name == "pool":
            r["rule"]["pool"] = "official_validation_images"
        elif name == "per_stratum":
            r["rule"]["per_stratum"] = {"main": 1, "supplement": 2}
        elif name == "nc":
            mel["main"][0]["copyright_license"] = "CC-BY-NC"
        elif name == "by_no_attribution":
            mel["main"][0].update(copyright_license="CC-BY", attribution=" ")
        elif name == "status":
            mel["main"][0]["http_status"] = 404
        elif name == "duplicate":
            mel["supplement"][0]["isic_id"] = mel["main"][0]["isic_id"]
        elif name == "over_full":
            mel["main"].append(_img(999))
        elif name == "missing_stratum":
            del r["strata"]["nevus"]
        elif name == "extra_key":
            mel["main"][0]["outcome"] = "main"
        elif name == "empty":
            for v in r["strata"].values():
                v["main"], v["supplement"] = [], []
    return m


@pytest.mark.parametrize("name", ["schema", "maps", "pool", "per_stratum", "nc", "by_no_attribution", "status",
                                  "duplicate", "over_full", "missing_stratum", "extra_key", "empty"])
def test_a_record_off_the_rule_is_refused(tmp_path, name):
    r = _a8()
    _mut(name)(r)
    sha = _w(tmp_path / "a8.json", CF.record_bytes(r))
    with pytest.raises(CF.CaseFigureError):
        CF.load_a8_record(tmp_path / "a8.json", sha)


def test_a_short_stratum_is_used_as_it_is():
    r = _a8()
    r["strata"]["seborrheic_keratosis"]["supplement"] = []
    rows = CF.a8_rows(r)
    assert len(rows) == 10 and not any(x["key"].startswith("seborrheic_keratosis_supplement") for x in rows)


# ------------------------------------------------------------------------------ step P2 --a8 (synthetic study)
def _files(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(T, "build_isic_cell", ST.tiny_builder)
    s = ST.make_study(tmp_path_factory.mktemp("a8"), 40, 12, 12)
    ST.analyse(s)
    cfg = FIT.load_all(str(s["cfg_path"]), str(s["run_path"]))
    admitted = FA.seal_dir(cfg) / FA.RECORD_NAME          # the validation pass copies this record to frozen/
    frozen = SE.frozen_dir(cfg)
    frozen.mkdir(parents=True, exist_ok=True)
    a8sha = _w(frozen / CP.A8_FROZEN_RECORD, admitted.read_bytes())
    receipt = Path(cfg["paths"]["results"]) / "train_analysis" / "ANALYZE_TRAIN_RECEIPT.json"
    s.update(cfg=cfg, root=Path(cfg["paths"]["root"]), a8sha=a8sha, frozen=frozen / CP.A8_FROZEN_RECORD,
             receipt_sha=hashlib.sha256(receipt.read_bytes()).hexdigest(), n_out=0,
             rows=CF.a8_rows(json.loads(admitted.read_bytes())))
    yield s
    mp.undo()


def _out(s, make=True) -> Path:
    s["n_out"] += 1
    d = s["root"] / "records" / f"a8_{s['n_out']}"
    if make:
        d.mkdir(parents=True)
    return d


def _argv(s, out: Path, a8sha: str | None = None, extra: tuple[str, ...] = ()) -> list[str]:
    return ["--config", str(s["cfg_path"]), "--run-config", str(s["run_path"]), "--a8", "--expect-a8-sha256",
            a8sha or s["a8sha"], "--expect-receipt-sha256", s["receipt_sha"], "--out-dir", str(out),
            "--fit-device", "cpu", *extra]


def _run_p2(argv) -> tuple[int, list[str]]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = CP.main(argv)
    return rc, buf.getvalue().splitlines()


@pytest.fixture(scope="module")
def good(study):
    before = _files(study["tmp"])
    out = _out(study)
    rc, lines = _run_p2(_argv(study, out))
    return {"rc": rc, "lines": lines, "out": out, "before": before, "after": _files(study["tmp"])}


def test_p2_writes_the_record_rows_in_the_ruled_order(study, good):
    assert good["rc"] == 0, good["lines"]
    rec = json.loads((good["out"] / CP.A8_SELECTION).read_bytes())
    assert rec["schema"] == CF.A8_SELECTION_SCHEMA and rec["a8_record_sha256"] == study["a8sha"]
    assert rec["cells"] == list(CF.A8_CELLS) and rec["seed"] == 1 and rec["maps_source"] == "A"
    assert rec["admission_witness_sha256"] == FA.verify_witness(study["cfg"])["witness_sha256"]
    assert rec["rows"] == [{k: x[k] for k in ("key", "stratum", "slot", "rank", "image")} for x in study["rows"]]
    assert set(rec["cases"]) == {x["key"] for x in study["rows"]}
    for x in study["rows"]:
        case = rec["cases"][x["key"]]
        assert set(case["decisions"]) == set(CF.A8_CELLS) and set(case["decisions"].values()) <= {0, 1}
        assert case["truth_melanoma"] == int(x["stratum"] == "melanoma") and 0 <= case["fold"] < 5


def test_p2_panels_hold_the_record_rows_only(study, good):
    rec = json.loads((good["out"] / CP.A8_SELECTION).read_bytes())
    pf = good["out"] / CP.A8_PANELS
    assert hashlib.sha256(pf.read_bytes()).hexdigest() == rec["panels_sha256"]
    want = {f"{x['key']}_{k}" for x in study["rows"] for k in
            ("canvas", "pattern64", *(f"{c}_gradcam16" for c in CF.A8_CELLS),
             *(f"{c}_grid4" for c in CF.A8_CELLS if FIT.is_grid(c)))}
    with np.load(pf) as z:
        assert set(z.files) == want
        for x in study["rows"]:
            assert z[f"{x['key']}_canvas"].shape[:2] == (512, 512)
            for c in CF.A8_CELLS:
                assert z[f"{x['key']}_{c}_gradcam16"].shape == (16, 16)
                if FIT.is_grid(c):
                    assert z[f"{x['key']}_{c}_grid4"].shape == (4, 4)


def test_p2_binds_every_cell_map_array_it_read(study, good):
    rec = json.loads((good["out"] / CP.A8_SELECTION).read_bytes())
    for c in CF.A8_CELLS:
        pc = rec["per_cell"][c]
        assert len(pc["fold_complete_receipts_sha256"]) == 5 and len(pc["fold_records_sha256"]) == 5
        for k in range(5):
            fdir, _ = FIT.fit_dirs(study["cfg"], c, str(k), False)
            names = pc["map_inputs_sha256"][f"fold{k}"]
            assert set(names) == set(CP.map_names(c))
            for name, h in names.items():
                assert hashlib.sha256((fdir / name).read_bytes()).hexdigest() == h


def test_p2_output_is_words_only(good):
    assert good["lines"] and all(P2_WORDS.fullmatch(x) for x in good["lines"]), good["lines"]
    assert not any("ISIC_" in x for x in good["lines"])


def test_p2_writes_only_the_two_files_in_the_new_folder(good):
    new = {k for k in good["after"] if k not in good["before"]}
    changed = {k for k in good["before"] if good["after"].get(k) != good["before"][k]}
    assert changed == set()
    assert {Path(k).name for k in new} == {CP.A8_SELECTION, CP.A8_PANELS}
    assert all(Path(k).parent.name == good["out"].name and Path(k).parent.parent.name == "records" for k in new)


def test_p2_is_deterministic(study, good):
    out = _out(study)
    rc, _ = _run_p2(_argv(study, out))
    a = json.loads((good["out"] / CP.A8_SELECTION).read_bytes())
    b = json.loads((out / CP.A8_SELECTION).read_bytes())
    for r in (a, b):
        r.pop("created_utc")
    assert rc == 0 and a == b


def test_p2_refuses_a_wrong_a8_pin_and_writes_nothing(study):
    out = _out(study)
    rc, lines = _run_p2(_argv(study, out, a8sha="f" * 64))
    assert rc == 2 and lines == ["CASE_FIGURE_REFUSED CaseFigureError"]
    assert not any(out.iterdir())


@pytest.mark.parametrize("case", ["a8_with_rule", "a8_without_pin", "case_with_a8_pin", "case_without_rule"])
def test_p2_refuses_a_mix_of_the_two_modes(study, case):
    out = _out(study)
    argv = _argv(study, out)
    if case == "a8_with_rule":
        argv += ["--rule", "x.json"]
    elif case == "a8_without_pin":
        argv = [v for i, v in enumerate(argv) if v != "--expect-a8-sha256" and argv[i - 1] != "--expect-a8-sha256"]
    else:
        argv = [v for v in argv if v != "--a8"]
        if case == "case_without_rule":
            argv = [v for i, v in enumerate(argv) if v != "--expect-a8-sha256" and argv[i - 1] != "--expect-a8-sha256"]
    rc, lines = _run_p2(argv)
    assert rc == 2 and lines == ["CASE_FIGURE_REFUSED Refused"]
    assert not any(out.iterdir())


def test_p2_refuses_a_frozen_record_that_the_witness_does_not_bind(study):
    orig = study["frozen"].read_bytes()
    out = _out(study)
    try:
        sha = _w(study["frozen"], orig + b"\n")
        rc, lines = _run_p2(_argv(study, out, a8sha=sha))
    finally:
        study["frozen"].write_bytes(orig)
    assert rc == 2 and lines == ["CASE_FIGURE_REFUSED Refused"]
    assert not any(out.iterdir())


# ------------------------------------------------------------------------------------ step P3 --figure a8
def build(tmp: Path, n_main: int = 1, n_sup: int = 1, mutate=None, out_name: str = RELEASE) -> dict:
    tmp.mkdir(parents=True, exist_ok=True)
    a8 = _a8(n_main, n_sup)
    a8sha = _w(tmp / "a8.json", CF.record_bytes(a8))
    rows = CF.a8_rows(a8)
    rng = np.random.default_rng(0)
    panels, cases = {}, {}
    for i, x in enumerate(rows):
        key = x["key"]
        panels.update({f"{key}_canvas": rng.integers(0, 255, (32, 32, 3), dtype=np.uint8),
                       f"{key}_pattern64": rng.random((len(AD.PATTERNS), 64, 64)).astype(np.float32)})
        for c in CF.A8_CELLS:
            panels[f"{key}_{c}_gradcam16"] = rng.random((16, 16))
            if c.endswith("_grid"):
                panels[f"{key}_{c}_grid4"] = rng.normal(size=(4, 4))
        cases[key] = {"stratum": x["stratum"], "slot": x["slot"], "rank": x["rank"], "fold": i % 5,
                      "truth_melanoma": int(x["stratum"] == "melanoma"),
                      "decisions": {c: (i + j) % 2 for j, c in enumerate(CF.A8_CELLS)}}
    buf = io.BytesIO()
    np.savez(buf, **panels)
    psha = _w(tmp / "panels.npz", buf.getvalue())
    per_cell = {c: {"cell_file_sha256": "3" * 64, "fold_complete_receipts_sha256": [f"{k}" * 64 for k in range(1, 6)],
                    "fold_records_sha256": {f"fold{k}": {"decision_record_sha256": "a" * 64, "rulebook_sha256": "b" * 64}
                                            for k in range(5)},
                    "map_inputs_sha256": {f"fold{k}": {"gradcam_heldout.npy": "c" * 64} for k in range(5)}}
                for c in CF.A8_CELLS}
    sel = {"schema": CF.A8_SELECTION_SCHEMA, "a8_record_sha256": a8sha, "admission_witness_sha256": "1" * 64,
           "analyze_train_receipt_sha256": "2" * 64, "seed": 1, "maps_source": "A", "cells": list(CF.A8_CELLS),
           "per_cell": per_cell, "rows": [{k: x[k] for k in ("key", "stratum", "slot", "rank", "image")} for x in rows],
           "cases": cases, "panels_file": CP.A8_PANELS, "panels_sha256": psha}
    if mutate:
        mutate(sel)
    ssha = _w(tmp / "selection.json", CF.record_bytes(sel))
    evidence, records, coord = tmp / "evidence", tmp / "records", tmp / "coordination"
    for d in (evidence, records / "a8_x", coord):
        d.mkdir(parents=True, exist_ok=True)
    out, cap = evidence / out_name, records / "a8_x" / f"caption_{out_name}.txt"
    out.mkdir()
    argv = ["--figure", "a8", "--a8-record", str(tmp / "a8.json"), "--expect-a8-sha256", a8sha,
            "--selection", str(tmp / "selection.json"), "--expect-selection-sha256", ssha,
            "--panels", str(tmp / "panels.npz"), "--out-dir", str(out), "--caption-out", str(cap),
            "--amendment-row", ROW, "--plan", PLAN, "--evidence-root", str(evidence), "--records-root", str(records),
            "--coordination-root", str(coord)]
    return {"argv": argv, "out": out, "cap": cap, "rows": rows, "a8sha": a8sha, "ssha": ssha, "psha": psha}


def _run_p3(argv) -> tuple[int, list[str]]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = CR.main(argv)
    return rc, buf.getvalue().splitlines()


def _tree(out: Path) -> list[str]:
    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())


def test_p3_writes_exactly_three_files_and_a_record_that_binds_them(tmp_path):
    b = build(tmp_path)
    rc, lines = _run_p3(b["argv"])
    assert rc == 0, lines
    want = sorted(f"{CR.A8_DIR}/{n}" for n in (CR.A8_PDF, CR.A8_SVG, CR.A8_RECORD))
    assert _tree(b["out"]) == want
    raw = (b["out"] / CR.A8_DIR / CR.A8_RECORD).read_bytes()
    assert lines == [f"A8_FIGURE_RENDER_OK files 3 record_sha256 {hashlib.sha256(raw).hexdigest()}"]
    rec = json.loads(raw)
    assert rec["schema"] == CR.A8_RECORD_SCHEMA and rec["label"] == CR.A8_LABEL
    assert rec["a8_record_sha256"] == b["a8sha"] and rec["selection_record_sha256"] == b["ssha"]
    assert rec["panels_npz_sha256"] == b["psha"] and rec["cells"] == list(CF.A8_CELLS) and rec["seed"] == 1
    for n in (CR.A8_PDF, CR.A8_SVG):
        assert rec["outputs"][n] == hashlib.sha256((b["out"] / CR.A8_DIR / n).read_bytes()).hexdigest()
    assert [p["row"] for p in rec["panels"]] == [x["key"] for x in b["rows"]]
    for p in rec["panels"]:
        assert p["split"] == "train" and p["licence"] == "CC0-1.0" and set(p["prediction"]) == set(CF.A8_CELLS)
    assert all(k.split("/")[0] in CF.A8_CELLS for k in (*rec["fold_record_sha256"], *rec["map_array_sha256"]))
    assert rec["amendment_row"] == ROW and rec["plan"] == PLAN


def test_p3_caption_is_only_under_the_records_root(tmp_path):
    b = build(tmp_path)
    rc, _ = _run_p3(b["argv"])
    assert rc == 0 and b["cap"].is_file() and not any(p.name == b["cap"].name for p in b["out"].rglob("*"))


def test_p3_bytes_are_deterministic(tmp_path):
    b1 = build(tmp_path / "one")
    b2 = build(tmp_path / "two")
    assert _run_p3(b1["argv"])[0] == 0 and _run_p3(b2["argv"])[0] == 0
    for n in (CR.A8_PDF, CR.A8_SVG):
        assert (b1["out"] / CR.A8_DIR / n).read_bytes() == (b2["out"] / CR.A8_DIR / n).read_bytes()


def _swap(sel: dict) -> None:
    sel["rows"][0], sel["rows"][1] = sel["rows"][1], sel["rows"][0]


def _rebind(sel: dict) -> None:
    sel["a8_record_sha256"] = "f" * 64


def _no_decision(sel: dict) -> None:
    next(iter(sel["cases"].values()))["decisions"].pop("rn50_gap")


def _cnxt_only(sel: dict) -> None:
    sel["cells"] = ["cnxt_grid"]


@pytest.mark.parametrize("mutate", [_swap, _rebind, _no_decision, _cnxt_only])
def test_p3_refuses_a_selection_off_the_record(tmp_path, mutate):
    b = build(tmp_path, mutate=mutate)
    rc, lines = _run_p3(b["argv"])
    assert rc == 2 and lines == ["CASE_FIGURE_RENDER_REFUSED RenderRefused"] and _tree(b["out"]) == []


def test_p3_refuses_the_case_figure_folder_name_and_a_rule_argument(tmp_path):
    b = build(tmp_path / "a", out_name="20261123-090000Z_RESULTS_RELEASE_ISIC_case_figure")
    rc, lines = _run_p3(b["argv"])
    assert rc == 2 and lines == ["CASE_FIGURE_RENDER_REFUSED RenderRefused"] and _tree(b["out"]) == []
    b = build(tmp_path / "b")
    rc, lines = _run_p3([*b["argv"], "--rule", "x.json"])
    assert rc == 2 and lines == ["CASE_FIGURE_RENDER_REFUSED RenderRefused"] and _tree(b["out"]) == []


def test_p3_refuses_a_panel_file_that_the_selection_does_not_bind(tmp_path):
    b = build(tmp_path)
    (tmp_path / "panels.npz").write_bytes((tmp_path / "panels.npz").read_bytes() + b"\0")
    rc, lines = _run_p3(b["argv"])
    assert rc == 2 and lines == ["CASE_FIGURE_RENDER_REFUSED RenderRefused"] and _tree(b["out"]) == []


def test_p3_release_mode_writes_the_manifest_of_the_three_files(tmp_path):
    b = build(tmp_path)
    assert _run_p3(b["argv"])[0] == 0
    rc, lines = _run_p3(["--mode", "release", "--figure", "case", "--out-dir", str(b["out"]), "--pass-note", NOTE])
    assert rc == 2 and lines == ["CASE_FIGURE_RENDER_REFUSED RenderRefused"]
    rc, lines = _run_p3(["--mode", "release", "--figure", "a8", "--out-dir", str(b["out"]), "--pass-note", NOTE])
    raw = (b["out"] / "RELEASE.json").read_bytes()
    assert rc == 0 and lines == [f"A8_FIGURE_RELEASE_OK release_json_sha256 {hashlib.sha256(raw).hexdigest()}"]
    man = json.loads(raw)
    assert man["point"] == "a8_figure" and man["study"] == "isic2017" and man["seed"] == 1 and not man["synthetic"]
    assert man["pass_note"] == NOTE
    assert [f["path"] for f in man["files"]] == sorted(f"{CR.A8_DIR}/{n}" for n in (CR.A8_PDF, CR.A8_SVG, CR.A8_RECORD))
    for f in man["files"]:
        assert f["sha256"] == hashlib.sha256((b["out"] / f["path"]).read_bytes()).hexdigest()


# ---- Figure S2 transposed, the style of Figures 1-2 (Claude main 20261124-203215Z section 3; synthetic only)
@pytest.mark.parametrize("n_main, n_sup", [(1, 1), (2, 2)])          # words under the maps; corner marks
def test_p3_figure_s2_is_transposed_at_its_printed_size(tmp_path, n_main, n_sup):
    b = build(tmp_path, n_main=n_main, n_sup=n_sup)
    assert _run_p3(b["argv"])[0] == 0
    d = b["out"] / CR.A8_DIR
    svg, pdf = (d / CR.A8_SVG).read_bytes(), (d / CR.A8_PDF).read_bytes()
    tag = re.search(rb"<svg\b[^>]*>", svg).group(0)
    w, h = (float(re.search(rb'\b' + k + rb'="([0-9.]+)pt"', tag).group(1)) * 25.4 / 72 for k in (b"width", b"height"))
    assert abs(w - 184.6) < 0.05 and h <= 164.0
    text = svg.decode("ascii")
    assert b"CenturyGothic" in pdf and "Grad-CAM" in text and "exact grid" in text and "melanoma" in text
    assert not any(x["image"]["isic_id"] in text for x in b["rows"])
