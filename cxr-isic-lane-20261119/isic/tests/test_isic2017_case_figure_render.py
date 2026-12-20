"""Synthetic controls for step P3 of the ISIC case figure (scripts/case_figure_render.py; integrator 154000Z,
161430Z, 161536Z, 161634Z, 161737Z; PI FINAL 1741): pinned and bound inputs, the licence evidence of each selected
image, exactly three create-only release files in the pipeline layout inside a <stamp>_RESULTS_RELEASE_ISIC_case_figure
folder, a record with the pipeline's key names that binds every hash, the empty strata with the ruled dispositions, a
caption only under the records root, deterministic PDF/SVG bytes, the RELEASE.json mode, words-only output. The
rendered figure is never inspected for content. Exploratory, post hoc."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
for _p in (str(ISIC), str(ISIC / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import case_figure_render as CR
import numpy as np
import pytest
from isic2017 import adapter as AD
from isic2017 import case_figure as CF
from isic2017 import figure_select as FS

SALT = "isic2017-case-figure|" + "7c" * 16 + "|"
IDS = [f"ISIC_{k:07d}" for k in range(24)]
PIPELINE = Path("__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-results-pipeline-20261119")
ROW = "AMENDMENTS row 2026-11-20 item 15 [PENDING]"
PLAN = "requests/20261120-151301Z_ISIC_lane_to_standin_integrator_ITEM2_CASE_FIGURE_RULE_RECORD_7EF5DBC5.md"
NOTE = "requests/20261121-090000Z_Claude_main_to_standin_integrator_CASE_FIGURE_PASS.md (sha256 " + "a" * 64 + ")"
RELEASE = "20261121-090000Z_RESULTS_RELEASE_ISIC_case_figure"
FN_IDS = set(IDS[6:12])
PANEL_KEYS = {"outcome", "source", "split", "licence", "isic_id", "attribution", "retrieved_utc", "label",
              "prediction", "heldout_fold"}


def _rule():
    return {"schema": CF.RULE_SCHEMA, "cell": {"cell": "cnxt_grid", "seed": 1},
            "decision": {"stratum_order": list(CF.STRATA)}, "order": {"salt": SALT}, "selection": {"per_stratum": 1}}


def _fetch(fn: str | None = None):
    """fn None: every image eligible; 'nc': the FN images are CC-BY-NC (stratum empty); 'down': every FN query
    gets HTTP 503 (stratum unreachable)."""
    def fetch(url, *, user_agent, timeout):
        i = url.rstrip("/").rsplit("/", 1)[-1]
        if fn == "down" and i in FN_IDS:
            return FS.FetchResult(503, b"", "text/plain")
        lic = "CC-BY-NC" if fn == "nc" and i in FN_IDS else ("CC-BY" if int(i[-1]) % 2 else "CC-0")
        return FS.FetchResult(200, json.dumps({"isic_id": i, "copyright_license": lic,
                                               "attribution": "Contributor"}).encode("utf-8"), "application/json")
    return fetch


def _w(p: Path, data: bytes) -> str:
    p.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def build(tmp: Path, strata=None, mutate=None, fn: str | None = None) -> dict:
    rsha = _w(tmp / "rule.json", CF.record_bytes(_rule()))
    q = FS._Querier(CF.URL_TEMPLATE, _fetch(fn), 0.0, lambda x: None, lambda: 0.0, lambda: "2026-11-20T00:00:00Z",
                    None)
    table = CF.build_table(IDS, _rule(), rsha, q.query, FS.assess, lambda: "2026-11-20T00:00:01Z")
    tsha = _w(tmp / "table.json", CF.record_bytes(table))
    by_id = CF.validate_table(table, _rule(), rsha, IDS)
    strata = strata or {"TP": IDS[0:6], "FN": IDS[6:12], "FP": IDS[12:18], "TN": IDS[18:24]}
    sel = CF.select(strata, by_id, SALT)
    rng = np.random.default_rng(0)
    panels, cases = {}, {}
    for s in CF.STRATA:
        if sel[s]["selected"] is None:
            continue
        panels.update({f"{s}_canvas": rng.integers(0, 255, (512, 512, 3), dtype=np.uint8),
                       f"{s}_lesion64": rng.random((64, 64)).astype(np.float32),
                       f"{s}_pattern64": rng.random((len(AD.PATTERNS), 64, 64)).astype(np.float32),
                       f"{s}_gradcam16": rng.random((16, 16)), f"{s}_grid4": rng.normal(size=(4, 4)),
                       f"{s}_features": rng.normal(size=5), f"{s}_symbols": np.array([0, 1, 2])})
        cases[s] = {"fold": 1, "truth": int(s in ("TP", "FN")), "decision": int(s in ("TP", "FP")),
                    "fired": {"rule": "r0", "consequent": 1,
                              "antecedents": [{"attribute": "pigment_network_area_in_lesion", "symbol": 1}],
                              "gate_tier": "PROVISIONAL"},
                    "feature_names": ["f"] * 5,
                    "symbol_attributes": ["streaks_present", "pigment_network_area_in_lesion",
                                          "negative_network_peripheral_share"]}     # registry names (Design 5B grid)
    buf = io.BytesIO()
    np.savez(buf, **panels)
    psha = _w(tmp / "panels.npz", buf.getvalue())
    rec = {"schema": CF.SELECTION_SCHEMA, "rule_sha256": rsha, "licence_table_sha256": tsha, "cell": "cnxt_grid",
           "seed": 1, "maps_source": "A", "strata": sel, "cases": cases, "panels_sha256": psha,
           "fold_complete_receipts_sha256": [f"{k}" * 64 for k in range(1, 6)],
           "fold_records_sha256": {f"fold{k}": {"decision_record_sha256": "a" * 64, "rulebook_sha256": "b" * 64}
                                   for k in range(5)},
           "map_inputs_sha256": {f"fold{k}": {"gradcam_heldout.npy": "c" * 64, "gradcam_rows.npy": "d" * 64,
                                              "grid_contrib_heldout.npy": "e" * 64} for k in range(5)}}
    if mutate:
        mutate(rec)
    ssha = _w(tmp / "selection.json", CF.record_bytes(rec))
    evidence, records, coord = tmp / "evidence", tmp / "records", tmp / "coordination"
    for d in (evidence, records / "case_figure_x", coord):
        d.mkdir(parents=True)
    out, cap = evidence / RELEASE, records / "case_figure_x" / "caption.txt"
    out.mkdir()
    argv = ["--rule", str(tmp / "rule.json"), "--expect-rule-sha256", rsha, "--table", str(tmp / "table.json"),
            "--expect-table-sha256", tsha, "--selection", str(tmp / "selection.json"), "--expect-selection-sha256",
            ssha, "--panels", str(tmp / "panels.npz"), "--out-dir", str(out), "--caption-out", str(cap),
            "--amendment-row", ROW, "--plan", PLAN, "--evidence-root", str(evidence), "--records-root", str(records),
            "--coordination-root", str(coord)]
    return {"argv": argv, "out": out, "cap": cap, "sel": rec, "rsha": rsha, "tsha": tsha, "ssha": ssha, "psha": psha,
            "tmp": tmp, "evidence": evidence, "records": records}


def _run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = CR.main(argv)
    return rc, buf.getvalue().splitlines()


def _tree(out: Path) -> list[str]:
    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())


def _set(argv: list[str], flag: str, value: str) -> list[str]:
    argv = list(argv)
    argv[argv.index(flag) + 1] = value
    return argv


def _record(b: dict) -> dict:
    return json.loads((b["out"] / CR.DIR / CR.RECORD).read_bytes())


def _pipeline():
    if not (PIPELINE / "results_pipeline" / "additions.py").is_file():
        pytest.skip("the results pipeline clone is not on this machine")
    sys.path.insert(0, str(PIPELINE))
    try:
        from results_pipeline import additions as PA
    finally:
        sys.path.remove(str(PIPELINE))
    return PA


def _files(out: Path) -> dict:
    files = {}
    for p in _tree(out):
        data = (out / p).read_bytes()
        files[p] = (hashlib.sha256(data).hexdigest(), json.loads(data) if p.endswith(".json") else None)
    return files


def test_three_files_in_the_pipeline_layout_and_a_binding_record(tmp_path):
    b = build(tmp_path)
    rc, lines = _run(b["argv"])
    assert rc == 0 and len(lines) == 1 and lines[0].startswith("CASE_FIGURE_RENDER_OK files 3 record_sha256 ")
    assert _tree(b["out"]) == sorted(f"results/case_figure/{n}" for n in (CR.PDF, CR.SVG, CR.RECORD))
    d = b["out"] / CR.DIR
    rec = _record(b)
    assert rec["schema"] == "isic2017.case_figure_record/3" and rec["label"] == "Exploratory, post hoc."
    assert (rec["rule_record_sha256"], rec["licence_table_sha256"], rec["selection_record_sha256"],
            rec["panels_npz_sha256"]) == (b["rsha"], b["tsha"], b["ssha"], b["psha"])
    for name, key in ((CR.PDF, "pdf"), (CR.SVG, "svg")):
        h = hashlib.sha256((d / name).read_bytes()).hexdigest()
        assert rec["outputs"][name] == h == rec["figure_sha256"][key]
    assert [p["outcome"] for p in rec["panels"]] == list(CF.STRATA) and rec["empty_strata"] == []
    assert rec["amendment_row"] == ROW and rec["plan"] == PLAN
    assert not ({"rule_sha256", "selection_sha256", "map_inputs_sha256", "dispositions", "n_selected", "cases",
                 "strata"} & set(rec))


def test_the_record_uses_the_pipeline_flat_maps_of_fold_records_and_map_arrays(tmp_path):
    b = build(tmp_path)
    assert _run(b["argv"])[0] == 0
    rec, sel = _record(b), b["sel"]
    fr = {}
    for k in range(5):
        fr[f"fold{k}/decision_record.json"] = sel["fold_records_sha256"][f"fold{k}"]["decision_record_sha256"]
        fr[f"fold{k}/rulebook.json"] = sel["fold_records_sha256"][f"fold{k}"]["rulebook_sha256"]
        fr[f"fold{k}/complete_receipt"] = sel["fold_complete_receipts_sha256"][k]
    assert rec["fold_record_sha256"] == fr
    assert rec["map_array_sha256"] == {f"fold{k}/{n}": h for k in range(5)
                                       for n, h in sel["map_inputs_sha256"][f"fold{k}"].items()}
    assert len(rec["map_array_sha256"]) == 15


def test_each_panel_carries_the_credit_and_outcome_keys(tmp_path):
    b = build(tmp_path)
    assert _run(b["argv"])[0] == 0
    words = {"TP": ("melanoma", "melanoma"), "FN": ("melanoma", "not melanoma"), "FP": ("not melanoma", "melanoma"),
             "TN": ("not melanoma", "not melanoma")}
    for p in _record(b)["panels"]:
        e = b["sel"]["strata"][p["outcome"]]["selected"]
        assert set(p) == PANEL_KEYS and (p["source"], p["split"]) == ("isic2017", "train")
        assert p["isic_id"] == e["isic_id"] and p["retrieved_utc"] == e["retrieved_utc"] and p["heldout_fold"] == 1
        assert (p["label"], p["prediction"]) == words[p["outcome"]]
        if e["copyright_license"] == "CC-BY":
            assert p["licence"] == "CC-BY-4.0" and p["attribution"].startswith("Contributor, CC BY 4.0 (")
            assert CR.CC_BY_URL in p["attribution"] and CR.NOTICE in p["attribution"]
        else:
            assert p["licence"] == "CC0-1.0" and p["attribution"] == ""


def test_the_caption_goes_only_under_the_records_root_with_label_prediction_and_credits(tmp_path):
    b = build(tmp_path)
    assert _run(b["argv"])[0] == 0
    cap = b["cap"].read_text(encoding="ascii")
    assert cap.startswith("Exploratory, post hoc.") and cap.count("out-of-fold prediction") == 4
    assert CR.NOTICE in cap and CR.CC_BY_URL in cap and "cnxt_grid" in cap
    assert "caption" not in " ".join(_tree(b["out"]))


def test_the_record_passes_the_pipelines_own_case_figure_check(tmp_path):
    PA = _pipeline()
    b = build(tmp_path)
    assert _run(b["argv"])[0] == 0
    PA.check_release("isic2017", "case_figure", _files(b["out"]))


def test_the_figure_bytes_are_deterministic(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a, b = build(tmp_path / "a"), build(tmp_path / "b")
    assert _run(a["argv"])[0] == 0 and _run(b["argv"])[0] == 0
    for name in (CR.PDF, CR.SVG):
        assert (a["out"] / CR.DIR / name).read_bytes() == (b["out"] / CR.DIR / name).read_bytes()


def test_the_release_mode_writes_a_pipeline_manifest_once(tmp_path):
    b = build(tmp_path)
    assert _run(b["argv"])[0] == 0
    rel = ["--mode", "release", "--out-dir", str(b["out"]), "--pass-note", NOTE]
    rc, lines = _run(rel)
    assert rc == 0 and lines[0].startswith("CASE_FIGURE_RELEASE_OK release_json_sha256 ")
    man = json.loads((b["out"] / "RELEASE.json").read_bytes())
    assert set(man) == {"schema", "study", "point", "seed", "synthetic", "created_utc", "release_rule", "pass_note",
                        "files"}
    assert (man["study"], man["point"], man["seed"], man["synthetic"]) == ("isic2017", "case_figure", 1, False)
    assert [f["path"] for f in man["files"]] == sorted(f"results/case_figure/{n}" for n in (CR.PDF, CR.SVG, CR.RECORD))
    assert all(set(f) == {"path", "bytes", "sha256"} for f in man["files"])
    assert _run(rel)[0] == 2                                     # never overwritten
    assert _run(["--mode", "release", "--out-dir", str(b["out"]), "--pass-note", "pending"])[0] == 2


@pytest.mark.parametrize("fn, strata, code, text", [
    (None, {"TP": IDS[0:6], "FN": [], "FP": IDS[6:18], "TN": IDS[18:24]}, "no_candidates",
     "no eligible CC0/CC BY image"),
    ("nc", None, "empty", "no eligible CC0/CC BY image"),
    ("down", None, "unreachable", "no usable licence answer before an eligible image")])
def test_an_empty_stratum_renders_the_rest_and_records_the_ruled_disposition(tmp_path, fn, strata, code, text):
    b = build(tmp_path, strata=strata, fn=fn)
    rc, lines = _run(b["argv"])
    assert rc == 0 and len(lines) == 1
    rec = _record(b)
    assert [p["outcome"] for p in rec["panels"]] == ["TP", "FP", "TN"]
    walked = b["sel"]["strata"]["FN"]["n_walked"]
    assert rec["empty_strata"] == [{"outcome": "FN", "disposition": text, "code": code, "n_walked": walked}]
    assert walked == {"no_candidates": 0, "empty": 6, "unreachable": 1}[code]
    assert f"No FN panel: {text} under the declared rule; nothing is substituted." in \
        b["cap"].read_text(encoding="ascii")
    assert lines[0].startswith("CASE_FIGURE_RENDER_OK files 3 record_sha256 ")      # words and the hash only


@pytest.mark.parametrize("fn, strata", [(None, {"TP": IDS[0:6], "FN": [], "FP": IDS[6:18], "TN": IDS[18:24]}),
                                        ("nc", None)])
def test_a_record_with_an_empty_stratum_passes_the_pipelines_check(tmp_path, fn, strata):
    PA = _pipeline()
    b = build(tmp_path, strata=strata, fn=fn)
    assert _run(b["argv"])[0] == 0
    PA.check_release("isic2017", "case_figure", _files(b["out"]))


@pytest.mark.parametrize("case", ["rule_pin", "table_pin", "selection_pin", "panels", "not_empty", "no_row"])
def test_refusals_write_nothing(tmp_path, case):
    b = build(tmp_path)
    argv = list(b["argv"])
    if case == "rule_pin":
        argv = _set(argv, "--expect-rule-sha256", "f" * 64)
    elif case == "table_pin":
        argv = _set(argv, "--expect-table-sha256", "f" * 64)
    elif case == "selection_pin":
        argv = _set(argv, "--expect-selection-sha256", "f" * 64)
    elif case == "panels":
        (tmp_path / "panels.npz").write_bytes((tmp_path / "panels.npz").read_bytes() + b"x")
    elif case == "not_empty":
        (b["out"] / "x.txt").write_text("x", encoding="ascii")
    else:
        argv = _set(argv, "--amendment-row", " ")
    before = _tree(b["out"])
    rc, lines = _run(argv)
    assert rc == 2 and lines[0].startswith("CASE_FIGURE_RENDER_REFUSED")
    assert _tree(b["out"]) == before and not b["cap"].exists()


@pytest.mark.parametrize("case", ["out_parent", "out_name", "cap_records_root", "cap_outside", "cap_coordination",
                                  "cap_release", "cap_clone", "cap_exists"])
def test_the_location_guards_refuse_and_write_nothing(tmp_path, case):
    """LOW-1 and MEDIUM-4 (integrator 161430Z, 161634Z, 161737Z)."""
    b = build(tmp_path)
    argv, cap = list(b["argv"]), b["cap"]
    if case == "out_parent":
        other = tmp_path / "elsewhere" / RELEASE
        other.mkdir(parents=True)
        argv = _set(argv, "--out-dir", str(other))
    elif case == "out_name":
        other = b["evidence"] / "20261121-090000Z_RESULTS_RELEASE_ISIC_test_opening"
        other.mkdir()
        argv = _set(argv, "--out-dir", str(other))
    elif case == "cap_records_root":
        cap = b["records"] / "caption.txt"
    elif case == "cap_outside":
        cap = tmp_path / "caption.txt"
    elif case == "cap_coordination":
        argv = _set(argv, "--coordination-root", str(b["records"] / "case_figure_x"))
    elif case == "cap_release":
        argv = _set(argv, "--records-root", str(tmp_path))
        cap = b["out"] / "caption.txt"
    elif case == "cap_clone":
        argv = _set(argv, "--records-root", str(CR.REPO.parent))
        cap = CR.REPO / "isic" / "tests" / "case_figure_caption_guard_never_written.txt"
    else:
        cap.write_text("x", encoding="ascii")
    argv = _set(argv, "--caption-out", str(cap))
    before = cap.exists()
    rc, lines = _run(argv)
    assert rc == 2 and lines == ["CASE_FIGURE_RENDER_REFUSED RenderRefused"]
    assert not _tree(b["out"]) and cap.exists() == before


def test_a_selected_image_that_is_not_an_eligible_table_entry_is_refused(tmp_path):
    def swap(rec):
        rec["strata"]["TP"]["selected"]["copyright_license"] = "CC-BY-NC"
    b = build(tmp_path, mutate=swap)
    rc, lines = _run(b["argv"])
    assert rc == 2 and lines == ["CASE_FIGURE_RENDER_REFUSED RenderRefused"] and not _tree(b["out"])


@pytest.mark.parametrize("mut", [lambda r: r.update(licence_table_sha256="0" * 64), lambda r: r.update(maps_source="B"),
                                 lambda r: r.pop("map_inputs_sha256"), lambda r: r.pop("fold_records_sha256"),
                                 lambda r: r.update(fold_complete_receipts_sha256=["1" * 64] * 4)])
def test_a_selection_with_a_wrong_binding_or_maps_source_is_refused(tmp_path, mut):
    b = build(tmp_path, mutate=mut)
    assert _run(b["argv"])[0] == 2 and not _tree(b["out"]) and not b["cap"].exists()


def test_extra_panel_rows_are_refused(tmp_path):
    b = build(tmp_path, strata={"TP": IDS[0:6], "FN": [], "FP": IDS[6:18], "TN": IDS[18:24]})
    with np.load(tmp_path / "panels.npz") as z:
        d = {k: z[k] for k in z.files}
    d["FN_canvas"] = d["TP_canvas"]
    buf = io.BytesIO()
    np.savez(buf, **d)
    data = buf.getvalue()
    (tmp_path / "panels.npz").write_bytes(data)
    rec = json.loads((tmp_path / "selection.json").read_bytes())
    rec["panels_sha256"] = hashlib.sha256(data).hexdigest()
    sdata = CF.record_bytes(rec)
    (tmp_path / "selection.json").write_bytes(sdata)
    argv = _set(b["argv"], "--expect-selection-sha256", hashlib.sha256(sdata).hexdigest())
    assert _run(argv)[0] == 2 and not _tree(b["out"])


# ---- Design 5B, the style of Figures 1-2 (Claude main 20261124-203215Z section 3; synthetic inputs only)
def _svg_mm(data: bytes) -> tuple[float, float]:
    tag = re.search(rb"<svg\b[^>]*>", data).group(0)
    return tuple(float(re.search(rb'\b' + k + rb'="([0-9.]+)pt"', tag).group(1)) * 25.4 / 72
                 for k in (b"width", b"height"))


def test_the_board_is_built_at_its_printed_size_in_century_gothic(tmp_path):
    b = build(tmp_path)
    assert _run(b["argv"])[0] == 0
    d = b["out"] / CR.DIR
    svg, pdf = (d / CR.SVG).read_bytes(), (d / CR.PDF).read_bytes()
    w, h = _svg_mm(svg)
    assert abs(w - 184.6) < 0.05 and h <= 114.8          # the printed width; no taller than the present figure
    svg.decode("ascii")
    assert b"Century Gothic" in svg and b"CenturyGothic" in pdf


def test_the_board_carries_the_label_and_prediction_words_and_no_image_id(tmp_path):
    b = build(tmp_path)
    assert _run(b["argv"])[0] == 0
    svg = (b["out"] / CR.DIR / CR.SVG).read_text(encoding="ascii")
    for word in ("Out-of-fold prediction", "Label", "not melanoma", "true positive (TP)", "false negative (FN)",
                 "false positive (FP)", "true negative (TN)", "readout", "decoded features", "rule that fired",
                 "PROVISIONAL", "gate tier"):
        assert word in svg
    assert "class 1" not in svg                          # the consequent prints as its class word (PI look verdict)
    assert not any(i in svg for i in IDS)


def test_an_empty_stratum_keeps_its_card_with_the_ruled_sentence(tmp_path):
    b = build(tmp_path, fn="nc")
    assert _run(b["argv"])[0] == 0
    svg = (b["out"] / CR.DIR / CR.SVG).read_text(encoding="ascii")
    assert "No FN panel:" in svg and "false negative (FN)" in svg


def _foreign_features(sel: dict) -> None:
    for case in sel["cases"].values():
        case["symbol_attributes"] = ["a", "b", "c"]


def test_a_decoded_feature_outside_the_registry_is_refused(tmp_path):
    b = build(tmp_path, mutate=_foreign_features)
    rc, lines = _run(b["argv"])
    assert rc == 2 and lines == ["CASE_FIGURE_RENDER_REFUSED RenderRefused"]
    assert _tree(b["out"]) == [] and not b["cap"].exists()


def test_a_missing_font_file_refuses_and_writes_nothing(tmp_path, monkeypatch):
    b = build(tmp_path)
    (tmp_path / "no_fonts").mkdir()
    monkeypatch.setenv("PIXTRA_FONT_DIR", str(tmp_path / "no_fonts"))
    rc, lines = _run(b["argv"])
    assert rc == 2 and lines == ["CASE_FIGURE_RENDER_REFUSED FileNotFoundError"]
    assert _tree(b["out"]) == [] and not b["cap"].exists()
