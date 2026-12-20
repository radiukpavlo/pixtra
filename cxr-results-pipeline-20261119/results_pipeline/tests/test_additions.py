"""PI FINAL 20261120-1655 additions (integrator rulings 151100Z): release points, receipt binding, NOT RUN
declarations, the cut-off, the case-figure exception and the proposed slots. Synthetic inputs only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from results_pipeline import additions as AD
from results_pipeline.build import build
from results_pipeline.common import AGGREGATE_CUTOFF, CELLS, POST_HOC_LABEL, RefuseError
from results_pipeline.fmt import load_format
from results_pipeline.ledger import Ledger
from results_pipeline.release import load_release
from results_pipeline.tests import fixtures as FX

HEX = "a" * 64
PASS = f"requests/20261124-100000Z_Claude_main_to_standin_integrator_FOLDER_CHECK_PASS.md (sha256 {HEX})"
DECIDED = f"requests/20261124-060100Z_standin_integrator_to_RESULTS_PIPELINE_lane_CUTOFF_NOT_RUN.md (sha256 {HEX})"


def release(root: Path, study: str, point: str, files: dict[str, Any], *, created: str = "2026-11-24T09:00:00Z",
            pass_note: str = PASS) -> Path:
    seed = 1 if study == "isic2017" else None
    rule = {"new_fits": FX.NF_RULE, "ham10000": FX.ham_rule()}.get(point, "SYNTHETIC test release")
    FX.write_release(root, study, point, files, seed=seed,          # new_fits and ham10000 cite their plans
                     release_rule=rule)
    man = json.loads((root / "RELEASE.json").read_text(encoding="ascii"))
    man.update(created_utc=created, pass_note=pass_note)
    (root / "RELEASE.json").write_bytes(FX.dumps(man))
    return root


def declaration(point: str, **kw: Any) -> dict:
    doc = {"addition": point, "reason": "not finished by the 24 Nov 06:00Z cut-off", "decided_by":
           "stand-in integrator", "record": DECIDED, "created_utc": "2026-11-24T06:01:00Z"}
    doc.update(kw)
    return doc


def new_fits_files(**receipt_kw: Any) -> dict[str, Any]:
    """The 24-file new_fits release in the producer's layout (fixtures.new_fits_release_files); ``receipt_kw``
    changes the seed-1 receipt."""
    files = FX.new_fits_release_files()
    files["results/new_fits/seed1/NEWTRAIN_ANALYZE_RECEIPT.json"].update(receipt_kw)
    return files


def test_label_and_cutoff_constants() -> None:
    assert POST_HOC_LABEL == "Exploratory, post hoc."
    assert AGGREGATE_CUTOFF == "2026-11-25T12:00:00Z"


def test_points_and_proposed_slot_grammar() -> None:
    assert AD.POINTS == {"isic2017": ("attribution", "ham10000", "case_figure", "new_fits"),
                         "cxr_prelim": ("attribution", "chexlocalize")}
    keys = set(AD.SLOT_KEYS)
    assert len(keys) == len(AD.SLOT_KEYS) == 546       # PI FINAL 2344: CheXlocalize 32 -> 160 (method token)
    assert {"isic-attr-del-ig-cnxt_grid", "cxr-attr-diff-mass-gradcam-rn50_gap", "isic-ham-links",
            "isic-ham-auroc-mel-full-cnxt_gap", "cxr-chexloc-miou-consolidation-gradcam-cnxt_grid",
            "isic-cbm-oof-concept-auroc-streaks-rn50", "isic-abl-rho-oof-8x8-cnxt",
            "isic-seeds-abl-rb-qualcov-2x2-rn50"} <= keys
    assert not any(k.startswith("isic-attr-diff-") and "-exact-" in k for k in keys)    # differences against exact
    assert "cxr-chexloc-miou-consolidation-cnxt_grid" not in keys                         # retired (PI FINAL 2344)


# ---------------------------------------------------------------------------------------------- NOT RUN
def test_declaration_prints_not_run(tmp_path: Path) -> None:
    c3 = FX.cxr_c3agg_release(tmp_path / "c3")
    nr = release(tmp_path / "nr", "cxr_prelim", "chexlocalize",
                 {"results/chexlocalize/NOT_RUN_DECLARATION.json": declaration("chexlocalize")},
                 created="2026-11-26T08:00:00Z")                 # a declaration may follow the cut-off
    out = tmp_path / "out"
    build([c3, nr], out, allow_synthetic=True)
    vals = (out / "results_values.tex").read_text(encoding="ascii")
    assert r"\resultvalue{cxr-chexloc-miou-airspace_opacity-exact-cnxt_grid}{not run}" in vals
    assert "cxr-attr-mass-exact-cnxt_grid" not in vals                       # no attribution release: MISSING
    assert "slot cxr-chexloc-hit-consolidation-ig-rn50_gap: not run" in (out / "not_run.txt").read_text(encoding="ascii")


@pytest.mark.parametrize(("doc", "match"), [
    (declaration("chexlocalize", record=f"requests/20261124-060100Z_ISIC_lane_to_standin_integrator_X.md "
                                        f"(sha256 {HEX})"), "Claude main or the stand-in integrator"),
    (declaration("chexlocalize", record="requests/x.md"), "record must be"),
    (declaration("chexlocalize", decided_by="ISIC lane 151500Z"), "decided_by must name"),
    (declaration("chexlocalize", decided_by=" "), "decided_by must name"),
    (declaration("attribution"), "is not this release's point"),
    ({**declaration("chexlocalize"), "extra": 1}, "keys must be exactly"),
    (declaration("chexlocalize", reason=" "), "reason must be a non-empty string"),
])
def test_declaration_refusals(tmp_path: Path, doc: dict, match: str) -> None:
    root = release(tmp_path / "nr", "cxr_prelim", "chexlocalize",
                   {"results/chexlocalize/NOT_RUN_DECLARATION.json": doc})
    with pytest.raises(RefuseError, match=match):
        load_release(root, allow_synthetic=True)


@pytest.mark.parametrize("record", [DECIDED, DECIDED.replace("standin_integrator_to_RESULTS_PIPELINE_lane",
                                                              "Claude_main_to_standin_integrator")])
def test_declaration_ruled_decided_by_is_accepted(tmp_path: Path, record: str) -> None:
    """Integrator 151700Z: a cut-off miss names Claude main's ruling and FINAL 0938, with a record by either."""
    doc = declaration("new_fits", decided_by="Claude main 150744Z section 3 and PI FINAL 0938", record=record)
    root = release(tmp_path / "nr", "isic2017", "new_fits", {"results/new_fits/NOT_RUN_DECLARATION.json": doc},
                   created="2026-11-26T08:00:00Z",
                   pass_note=PASS.replace("20261124-100000Z", "20261126-080000Z"))   # exempt from the cut-off
    assert load_release(root, allow_synthetic=True).point == "new_fits"


def test_declaration_is_the_only_file(tmp_path: Path) -> None:
    files = new_fits_files()
    files["results/new_fits/NOT_RUN_DECLARATION.json"] = declaration("new_fits")
    with pytest.raises(RefuseError, match="the only file of its release"):
        load_release(release(tmp_path / "r", "isic2017", "new_fits", files), allow_synthetic=True)


# ---------------------------------------------------------------------------------------------- results releases
def test_results_release_binds_and_fills(tmp_path: Path) -> None:
    """The new_fits release (three receipts, 21 outputs) binds and fills its reviewed slots from seed 1; the two
    unfilled families stay MISSING with their reason (Claude main 182143Z)."""
    rel = load_release(release(tmp_path / "nf", "isic2017", "new_fits", new_fits_files()), allow_synthetic=True)
    assert rel.point == "new_fits" and len(rel.files) == 24
    out = tmp_path / "out"
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    build([FX.isic_release(tmp_path / "s1"), tmp_path / "nf"], out, allow_synthetic=True, isic_config=cfg)
    status = {r.split("\t")[0]: r for r in (out / "slot_status.tsv").read_text(encoding="ascii").splitlines()}
    assert "\tOK\t" in status["isic-cbm-oof-auroc-mel-cnxt"]
    assert "MISSING" in status["isic-abl-del-2x2-cnxt"] and "not used in the text" in status["isic-abl-del-2x2-cnxt"]
    assert "isic-cbm-oof-auroc-mel-cnxt" in (out / "results_values.tex").read_text(encoding="ascii")


@pytest.mark.parametrize(("change", "match"), [
    ({"outputs": {}}, "outputs must name every output file"),
    ({"amendment_row": ""}, "amendment_row must name"),
    ({"plan": None}, "plan must name"),
    ({"outputs": {"attribution/cells/cnxt_grid.json": HEX}}, "not exactly the copied files"),
    ({"outputs": {"attribution/ATTRIBUTION_BENCHMARK.json": HEX}}, "does not bind the copied file"),
])
def test_receipt_refusals(tmp_path: Path, change: dict, match: str) -> None:
    """Every point except new_fits keeps the receipt keys, amendment_row and plan included (integrator 182207Z
    item 3 (a)); shown at the ISIC attribution point."""
    files = FX.isic_attr_files()
    files["results/attribution/ATTRIBUTION_RECEIPT.json"].update(change)
    with pytest.raises(RefuseError, match=match):
        load_release(release(tmp_path / "ia", "isic2017", "attribution", files), allow_synthetic=True)


def test_receipt_required(tmp_path: Path) -> None:
    files = FX.isic_attr_files()
    del files["results/attribution/ATTRIBUTION_RECEIPT.json"]
    with pytest.raises(RefuseError, match="the producer receipt .* is required"):
        load_release(release(tmp_path / "ia", "isic2017", "attribution", files), allow_synthetic=True)


# ---------------------------------------------------------------------------------------------- receipt key forms
# 205836Z section 2, integrator 205939Z: the three producers' own `outputs` key forms (synthetic bytes only)
BENCH, GRIDS, CHEX = FX.dumps({"label": "b"}), FX.dumps({"label": "g"}), FX.dumps({"label": "c"})
ISIC_ATTR = ("isic2017", "attribution", {"ATTRIBUTION_BENCHMARK.json": BENCH},
             {"attribution/ATTRIBUTION_BENCHMARK.json": FX.sha(BENCH),          # attrib_benchmark.py (533b653) l.444-456
              "attribution/cells/cnxt_grid.json": HEX, "attribution/cells/rn50_gap.json": "b" * 64})
CXR_ATTR = ("cxr_prelim", "attribution", {"ATTRIBUTION_BENCHMARK.json": BENCH, "AGGREGATE_GRIDS.json": GRIDS},
            {"results/attribution/ATTRIBUTION_BENCHMARK.json": FX.sha(BENCH),   # s18_attrib_benchmark.py (7aee5cb) l.498
             "results/attribution/AGGREGATE_GRIDS.json": FX.sha(GRIDS)})
CHEXLOC = ("cxr_prelim", "chexlocalize", {"CHEXLOCALIZE_AGGREGATES.json": CHEX},
           {"CHEXLOCALIZE_AGGREGATES.json": FX.sha(CHEX)})                      # release script b51cb146: bare name


def producer_files(study: str, point: str, outs: dict[str, bytes], outputs: dict[str, Any]) -> dict[str, Any]:
    d = AD.directory(study, point)
    files: dict[str, Any] = {d + k: v for k, v in outs.items()}
    files[d + AD.RECEIPTS[(study, point)]] = {"outputs": outputs, "amendment_row": "row 2026-11-21 A",
                                              "plan": "requests/plan.md"}
    return files


@pytest.mark.parametrize("form", [ISIC_ATTR, CXR_ATTR, CHEXLOC], ids=["isic_attribution", "cxr_attribution",
                                                                    "chexlocalize"])
def test_receipt_key_forms_of_the_producers_are_accepted(tmp_path: Path, form: tuple) -> None:
    study, point, outs, outputs = form
    rel = load_release(release(tmp_path / "r", study, point, producer_files(study, point, outs, dict(outputs))),
                       allow_synthetic=True)
    assert rel.point == point and len(rel.files) == len(outs) + 1        # the cells are named, never released


def _without(d: dict, key: str) -> dict:
    return {k: v for k, v in d.items() if k != key}


@pytest.mark.parametrize(("form", "outputs", "match"), [
    # a foreign prefix is not stripped: the copied benchmark is then not named
    (ISIC_ATTR, {**_without(ISIC_ATTR[3], "attribution/ATTRIBUTION_BENCHMARK.json"),
                 "other/ATTRIBUTION_BENCHMARK.json": FX.sha(BENCH)}, "not exactly the copied files"),
    (ISIC_ATTR, {**_without(ISIC_ATTR[3], "attribution/ATTRIBUTION_BENCHMARK.json"),
                 "results/new_fits/ATTRIBUTION_BENCHMARK.json": FX.sha(BENCH)}, "not exactly the copied files"),
    # an uncopied entry that is not a per-cell file of the ISIC attribution point
    (ISIC_ATTR, {**ISIC_ATTR[3], "attribution/ATTRIB_RESULT.json": HEX}, "neither copied nor a named-but-not-released"),
    (ISIC_ATTR, {**ISIC_ATTR[3], "attribution/cells/sub/cnxt_grid.json": HEX}, "neither copied nor"),
    (CXR_ATTR, {**CXR_ATTR[3], "results/attribution/cells/cnxt_grid.json": HEX}, "neither copied nor"),
    (CHEXLOC, {**CHEXLOC[3], "cells/cnxt_grid.json": HEX}, "neither copied nor"),
    # a hash that does not bind, a copied output not named, one name twice
    (ISIC_ATTR, {**ISIC_ATTR[3], "attribution/ATTRIBUTION_BENCHMARK.json": HEX}, "does not bind the copied file"),
    (CXR_ATTR, _without(CXR_ATTR[3], "results/attribution/AGGREGATE_GRIDS.json"), "not exactly the copied files"),
    (ISIC_ATTR, {**ISIC_ATTR[3], "ATTRIBUTION_BENCHMARK.json": FX.sha(BENCH)}, "twice"),
], ids=["foreign_prefix", "other_point_prefix", "unknown_entry", "nested_cell", "cell_at_cxr_attribution",
        "cell_at_chexlocalize", "hash_mismatch", "copied_not_named", "named_twice"])
def test_receipt_key_refusals(tmp_path: Path, form: tuple, outputs: dict, match: str) -> None:
    study, point, outs, _ = form
    root = release(tmp_path / "r", study, point, producer_files(study, point, outs, outputs))
    with pytest.raises(RefuseError, match=match):
        load_release(root, allow_synthetic=True)


def test_receipt_name_strips_only_the_points_own_directory() -> None:
    assert AD.receipt_name("isic2017", "attribution", "attribution/cells/x.json") == "cells/x.json"
    assert AD.receipt_name("cxr_prelim", "attribution", "results/attribution/X.json") == "X.json"
    assert AD.receipt_name("isic2017", "new_fits", "seed1/cbm_cnxt.json") == "seed1/cbm_cnxt.json"
    assert AD.receipt_name("isic2017", "attribution", "results/new_fits/X.json") == "results/new_fits/X.json"
    with pytest.raises(RefuseError, match="must be a string"):
        AD.receipt_name("isic2017", "attribution", 7)


@pytest.mark.parametrize(("created", "pass_note", "match"), [
    ("2026-11-25T12:00:01Z", PASS, "created_utc .* is after the cut-off"),
    ("2026-11-25 10:00", PASS, "created_utc must be"),
    ("2026-11-25T11:00:00Z", PASS.replace("20261124-100000Z", "20261125-120001Z"), "pass note .* after the cut-off"),
    ("2026-11-25T11:00:00Z", "SYNTHETIC: no pass note", "pass_note must read"),
])
def test_cutoff_refusals(tmp_path: Path, created: str, pass_note: str, match: str) -> None:
    root = release(tmp_path / "nf", "isic2017", "new_fits", new_fits_files(), created=created, pass_note=pass_note)
    with pytest.raises(RefuseError, match=match):
        load_release(root, allow_synthetic=True)


def test_cutoff_boundary_is_allowed(tmp_path: Path) -> None:
    root = release(tmp_path / "nf", "isic2017", "new_fits", new_fits_files(), created=AGGREGATE_CUTOFF,
                   pass_note=PASS.replace("20261124-100000Z", "20261125-120000Z"))
    assert load_release(root, allow_synthetic=True).point == "new_fits"


def test_paths_stay_in_their_point(tmp_path: Path) -> None:
    files = new_fits_files()
    files["results/test_opening/TEST_RESULTS.json"] = {"label": "x"}
    with pytest.raises(RefuseError, match="not on the isic2017 new_fits allowlist"):
        load_release(release(tmp_path / "a", "isic2017", "new_fits", files), allow_synthetic=True)
    with pytest.raises(RefuseError, match="not on the isic2017 attribution allowlist"):
        load_release(release(tmp_path / "b", "isic2017", "attribution", new_fits_files()), allow_synthetic=True)
    root = FX.write_release(tmp_path / "c", "cxr_prelim", "c3agg",
                            {"results/attribution/ATTRIBUTION_BENCHMARK.json": {"label": "x"}})
    with pytest.raises(RefuseError, match="not on the cxr_prelim allowlist"):
        load_release(root, allow_synthetic=True)


# ---------------------------------------------------------------------------------------------- case figure
PDF, SVG = b"%PDF-1.4 synthetic\n", b"<svg xmlns='http://www.w3.org/2000/svg'/>\n"


def panels(**kw: Any) -> list[dict]:
    """Synthetic panels with the credit keys of Claude main 160151Z; TP and FP are CC BY (credited), FN and TN CC0."""
    out = [{"outcome": o, "isic_id": f"SYNTH_{i + 1:04d}", "source": "isic2017", "split": "train",
            "licence": "CC-BY-4.0" if i % 2 == 0 else "CC0-1.0",
            "attribution": f"Synthetic Clinic {i} & Co_; resized, padded and overlaid" if i % 2 == 0 else "",
            "retrieved_utc": "2026-11-20T15:00:00Z",
            # Claude main 161504Z: the caption keys (synthetic words and numbers)
            "label": "SYNLABEL" if i < 2 else 0, "prediction": 0.25 * i if i % 2 else "SYNPRED",
            "heldout_fold": i}
           for i, o in enumerate(("TP", "FN", "FP", "TN"))]
    out[0].update(kw)
    return out


def es(outcome: str, **kw: Any) -> dict:
    """One empty_strata entry (integrator 161536Z, MEDIUM-3); n_walked is synthetic and never asserted on."""
    entry = {"outcome": outcome, "disposition": AD.EMPTY_DISPOSITION, "code": "empty", "n_walked": 0}
    entry.update(kw)
    return entry


def case_files(pdf: bytes = PDF, svg: bytes = SVG, **record_kw: Any) -> dict[str, Any]:
    record = {"figure_sha256": {"pdf": FX.sha(PDF), "svg": FX.sha(SVG)}, "panels": panels(),
              "label": POST_HOC_LABEL, "empty_strata": [],
              "selection_record_sha256": HEX, "rule_record_sha256": "b" * 64, "amendment_row": "row 2026-11-20 D", "plan": "requests/plan.md",
              "fold_record_sha256": {"fold0": HEX, "fold3": HEX},
              "map_array_sha256": {"fold0/gradcam_heldout.npy": HEX, "fold3/grid_contrib_heldout.npy": HEX},
              "outputs": {"fig_isic_cases.pdf": FX.sha(pdf), "fig_isic_cases.svg": FX.sha(svg)}}
    record.update(record_kw)
    return {"results/case_figure/fig_isic_cases.pdf": pdf, "results/case_figure/fig_isic_cases.svg": svg,
            "results/case_figure/CASE_FIGURE_RECORD.json": record}


def test_case_figure_two_files_bound_and_never_decoded(tmp_path: Path) -> None:
    rel = load_release(release(tmp_path / "cf", "isic2017", "case_figure", case_files()), allow_synthetic=True)
    fig = rel.files["results/case_figure/fig_isic_cases.pdf"]
    assert fig.data is None and fig.sha256 == FX.sha(PDF)


@pytest.mark.parametrize(("files", "match"), [
    (case_files(pdf=b"%PDF other\n"), "figure_sha256 does not bind"),
    (case_files(panels=panels(licence="CC-BY-NC-4.0")), "never HAM10000, a test-split image or an NC licence"),
    (case_files(panels=panels(source="ham10000")), "never HAM10000, a test-split image or an NC licence"),
    (case_files(panels=panels()[:3]), "name each of TP, FN, FP and TN exactly once"),
    (case_files(panels=panels(split="test")), "a test-split image"),
    (case_files(selection_record_sha256="abc"), "selection_record_sha256 must bind"),
    (case_files(rule_record_sha256=None), "rule_record_sha256 must bind the rule record"),
    (case_files(rule_record_sha256="B" * 64), "rule_record_sha256 must bind the rule record"),
    (case_files(fold_record_sha256={}), "fold_record_sha256 must map every fold record"),
    (case_files(map_array_sha256={"a.npy": "XYZ"}), "map_array_sha256 must map every map array"),
    (case_files(map_array_sha256=None), "map_array_sha256 must map every map array"),
    (case_files(panels=panels(outcome="FN")), "name each of TP, FN, FP and TN exactly once"),
    # LOW-1: the record asserts the label
    (case_files(label=None), "label must be exactly"),
    (case_files(label="Exploratory."), "label must be exactly"),
    # Claude main 160151Z: the credit keys
    (case_files(panels=panels(isic_id="")), "needs its isic_id"),
    (case_files(panels=panels(attribution=None)), "needs an attribution string"),
    (case_files(panels=panels(attribution=" ")), "CC BY, so its attribution must credit the work"),
    (case_files(panels=panels(retrieved_utc="2026-11-20")), "needs retrieved_utc"),
    (case_files(panels=panels(retrieved_utc="2026-11-31T10:00:00Z")), "needs retrieved_utc"),
    # Claude main 161504Z: the caption keys
    (case_files(panels=panels(label=None)), "needs label"),
    (case_files(panels=panels(label=" ")), "needs label"),
    (case_files(panels=panels(label=0.5)), "needs label"),
    (case_files(panels=panels(prediction=None)), "needs prediction"),
    (case_files(panels=panels(prediction=True)), "needs prediction"),
    (case_files(panels=panels(prediction=float("nan"))), "needs prediction"),
    (case_files(panels=panels(heldout_fold=-1)), "needs heldout_fold"),
    (case_files(panels=panels(heldout_fold="2")), "needs heldout_fold"),
    # Claude main 155532Z option A and the integrator's MEDIUM-3 ruling (161536Z): an empty stratum carries exactly
    # outcome, disposition, code and n_walked, the ruled sentence of its code, never a substitute
    (case_files(panels=[]), "at least one rendered outcome panel"),
    (case_files(empty_strata=None), "empty_strata must be a list"),
    (case_files(panels=panels()[1:], empty_strata=[es("TP", disposition="none found")]), "with its ruled disposition"),
    (case_files(panels=panels()[1:], empty_strata=[es("TP", code="missing")]), "with its ruled disposition"),
    (case_files(panels=panels()[1:], empty_strata=[es("TP", code="unreachable")]), "with its ruled disposition"),
    (case_files(panels=panels()[1:], empty_strata=[es("TP", code="empty",
                                                       disposition=AD.UNREACHABLE_DISPOSITION)]),
     "with its ruled disposition"),
    (case_files(panels=panels()[1:], empty_strata=[es("XX")]), "must carry exactly"),
    (case_files(panels=panels()[1:], empty_strata=[{k: v for k, v in es("TP").items() if k != "code"}]),
     "must carry exactly"),
    (case_files(panels=panels()[1:], empty_strata=[{**es("TP"), "extra": 1}]), "must carry exactly"),
    (case_files(panels=panels()[1:], empty_strata=[es("TP", n_walked=-1)]), "n_walked must be an integer >= 0"),
    (case_files(panels=panels()[1:], empty_strata=[es("TP", n_walked="3")]), "n_walked must be an integer >= 0"),
    (case_files(panels=panels()[1:], empty_strata=[es("TP", n_walked=True)]), "n_walked must be an integer >= 0"),
    (case_files(empty_strata=[es("TP")]), "name each of TP, FN, FP and TN exactly once"),
])
def test_case_figure_refusals(tmp_path: Path, files: dict, match: str) -> None:
    with pytest.raises(RefuseError, match=match):
        load_release(release(tmp_path / "cf", "isic2017", "case_figure", files), allow_synthetic=True)


@pytest.mark.parametrize(("code", "disposition"), [
    ("empty", "no eligible CC0/CC BY image"),
    ("no_candidates", "no eligible CC0/CC BY image"),
    ("unreachable", "no usable licence answer before an eligible image"),
])
def test_case_figure_empty_stratum_is_recorded_not_substituted(tmp_path: Path, code: str, disposition: str) -> None:
    """Option A (MEDIUM-3): three rendered panels and one empty stratum pass, on the empty and the unreachable paths;
    the walked count is checked by type only and never reaches the panels."""
    files = case_files(panels=[p for p in panels() if p["outcome"] != "FP"],
                       empty_strata=[es("FP", code=code, disposition=disposition)])
    rel = load_release(release(tmp_path / "cf", "isic2017", "case_figure", files), allow_synthetic=True)
    rec = rel.files["results/case_figure/CASE_FIGURE_RECORD.json"].data
    assert [p["outcome"] for p in AD.case_panels(rec)] == ["TP", "FN", "TN"]
    assert all("n_walked" not in p for p in AD.case_panels(rec))


def test_case_figure_credit_rows_in_figsources(tmp_path: Path) -> None:
    """Integrator 160400Z item 5: one row per rendered panel (placement "case figure", stratum = outcome), CC0 prints
    "none required", an empty stratum has no row and no count, and the caption carries the label (LOW-1)."""
    files = case_files(panels=[p for p in panels() if p["outcome"] != "FP"], empty_strata=[es("FP")])
    cf = release(tmp_path / "cf", "isic2017", "case_figure", files)
    out = tmp_path / "out"
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    build([FX.isic_release(tmp_path / "s1"), cf], out, allow_synthetic=True, isic_config=cfg)
    tex = FX.table_tex(out / "tables" / "supp_isic_figsources.tex")
    md = (out / "tables" / "supp_isic_figsources.md").read_text(encoding="ascii")
    rows = [r for r in tex.splitlines() if " & case figure & " in r]
    assert rows == [
        ("SYNTH\\_0001 & TP & case figure & CC-BY-4.0 & Synthetic Clinic 0 \\& Co\\_; resized, padded and overlaid "
         "& 2026-11-20T15:00:00Z \\\\"),
        "SYNTH\\_0002 & FN & case figure & CC0-1.0 & none required & 2026-11-20T15:00:00Z \\\\",
        "SYNTH\\_0004 & TN & case figure & CC0-1.0 & none required & 2026-11-20T15:00:00Z \\\\"]
    assert " & FP & " not in tex and "n_walked" not in tex and "n_walked" not in md
    assert POST_HOC_LABEL in tex and POST_HOC_LABEL in md
    assert "| SYNTH_0002 | FN | case figure | CC0-1.0 | none required | 2026-11-20T15:00:00Z |" in md
    assert "SYNTH\\_S002" in tex                                      # the selection-record rows stay
    status = (out / "slot_status.tsv").read_text(encoding="ascii") + (out / "not_run.txt").read_text(encoding="ascii")
    assert "n_walked" not in status


def test_case_caption_file_is_built_in_figure_order(tmp_path: Path) -> None:
    """Claude main 161504Z (MEDIUM-4): fig_isic_cases_caption.tex, one line per panel in TP, FN, FP, TN order and the
    ruled disposition for an empty stratum (never its count); synthetic record only."""
    files = case_files(panels=[p for p in panels() if p["outcome"] != "FP"],
                       empty_strata=[es("FP", code="unreachable", disposition=AD.UNREACHABLE_DISPOSITION)])
    cf = release(tmp_path / "cf", "isic2017", "case_figure", files)
    out = tmp_path / "out"
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    build([FX.isic_release(tmp_path / "s1"), cf], out, allow_synthetic=True, isic_config=cfg)
    cap = (out / "fig_isic_cases_caption.tex").read_text(encoding="ascii").splitlines()
    assert cap[0].startswith("% fig_isic_cases_caption.tex -- generated by results_pipeline")
    assert any("SYNTHETIC" in x for x in cap[:3])
    body = [x for x in cap if not x.startswith("%")]
    assert body == ["TP: SYNTH\\_0001, held-out fold 0; label SYNLABEL; prediction SYNPRED.",
                    "FN: SYNTH\\_0002, held-out fold 1; label SYNLABEL; prediction 0.250.",
                    "FP: no usable licence answer before an eligible image.",
                    "TN: SYNTH\\_0004, held-out fold 3; label 0; prediction 0.750."]
    assets = json.loads((out / "assets.json").read_text(encoding="ascii"))
    assert "fig_isic_cases_caption.tex" in assets["files"]
    assert_no_outcome_next_to_an_id(out, n_id_rows=3 + 3)
    for name in ("slot_status.tsv", "not_run.txt", "missing.txt"):
        text = (out / name).read_text(encoding="ascii")
        assert "SYNTH_0001" not in text and "SYNLABEL" not in text and "n_walked" not in text, name


def assert_no_outcome_next_to_an_id(out: Path, n_id_rows: int) -> None:
    """Integrator 162718Z / Claude main 162754Z: no provenance row carries an outcome, label or prediction next to
    an isic_id; the id rows keep exactly the id and the credit keys."""
    rows = json.loads((out / "number_provenance.json").read_text(encoding="ascii"))["rows"]
    id_rows = [r for r in rows if "CASE_FIGURE_RECORD" in str(r.get("source"))]
    assert len(id_rows) == n_id_rows
    for r in id_rows:
        assert set(json.loads(r["raw"])) == {"isic_id", "licence", "attribution", "retrieved_utc"}, r
        # integrator 165552Z (F1), Claude main 165707Z: a neutral place and a pointer by isic_id, never a panel index
        assert r["place"] in ("case_figure/credit", "case_figure/caption"), r
        assert r["pointer"] == "/panels[isic_id=" + json.loads(r["raw"])["isic_id"] + "]", r
        words = set(str(r["printed"]).replace("|", " ").split()) | set(str(r["place"]).split("/"))
        assert not words & {"TP", "FN", "FP", "TN", "outcome", "label", "prediction"}, r
        assert "SYNLABEL" not in json.dumps(r) and "SYNPRED" not in json.dumps(r), r
    csv_text = (out / "number_provenance.csv").read_text(encoding="ascii")
    assert "SYNLABEL" not in csv_text and "SYNPRED" not in csv_text
    assert not any(f"{o} | case figure" in csv_text or f"| {o} |" in csv_text for o in ("TP", "FN", "FP", "TN"))


def test_case_provenance_is_ordered_by_id_not_by_figure_position(tmp_path: Path) -> None:
    """Integrator 165552Z (F1), Claude main 165707Z: the ids run against the figure order here (TP has the largest
    id), so a provenance in figure order would show; the built table and caption keep the figure order."""
    ps = panels()
    for p, new_id in zip(ps, ("SYNTH_0004", "SYNTH_0003", "SYNTH_0002", "SYNTH_0001"), strict=True):
        p["isic_id"] = new_id
    cf = release(tmp_path / "cf", "isic2017", "case_figure", case_files(panels=ps))
    out = tmp_path / "out"
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    build([FX.isic_release(tmp_path / "s1"), cf], out, allow_synthetic=True, isic_config=cfg)
    rows = json.loads((out / "number_provenance.json").read_text(encoding="ascii"))["rows"]
    for asset in ("supp_isic_figsources", "fig_isic_cases_caption.tex"):
        ids = [json.loads(r["raw"])["isic_id"] for r in rows
               if r["asset"] == asset and "CASE_FIGURE_RECORD" in str(r.get("source"))]
        assert ids == ["SYNTH_0001", "SYNTH_0002", "SYNTH_0003", "SYNTH_0004"], asset
    assert_no_outcome_next_to_an_id(out, n_id_rows=4 + 4)
    tex = FX.table_tex(out / "tables" / "supp_isic_figsources.tex")
    assert [r.split(" & ")[0] for r in tex.splitlines() if " & case figure & " in r] == [
        "SYNTH\\_0004", "SYNTH\\_0003", "SYNTH\\_0002", "SYNTH\\_0001"]                # figure order: TP, FN, FP, TN
    cap = [x for x in (out / "fig_isic_cases_caption.tex").read_text(encoding="ascii").splitlines()
           if not x.startswith("%")]
    assert [x.split(",")[0] for x in cap] == ["TP: SYNTH\\_0004", "FN: SYNTH\\_0003", "FP: SYNTH\\_0002",
                                              "TN: SYNTH\\_0001"]


def test_no_caption_file_without_case_figure(tmp_path: Path) -> None:
    out = tmp_path / "out"
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    build([FX.isic_release(tmp_path / "s1")], out, allow_synthetic=True, isic_config=cfg)
    assert not (out / "fig_isic_cases_caption.tex").exists()


@pytest.mark.parametrize("bad", [{"isic_id": ""}, {"heldout_fold": -1}, {"split": "test"}, {"retrieved_utc": "x"}])
def test_release_check_never_prints_outcome_label_or_prediction(tmp_path: Path, bad: dict) -> None:
    """Claude main 161504Z: a refusal names the panel index and the key, never outcome, label or prediction."""
    files = case_files(panels=panels(outcome="TP", label="SYNLABEL", prediction="SYNPRED", **bad))
    with pytest.raises(RefuseError) as exc:
        load_release(release(tmp_path / "cf", "isic2017", "case_figure", files), allow_synthetic=True)
    msg = str(exc.value)
    assert "SYNLABEL" not in msg and "SYNPRED" not in msg and "'TP'" not in msg and ": TP" not in msg


def test_figsources_without_case_figure_has_no_label(tmp_path: Path) -> None:
    out = tmp_path / "out"
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    build([FX.isic_release(tmp_path / "s1")], out, allow_synthetic=True, isic_config=cfg)
    tex = FX.table_tex(out / "tables" / "supp_isic_figsources.tex")
    assert POST_HOC_LABEL not in tex and " & case figure & " not in tex


def test_post_hoc_table_without_label_is_refused() -> None:
    from results_pipeline import supp_tables as ST
    t = ST.Table("supp_x", "Caption without the label.", ["A"], [["1"]], post_hoc=True)
    with pytest.raises(RefuseError, match="must carry 'Exploratory, post hoc.'"):
        ST.render_latex(t, False)
    with pytest.raises(RefuseError, match="must carry 'Exploratory, post hoc.'"):
        ST.render_markdown(t, False)
    t.caption = POST_HOC_LABEL + " " + t.caption
    assert POST_HOC_LABEL in ST.render_latex(t, False)


# ---------------------------------------------------------------------------------------------- N6, N3, N1
@pytest.mark.parametrize(("reason", "ok"), [
    ("x" * AD.REASON_MAX, True),
    ("compute cut-off passed before the run finished (24 Nov, commit 0a1b2c3)", True),
    ("x" * (AD.REASON_MAX + 1), False),
    ("cut-off missed " + chr(0xE9), False),
    ("cut-off\tmissed", False),
    ("line one\nline two", False),
])
def test_declaration_reason_is_bounded_printable_ascii(tmp_path: Path, reason: str, ok: bool) -> None:
    """N6 (Claude main 160025Z section 1): at most 300 printable ASCII characters; digits are allowed."""
    root = release(tmp_path / "nr", "cxr_prelim", "chexlocalize",
                   {"results/chexlocalize/NOT_RUN_DECLARATION.json": declaration("chexlocalize", reason=reason)})
    if ok:
        assert load_release(root, allow_synthetic=True).point == "chexlocalize"
    else:
        with pytest.raises(RefuseError, match="at most 300 printable ASCII"):
            load_release(root, allow_synthetic=True)


@pytest.mark.parametrize("created", ["2026-11-24", "2026-11-00T00:00:00Z", "2026-11-24T25:00:00Z", 20261124])
def test_declaration_created_utc_is_a_calendar_time(tmp_path: Path, created: Any) -> None:
    """N3 (review 155901Z)."""
    root = release(tmp_path / "nr", "cxr_prelim", "chexlocalize",
                   {"results/chexlocalize/NOT_RUN_DECLARATION.json": declaration("chexlocalize", created_utc=created)})
    with pytest.raises(RefuseError, match="created_utc must be a real calendar time"):
        load_release(root, allow_synthetic=True)


@pytest.mark.parametrize(("created", "pass_note", "match"), [
    ("2026-11-00T00:00:00Z", PASS, "created_utc must be a real calendar time"),
    ("2026-11-24T09:00:60Z", PASS, "created_utc must be a real calendar time"),
    ("2026-11-24T09:00:00Z", PASS.replace("20261124-100000Z", "20261124-250000Z"), "not a real calendar time"),
    ("2026-11-24T09:00:00Z", PASS.replace("20261124-100000Z", "20261100-100000Z"), "not a real calendar time"),
])
def test_cutoff_stamps_are_calendar_times(tmp_path: Path, created: str, pass_note: str, match: str) -> None:
    """N1 (review 155901Z): malformed stamps that sort before the cut-off are refused too."""
    root = release(tmp_path / "nf", "isic2017", "new_fits", new_fits_files(), created=created, pass_note=pass_note)
    with pytest.raises(RefuseError, match=match):
        load_release(root, allow_synthetic=True)


def test_figure_files_only_at_the_case_figure_point(tmp_path: Path) -> None:
    files = {"results/attribution/fig_isic_cases.pdf": PDF}
    with pytest.raises(RefuseError, match="not a clean relative .json path"):
        load_release(release(tmp_path / "a", "isic2017", "attribution", files), allow_synthetic=True)
    files = case_files()
    files["results/case_figure/extra.png"] = b"x"
    with pytest.raises(RefuseError, match="not a clean relative .json path"):
        load_release(release(tmp_path / "b", "isic2017", "case_figure", files), allow_synthetic=True)


# ---------------------------------------------------------------------------------------------- the cut-off, all points
def _patch_manifest(root: Path, **kw: Any) -> Path:
    man = json.loads((root / "RELEASE.json").read_text(encoding="ascii"))
    man.update(kw)
    (root / "RELEASE.json").write_bytes(FX.dumps(man))
    return root


@pytest.mark.parametrize(("kw", "match"), [
    ({"created_utc": "2026-11-25T12:00:01Z"}, "created_utc .* is after the cut-off"),
    ({"pass_note": PASS.replace("20261124-100000Z", "20261125-120001Z")}, "pass note .* after the cut-off"),
    ({"pass_note": "SYNTHETIC: no pass note"}, "pass_note must read"),
])
def test_cutoff_binds_the_existing_points(tmp_path: Path, kw: dict, match: str) -> None:
    """Claude main 151043Z section 2: the same two tests for every release point, the four existing ones included."""
    c3 = _patch_manifest(FX.cxr_c3agg_release(tmp_path / "c3"), **kw)
    with pytest.raises(RefuseError, match=match):
        load_release(c3, allow_synthetic=True)
    s1 = _patch_manifest(FX.isic_release(tmp_path / "s1"), **kw)
    with pytest.raises(RefuseError, match=match):
        load_release(s1, allow_synthetic=True)


def test_existing_points_pass_on_time(tmp_path: Path) -> None:
    c3 = _patch_manifest(FX.cxr_c3agg_release(tmp_path / "c3"), created_utc=AGGREGATE_CUTOFF,
                         pass_note=PASS.replace("20261124-100000Z", "20261125-120000Z"))
    assert load_release(c3, allow_synthetic=True).point == "c3agg"


# ---------------------------------------------------------------------------------------------- value pointers
# Integrator 213010Z: final pointers read from the producer code (git show), tested against fixtures shaped like the
# producer's writer; a pointer to a key the producer does not write fails.
ISIC_BENCH = "isic1:results/attribution/ATTRIBUTION_BENCHMARK.json"
ISIC_REC = "isic1:results/attribution/ATTRIBUTION_RECEIPT.json"
ISIC_ATTR = [s for s in AD.SLOTS if s.study == "isic2017" and s.point == "attribution"]


def _attr_ledger(docs: dict[str, Any]) -> Ledger:
    return Ledger(docs, {k: "c" * 64 for k in docs}, load_format(None))


def test_isic_attribution_pointers_resolve_against_the_producer_layout() -> None:
    res = AD.slots(_attr_ledger({ISIC_BENCH: FX.isic_attr_benchmark(), ISIC_REC: {}}))
    assert len(ISIC_ATTR) == 4 * 5 * 4 + 4 * 4 * 4
    not_ok = {s.key: res[s.key].status for s in ISIC_ATTR if res[s.key].status != "OK"}
    assert not_ok == {f"isic-attr-point-occlusion-{c}": "NE" for c in CELLS}        # the producer's NE, never 0
    assert res["isic-attr-mass-exact-cnxt_grid"].text == "0.500 (0.470 to 0.540)"     # lesion region, not a pattern
    assert res["isic-attr-point-exact-cnxt_grid"].text == "0.600 (0.550 to 0.650)"
    assert res["isic-attr-del-exact-cnxt_grid"].text == "0.300 (0.250 to 0.350)"
    assert res["isic-attr-ins-exact-cnxt_grid"].text == "0.700 (0.650 to 0.750)"
    assert res["isic-attr-diff-mass-gradcam-cnxt_grid"].text == "0.470 (0.440 to 0.510)"   # paired_minus_exact
    assert res["isic-attr-diff-del-ig-cnxt_grid"].text == "0.250 (0.200 to 0.300)"
    assert all(res[s.key].status == "MISSING" for s in AD.SLOTS if s.study == "cxr_prelim")   # no CXR release here


def test_isic_attribution_pointers_follow_the_producer_grammar() -> None:
    import re

    shape = re.compile(r"/cells/(cnxt_grid|cnxt_gap|rn50_grid|rn50_gap)/(methods|paired_minus_exact)/"
                       r"(exact|gradcam|gradcampp|ig|occlusion)/(regions/lesion/(mass_share|pointing)|deletion_auc|"
                       r"insertion_auc)")
    for s in ISIC_ATTR:
        vs = AD.value_slot(s)
        assert vs is not None and vs.refs[0].src == ISIC_BENCH and shape.fullmatch(vs.refs[0].ptr), s.key
        assert ("/paired_minus_exact/" in vs.refs[0].ptr) == ("-attr-diff-" in s.key)
        assert "/paired_minus_exact/exact/" not in vs.refs[0].ptr                    # the producer pairs against exact
    # only the reviewed producer layouts have pointers: attribution, CheXlocalize since PI FINAL 2344 (214619Z), and
    # ham10000 since Package P (Claude main 200540Z; test_ham10000)
    assert all(AD.value_slot(s) is None for s in AD.SLOTS
               if s.point not in ("attribution", "chexlocalize", "ham10000"))


def _rename(path: tuple[str, ...], new: str):
    def edit(bench: dict) -> None:
        node = bench
        for k in path[:-1]:
            node = node[k]
        node[new] = node.pop(path[-1])
    return edit


@pytest.mark.parametrize(("edit", "key"), [
    (_rename(("cells", "cnxt_grid", "methods", "exact", "regions", "lesion"), "lesion_mask"),
     "isic-attr-mass-exact-cnxt_grid"),
    (_rename(("cells", "cnxt_grid", "methods", "exact", "regions", "lesion", "pointing"), "pointing_4x4"),
     "isic-attr-point-exact-cnxt_grid"),
    (_rename(("cells", "cnxt_grid", "methods", "exact", "deletion_auc"), "del_auc"), "isic-attr-del-exact-cnxt_grid"),
    (_rename(("cells", "rn50_gap", "paired_minus_exact"), "paired"), "isic-attr-diff-ins-ig-rn50_gap"),
    (_rename(("cells", "cnxt_gap"), "cnxt_gap_x"), "isic-attr-ins-gradcampp-cnxt_gap"),
], ids=["region", "pointing", "deletion", "paired_block", "cell"])
def test_isic_attribution_pointer_to_an_unwritten_key_is_missing(edit, key: str) -> None:
    bench = FX.isic_attr_benchmark()
    edit(bench)
    r = AD.slots(_attr_ledger({ISIC_BENCH: bench, ISIC_REC: {}}))[key]
    assert r.status == "MISSING" and "absent" in r.reason, (key, r.status, r.reason)


def test_isic_attribution_values_in_a_build(tmp_path: Path) -> None:
    attr = release(tmp_path / "attr", "isic2017", "attribution", FX.isic_attr_files())
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    out = tmp_path / "out"
    build([FX.isic_release(tmp_path / "s1"), attr], out, allow_synthetic=True, isic_config=cfg)
    vals = (out / "results_values.tex").read_text(encoding="ascii")
    assert r"\resultvalue{isic-attr-mass-exact-cnxt_grid}{0.500 (0.470 to 0.540)}" in vals
    assert r"\resultvalue{isic-attr-point-occlusion-rn50_gap}{NE}" in vals
    status = (out / "slot_status.tsv").read_text(encoding="ascii")
    row = next(r for r in status.splitlines() if r.startswith("isic-attr-diff-mass-gradcam-cnxt_grid\t"))
    assert row.split("\t")[1] == "OK", row
    prov = json.loads((out / "number_provenance.json").read_text(encoding="ascii"))
    ptrs = {r["pointer"] for r in prov["rows"] if r["slot"] == "isic-attr-mass-exact-cnxt_grid"}
    assert ptrs == {"/cells/cnxt_grid/methods/exact/regions/lesion/mass_share"}


CXR_BENCH = "cxr:results/attribution/ATTRIBUTION_BENCHMARK.json"
CXR_GRIDS = "cxr:results/attribution/AGGREGATE_GRIDS.json"
CXR_REC = "cxr:results/attribution/ATTRIBUTION_RECEIPT.json"
CXR_ATTR = [s for s in AD.SLOTS if s.study == "cxr_prelim" and s.point == "attribution"]


def _cxr_docs(files: dict[str, Any] | None = None) -> dict[str, Any]:
    f = files if files is not None else FX.cxr_attr_files()
    return {CXR_BENCH: json.loads(f["results/attribution/ATTRIBUTION_BENCHMARK.json"]),
            CXR_GRIDS: json.loads(f["results/attribution/AGGREGATE_GRIDS.json"]), CXR_REC: {}}


def test_cxr_attribution_pointers_resolve_against_the_producer_layout() -> None:
    res = AD.slots(_attr_ledger(_cxr_docs()))
    assert len(CXR_ATTR) == 4 * 5 * 4 + 4 * 4 * 4
    not_ok = {s.key: res[s.key].status for s in CXR_ATTR if res[s.key].status != "OK"}
    ne_cell = {s.key for s in CXR_ATTR if s.key.endswith("-rn50_gap")}              # the producer's NE cell (l.300)
    assert len(ne_cell) == 36 and all(not_ok[k] == "NE" for k in ne_cell)
    assert {k for k in not_ok if k not in ne_cell} == {f"cxr-attr-point-ig-{c}" for c in CELLS if c != "rn50_gap"}
    assert res["cxr-attr-mass-exact-cnxt_grid"].text == "0.400 (0.370 to 0.430)"      # patient_weighted with ci
    assert res["cxr-attr-point-exact-cnxt_grid"].text == "0.500 (0.470 to 0.530)"     # cell_hit
    assert res["cxr-attr-del-exact-cnxt_grid"].text == "0.200 (0.150 to 0.250)"
    assert res["cxr-attr-diff-mass-gradcam-cnxt_grid"].text == "0.380 (0.350 to 0.410)"
    assert res["cxr-attr-grids-n-cnxt_grid"].status == "OK" and res["cxr-attr-grids-n-cnxt_grid"].text == "30"
    assert all(res[s.key].status == "MISSING" for s in ISIC_ATTR)                     # no ISIC release here


def test_cxr_grids_n_is_ne_for_an_ne_cell() -> None:
    res = AD.slots(_attr_ledger(_cxr_docs(FX.cxr_attr_files(ne_cell="cnxt_grid"))))
    assert res["cxr-attr-grids-n-cnxt_grid"].status == "NE"
    assert res["cxr-attr-mass-exact-cnxt_grid"].status == "NE"


def test_cxr_attribution_pointers_follow_the_producer_grammar() -> None:
    import re

    shape = re.compile(r"/cells/(cnxt_grid|cnxt_gap|rn50_grid|rn50_gap)/(methods|paired_minus_exact)/"
                       r"(exact|gradcam|gradcampp|ig|occlusion)/(mass_share|cell_hit|deletion_auc|insertion_auc)")
    for s in CXR_ATTR:
        vs = AD.value_slot(s)
        assert vs is not None and vs.refs[0].src == CXR_BENCH and shape.fullmatch(vs.refs[0].ptr), s.key
        assert ("/paired_minus_exact/" in vs.refs[0].ptr) == ("-attr-diff-" in s.key)
        assert [r.ptr for r in vs.ne_at] == ["/cells/" + vs.refs[0].ptr.split("/")[2]]
    g = AD.value_slot(AD.ATTR_GRIDS_N)
    assert g is not None and (g.refs[0].src, g.refs[0].ptr, g.kind) == (CXR_GRIDS, "/cells/cnxt_grid/n_images", "count")
    # integrator 221451Z section 5: the per-grid counts (s18_attrib_benchmark.py at 7aee5cb l.338-343)
    for s, ptr in zip(AD.ATTR_GRIDS_N_PER_GRID, ("/cells/cnxt_grid/exact_grid/n", "/cells/cnxt_grid/gradcam/n"), strict=True):
        vs = AD.value_slot(s)
        assert vs is not None and (vs.refs[0].src, vs.refs[0].ptr, vs.kind) == (CXR_GRIDS, ptr, "count"), s.key
        assert [r.ptr for r in vs.ne_at] == ["/cells/cnxt_grid"]


def _cxr_rename(file: str, path: tuple[str, ...], new: str):
    def edit(docs: dict) -> None:
        node = docs[file]
        for k in path[:-1]:
            node = node[k]
        node[new] = node.pop(path[-1])
    return edit


@pytest.mark.parametrize(("edit", "key"), [
    (_cxr_rename(CXR_BENCH, ("cells", "cnxt_grid", "methods", "exact", "cell_hit"), "pointing"),
     "cxr-attr-point-exact-cnxt_grid"),
    (_cxr_rename(CXR_BENCH, ("cells", "cnxt_grid", "methods", "exact", "mass_share"), "box_mass"),
     "cxr-attr-mass-exact-cnxt_grid"),
    (_cxr_rename(CXR_BENCH, ("cells", "rn50_grid", "paired_minus_exact"), "paired"), "cxr-attr-diff-del-ig-rn50_grid"),
    (_cxr_rename(CXR_GRIDS, ("cells", "cnxt_grid", "n_images"), "n"), "cxr-attr-grids-n-cnxt_grid"),
], ids=["cell_hit", "mass_share", "paired_block", "grids_n"])
def test_cxr_attribution_pointer_to_an_unwritten_key_is_missing(edit, key: str) -> None:
    docs = _cxr_docs()
    edit(docs)
    r = AD.slots(_attr_ledger(docs))[key]
    assert r.status == "MISSING" and "absent" in r.reason, (key, r.status, r.reason)


def test_cxr_attribution_values_in_a_build(tmp_path: Path) -> None:
    attr = release(tmp_path / "attr", "cxr_prelim", "attribution", FX.cxr_attr_files())
    out = tmp_path / "out"
    build([FX.cxr_c3agg_release(tmp_path / "c3"), attr], out, allow_synthetic=True)
    vals = (out / "results_values.tex").read_text(encoding="ascii")
    assert r"\resultvalue{cxr-attr-mass-exact-cnxt_grid}{0.400 (0.370 to 0.430)}" in vals
    assert r"\resultvalue{cxr-attr-grids-n-cnxt_grid}{30}" in vals
    assert r"\resultvalue{cxr-attr-grids-n-exact-cnxt_grid}{29}" in vals          # integrator 221451Z s5
    assert r"\resultvalue{cxr-attr-grids-n-gradcam-cnxt_grid}{28}" in vals
    assert "n_ne_zero_positive_mass" not in vals                                   # not printed
    assert r"\resultvalue{cxr-attr-ins-occlusion-rn50_gap}{NE}" in vals
    prov = json.loads((out / "number_provenance.json").read_text(encoding="ascii"))
    ptrs = {r["pointer"] for r in prov["rows"] if r["slot"] == "cxr-attr-point-exact-cnxt_grid"}
    assert ptrs == {"/cells/cnxt_grid/methods/exact/cell_hit"}


# ---------------------------------------------------------------------------------------------- CheXlocalize
CHEX_RES = "cxr:results/chexlocalize/CHEXLOCALIZE_AGGREGATES.json"
CHEX_REC = "cxr:results/chexlocalize/CHEXLOCALIZE_RELEASE_RECEIPT.json"
CHEX_SLOTS = [s for s in AD.SLOTS if s.study == "cxr_prelim" and s.point == "chexlocalize"]


def _chex_docs(files: dict[str, Any] | None = None) -> dict[str, Any]:
    f = files if files is not None else FX.cxr_chexloc_files()
    return {CHEX_RES: json.loads(f["results/chexlocalize/CHEXLOCALIZE_AGGREGATES.json"]), CHEX_REC: {}}


def test_chexlocalize_pointers_resolve_against_the_producer_layout() -> None:
    """Integrator 214619Z section 3 (PI FINAL 2344): 160 token slots; the three requested cells resolve, the cell not
    requested (rn50_gap) is MISSING; an NE evaluation (occlusion hit, primary cell) is NE, never 0."""
    res = AD.slots(_attr_ledger(_chex_docs()))
    assert len(CHEX_SLOTS) == 4 * 2 * 5 * 4
    for s in CHEX_SLOTS:
        r = res[s.key]
        if s.key.endswith("-rn50_gap"):
            assert r.status == "MISSING" and "absent" in r.reason, s.key
        elif s.key.startswith("cxr-chexloc-hit-") and s.key.endswith("-occlusion-cnxt_grid"):
            assert r.status == "NE" and r.text == "NE", s.key
        else:
            assert r.status == "OK" and " to " in (r.text or ""), (s.key, r.status, r.reason)


def test_chexlocalize_pointers_follow_the_rulings() -> None:
    """View rule all (PIN-4), miou = A_iou (setting A, PIN-7), hit without a setting, mass and point from the
    patient bootstrap; the enclosing evaluation is the NE pointer."""
    import re
    shape = re.compile(r"/cells/(cnxt_grid|cnxt_gap|rn50_grid|rn50_gap)/methods/(exact|gradcam|gradcampp|ig|occlusion)/"
                       r"(A_iou/all/tasks/(Airspace Opacity|Consolidation)|hit/all/tasks/(Airspace Opacity|Consolidation)|"
                       r"ours_patient_bootstrap/all/(Airspace Opacity|Consolidation)/(mass_share|pointing_4x4))")
    for s in CHEX_SLOTS:
        vs = AD.value_slot(s)
        assert vs is not None and vs.refs[0].src == CHEX_RES and shape.fullmatch(vs.refs[0].ptr), s.key
        metric = s.key.split("-")[2]
        leaf = {"miou": "/A_iou/all/", "hit": "/hit/all/", "mass": "/mass_share", "point": "/pointing_4x4"}[metric]
        assert leaf in vs.refs[0].ptr
        if "/tasks/" in vs.refs[0].ptr:
            assert vs.ne_at[0].ptr == vs.refs[0].ptr.split("/tasks/")[0]
        else:
            assert vs.ne_at[0].ptr.endswith("/ours_patient_bootstrap/all")
        assert "B_iou" not in vs.refs[0].ptr and "frontal" not in vs.refs[0].ptr
    assert AD.value_slot(AD.AddSlot("cxr-chexloc-miou-airspace_opacity-cnxt_grid", "cxr_prelim", "chexlocalize",
                                    "retired")) is None           # the un-tokened name is no longer a pointer


@pytest.mark.parametrize(("edit", "key"), [
    (_cxr_rename(CHEX_RES, ("cells", "cnxt_grid", "methods", "exact", "A_iou"), "a_iou"),
     "cxr-chexloc-miou-airspace_opacity-exact-cnxt_grid"),
    (_cxr_rename(CHEX_RES, ("cells", "cnxt_grid", "methods", "gradcam", "A_iou", "all", "tasks", "Consolidation"),
                 "consolidation"), "cxr-chexloc-miou-consolidation-gradcam-cnxt_grid"),
    (_cxr_rename(CHEX_RES, ("cells", "cnxt_gap", "methods", "ig", "ours_patient_bootstrap", "all", "Airspace Opacity",
                            "pointing_4x4"), "pointing"), "cxr-chexloc-point-airspace_opacity-ig-cnxt_gap"),
], ids=["A_iou", "task", "pointing_4x4"])
def test_chexlocalize_pointer_to_an_unwritten_key_is_missing(edit, key: str) -> None:
    docs = _chex_docs()
    edit(docs)
    r = AD.slots(_attr_ledger(docs))[key]
    assert r.status == "MISSING" and "absent" in r.reason, (key, r.status, r.reason)


def test_chexlocalize_values_and_table_in_a_build(tmp_path: Path) -> None:
    chex = release(tmp_path / "chex", "cxr_prelim", "chexlocalize", FX.cxr_chexloc_files())
    out = tmp_path / "out"
    build([FX.cxr_c3agg_release(tmp_path / "c3"), chex], out, allow_synthetic=True)
    vals = (out / "results_values.tex").read_text(encoding="ascii")
    assert r"\resultvalue{cxr-chexloc-miou-airspace_opacity-exact-cnxt_grid}{0.300 (0.250 to 0.350)}" in vals
    assert r"\resultvalue{cxr-chexloc-miou-consolidation-gradcam-cnxt_grid}{0.330 (0.280 to 0.380)}" in vals
    assert r"\resultvalue{cxr-chexloc-hit-consolidation-occlusion-cnxt_grid}{NE}" in vals
    assert r"\resultvalue{cxr-chexloc-status}{run}" in vals
    tex = FX.table_tex(out / "tables" / "supp_cxr_chexlocalize.tex")
    assert POST_HOC_LABEL in tex and "Preliminary, single seed, development-stage." in tex
    assert r"\begin{table}" in tex and tex.count(r"}p{\dimexpr") == 8        # 8 columns, one float
    body = [ln for ln in tex.splitlines() if ln.endswith(r" \\") and not ln.startswith(r"\textbf")]
    assert len(body) == 5 * 3                                                    # 5 methods x (2 pathologies + overall)
    assert body[0].startswith("Exact grid & Airspace Opacity & 0.300 (0.250 to 0.350) & 0.700 (0.650 to 0.750) & ")
    assert body[2].startswith("Exact grid & Overall & 0.305 (0.255 to 0.355) & ")
    assert body[2].split(" & ")[4:6] == ["--", "--"]                            # mass and pointing: no overall
    assert "Occlusion & Airspace Opacity & 0.380 (0.330 to 0.430) & NE & " in tex
    prov = json.loads((out / "number_provenance.json").read_text(encoding="ascii"))
    rows = [r for r in prov["rows"] if r["asset"] == "supp_cxr_chexlocalize"]
    assert len(rows) == 5 * (2 * 6 + 4) and all(r["source"] == CHEX_RES for r in rows)
    # n_rows, n_nan and full_sample_mean stay in the raw provenance only; never printed (Claude main 214231Z)
    assert not any(k in vals + tex for k in ("n_nan", "n_rows", "full_sample_mean"))
    md = (out / "tables" / "supp_cxr_chexlocalize.md").read_text(encoding="ascii")
    assert "| Grad-CAM | Consolidation | 0.330 (0.280 to 0.380) |" in md
    # review 221823Z NIT-1: the bootstrap mean, setting B's rule and the patient-weighted points are stated
    assert "bootstrap mean IoU of setting A" in tex and "when the segmentation or the ground truth is empty" in tex
    assert "patient-weighted, with patient-cluster bootstrap intervals" in tex


def test_chexlocalize_table_is_gated_on_its_release(tmp_path: Path) -> None:
    """Review 221823Z LOW-1, ruled (a) (integrator 221900Z): no CheXlocalize release -> no table; a NOT_RUN
    declaration -> the table with every value cell "not run" (as additions.slots()); the release -> values (above)."""
    c3 = FX.cxr_c3agg_release(tmp_path / "c3")
    build([c3], tmp_path / "none", allow_synthetic=True)
    assert not (tmp_path / "none" / "tables" / "supp_cxr_chexlocalize.tex").exists()
    assert not (tmp_path / "none" / "tables" / "supp_cxr_chexlocalize.md").exists()
    nr = release(tmp_path / "nr", "cxr_prelim", "chexlocalize",
                 {"results/chexlocalize/NOT_RUN_DECLARATION.json": declaration("chexlocalize")})
    build([c3, nr], tmp_path / "decl", allow_synthetic=True)
    tex = FX.table_tex(tmp_path / "decl" / "tables" / "supp_cxr_chexlocalize.tex")
    body = [ln for ln in tex.splitlines() if ln.endswith(r" \\") and not ln.startswith(r"\textbf")]
    assert len(body) == 15 and all("MISSING" not in ln and "not run" in ln for ln in body)
    assert body[2].split(" & ")[4:6] == ["--", "--"]
    prov = json.loads((tmp_path / "decl" / "number_provenance.json").read_text(encoding="ascii"))
    rows = [r for r in prov["rows"] if r["asset"] == "supp_cxr_chexlocalize"]
    assert len(rows) == 80 and {(r["status"], r["source"], r["pointer"]) for r in rows} == {
        ("NOT_RUN", "cxr:results/chexlocalize/NOT_RUN_DECLARATION.json", "/reason")}
