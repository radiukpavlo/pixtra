"""End-to-end builds on synthetic releases: planted values land in the exact slots, statuses are right, outputs are
ASCII/LF and byte-identical on a rebuild, and every manuscript slot is accounted for."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

import pytest

from results_pipeline import (
    additions,
    eligible_cxr,
    seeds_isic,
    slots_cxr,
    slots_isic,
    supp_tables,
)
from results_pipeline.build import build
from results_pipeline.cli import main
from results_pipeline.common import CELLS, RefuseError
from results_pipeline.fmt import load_format
from results_pipeline.ledger import Ledger
from results_pipeline.manuscript_slots import (
    ADOPTED_CHEXLOC_SLOTS,
    ADOPTED_GRIDS_N_SLOTS,
    ADOPTED_SEED_SLOTS,
    NOT_FROM_PIPELINE,
    PIPELINE_PROPOSED_SLOTS,
    R32_RECORD_SLOTS,
    R32_SLOTS,
    RETIRED_SLOTS,
    TABLE_SLOTS,
)
from results_pipeline.tests import fixtures as FX

VALUE = re.compile(r"^\\resultvalue\{([^}]+)\}\{(.*)\}$")


def config(tmp: Path) -> Path:
    p = tmp / "isic2017.yaml"
    p.write_bytes(FX.CONFIG_BYTES)
    return p


def values(out: Path) -> dict[str, str]:
    got = {}
    for line in (out / "results_values.tex").read_text(encoding="ascii").splitlines():
        m = VALUE.match(line)
        if m:
            got[m.group(1)] = m.group(2)
    return got


def status(out: Path) -> dict[str, str]:
    rows = (out / "slot_status.tsv").read_text(encoding="ascii").splitlines()[1:]
    return {r.split("\t")[0]: r.split("\t")[1] for r in rows}


@pytest.fixture
def full_build(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    # defaults: D5 variant "full" and the s12 book "primary_shared_geometry" (integrator 140900Z)
    build(FX.all_releases(tmp_path), out, allow_synthetic=True, isic_config=cfg)
    return out


def test_cxr_planted_values(full_build: Path) -> None:
    v = values(full_build)
    assert v["AUROC-cnxt_grid-core"] == "0.800 (0.770 to 0.830)"
    assert v["AUROC-rn50_gap-core"] == "0.830 (0.800 to 0.860)"
    assert v["AP-cnxt_gap-core"] == "0.510"                      # X3: point only
    assert v["Brier-rn50_grid-core"] == "0.120"
    assert v["ECE-cnxt_grid-core"] == "0.020"
    assert v["geom-cnxt_grid"] == "0.300 (0.250 to 0.350)"
    assert v["geom-rn50_gap"] == "NE"                            # h1_rho status NE
    assert v["perm-geom-cnxt_grid"] == "0.002 ($-$0.020 to 0.030)"   # D3: null mean and 95 % range
    assert v["perm-geom-rn50_gap"] == "NE"
    assert v["diffgeom-cnxt"] == "0.120 (0.050 to 0.190)"
    assert v["diffgeom-rn50"] == "$-$0.080 ($-$0.150 to $-$0.010)"
    assert v["diffAUROC-cnxt"] == "0.004 ($-$0.010 to 0.020)"
    assert v["AUROC-range-core"] == "0.800 to 0.830"
    assert v["fold-sizes"] == "100 to 104"
    assert v["pointing-exact-cnxt_grid"] == "0.700 (0.600 to 0.800)"
    assert v["pointing-gradcam-rn50_gap"] == "0.630 (0.500 to 0.700)"
    assert v["pointing-center"] == "0.350 (0.300 to 0.400)"       # D4: primary cell
    assert v["n-pointing"] == "120"
    assert v["rand-pointing-exact-cnxt_grid"] == "0.250 (0.150 to 0.350)"   # D4: head_last_stage
    assert v["permutations"] == "1000"
    assert v["perm-fidelity-cnxt_grid"] == "0.500 (0.450 to 0.550)"
    assert v["rb-nrules-cnxt_grid"] == "5"
    assert v["tier-uncertified-rn50_grid"] == "4"
    assert v["rb-coverage-valsel-cnxt_grid"] == "0.750 (0.700 to 0.800)"    # 1 - default coverage, bounds swapped
    assert v["rb-fidelity-valsel-cnxt_gap"] == "0.900 (0.860 to 0.930)"
    assert v["certcov-valsel-rn50_grid"] == "0.400 (0.350 to 0.450)"
    assert v["rb-nrules-rn50_gap"] == "not run"                  # C5 receipt NOT_RUN
    assert v["rb-fidelity-valsel-folds-range-cnxt_grid"] == "0.850 to 0.920"
    assert v["valsel-studies"] == "300" and v["valsel-qc-exclusions"] == "4"
    assert v["valsel-read-date"] == "2026-11-22"
    assert v["gpu-hours-total"] == "61.5" and v["gpu-hours-per-fit"] == "2.4 to 3.9"
    assert v["power-cut-resumes"] == "3" and v["fits-completed"] == "24"
    assert v["prelim-run-dates"] == "2026-11-18 to 2026-11-21"
    assert v["qc-exclusions"] == "0"                     # C0 /recorded/rebuild/decode_failures (integrator 175743Z)
    assert v["bootstrap-replicates"] == "2000"           # prelim01.yaml /evaluation/n_boot (integrator 175743Z)
    assert "microbatch-by-backbone" not in v              # retired (Claude main 173859Z)
    # integrator 173526Z and 173654Z: the prelim_inputs point
    assert v["train-studies"] == "1200" and v["train-patients"] == "900"
    assert v["heads-list"] == "Y\\_pcgr\\_core, pleural\\_effusion, cardiomegaly" and v["n-aux-heads"] == "2"
    assert v["run-seed"] == "17" and v["lr"] == "0.0001" and v["wd"] == "$5\\times 10^{-5}$"
    assert v["effective-batch"] == "64" and v["max-epochs"] == "30" and v["patience"] == "5"


def test_isic_planted_values(full_build: Path) -> None:
    v = values(full_build)
    assert v["isic-rho-oof-cnxt_grid"] == "0.250 (0.200 to 0.300)"
    assert v["isic-rho-oof-rn50_gap"] == "0.310 (0.260 to 0.360)"
    assert v["isic-rho-test-cnxt_gap"] == "0.240 (0.190 to 0.290)"
    assert v["isic-diffrho-oof-cnxt"] == "0.060 (0.010 to 0.110)"
    assert v["isic-diffrho-test-rn50"] == "$-$0.020 ($-$0.070 to 0.030)"
    assert v["isic-test-auroc-mel-cnxt_grid"] == "0.800 (0.760 to 0.840)"   # D5 variant "full"
    assert v["isic-test-auroc-sk-cnxt_grid"] == "0.850 (0.800 to 0.900)"
    assert v["isic-test-ece-mel-cnxt_grid"] == "0.030 (0.020 to 0.050)"
    assert v["isic-mass-lesion-exact-oof-cnxt_grid"] == "0.550 (0.520 to 0.580)"
    assert v["isic-mass-lesion-exact-test-rn50_grid"] == "0.550 (0.520 to 0.580)"
    assert v["isic-mass-lesion-gradcam-oof-rn50_gap"] == "0.530 (0.500 to 0.560)"
    assert v["isic-mass-lesion-diff-oof-cnxt_grid"] == "0.050 (0.010 to 0.090)"
    assert v["isic-mass-lesion-uniform-test-cnxt_grid"] == "0.300 (0.280 to 0.320)"   # v3 names (ruling B)
    assert v["isic-mass-lesion-uniform-oof-cnxt_grid"] == "0.300 (0.280 to 0.320)"
    assert v["isic-mass-patterns-oof-cnxt_grid"] == "0.100 to 0.160"
    assert v["isic-rand-mass-exact-oof-cnxt_grid"] == "$-$0.200 ($-$0.240 to $-$0.160)"
    assert v["isic-rand-mass-exact-test-cnxt_grid"] == "$-$0.150 ($-$0.190 to $-$0.110)"
    assert v["isic-ne-targets"] == "2"
    assert v["isic-presence-auroc-range-cnxt_grid"] == "0.600 to 0.750"
    assert v["isic-oof-auroc-mel-range"] == "0.780 to 0.810"
    assert v["isic-fold-nrules-cnxt_grid"] == "3 to 4"
    assert v["isic-fold-certified-cnxt_grid"] == "1 to 3"
    assert v["isic-fold-fidelity-cnxt_gap"] == "0.880 (0.850 to 0.910)"
    assert v["isic-fold-certcov-rn50_grid"] == "0.420 (0.380 to 0.460)"     # D6: qualified_coverage
    assert v["isic-fold-cart-fidelity-cnxt_grid"] == "0.800 (0.760 to 0.840)"
    assert v["isic-test-rb-coverage-cnxt_grid"] == "0.550 (0.500 to 0.600)"   # v3: coverage_by_rules
    assert v["isic-test-rb-qualcov-cnxt_grid"] == "0.380 (0.330 to 0.430)"    # v3: qualified_coverage
    assert v["isic-test-rb-criteria-cnxt_grid"] == ("criterion 1: met; criterion 2: met; "
                                                    "criterion 3: 0.380 (0.330 to 0.430)")    # ruling E
    assert v["isic-fold-heldout-sizes"] == "400 to 404"
    assert v["isic-fold-heldout-melanoma"] == "70 to 74"
    assert v["isic-train-images"] == "2000" and v["isic-test-images"] == "600"
    assert v["isic-group-max"] == "3" and v["isic-groups-multi"] == "50"
    assert v["isic-val-linked"] == "3" and v["isic-test-linked"] == "2"
    assert v["isic-test-linked-val"] == "1"                                  # ruling F: its own slot


def test_statuses_and_text_outputs(full_build: Path) -> None:
    st = status(full_build)
    assert st["qc-exclusions"] == "OK" and st["isic-fold-admission"] == "OK" and st["isic-qc-exclusions"] == "OK"
    v = values(full_build)
    assert v["isic-qc-exclusions"] == "none"                                   # Claude main 173131Z D2, declared
    assert re.fullmatch(r"\\texttt\{[0-9a-f]{12}\}", v["isic-fold-admission"])  # D3: the released record's SHA-256
    assert st["train-patients"] == "OK" and st["lr"] == "OK"
    assert st["rb-nrules-rn50_gap"] == "NOT_RUN" and st["geom-rn50_gap"] == "NE"
    nr = (full_build / "not_run.txt").read_text(encoding="ascii")
    assert "CXR C5 inference rn50_gap: NOT_RUN (receipt)" in nr
    assert "CXR C5 ensemble cnxt_gap: NOT_RUN (receipt)" in nr
    d = (full_build / "direction_suggestions.txt").read_text(encoding="ascii")
    assert "diffgeom-cnxt\thigher" in d and "diffgeom-rn50\tlower" in d
    assert "diffAUROC-cnxt\tnot distinguishable" in d
    for p in full_build.rglob("*"):
        if p.is_file() and p.suffix != ".pdf":
            data = p.read_bytes()
            assert data.isascii() and b"\r" not in data, p.name
    assert "SYNTHETIC" in (full_build / "results_values.tex").read_text(encoding="ascii")


def test_missing_before_release(tmp_path: Path) -> None:
    out = tmp_path / "out"
    build([FX.cxr_c3agg_release(tmp_path / "r")], out, allow_synthetic=True)
    st, v = status(out), values(out)
    assert st["rb-nrules-cnxt_grid"] == "MISSING" and "rb-nrules-cnxt_grid" not in v
    assert st["isic-rho-oof-cnxt_grid"] == "MISSING"
    assert st["isic-test-auroc-mel-cnxt_grid"] == "MISSING"            # default variant full; no ISIC release
    assert v["AUROC-cnxt_grid-core"] == "0.800 (0.770 to 0.830)"
    miss = (out / "missing.txt").read_text(encoding="ascii")
    assert "rb-nrules-cnxt_grid\tMISSING\tsource cxr:results/g3/rules_valsel_cnxt_grid.json is in no release" in miss


def test_provenance_rows(full_build: Path) -> None:
    rows = list(csv.DictReader((full_build / "number_provenance.csv").open(encoding="ascii", newline="")))
    hit = [r for r in rows if r["slot"] == "AUROC-cnxt_grid-core"]
    assert {r["pointer"] for r in hit} == {"/cells/cnxt_grid/auroc_per_head/Y_pcgr_core/auroc",
                                           "/cells/cnxt_grid/auroc_per_head/Y_pcgr_core/auroc_ci"}
    assert all(r["source"] == "cxr:results/factorial.json" and len(r["sha256"]) == 64 for r in hit)
    assert all(r["printed"] == "0.800 (0.770 to 0.830)" for r in hit)
    j = json.loads((full_build / "number_provenance.json").read_text(encoding="ascii"))
    assert j["synthetic"] is True and len(j["rows"]) == len(rows)
    assets = json.loads((full_build / "assets.json").read_text(encoding="ascii"))
    for rel, digest in assets["files"].items():
        import hashlib
        assert hashlib.sha256((full_build / rel).read_bytes()).hexdigest() == digest


def test_rebuild_is_byte_identical(tmp_path: Path) -> None:
    rels = FX.all_releases(tmp_path / "rels")
    a, b = tmp_path / "a", tmp_path / "b"
    for out in (a, b):
        build(rels, out, allow_synthetic=True, isic_test_variant="full", isic_config=config(tmp_path))
    fa = sorted(p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file())
    fb = sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file())
    assert fa == fb
    for rel in fa:
        assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel


def test_supplementary_tables(full_build: Path) -> None:
    names = sorted(p.name for p in (full_build / "tables").iterdir())
    for n in ("supp_cxr_pointing", "supp_cxr_aux_auroc", "supp_cxr_eligible_only", "supp_cxr_rulebooks",
              "supp_isic_localization", "supp_isic_targets", "supp_isic_variants", "supp_isic_figsources",
              "supp_isic_seeds", "supp_isic_rulebooks"):
        assert f"{n}.tex" in names and f"{n}.md" in names
    fs = FX.table_tex(full_build / "tables" / "supp_isic_figsources.tex")
    assert "SYNTH\\_S002" in fs and "A \\& B\\_C" in fs and "Clinic 50\\%" in fs
    # review M1: a non-ASCII attribution prints as LaTeX accents (TeX) and HTML entities (Markdown)
    assert "Hospital Cl\\'{\\i}nic de Barcelona \\textcopyright{}" in fs
    fs_md = (full_build / "tables" / "supp_isic_figsources.md").read_text(encoding="ascii")
    assert "Hospital Cl&#xED;nic de Barcelona &#xA9;" in fs_md
    # integrator 213545Z section 2 items 1-2: the seeds table breaks across pages; the figure-source cells wrap
    raw_fs = (full_build / "tables" / "supp_isic_figsources.tex").read_text(encoding="ascii")
    assert "2026-" + supp_tables.TOKEN_BREAK + "11-" in raw_fs and "\\begin{table}" in raw_fs
    seeds_tex = FX.table_tex(full_build / "tables" / "supp_isic_seeds.tex")
    assert "\\begin{longtable}{" in seeds_tex and "\\endhead" in seeds_tex and "\\begin{table}" not in seeds_tex
    assert "\\caption{" + supp_tables.ISIC_LABEL + " Sensitivity to the training seed" in seeds_tex
    assert supp_tables.TOKEN_BREAK not in seeds_tex      # only copied-text tables get token breaks
    tg = FX.table_tex(full_build / "tables" / "supp_isic_targets.tex")
    # D11 (lane 153818Z Q3; Manuscript_2 155500Z): the 23 targets as rows, 4 cells x 2 splits as columns, entries yes
    # or the F/G/B codes (M = missing); n_groups is not printed; a longtable
    assert "\\begin{longtable}{" in tg and tg.count("}p{\\dimexpr") == 10 and "\\endhead" in tg   # 10 columns
    assert ("\\textbf{Family} & \\textbf{Target} & \\textbf{cnxt\\_grid OOF} & \\textbf{cnxt\\_grid test} & "
            "\\textbf{cnxt\\_gap OOF} & \\textbf{cnxt\\_gap test} & \\textbf{rn50\\_grid OOF} & "
            "\\textbf{rn50\\_grid test} & \\textbf{rn50\\_gap OOF} & \\textbf{rn50\\_gap test}") in tg
    sep = "(separate, not in the aggregate)"
    fams = ["area"] * 4 + ["centroid"] * 8 + ["peripheral share"] * 4 + [f"lesion {sep}"] * 3 + [f"presence {sep}"] * 4
    rows = [r for r in tg.splitlines() if r.split(" & ")[0] in set(fams)]
    assert len(rows) == 23 and [r.split(" & ")[0] for r in rows] == fams          # family-major (integrator 002000Z)
    assert rows[0] == "area & pigment\\_network\\_area\\_in\\_lesion & " + " & ".join(["yes"] * 8) + " \\\\"
    assert [r.split(" & ")[1] for r in rows[4:6]] == ["pigment\\_network\\_centroid\\_x",
                                                       "pigment\\_network\\_centroid\\_y"]
    assert "peripheral share & streaks\\_peripheral\\_share & " + " & ".join(["F,B"] * 8) + " \\\\" in rows
    assert "centroid & milia\\_like\\_cysts\\_centroid\\_x & " + " & ".join(["G"] * 8) + " \\\\" in rows
    assert sum(r.count(" & yes") for r in rows) == 8 * 19
    assert "380" not in tg and "11 groups" not in tg                              # n_groups not printed
    # the caption: the three estimability rules (Manuscript_2 002100Z wording) and the legend of every code
    assert ("only if it is fitted in all fits, observed in at least 20 held-out groups, and its training-mean "
            "baseline has a positive error.") in tg
    assert ("F = not fitted in every fit; G = observed in fewer than 20 held-out groups; B = the training-mean "
            "baseline error is not positive; M = missing (no released source).") in tg
    tg_md = (full_build / "tables" / "supp_isic_targets.md").read_text(encoding="ascii")
    # Manuscript_2 155500Z: n_groups stays in the Markdown companion
    assert ("| lesion (separate, not in the aggregate) | lesion_centroid_y | "
            + " | ".join(["G (11 groups)"] * 8) + " |") in tg_md
    assert "| area | pigment_network_area_in_lesion | " + " | ".join(["yes (380 groups)"] * 8) + " |" in tg_md
    aux = (full_build / "tables" / "supp_cxr_aux_auroc.md").read_text(encoding="ascii")
    assert aux.index("Y_pcgr_core") < aux.index("Y_aux_effusion")
    assert (full_build / "figures" / "fig_grid_minus_gap.svg").is_file()
    assert (full_build / "figures" / "fig_grid_minus_gap.pdf").is_file()


def test_isic_seeds_all_evaluated(full_build: Path) -> None:
    """PI FINAL 1642 B: seeds 2-3 inside the single seed-1 release; the adopted slots are the seed 1-3 range
    (sensitivity class); the primary slots stay seed 1."""
    v = values(full_build)
    assert v["isic-seeds-rho-oof-cnxt_grid"] == "0.250 to 0.252"
    assert v["isic-seeds-diffrho-oof-cnxt"] == "0.060 to 0.062"
    assert v["isic-seeds-test-auroc-mel-cnxt_grid"] == "0.800 to 0.802"           # variant full, full split
    assert v["isic-seeds-mass-lesion-exact-test-cnxt_grid"] == "0.530 to 0.532"
    assert v["isic-seeds-test-ece-mel-cnxt_grid"] == "0.030"                      # equal over seeds
    assert v["isic-seeds-val-qualified-rules-cnxt_grid"] == "1 to 3"              # count_true per seed: 2, 3, 1
    assert v["isic-test-auroc-mel-cnxt_grid"] == "0.800 (0.760 to 0.840)"        # primary: seed 1 only
    assert v["isic-rho-oof-cnxt_grid"] == "0.250 (0.200 to 0.300)"
    seeds = (full_build / "tables" / "supp_isic_seeds.md").read_text(encoding="ascii")
    assert "| Rules in the full-train rulebook | cnxt_grid | 3 | 4 | 5 | 3 to 5 |" in seeds
    assert "| AUROC, melanoma, test | cnxt_grid | 0.800 (0.760 to 0.840) | 0.801 (0.761 to 0.841) | " in seeds
    assert "ISIC seed" not in (full_build / "not_run.txt").read_text(encoding="ascii")


def test_isic_seeds_mixed_not_run_and_evaluation_failed(tmp_path: Path) -> None:
    """not_run / not_run_declared / evaluation_failed give a marked status, never a number (integrator 233940Z)."""
    status = {(3, "train", "rn50_gap"): "not_run", (3, "val", "rn50_gap"): "not_run_declared",
              (3, "test", "rn50_gap"): "not_run_declared", (2, "test", "cnxt_grid"): "evaluation_failed"}
    out = tmp_path / "out"
    build([FX.isic_release(tmp_path / "s1", empty_clean=True, status=status)], out, allow_synthetic=True,
          isic_config=config(tmp_path))
    v = values(out)
    assert v["isic-seeds-rho-oof-rn50_gap"] == "0.310 to 0.311 (seed 3: not run)"
    assert v["isic-seeds-diffrho-oof-rn50"] == "$-$0.030 to $-$0.029 (seed 3: not estimated)"
    assert v["isic-seeds-test-auroc-mel-cnxt_grid"] == "0.800 to 0.802 (seed 2: evaluation failed)"
    assert v["isic-seeds-test-auroc-mel-rn50_gap"] == "0.830 to 0.831 (seed 3: declared not run)"
    assert v["isic-seeds-rho-oof-cnxt_grid"] == "0.250 to 0.252"
    seeds = (out / "tables" / "supp_isic_seeds.md").read_text(encoding="ascii")
    assert "| AUROC, melanoma, test | cnxt_grid | 0.800 (0.760 to 0.840) | evaluation failed | " in seeds
    assert "| Rules in the full-train rulebook | rn50_gap | 6 | 7 | declared not run | 6 to 7 (seed 3: declared not run) |" in seeds
    nr = (out / "not_run.txt").read_text(encoding="ascii")
    assert "ISIC seed3 rn50_gap (train side): not run (producer status)" in nr
    assert "ISIC seed3 rn50_gap (validation): declared not run (producer status)" in nr
    assert "ISIC seed2 cnxt_grid (test, full split): evaluation failed (producer status)" in nr
    loc = (out / "tables" / "supp_isic_localization.md").read_text(encoding="ascii")
    assert "| cnxt_grid | test, clean subset | exact grid | NE |" in loc
    prov = json.loads((out / "number_provenance.json").read_text(encoding="ascii"))["rows"]
    assert any(r["how"] == "seed_status" and r["printed"] == "evaluation failed"
               and r["pointer"] == "/results/full_split/seeds/seed2/cells/cnxt_grid/status" for r in prov)


def test_format_override(tmp_path: Path) -> None:
    f = tmp_path / "fmt.json"
    f.write_text(json.dumps({"decimals": {"prob": 2}, "interval": "{est} [{lo}, {hi}]", "minus": "-"}),
                 encoding="ascii")
    out = tmp_path / "out"
    build(FX.all_releases(tmp_path / "rels"), out, allow_synthetic=True, format_path=f,
          isic_config=config(tmp_path))
    v = values(out)
    assert v["AUROC-cnxt_grid-core"] == "0.80 [0.77, 0.83]"
    assert v["diffgeom-rn50"] == "-0.080 [-0.150, -0.010]"


@pytest.mark.parametrize("cell", [
    "2026-11-20T15:00:00Z",
    "Synthetic Clinic 0 \\& Co\\_; resized, padded and overlaid",
    "https://example.org/synthetic/statement\\_0001",
    "SyntheticInstitutionWithAVeryLongName",
    "Hospital Cl\\'{\\i}nic de Barcelona \\textcopyright{} 2026--2027",
    "CC0-1.0",
])
def test_wrap_tokens_adds_break_points_only(cell: str) -> None:
    """Integrator 213545Z section 2 item 2: break points after separators and inside long runs; the printed text,
    control sequences included, is unchanged once the break points are removed; no unbroken run is longer than
    TOKEN_LONG, and an ordinary word (Barcelona) is not split."""
    out = supp_tables._wrap_tokens(cell)
    assert out.replace(supp_tables.TOKEN_BREAK, "") == cell
    for piece in re.split(r"\\[A-Za-z]+|\\.|[^A-Za-z0-9]", out.replace(supp_tables.TOKEN_BREAK, " ")):
        assert len(piece) <= supp_tables.TOKEN_LONG
    if "Barcelona" in cell:
        assert "\\textcopyright{}" in out and "\\'{\\i}nic" in out and "Barcelona" in out


def test_wrap_tokens_only_where_asked() -> None:
    t = supp_tables.Table("t", "c", ["A"], rows=[["SyntheticInstitutionWithAVeryLongName"]])
    assert supp_tables.TOKEN_BREAK not in supp_tables.render_latex(t, synthetic=True)
    t.wrap_tokens = True
    assert supp_tables.TOKEN_BREAK in supp_tables.render_latex(t, synthetic=True)


def test_build_refusals(tmp_path: Path) -> None:
    rels = FX.all_releases(tmp_path / "rels")
    with pytest.raises(RefuseError, match="synthetic release is refused"):
        build(rels, tmp_path / "o1")
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "x").write_text("x", encoding="ascii")
    with pytest.raises(RefuseError, match="not empty"):
        build(rels, busy, allow_synthetic=True)
    with pytest.raises(RefuseError, match="inside a release folder"):
        build(rels, rels[0] / "out", allow_synthetic=True)
    with pytest.raises(RefuseError, match="must be one of"):
        build(rels, tmp_path / "o2", allow_synthetic=True, isic_test_variant="best")
    with pytest.raises(RefuseError, match="two releases"):
        build([rels[0], FX.cxr_c3agg_release(tmp_path / "dup")], tmp_path / "o3", allow_synthetic=True)
    with pytest.raises(RefuseError, match="needs --isic-config"):       # integrator 141520Z
        build(rels, tmp_path / "o5", allow_synthetic=True)
    assert not (tmp_path / "o5").exists()


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rels = [str(p) for p in FX.all_releases(tmp_path / "rels")]
    assert main(["verify", "--release", rels[0]]) == 2
    assert "REFUSED" in capsys.readouterr().err
    assert main(["verify", "--release", rels[0], "--allow-synthetic"]) == 0
    rel_args = [a for r in rels for a in ("--release", r)]
    assert main(["build", "--out", str(tmp_path / "x"), "--allow-synthetic", *rel_args]) == 2   # no --isic-config
    assert "needs --isic-config" in capsys.readouterr().err
    assert not (tmp_path / "x").exists()
    args = ["build", "--out", str(tmp_path / "o"), "--allow-synthetic", "--isic-config", str(config(tmp_path))]
    for r in rels:
        args += ["--release", r]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["synthetic"] is True


def test_failed_build_leaves_nothing(tmp_path: Path) -> None:
    """Review M1: an untranslatable copied character refuses the whole build after earlier files were staged; the
    output folder and the staging folder are both gone."""
    rels = FX.all_releases(tmp_path / "rels")
    files = FX.isic_files()
    fig = json.loads(files["artifacts/frozen/FIGURE_SELECTION_RECORD.json"])
    fig["strata"]["nevus"]["main"][0]["attribution"] = "Clinic " + chr(0x4E2D)
    files["artifacts/frozen/FIGURE_SELECTION_RECORD.json"] = FX.dumps(fig)
    vs = "artifacts/sealing/VALIDATION_PASS_STARTED.json"
    st = json.loads(files[vs])
    st["figure_selection_record_sha256"] = FX.sha(files["artifacts/frozen/FIGURE_SELECTION_RECORD.json"])
    files[vs] = FX.dumps(st)
    files["artifacts/sealing/VALIDATION_PASS_COMPLETED.json"]["started_sha256"] = FX.sha(files[vs])
    rels[-1] = FX.write_release(tmp_path / "rels" / "isic_cjk", "isic2017", "test_opening", files, seed=1)
    out = tmp_path / "o" / "out"
    with pytest.raises(RefuseError, match="no LaTeX form for the character U\\+4E2D"):
        build(rels, out, allow_synthetic=True, isic_config=config(tmp_path))
    assert not out.exists() and list((tmp_path / "o").iterdir()) == []


def _junction(link: Path, target: Path) -> None:
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_out_link_and_bad_format_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review M5: --out may not be a link or junction (also dangling); a bad --format-json exits 2."""
    rels = [str(p) for p in FX.all_releases(tmp_path / "rels")]
    target = tmp_path / "elsewhere"
    target.mkdir()
    link = tmp_path / "linked_out"
    _junction(link, target)
    with pytest.raises(RefuseError, match="link or junction"):
        build(rels, link, allow_synthetic=True, isic_config=config(tmp_path))
    bad = tmp_path / "fmt.json"
    bad.write_text("{not json", encoding="ascii")
    args = ["build", "--out", str(tmp_path / "o"), "--allow-synthetic", "--isic-config", str(config(tmp_path)),
            "--format-json", str(bad), *[a for r in rels for a in ("--release", r)]]
    assert main(args) == 2
    assert "--format-json" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_isic_config_unreadable_or_linked_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Fix-check LOW-1: a missing or linked --isic-config is a refusal (exit 2); assets.json records the digest that
    was checked."""
    rels = [str(p) for p in FX.all_releases(tmp_path / "rels")]
    with pytest.raises(RefuseError, match="--isic-config absent.yaml: cannot be read"):
        build(rels, tmp_path / "o1", allow_synthetic=True, isic_config=tmp_path / "absent.yaml")
    cfg_dir = tmp_path / "cfgdir"
    cfg_dir.mkdir()
    (cfg_dir / "isic2017.yaml").write_bytes(FX.CONFIG_BYTES)
    _junction(tmp_path / "linked_cfg", cfg_dir)
    args = ["build", "--out", str(tmp_path / "o2"), "--allow-synthetic", "--isic-config",
            str(tmp_path / "linked_cfg"), *[a for r in rels for a in ("--release", r)]]
    assert main(args) == 2
    assert "--isic-config linked_cfg: a link is refused" in capsys.readouterr().err
    assert not (tmp_path / "o1").exists() and not (tmp_path / "o2").exists()
    out = tmp_path / "o3"
    build(rels, out, allow_synthetic=True, isic_config=config(tmp_path))
    assets = json.loads((out / "assets.json").read_text(encoding="ascii"))
    assert assets["params"]["isic_config_sha256"] == FX.sha(FX.CONFIG_BYTES)


def test_tex_escape_nfd_equals_nfc() -> None:
    """Fix-check LOW-2: a decomposed accent prints like the precomposed letter; other scripts still refuse."""
    nfc, nfd = "Cl" + chr(0xED) + "nic", "Cli" + chr(0x301) + "nic"
    assert supp_tables.tex_escape(nfd) == supp_tables.tex_escape(nfc) == "Cl\\'{\\i}nic"
    assert supp_tables.md_escape(nfd) == supp_tables.md_escape(nfc) == "Cl&#xED;nic"
    with pytest.raises(RefuseError, match="no LaTeX form"):
        supp_tables.tex_escape(chr(0x4E2D))


def test_isic_targets_all_23_missing_and_refusals() -> None:
    """D11: an absent source or target prints M, a non-integer n_groups stays out of the printed table (Markdown
    MISSING), an estimable flag that disagrees with ne_reasons (or a non-bool flag) is refused, and an NE reason
    without a code is refused, never silently coded."""
    tr = FX.isic_test_results(1)
    oof = {"rho_mae": FX.rho_mae(0.25)}
    tg = oof["rho_mae"]["targets"]
    del tg["streaks_centroid_y"]
    tg["pigment_network_area_in_lesion"]["n_groups"] = True
    docs = {"isic1:results/test_opening/TEST_RESULTS.json": tr, slots_isic.train(1, "cnxt_grid"): oof}
    t = supp_tables.isic_targets(Ledger(docs, {}, load_format(None)), 1)
    assert len(t.rows) == 23 and all(len(r) == 10 for r in t.rows)
    # columns: cnxt_grid OOF, cnxt_grid test, then the 3 other cells (their OOF absent: M)
    assert t.rows[0] == ["area", "pigment\\_network\\_area\\_in\\_lesion", "yes", "yes", "M", "yes", "M", "yes",
                         "M", "yes"]
    assert t.md_rows[0][2] == "yes (MISSING groups)"
    row = next(r for r in t.rows if r[1] == "streaks\\_centroid\\_y")
    assert row[2] == "M" and row[3] == "yes"
    for bad in ({"estimable": True, "ne_reasons": ["x"]}, {"estimable": False, "ne_reasons": []},
                {"estimable": 1, "ne_reasons": []}, {"estimable": True}):
        oof["rho_mae"]["targets"]["streaks_centroid_y"] = bad
        with pytest.raises(RefuseError, match="disagrees with ne_reasons"):
            supp_tables.isic_targets(Ledger(docs, {}, load_format(None)), 1)
    oof["rho_mae"]["targets"]["streaks_centroid_y"] = {"estimable": False, "ne_reasons": ["observed_groups_below_15"]}
    with pytest.raises(RefuseError, match="NE reason\\(s\\) without a code"):
        supp_tables.isic_targets(Ledger(docs, {}, load_format(None)), 1)


def test_rulebook_tables(full_build: Path) -> None:
    """Manuscript_2 160500Z / 161800Z (lane 155847Z): ranges only, no means; the non-default qualified count with the
    default marked apart; criterion 3 without a threshold; the CXR ensemble sensitivity gated by its receipt."""
    ib = FX.table_tex(full_build / "tables" / "supp_isic_rulebooks.tex")
    rows = {r.split(" & ")[0]: r.split(" & ")[1:] for r in ib.splitlines() if " & " in r and "textbf" not in r}
    assert rows["Fold rulebooks: rules per fold (range)"][0] == "3 to 4"
    assert rows["Fold rulebooks: certified rules on the gate roles (range)"][0] == "1 to 3"
    assert rows["Fold rulebooks: held-out fidelity"][0] == "0.880 (0.850 to 0.910)"
    assert rows["Fold rulebooks: held-out certified coverage"][1] == "0.420 (0.380 to 0.460)"
    assert rows["Baseline fidelity, 1R"][2] == "0.800 (0.760 to 0.840)"
    # val_cell(1, i): 3 + i rules, 1 + (1 + i) % 3 of them qualify, the default never
    assert [x.rstrip(" \\") for x in rows["Full-train rulebook: rules"]] == ["3", "4", "5", "6"]
    assert [x.rstrip(" \\") for x in rows["qualified non-default rules (validation)"]] == ["2", "3", "1", "2"]
    assert [x.rstrip(" \\") for x in rows["default rule qualified: yes/no"]] == ["no"] * 4
    assert rows["Full-train rulebook, test: fidelity"][0] == "0.860 (0.830 to 0.890)"
    assert rows["Full-train rulebook, test: rule coverage"][0] == "0.550 (0.500 to 0.600)"
    assert rows["criterion 1: met / not met"][0] == "met"
    assert rows["criterion 2: met / not met"][3].rstrip(" \\") == "met"
    assert rows["criterion 3: reported qualified coverage (no threshold)"][0] == "0.380 (0.330 to 0.430)"
    assert "descriptive; validation reused; not certification" in ib and "where the baseline decides" in ib
    assert " mean " not in ib
    cb = FX.table_tex(full_build / "tables" / "supp_cxr_rulebooks.tex")
    crow = {r.split(" & ")[0]: r.split(" & ")[1:] for r in cb.splitlines() if r.startswith(("cnxt", "rn50"))}
    assert crow["cnxt\\_grid"] == ["0.850 to 0.920", "6", "3", "0.890 (0.850 to 0.920)", "1.000 (1.000 to 1.000)",
                                   "0.940 (0.900 to 0.970)", "0.450 (0.400 to 0.500) \\\\"]
    assert crow["cnxt\\_gap"][0] == "not run"                       # its ENSEMBLE receipt says NOT_RUN
    assert crow["rn50\\_gap"][0] == "not run"
    assert cb.count(supp_tables.CXR_RULEBOOK_LABEL) == 1 and "permut" not in cb.lower()


def test_no_rulebook_column_or_slot_is_a_fold_mean(full_build: Path) -> None:
    """Integrator ruling 160614Z: no mean over folds or fold models is computed; per-fold values print as ranges
    (minimum to maximum) only, and there is no mean column. Checked on the declared derivations, on every provenance
    row of the two rulebook tables, and on every rulebook slot."""
    from results_pipeline.ledger import DERIVATIONS
    assert not any("mean" in k for k in DERIVATIONS)
    per_fold = ("/folds/", "/per_fold_diagnostic/")
    rows = list(csv.DictReader((full_build / "number_provenance.csv").open(encoding="ascii", newline="")))
    rb = [r for r in rows if r["asset"] in ("supp_isic_rulebooks", "supp_cxr_rulebooks")]
    assert rb and {r["asset"] for r in rb} == {"supp_isic_rulebooks", "supp_cxr_rulebooks"}
    for r in rb:
        assert r["how"] in ("est", "range", "len_range", "len", "qualified_nondefault", "default_qualified",
                            "criterion_met"), r
        if any(p in (r["pointer"] or "") for p in per_fold):
            assert r["how"] in ("range", "len_range"), r            # per-fold values: min to max only
    for name in ("supp_isic_rulebooks", "supp_cxr_rulebooks"):
        tex = FX.table_tex(full_build / "tables" / f"{name}.tex").lower()
        assert "mean" not in tex and "wilson" not in tex, name
    fold_slots = [s for s in slots_isic.slots(1, "full") + slots_cxr.slots()
                  if any(p in ref.ptr for ref in s.refs for p in per_fold)]
    assert fold_slots and all(s.how in ("range", "len_range") for s in fold_slots)


def test_figure_3_two_files_and_labelled_gaps(full_build: Path, tmp_path: Path) -> None:
    """Figure 3 (Manuscript_2 155500Z): fig_isic_rho (out of fold and the full test split) and fig_cxr_rho (c3agg
    h1_rho), each pdf + svg; an NE cell is a labelled gap; a one-study build writes only its own panel."""
    for stem in ("fig_isic_rho", "fig_cxr_rho"):
        for ext in ("svg", "pdf"):
            assert (full_build / "figures" / f"{stem}.{ext}").is_file(), (stem, ext)
    cx = (full_build / "figures" / "fig_cxr_rho.svg").read_text(encoding="ascii")
    assert "Preliminary, single seed, development-stage." in cx
    assert "out of fold: NE" in cx                                  # geom-rn50_gap is NE in the fixture
    ix = (full_build / "figures" / "fig_isic_rho.svg").read_text(encoding="ascii")
    assert "test, full split" in ix and "out of fold" in ix and "Exploratory, not pre-registered." in ix
    out = tmp_path / "cxr_only"
    build([FX.cxr_c3agg_release(tmp_path / "r")], out, allow_synthetic=True)
    names = sorted(p.name for p in (out / "figures").iterdir())
    assert "fig_cxr_rho.svg" in names and "fig_isic_rho.svg" not in names
    assets = json.loads((out / "assets.json").read_text(encoding="ascii"))
    assert "figures/fig_cxr_rho.pdf" in assets["files"]


def test_adopted_r29_slots(full_build: Path, tmp_path: Path) -> None:
    """Lane 155206Z section 4: isic-oof-auroc-mel-cnxt_grid; cxr-chexloc-status run / not run / MISSING;
    cxr-attr-grids-n-cnxt_grid MISSING until lane 2's layout (not run under a declaration)."""
    v, st = values(full_build), status(full_build)
    assert v["isic-oof-auroc-mel-cnxt_grid"] == "0.780 (0.740 to 0.820)"
    assert st["cxr-chexloc-status"] == "MISSING" and "cxr-chexloc-status" not in v
    assert st["cxr-attr-grids-n-cnxt_grid"] == "MISSING"
    from results_pipeline.tests.test_additions import DECIDED, declaration, release
    c3 = FX.cxr_c3agg_release(tmp_path / "c3")
    nr = release(tmp_path / "nr", "cxr_prelim", "chexlocalize",
                 {"results/chexlocalize/NOT_RUN_DECLARATION.json": declaration("chexlocalize", record=DECIDED)})
    build([c3, nr], tmp_path / "o1", allow_synthetic=True)
    assert values(tmp_path / "o1")["cxr-chexloc-status"] == "not run"
    outs = {"CHEXLOCALIZE_AGGREGATES.json": FX.dumps({"label": "x"})}
    files = {f"results/chexlocalize/{k}": b for k, b in outs.items()}
    files["results/chexlocalize/CHEXLOCALIZE_RELEASE_RECEIPT.json"] = {
        "outputs": {k: FX.sha(b) for k, b in outs.items()}, "amendment_row": "row 2026-11-21 C", "plan": "p.md"}
    run = release(tmp_path / "run", "cxr_prelim", "chexlocalize", files)
    build([c3, run], tmp_path / "o2", allow_synthetic=True)
    v2, st2 = values(tmp_path / "o2"), status(tmp_path / "o2")
    assert v2["cxr-chexloc-status"] == "run" and st2["cxr-chexloc-status"] == "OK"
    assert st2["cxr-chexloc-miou-consolidation-exact-cnxt_grid"] == "MISSING"   # the producer key is absent
    assert st2["cxr-attr-grids-n-cnxt_grid"] == "MISSING"


def test_qualified_and_criterion_derivations_refuse_bad_shapes() -> None:
    from results_pipeline.ledger import Ref, Slot
    led = Ledger({"s": {"l": [{"rule": "r0", "meets_tier_thresholds_descriptively": True}],
                        "c": {"met": "yes"}}}, {}, load_format(None))
    for how in ("qualified_nondefault", "default_qualified"):
        r = led.resolve(Slot("k", how, (Ref("s", "/l"),)), "t")
        assert r.status == "MISSING" and "exactly one default rule entry" in r.reason
    r = led.resolve(Slot("k", "criterion_met", (Ref("s", "/c"),)), "t")
    assert r.status == "MISSING" and "boolean met field" in r.reason
    led.docs["s"]["c"] = {"met": False, "ne": True}
    assert led.resolve(Slot("k", "criterion_met", (Ref("s", "/c"),)), "t").text == "not met (NE)"


def test_ne_objects_print_ne_not_missing() -> None:
    """Review M3: s12 NE objects without the leaf keys, and an NE test variant in the seeds table."""
    fac = FX.cxr_factorial()
    fac["permutation_control_diagnostics"]["rho"]["cnxt_grid"] = {"label": "x", "status": "NE", "reason": "r"}
    book = fac["permutation_control_diagnostics"]["rule_fidelity"]["cnxt_grid"]["primary_shared_geometry"]
    book.update(status="NE", reason="rulebook empty in every fold")
    del book["fid_cov"]
    tr = FX.isic_test_results(1)
    tr["results"]["full_split"]["cells"]["rn50_gap"]["classification"]["full"] = FX.ne_obj("no rows")
    led = Ledger({slots_cxr.FACT: fac, "isic1:results/test_opening/TEST_RESULTS.json": tr}, {}, load_format(None))
    by_key = {s.key: s for s in slots_cxr.slots()}
    for k in ("permutations", "perm-fidelity-cnxt_grid"):
        r = led.resolve(by_key[k], "t")
        assert (r.status, r.text) == ("NE", "NE"), k
    t = supp_tables.isic_seeds(led, "full")
    row = next(r for r in t.rows if r[0] == "AUROC, melanoma, test" and r[1] == "rn50\\_gap")
    assert row[2] == "NE"


def test_two_not_run_seeds_are_one_stacked_label(tmp_path: Path) -> None:
    """Review L1."""
    out = tmp_path / "out"
    status = {(s, "train", c): "not_run" for s in (2, 3) for c in CELLS}
    build([FX.isic_release(tmp_path / "s1", status=status)], out, allow_synthetic=True, isic_config=config(tmp_path))
    svg = (out / "figures" / "fig_isic_seeds.svg").read_text(encoding="ascii")
    pos = re.findall(r"translate\(([0-9.]+) ([0-9.]+)\)\">seed (\d): not run<", svg)
    assert len(pos) == 8                                              # seeds 2 and 3 in each of the four cells
    at = {(x, y) for x, y, _ in pos}
    assert len(at) == 8                                               # no two labels at the same point
    assert len({x for x, _, _ in pos}) == 4                           # stacked: same x per cell, different y


# Manuscript_2 20261120-000500Z section 1, verbatim (brace forms expanded)
ADOPTED_16 = {*(f"isic-seeds-rho-oof-{c}" for c in ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")),
              "isic-seeds-diffrho-oof-cnxt", "isic-seeds-diffrho-oof-rn50",
              *(f"isic-seeds-test-auroc-mel-{c}" for c in ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")),
              "isic-seeds-test-ece-mel-cnxt_grid", "isic-seeds-mass-lesion-gradcam-test-cnxt_grid",
              "isic-seeds-mass-lesion-exact-test-cnxt_grid", "isic-seeds-test-rb-fidelity-cnxt_grid",
              "isic-seeds-test-rb-qualcov-cnxt_grid", "isic-seeds-val-qualified-rules-cnxt_grid"}


def test_every_manuscript_slot_is_accounted_for() -> None:
    keys = [s.key for s in slots_cxr.slots() + slots_isic.slots(1, "full")] + list(seeds_isic.SLOT_KEYS)
    keys += list(eligible_cxr.SLOT_KEYS) + list(additions.SLOT_KEYS) + list(additions.ADOPTED_SLOT_KEYS)
    produced = set(keys)
    assert len(produced) == len(keys)                                                 # no duplicate keys
    # PI FINAL 1642 B: the 16 seed range slots, adopted unchanged by Manuscript_2 (000500Z section 1)
    assert set(seeds_isic.SLOT_KEYS) == set(ADOPTED_SEED_SLOTS) == ADOPTED_16
    # the proposals until Manuscript_2 adopts them: PI FINAL 0736 decision 4 (eligible-only) and the PI FINAL 1655
    # additions that the text does not use
    assert set(PIPELINE_PROPOSED_SLOTS) <= set(eligible_cxr.SLOT_KEYS) | set(additions.SLOT_KEYS)
    assert not (set(ADOPTED_SEED_SLOTS) & set(R32_SLOTS))      # since r30 the seed slots are table rows only
    # the lane's r29 adoption (155206Z section 4) is in the text and produced
    assert {"isic-oof-auroc-mel-cnxt_grid", "cxr-chexloc-status", "cxr-attr-grids-n-cnxt_grid"} <= set(R32_SLOTS)
    assert len(R32_SLOTS) == len(set(R32_SLOTS)) == 198                   # 200 less the 2 retired (PI FINAL 2344)
    # 200 results + 12 table bodies = the 212 \resultslot names of ffe06e8 (227 with the 15 records), plus
    # supp_isic_grid_deletion (D1; Claude main 184131Z with PI FINAL 2102), which Manuscript_2 adds at its switch
    assert len(set(R32_SLOTS) | set(TABLE_SLOTS)) == 211 and len(set(R32_SLOTS) | set(TABLE_SLOTS) | set(RETIRED_SLOTS)) == 213
    assert set(RETIRED_SLOTS) == {"cxr-chexloc-miou-airspace_opacity-cnxt_grid", "cxr-chexloc-miou-consolidation-cnxt_grid"}
    assert not (set(RETIRED_SLOTS) & produced)
    assert set(ADOPTED_CHEXLOC_SLOTS) <= produced and len(ADOPTED_CHEXLOC_SLOTS) == 4
    assert set(ADOPTED_GRIDS_N_SLOTS) <= produced and len(ADOPTED_GRIDS_N_SLOTS) == 2       # integrator 221451Z s5
    for gone in ("rb-wilson-valsel-cnxt_grid", "microbatch-by-backbone"):        # out of the text (4d09340, 29c6019)
        assert gone not in set(R32_SLOTS) | set(NOT_FROM_PIPELINE) | produced
    assert {"bootstrap-replicates", "qc-exclusions", "isic-qc-exclusions", "isic-fold-admission"} <= produced
    assert set(NOT_FROM_PIPELINE) == {k for k, v in NOT_FROM_PIPELINE.items() if v.startswith("a supplementary")}
    built = {k for k, v in TABLE_SLOTS.items() if v.startswith("built")}
    assert built == {"supp_cxr_rulebooks", "supp_isic_figsources", "supp_isic_rulebooks", "supp_isic_targets"}
    assert TABLE_SLOTS["supp_cxr_chexlocalize"].startswith("gated:")              # LOW-1, ruling (a) (221900Z)
    for s in ("isic", "cxr"):                                 # the attribution layout (V2, CM 141343Z): release-gated
        for kind in ("benchmark", "paired"):
            assert TABLE_SLOTS[f"supp_{s}_attr_{kind}"].startswith("gated:")
    for name in ("supp_isic_cbm", "supp_isic_grid_ablation", "supp_isic_grid_deletion"):     # step C (FINAL 2102)
        assert TABLE_SLOTS[name].startswith("gated:")
    assert TABLE_SLOTS["supp_isic_ham10000"].startswith("gated:")       # Package P (Claude main 200540Z)
    assert built <= {t.name for t in supp_tables.all_tables(Ledger({}, {}, load_format(None)), True, True, "full")}
    targets = set(R32_SLOTS) | set(ADOPTED_SEED_SLOTS) | set(ADOPTED_CHEXLOC_SLOTS) | set(ADOPTED_GRIDS_N_SLOTS)
    unaccounted = targets - produced - set(NOT_FROM_PIPELINE)
    assert not unaccounted, sorted(unaccounted)
    stray = produced - targets
    assert stray == set(PIPELINE_PROPOSED_SLOTS), sorted(stray)
    assert not (set(PIPELINE_PROPOSED_SLOTS) & targets)
    assert not (set(NOT_FROM_PIPELINE) & produced)              # a name is produced or classed, never both
    assert set(NOT_FROM_PIPELINE) <= targets                    # no stale class entries
    records = set(R32_RECORD_SLOTS)                             # record slots are not numeric results
    assert len(records) == 15 and not (records & (produced | targets | set(NOT_FROM_PIPELINE)))
    assert {"isic-amendment-row", "isic-plan-review", "isic-seeds-row", "isic-download-manifest",
            "isic-test-opening-record", "isic-figure-selection-record", "isic-run-record-and-node-hours",
            "isic-case-figure-selection-record", "pi1655-addition-rows"} <= records


def test_isic_config_binding_and_d5(tmp_path: Path) -> None:
    rels = FX.all_releases(tmp_path / "rels")
    good = tmp_path / "good.yaml"
    good.write_bytes(FX.CONFIG_BYTES)
    other = tmp_path / "other.yaml"
    other.write_bytes(FX.CONFIG_BYTES + b"# changed\n")
    with pytest.raises(RefuseError, match="config_sha256 differs"):
        build(rels, tmp_path / "o1", allow_synthetic=True, isic_config=other)
    with pytest.raises(RefuseError, match="differs from the config's primary_classifier 'full'"):
        build(rels, tmp_path / "o2", allow_synthetic=True, isic_config=good, isic_test_variant="ensemble")
    with pytest.raises(RefuseError, match="needs the ISIC seed-1 release"):
        build(rels[:3], tmp_path / "o3", allow_synthetic=True, isic_config=good)
    out = tmp_path / "o4"
    build(rels, out, allow_synthetic=True, isic_config=good)
    assert values(out)["isic-test-auroc-mel-cnxt_grid"] == "0.800 (0.760 to 0.840)"     # default "full"
    assert values(out)["perm-fidelity-cnxt_grid"] == "0.500 (0.450 to 0.550)"            # default book


# ---------------------------------------------------------------- PI FINAL 0736 decision 4: s09 eligible-only
def test_cxr_eligible_only_computed_and_empty(full_build: Path) -> None:
    v = values(full_build)
    assert v["cxr-eligible-rho-oof-cnxt_grid"] == "0.180 (0.100 to 0.250)"          # computed form
    assert v["cxr-eligible-rho-oof-rn50_gap"] == eligible_cxr.NOT_COMPUTED             # empty form
    assert eligible_cxr.NOT_COMPUTED == "not computed: no box-geometry family was eligible in all five folds"
    tex = FX.table_tex(full_build / "tables" / "supp_cxr_eligible_only.tex")
    assert "cnxt\\_grid & 0.180 (0.100 to 0.250) & union\\_area, bands & 5 & 2 & 0 & 0 & 5 & 4 \\\\" in tex
    assert ("rn50\\_gap & not computed: no box-geometry family was eligible in all five folds & none & "
            "2 & 0 & 1 & 0 & 4 & 3 \\\\") in tex
    assert "Eligible-only primary aggregate: targets eligible in all five folds; counts are folds of 5" in tex
    assert "post hoc" not in tex
    prov = json.loads((full_build / "number_provenance.json").read_text(encoding="ascii"))
    rows = prov["rows"] if isinstance(prov, dict) else prov
    ptr = "/data/eligible_only_primary/eligible_in_all_folds/box_band_bottom_fraction"
    assert any(r["source"] == "cxr:results/rn50_gap/review_checks.json" and r["pointer"] == ptr
               and r["printed"] == "3" for r in rows)


def test_cxr_eligible_only_text_follows_the_form_not_the_cell(tmp_path: Path) -> None:
    out = tmp_path / "out"
    build([FX.cxr_c3agg_release(tmp_path / "c3", eligible_empty=("cnxt_grid",))], out, allow_synthetic=True)
    v = values(out)
    assert v["cxr-eligible-rho-oof-cnxt_grid"] == eligible_cxr.NOT_COMPUTED
    assert v["cxr-eligible-rho-oof-rn50_grid"] == "0.180 (0.100 to 0.250)"


def _elig(**kw: object) -> dict:
    b = FX.eligible_block(empty=False)
    b.update(kw)
    return b


@pytest.mark.parametrize(("block", "match"), [
    (_elig(rho="0.18"), "rho is not a finite number"),
    (_elig(rho=0.5), "rho is not the mean of per_family"),
    (_elig(ci=[0.3, 0.1]), "ci is not two finite numbers"),
    (_elig(ci=None), "ci is not two finite numbers"),
    (_elig(families=["bands", "union_area"]), "disagree with the counts"),
    (_elig(families=["union_area"], per_family={"union_area": 0.18}), "disagree with the counts"),
    (_elig(per_family={"union_area": 0.21, "centroid": 0.15}), "per_family does not give"),
    (_elig(families=[], rho=None, ci=None, per_family={}), "empty form although"),
    (_elig(eligible_in_all_folds={**FX.ELIG_COMPUTED_COUNTS, "box_centroid_x": True}), "integer count 0-5"),
    (_elig(eligible_in_all_folds={**FX.ELIG_COMPUTED_COUNTS, "box_centroid_x": 6}), "integer count 0-5"),
    (_elig(eligible_in_all_folds={k: v for k, v in FX.ELIG_COMPUTED_COUNTS.items() if k != "box_centroid_y"}),
     "exactly the 6 primary targets"),
    (_elig(extra=1), "keys differ"),
    ({**FX.eligible_block(empty=True), "rho": 0.1}, "neither the empty form nor a computed form"),
    ("absent", "block absent"),
])
def test_cxr_eligible_only_malformed_refuses(tmp_path: Path, block: object, match: str) -> None:
    doc = FX.cxr_review_checks("rn50_grid", block)
    if block == "absent":
        del doc["data"]["eligible_only_primary"]
    rel = FX.cxr_c3agg_release(tmp_path / "c3", review_checks={"results/rn50_grid/review_checks.json": doc})
    with pytest.raises(RefuseError, match=match):
        build([rel], tmp_path / "out", allow_synthetic=True)


def test_cxr_eligible_only_missing_file_refuses(tmp_path: Path) -> None:
    with pytest.raises(RefuseError, match="requires .*results/cnxt_gap/review_checks.json"):
        FX.cxr_c3agg_release(tmp_path / "c3", review_checks={"results/cnxt_gap/review_checks.json": None})
        build([tmp_path / "c3"], tmp_path / "out", allow_synthetic=True)


def test_built_tables_wrap_to_the_line_width(full_build: Path) -> None:
    """Manuscript_2 163641Z section 2: plain l columns made six overfull boxes in r30 rev4. Every built table now uses
    n equal ragged-right paragraph columns that fill the line width; wide tables are set smaller; an escaped
    underscore is a break point."""
    for path in sorted((full_build / "tables").glob("*.tex")):
        tex = path.read_text(encoding="ascii")
        spec = re.search(r"\\begin\{(?:longtable|tabular)\}\{(.*)\}$", tex, re.MULTILINE)
        assert spec, path.name
        head = next(x for x in tex.splitlines() if x.startswith(r"\textbf{"))
        n = head.count(" & ") + 1
        col = (r">{\raggedright\arraybackslash\hspace{0pt}}p{\dimexpr(\linewidth-" + str(2 * n) + r"\tabcolsep)/"
               + str(n) + r"\relax}")
        assert spec.group(1) == col * n, path.name
        assert (r"\scriptsize" in tex) == (n >= supp_tables.WIDE_TABLE), path.name
        body = tex.split(r"\label{", 1)[1].split("\n", 1)[1]
        assert not re.search(r"\\_(?!\\hspace\{0pt\})", body), path.name
