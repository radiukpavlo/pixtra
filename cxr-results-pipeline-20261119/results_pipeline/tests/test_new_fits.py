"""Step C (PI FINAL 2011 decision 1, FINAL 2102 build (i)): the ISIC new_fits reader (three per-seed receipts, NEW
LANE 1 181831Z step C; the plan and row citations of integrator 182207Z), its slots and seed ranges, the three tables,
the registry count (NIT-3), Figure 4's format word (NIT-1) and S11 as a longtable (R-ALL8B-1). Synthetic inputs only."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from results_pipeline import additions as AD
from results_pipeline import figures as FG
from results_pipeline import supp_tables as ST
from results_pipeline.build import build
from results_pipeline.common import POST_HOC_LABEL, RefuseError
from results_pipeline.fmt import load_format
from results_pipeline.ledger import MISSING, NOT_RUN, Ledger, Resolved
from results_pipeline.manuscript_slots import TABLE_SLOTS
from results_pipeline.release import load_release
from results_pipeline.tests import fixtures as FX
from results_pipeline.tests.test_additions import declaration

D = "results/new_fits/"
REC = "NEWTRAIN_ANALYZE_RECEIPT.json"


def rebind(files: dict[str, Any], name: str, doc: dict) -> None:
    """Replace one output (``seed<s>/<file>``) and rebind it in its seed's receipt."""
    raw = FX.dumps(doc)
    files[D + name] = raw
    files[f"{D}{name.split('/')[0]}/{REC}"]["outputs"][name] = FX.sha(raw)


def nf(tmp: Path, files: dict[str, Any] | None = None, rule: str = FX.NF_RULE) -> Path:
    return FX.new_fits_release(tmp / "nf", files, release_rule=rule)


# ---------------------------------------------------------------------------------------------- the release
def test_release_of_three_receipts_is_accepted(tmp_path: Path) -> None:
    rel = load_release(nf(tmp_path), allow_synthetic=True)
    assert rel.point == "new_fits" and len(rel.files) == 24
    recs = [rel.files[f"{D}seed{s}/{REC}"].data for s in (1, 2, 3)]
    assert (
        recs[0]["code_sha256"] != recs[1]["code_sha256"]
    )  # never compared across seeds (flag 6)


def _cell_with(name: str, **kw: Any) -> dict:
    s = int(name.split("/")[0][4:])
    doc = FX.nf_cell(name.split("/")[1][:-5], s)
    doc.update(kw)
    return doc


def _drop(doc: dict, *path: str) -> dict:
    d = doc
    for k in path[:-1]:
        d = d[k]
    del d[path[-1]]
    return doc


def _receipt(files: dict, s: int) -> dict:
    return files[f"{D}seed{s}/{REC}"]


REFUSALS = {
    "missing_seed_receipt": (
        lambda f: f.pop(f"{D}seed2/{REC}"),
        "one producer receipt per seed",
    ),
    "binds_other_seed": (
        lambda f: _receipt(f, 1)["outputs"].update({"seed2/cnxt_cbm.json": "a" * 64}),
        "exactly the seven files of seed 1",
    ),
    "hash_mismatch": (
        lambda f: _receipt(f, 3)["outputs"].update({"seed3/contrasts.json": "a" * 64}),
        "does not bind the copied file",
    ),
    "receipt_seed": (
        lambda f: _receipt(f, 2).update(seed=3),
        "seed must be the integer 2",
    ),
    "receipt_seed_bool": (
        lambda f: _receipt(f, 1).update(seed=True),
        "seed must be the integer 1",
    ),
    "receipt_schema": (
        lambda f: _receipt(f, 1).update(schema="isic2017.newtrain_analyze/2"),
        "schema must be",
    ),
    "receipt_pointer": (
        lambda f: _receipt(f, 2).pop("comparators"),
        "missing /comparators",
    ),
    "cell_name": (
        lambda f: rebind(
            f,
            "seed1/cnxt_grid2.json",
            _cell_with("seed1/cnxt_grid2.json", cell="cnxt_grid8"),
        ),
        "/cell must be 'cnxt_grid2'",
    ),
    "cell_seed": (
        lambda f: rebind(
            f, "seed3/rn50_cbm.json", _cell_with("seed3/rn50_cbm.json", seed=1)
        ),
        "/seed must be the integer 3",
    ),
    "cell_pointer": (
        lambda f: rebind(
            f,
            "seed3/rn50_grid8.json",
            _drop(
                _cell_with("seed3/rn50_grid8.json"),
                "rules",
                "routes_heldout",
                "qualified_coverage",
            ),
        ),
        "missing /rules/routes_heldout/qualified_coverage",
    ),
    "contrasts_pointer": (
        lambda f: rebind(
            f,
            "seed2/contrasts.json",
            _drop(FX.nf_contrasts(2), "contrasts", "rn50_cbm - rn50_gap"),
        ),
        "missing /contrasts/rn50_cbm - rn50_gap/mae/delta",
    ),
    # review 192508Z LOW-2: the three refusals no test reached
    "output_not_copied": (
        lambda f: f.pop(f"{D}seed1/cnxt_grid2.json"),
        "outputs/seed1/cnxt_grid2.json is not copied",
    ),
    "outputs_not_dict": (
        lambda f: _receipt(f, 1).update(outputs=["seed1/cnxt_grid2.json"]),
        "outputs must name every output file",
    ),
    "receipt_not_object": (
        lambda f: f.update({f"{D}seed2/{REC}": FX.dumps(["not", "an", "object"])}),
        "the receipt is not a JSON object",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_release_refusals(tmp_path: Path, case: str) -> None:
    files = FX.new_fits_release_files()
    edit, match = REFUSALS[case]
    edit(files)
    with pytest.raises(
        RefuseError, match=re.escape(match) if "/" in match or "'" in match else match
    ):
        load_release(nf(tmp_path, files), allow_synthetic=True)


@pytest.mark.parametrize(
    "name",
    [
        "NEW_FITS_RECEIPT.json",
        "seed1/cbm_cnxt.json",
        "seed1/extra.json",
        "seed4/cnxt_cbm.json",
    ],
)
def test_names_off_the_producer_layout_are_refused(tmp_path: Path, name: str) -> None:
    files = FX.new_fits_release_files()
    files[D + name] = {"label": "x"}
    with pytest.raises(RefuseError, match="not on the isic2017 new_fits allowlist"):
        load_release(nf(tmp_path, files), allow_synthetic=True)


@pytest.mark.parametrize(
    ("drop", "role"),
    [
        (AD.NEW_FITS_PLAN[1], "the plan sha256"),
        (AD.NEW_FITS_ROWS[0], "row commit 1"),
        (AD.NEW_FITS_ROWS[1], "row commit 2"),
    ],
)
def test_release_rule_must_cite_the_plan_and_both_rows(
    tmp_path: Path, drop: str, role: str
) -> None:
    """Integrator 182207Z item 3 (b): each missing citation refuses, named by role; the rule text is never quoted."""
    with pytest.raises(RefuseError, match=f"missing {role}") as exc:
        load_release(
            nf(tmp_path, rule=FX.NF_RULE.replace(drop, "x")), allow_synthetic=True
        )
    assert "SYNTHETIC new_fits release" not in str(exc.value)


def test_release_rule_citations_are_the_ruled_ones() -> None:
    assert AD.NEW_FITS_PLAN == (
        "requests/20261120-150815Z_NEW_LANE_1_to_standin_integrator_ISIC_CBM_GRID_ABLATION_PI1655_PLAN.md",
        "893d9951f61f070ef6125e9f16b8f7862ebebcc02e319c1789c25576bd9d63b2",
    )
    assert AD.NEW_FITS_ROWS == (
        "0e4331fa17f369176df3d39e9d10c95f993c9b10",
        "a72aa2dce72acd1bb53d7403c470851e8fabb311",
    )
    assert all(v in FX.NF_RULE for v in (AD.NEW_FITS_PLAN[1], *AD.NEW_FITS_ROWS))


def test_release_rule_check_only_for_new_fits_and_not_a_declaration(
    tmp_path: Path,
) -> None:
    """The only exemption is a NOT_RUN declaration (Claude main 190228Z); other points need no citation."""
    files = {f"{D}NOT_RUN_DECLARATION.json": declaration("new_fits")}
    FX.write_release(
        tmp_path / "decl",
        "isic2017",
        "new_fits",
        files,
        seed=1,
        release_rule="no citation",
    )
    assert load_release(tmp_path / "decl", allow_synthetic=True).point == "new_fits"
    assert (
        AD.release_rule_problem("isic2017", "attribution", "no citation", set()) is None
    )
    assert (
        AD.release_rule_problem("cxr_prelim", "chexlocalize", "no citation", set())
        is None
    )


# ---------------------------------------------------------------------------------------------- slots
MAIN_TEXT_9 = (
    "isic-abl-oof-auroc-mel-2x2-cnxt",
    "isic-abl-oof-auroc-mel-8x8-cnxt",
    "isic-abl-rho-oof-2x2-cnxt",
    "isic-abl-rho-oof-8x8-cnxt",
    "isic-abl-mass-lesion-2x2-cnxt",
    "isic-abl-mass-lesion-8x8-cnxt",
    "isic-abl-rb-fidelity-2x2-cnxt",
    "isic-abl-rb-fidelity-8x8-cnxt",
    "isic-cbm-oof-auroc-mel-cnxt",
)


def _ledger(files: dict[str, Any]) -> Ledger:
    docs = {
        f"isic1:{p}": (json.loads(v) if isinstance(v, bytes) else v)
        for p, v in files.items()
    }
    return Ledger(docs, {k: "0" * 64 for k in docs}, load_format(None))


def test_main_text_slots_read_seed_one() -> None:
    res = AD.slots(_ledger(FX.new_fits_release_files()))
    for k in MAIN_TEXT_9:
        assert res[k].status == "OK", (k, res[k].reason)
    # the exact grid at g x g (Claude main 182143Z); seed 1 only
    assert [u["pointer"] for u in res["isic-abl-mass-lesion-2x2-cnxt"].used] == [
        "/localisation/grid/lesion/mass_share"
    ]
    assert [u["source"] for u in res["isic-abl-rho-oof-8x8-cnxt"].used] == [
        "isic1:results/new_fits/seed1/cnxt_grid8.json"
    ]
    assert res["isic-cbm-oof-concept-auroc-streaks-rn50"].status == "OK"


def test_seed_ranges_are_min_to_max_with_ne_named() -> None:
    res = AD.slots(_ledger(FX.new_fits_release_files()))
    r = res["isic-seeds-abl-rho-oof-2x2-cnxt"]
    assert (
        r.status == "OK"
        and " to " in (r.text or "")
        and r.lo is not None
        and r.lo <= (r.hi or 0)
    )
    ne = AD.slots(_ledger(FX.new_fits_release_files(ne_seed=2)))[
        "isic-seeds-cbm-oof-auroc-mel-cnxt"
    ]
    assert ne.status == "OK" and "seed 2: NE" in (ne.text or "")


def test_a_missing_seed_file_gives_missing_never_a_partial_range() -> None:
    files = FX.new_fits_release_files()
    del files[f"{D}seed3/cnxt_cbm.json"]
    r = AD.slots(_ledger(files))["isic-seeds-cbm-oof-auroc-mel-cnxt"]
    assert r.status == MISSING and r.text is None


@pytest.mark.parametrize(
    "key",
    [
        "isic-abl-del-2x2-cnxt",
        "isic-seeds-abl-del-8x8-rn50",
        "isic-abl-rb-nrules-8x8-cnxt",
        "isic-seeds-abl-rb-nrules-2x2-rn50",
    ],
)
def test_unfilled_families_stay_missing_with_their_reason(key: str) -> None:
    r = AD.slots(_ledger(FX.new_fits_release_files()))[key]
    assert r.status == MISSING and "not used in the text" in r.reason


# ---------------------------------------------------------------------------------------------- tables
@pytest.fixture(scope="module")
def nf_build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("nf_build")
    cfg = tmp / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    out = tmp / "out"
    build(
        [FX.isic_release(tmp / "s1"), FX.new_fits_release(tmp / "nf")],
        out,
        allow_synthetic=True,
        isic_config=cfg,
    )
    return out


def _body(path: Path) -> list[str]:
    tex = FX.table_tex(path)
    return [
        ln
        for ln in tex.splitlines()
        if ln.endswith(r" \\")
        and not ln.startswith(r"\textbf")
        and not ln.startswith(r"\label")
    ]


@pytest.mark.parametrize(
    ("name", "rows", "cols"),
    [
        ("supp_isic_cbm", 18, 4),
        ("supp_isic_grid_ablation", 34, 5),
        ("supp_isic_grid_deletion", 32, 6),
    ],
)
def test_tables_shape_label_and_values(
    nf_build: Path, name: str, rows: int, cols: int
) -> None:
    tex = FX.table_tex(nf_build / "tables" / f"{name}.tex")
    assert r"\begin{longtable}" in tex and tex.count(r"}p{\dimexpr") == cols
    assert re.search(r"\\caption\{" + re.escape(POST_HOC_LABEL), tex)
    assert (
        "official training split" in tex
        and "no mean, no pooling" in tex
        and ST.ATTR_NO_ADJUSTMENT in tex
    )
    body = [
        ln
        for ln in _body(nf_build / "tables" / f"{name}.tex")
        if not ln.startswith("Cell &")
    ]
    assert len(body) == rows and all(ln.count(" & ") == cols - 1 for ln in body)
    assert not any("MISSING" in ln for ln in body)


def test_ablation_four_by_four_rows_are_the_main_study(nf_build: Path) -> None:
    body = _body(nf_build / "tables" / "supp_isic_grid_ablation.tex")
    four = [ln for ln in body if "4x4 (main study)" in ln]
    assert len(four) == 2 * 5 and all(ln.endswith(r"& -- \\") for ln in four)
    tex = FX.table_tex(nf_build / "tables" / "supp_isic_grid_ablation.tex")
    assert (
        r"Table~\ref{tab:supp_isic_seeds}" in tex and "main study's seed-1 cells" in tex
    )
    prov = json.loads((nf_build / "number_provenance.json").read_text(encoding="ascii"))
    rows = [r for r in prov["rows"] if r["asset"] == "supp_isic_grid_ablation"]
    assert any(
        r["source"] is None and r["place"].endswith("/range") for r in rows
    )  # a range row has no source
    srcs = {r["source"] for r in rows} - {None}
    assert "isic1:results/train_analysis/cnxt_grid.json" in srcs
    assert {s for s in srcs if "new_fits" in s} == {
        f"isic1:results/new_fits/seed{s}/{f}"
        for s in (1, 2, 3)
        for f in (
            "cnxt_grid2.json",
            "cnxt_grid8.json",
            "rn50_grid2.json",
            "rn50_grid8.json",
            "contrasts.json",
        )
    }


def test_tables_are_gated_on_the_release(tmp_path: Path) -> None:
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    build(
        [FX.isic_release(tmp_path / "s1")],
        tmp_path / "out",
        allow_synthetic=True,
        isic_config=cfg,
    )
    for name in ("supp_isic_cbm", "supp_isic_grid_ablation", "supp_isic_grid_deletion"):
        assert not (tmp_path / "out" / "tables" / f"{name}.tex").exists()
    assert ST.new_fits_tables(Ledger({}, {}, load_format(None))) == []


def test_build_i_is_the_committed_variant() -> None:
    """PI FINAL 2102 (Claude main 190228Z): build (i) = D1 + V-full + R-ALL8B-1."""
    assert (ST.NF_VARIANT, ST.NF_DELETION_TABLE, ST.LOCALIZATION_LONG) == (
        "full",
        True,
        True,
    )


def test_localization_is_a_longtable(nf_build: Path) -> None:
    """R-ALL8B-1: S11 no longer floats past the attribution longtables (number order)."""
    tex = FX.table_tex(nf_build / "tables" / "supp_isic_localization.tex")
    assert r"\begin{longtable}" in tex and r"\begin{table}" not in tex


# ---------------------------------------------------------------------------------------------- NIT-3, NIT-1
def test_readme_count_equals_the_registry() -> None:
    kinds = [v.split(":")[0] for v in TABLE_SLOTS.values()]
    n, built, gated = len(kinds), kinds.count("built"), kinds.count("gated")
    readme = (Path(AD.__file__).parent / "README.md").read_text(encoding="ascii")
    text = re.sub(r"\s+", " ", readme)
    assert (
        f"{n} table-body placeholders: {built} built, {gated} gated, written only with their release, and "
        f"{n - built - gated} waiting"
    ) in text


def test_figure_4_writes_the_format_word(tmp_path: Path) -> None:
    rows = {
        "mass": [
            ("cnxt_grid", "exact", Resolved("a", NOT_RUN, "not run")),
            ("cnxt_grid", "gradcam", Resolved("b", MISSING, None)),
        ]
    }
    paths = FG.fig_attr_benchmark(
        [("(a) ISIC", rows), ("(b) CXR", None)], tmp_path / "fig4", synthetic=True
    )
    svg = next(p for p in paths if p.suffix == ".svg").read_text(encoding="utf-8")
    assert "not run" in svg and "MISSING" in svg and "NOT_RUN" not in svg
