"""The attribution layout (plan 150434Z sections 2.1-2.2; variant V2, Claude main 141343Z; Manuscript_2 135854Z): the
four supplementary tables, Figure 4 fig_attr_benchmark and Figure 6a fig_cxr_grids. Synthetic inputs only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from results_pipeline import additions as AD
from results_pipeline import figures as FG
from results_pipeline import supp_tables as ST
from results_pipeline.build import build
from results_pipeline.common import CELLS, POST_HOC_LABEL, RefuseError
from results_pipeline.fmt import load_format
from results_pipeline.ledger import NE, OK, Ledger, Resolved
from results_pipeline.tests import fixtures as FX
from results_pipeline.tests.test_additions import release

TABLES = (
    "supp_isic_attr_benchmark",
    "supp_isic_attr_paired",
    "supp_cxr_attr_benchmark",
    "supp_cxr_attr_paired",
)


def _rels(tmp: Path, cxr_files: dict | None = None) -> list[Path]:
    return [
        *FX.all_releases(tmp / "rels"),
        release(tmp / "isic_attr", "isic2017", "attribution", FX.isic_attr_files()),
        release(
            tmp / "cxr_attr",
            "cxr_prelim",
            "attribution",
            cxr_files if cxr_files is not None else FX.cxr_attr_files(),
        ),
    ]


def _build(tmp: Path, out_name: str = "out", cxr_files: dict | None = None) -> Path:
    cfg = tmp / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    out = tmp / out_name
    build(_rels(tmp, cxr_files), out, allow_synthetic=True, isic_config=cfg)
    return out


@pytest.fixture
def attr_build(tmp_path: Path) -> Path:
    return _build(tmp_path)


def _md_rows(path: Path) -> list[str]:
    lines = [
        ln
        for ln in path.read_text(encoding="ascii").splitlines()
        if ln.startswith("| ")
    ]
    return lines[1:]  # the first is the header


def test_attr_tables_gated_without_a_release() -> None:
    led = Ledger({}, {}, load_format(None))
    assert ST.attr_tables(led, AD.CXR) == [] and ST.attr_tables(led, AD.ISIC) == []
    names = {t.name for t in ST.all_tables(led, True, True, "full")}
    assert not names & set(TABLES)


def test_attr_tables_written_with_rows_labels_and_no_random_order(
    attr_build: Path,
) -> None:
    for name, n_rows in zip(TABLES, (20, 16, 20, 16), strict=True):
        tex = (attr_build / "tables" / f"{name}.tex").read_text(encoding="ascii")
        md = attr_build / "tables" / f"{name}.md"
        assert len(_md_rows(md)) == n_rows, name
        caption = tex.split(r"\caption{", 1)[1]
        assert caption.startswith(POST_HOC_LABEL), (
            name
        )  # every caption starts with the label
        assert ("cxr" in name) == caption.startswith(
            POST_HOC_LABEL + " " + ST.CXR_LABEL
        ), name
        assert ("paired" in name) == (ST.ATTR_NO_ADJUSTMENT in tex), name  # item 30
        assert ("Integrated gradients exceeded" in tex) == (
            name == "supp_cxr_attr_benchmark"
        ), name
        assert (
            "Random order" not in tex and "random_order" not in tex
        )  # V2 (CM 141343Z)
        assert r"\begin{longtable}" in tex and "MISSING" not in tex


def test_attr_tables_columns_and_exact_label_per_cell(attr_build: Path) -> None:
    for name in TABLES:
        md = (attr_build / "tables" / f"{name}.md").read_text(encoding="ascii")
        head = next(ln for ln in md.splitlines() if ln.startswith("| "))
        assert head.count("|") - 1 == 6, name  # cell, method and the four metrics
        assert all(
            r.count("|") - 1 == 6
            for r in _md_rows(attr_build / "tables" / f"{name}.md")
        ), name
    bench = _md_rows(attr_build / "tables" / "supp_cxr_attr_benchmark.md")
    exact = [r.split("|")[1:3] for r in bench if "Exact" in r]
    assert [(c.strip(), m.strip()) for c, m in exact] == [
        (c, "Exact grid" if c.endswith("_grid") else "Exact CAM") for c in CELLS
    ]


def test_attr_outputs_read_no_ham10000_or_chexlocalize_input(tmp_path: Path) -> None:
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    out = tmp_path / "out"
    rels = [
        *_rels(tmp_path),
        release(
            tmp_path / "chex", "cxr_prelim", "chexlocalize", FX.cxr_chexloc_files()
        ),
    ]
    build(rels, out, allow_synthetic=True, isic_config=cfg)
    prov = json.loads((out / "number_provenance.json").read_text(encoding="ascii"))
    sources = {
        r["source"] for r in prov["rows"] if r["asset"] in (*TABLES, "fig_cxr_grids")
    }
    assert sources == {
        "cxr:results/attribution/ATTRIBUTION_BENCHMARK.json",
        "cxr:results/attribution/AGGREGATE_GRIDS.json",
        "isic1:results/attribution/ATTRIBUTION_BENCHMARK.json",
    }
    assert not any("ham10000" in s or "chexlocalize" in s for s in sources)


def test_attr_tables_read_the_reviewed_slots_and_the_ig_pointers(
    attr_build: Path,
) -> None:
    prov = json.loads(
        (attr_build / "number_provenance.json").read_text(encoding="ascii")
    )
    rows = [r for r in prov["rows"] if r["asset"] in TABLES]
    keyed = {r["slot"] for r in rows if r["slot"] and ":" not in r["slot"]}
    expected = {s.key for s in AD.SLOTS if s.point == "attribution"} - set(
        AD.GRIDS_N_FIELD
    )
    assert keyed == expected  # every value cell is an existing addition slot
    ig = {(r["place"], r["pointer"]) for r in rows if r["slot"] and ":ig_" in r["slot"]}
    # the fixture's NE cell (rn50_gap) prints NE from its enclosing object; the others read the two counts
    assert ig == {
        (
            f"{c}/ig_completeness/{leaf}",
            f"/cells/{c}" if c == "rn50_gap" else f"/cells/{c}/ig_completeness/{leaf}",
        )
        for c in CELLS
        for leaf in ("n_over_tolerance", "n_images")
    }
    assert not any(
        "random_order" in (r["pointer"] or "") for r in prov["rows"]
    )  # V2: no random-order pointer


def test_attr_figures_written_labelled_and_grids_from_aggregate_grids_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[object] = []
    real = FG.grids_matrices
    monkeypatch.setattr(
        FG, "grids_matrices", lambda doc: (seen.append(doc), real(doc))[1]
    )
    out = _build(tmp_path)
    released = json.loads(
        FX.cxr_attr_files()["results/attribution/AGGREGATE_GRIDS.json"]
    )
    assert seen == [released]  # the one input: AGGREGATE_GRIDS.json
    for stem in ("fig_attr_benchmark", "fig_cxr_grids"):
        for ext in ("svg", "pdf"):
            assert (out / "figures" / f"{stem}.{ext}").is_file()
        svg = (out / "figures" / f"{stem}.svg").read_text(encoding="ascii")
        assert POST_HOC_LABEL in svg and "SYNTHETIC - not a result" in svg
    grids = (out / "figures" / "fig_cxr_grids.svg").read_text(encoding="ascii")
    assert (
        grids.count("<image") == 3 and "ConvNeXt grid" in grids
    )  # two maps and the colour bar
    assert "(n = 29)" in grids and "(n = 28)" in grids  # the reviewed grids-n slots
    prov = json.loads((out / "number_provenance.json").read_text(encoding="ascii"))
    fig = {r["pointer"] for r in prov["rows"] if r["asset"] == "fig_cxr_grids"}
    assert fig == {
        f"/cells/cnxt_grid/{k}/mean_normalised_positive_4x4"
        for k in ("exact_grid", "gradcam")
    }
    assert {r["source"] for r in prov["rows"] if r["asset"] == "fig_cxr_grids"} == {
        "cxr:results/attribution/AGGREGATE_GRIDS.json"
    }


def test_attr_figures_byte_identical_on_a_rebuild(tmp_path: Path) -> None:
    a, b = _build(tmp_path, "a"), _build(tmp_path, "b")
    for stem in ("fig_attr_benchmark", "fig_cxr_grids"):
        for ext in ("svg", "pdf"):
            assert (a / "figures" / f"{stem}.{ext}").read_bytes() == (
                b / "figures" / f"{stem}.{ext}"
            ).read_bytes()


def _grids_doc(
    exact: object = None, gradcam: object = None, cell: dict | None = None
) -> dict:
    ok = [[0.1] * 4 for _ in range(4)]
    body = (
        cell
        if cell is not None
        else {
            "exact_grid": {FG.GRIDS_FIELD: ok if exact is None else exact, "n": 3},
            "gradcam": {FG.GRIDS_FIELD: ok if gradcam is None else gradcam, "n": 3},
        }
    )
    return {"cells": {FG.GRIDS_CELL: body}}


@pytest.mark.parametrize(
    "bad",
    [
        [[0.1] * 4] * 3,
        [[0.1] * 3] * 4,
        [[float("nan")] * 4] * 4,
        [[True] * 4] * 4,
        [[float("inf")] * 4] * 4,
        [["0.1"] * 4] * 4,
        "map",
    ],
)
def test_grids_matrices_refuse_anything_but_a_finite_4x4(bad: object) -> None:
    with pytest.raises(RefuseError, match="not a 4x4 of finite numbers"):
        FG.grids_matrices(_grids_doc(exact=bad))


def test_grids_matrices_missing_cell_or_field_refuses() -> None:
    with pytest.raises(RefuseError, match="has no /cells/cnxt_grid"):
        FG.grids_matrices({"cells": {}})
    with pytest.raises(RefuseError, match="is missing"):
        FG.grids_matrices(_grids_doc(cell={"exact_grid": {}, "gradcam": {}}))


def test_null_map_and_ne_cell_print_ne_and_draw_nothing(tmp_path: Path) -> None:
    doc = _grids_doc()
    doc["cells"][FG.GRIDS_CELL]["exact_grid"][FG.GRIDS_FIELD] = None
    mats = FG.grids_matrices(doc)
    assert mats["exact_grid"] is None and mats["gradcam"] is not None
    n = {k: Resolved(k, OK, "3") for k, _l in FG.GRIDS_PANELS}
    FG.fig_cxr_grids(mats, n, tmp_path / "one", synthetic=True)
    svg = (tmp_path / "one.svg").read_text(encoding="ascii")
    assert svg.count("<image") == 2  # one map and the colour bar
    assert ">NE</text>" in svg
    ne = FG.grids_matrices(
        _grids_doc(cell={"status": "NE", "reason": "no eligible image"})
    )
    assert ne == {"exact_grid": None, "gradcam": None}
    FG.fig_cxr_grids(
        ne,
        {k: Resolved(k, NE, "NE") for k, _l in FG.GRIDS_PANELS},
        tmp_path / "none",
        synthetic=True,
    )
    assert (tmp_path / "none.svg").read_text(encoding="ascii").count("<image") == 0


def test_fig_attr_benchmark_without_one_release_labels_the_row(tmp_path: Path) -> None:
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    out = tmp_path / "out"
    build(
        [
            *FX.all_releases(tmp_path / "rels"),
            release(
                tmp_path / "cxr_attr", "cxr_prelim", "attribution", FX.cxr_attr_files()
            ),
        ],
        out,
        allow_synthetic=True,
        isic_config=cfg,
    )
    svg = (out / "figures" / "fig_attr_benchmark.svg").read_text(encoding="ascii")
    assert "(a) ISIC 2017: no attribution release" in svg
    assert not (out / "tables" / "supp_isic_attr_benchmark.tex").exists()
    assert (out / "tables" / "supp_cxr_attr_benchmark.tex").is_file()


def test_no_attribution_release_writes_no_attribution_output(tmp_path: Path) -> None:
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    out = tmp_path / "out"
    build(
        FX.all_releases(tmp_path / "rels"), out, allow_synthetic=True, isic_config=cfg
    )
    files = {p.name for p in out.rglob("*") if p.is_file()}
    assert not any(
        n.startswith(
            ("fig_attr_benchmark", "fig_cxr_grids", "supp_isic_attr", "supp_cxr_attr")
        )
        for n in files
    )
