"""fig_cxr_rulebook_card (Manuscript_2 175428Z section 3; integrator 210331Z): the primary cell's rulebook card.
Synthetic inputs only."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from results_pipeline import rulebook_card as RC
from results_pipeline import slots_cxr as SC
from results_pipeline.build import build
from results_pipeline.common import RefuseError
from results_pipeline.figures import CARD_WRAP, _wrap_antecedent, card_length_counts
from results_pipeline.fmt import load_format
from results_pipeline.ledger import Ledger
from results_pipeline.tests import fixtures as FX

CELL = "cnxt_grid"
ROWS = [
    ["1", "SYNTH_feat_a == present", "SYNTH_class_1", "CERTIFIED", "0.400", "0.950"],
    [
        "2",
        "SYNTH_feat_b <= 0.5 AND SYNTH_feat_c > 2",
        "SYNTH_class_0",
        "PROVISIONAL",
        "0.000",
        "NE",
    ],
    ["3", "otherwise", "SYNTH_class_0", "default route", "0.600", "0.700"],
]


def docs(frozen: dict | None = None, cert: dict | None = None) -> dict[str, Any]:
    return {
        SC.frozen(CELL): frozen if frozen is not None else FX.cxr_frozen(CELL),
        SC.cert(CELL): cert
        if cert is not None
        else FX.cxr_rules_valsel(CELL, 0, "a" * 64, "b" * 64),
    }


def ledger(d: dict[str, Any]) -> Ledger:
    return Ledger(d, {k: "c" * 64 for k in d}, load_format(None))


@pytest.fixture(scope="module")
def card_build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("card")
    out = tmp / "out"
    build(
        [FX.cxr_c3agg_release(tmp / "c3"), FX.cxr_c5_release(tmp / "c5")],
        out,
        allow_synthetic=True,
    )
    return out


def test_card_rows_in_first_match_order_with_footer() -> None:
    led = ledger(docs())
    card = RC.card(led, led.fmt)
    assert card is not None and card.cell == CELL
    assert card.rows == ROWS  # rank, antecedent, consequent, tier, coverage, fidelity
    assert [label for label, _ in card.footer] == [
        "Rulebook coverage",
        "Fidelity",
        "Certified coverage",
    ]
    assert [text for _, text in card.footer] == [
        "0.750 (0.700 to 0.800)",
        "0.900 (0.860 to 0.930)",
        "0.400 (0.350 to 0.450)",
    ]
    rows = [r for r in led.rows if r["asset"] == RC.ASSET]
    assert {r["source"] for r in rows} == {
        SC.frozen(CELL),
        SC.cert(CELL),
    }  # cnxt_grid only, no ensemble
    ptrs = {r["pointer"]: r for r in rows}
    assert (
        ptrs["/rules/1/valsel/precision"]["status"] == "NE"
    )  # zero support: NE, never 0
    assert {
        "/rulebook/rules/0/names",
        "/rulebook/class_labels/1",
        "/default_rule/valsel/share_decided",
        "/default_rule/tier",
        "/routes/default/coverage",
        "/routes/certified/coverage_ci95",
    } <= set(ptrs)
    assert not any(
        "wilson" in (r["pointer"] or "") for r in rows
    )  # no Wilson bound anywhere


def test_card_needs_both_sources() -> None:
    d = docs()
    for k in list(d):
        part = {kk: v for kk, v in d.items() if kk != k}
        assert RC.card(ledger(part), load_format(None)) is None


def _cert() -> dict:
    return FX.cxr_rules_valsel(CELL, 0, "a" * 64, "b" * 64)


def _drop_rule(c: dict) -> None:
    c["rules"].pop()


def _formal(c: dict) -> None:
    c["rules"][0]["formal"] = "(SYNTH_other == x) => d_model[Y_pcgr_core] = 1"


def _consequent(c: dict) -> None:
    c["rules"][0]["consequent"] = 0


def _position(c: dict) -> None:
    c["rules"][1]["position"] = 1


def _tier(c: dict) -> None:
    c["rules"][0]["tier"] = ""


@pytest.mark.parametrize(
    "edit",
    [_drop_rule, _formal, _consequent, _position, _tier],
    ids=["count", "formal", "consequent", "position", "tier"],
)
def test_card_refuses_a_certification_that_does_not_match(edit) -> None:
    cert = _cert()
    edit(cert)
    with pytest.raises(RefuseError, match=RC.ASSET):
        RC.card(ledger(docs(cert=cert)), load_format(None))


def test_card_refuses_a_default_rule_not_last() -> None:
    frozen = FX.cxr_frozen(CELL)
    frozen["rulebook"]["rules"][0]["is_default"] = True
    with pytest.raises(RefuseError, match="default rule must be last"):
        RC.card(ledger(docs(frozen=frozen)), load_format(None))


def test_card_label_falls_back_to_the_code() -> None:
    frozen = copy.deepcopy(FX.cxr_frozen(CELL))
    del frozen["rulebook"]["class_labels"]
    card = RC.card(ledger(docs(frozen=frozen)), load_format(None))
    assert card is not None and [r[2] for r in card.rows] == ["1", "0", "0"]


def test_card_figure_in_a_build(card_build: Path, tmp_path: Path) -> None:
    for ext in ("svg", "pdf"):
        assert (card_build / "figures" / f"{RC.ASSET}.{ext}").is_file()
    svg = (card_build / "figures" / f"{RC.ASSET}.svg").read_text(encoding="ascii")
    for text in (
        "SYNTHETIC - not a result.",
        "Preliminary, single seed, development-stage.",
        "Primary cell ConvNeXt grid",
        "SYNTH_feat_a == present",
        "SYNTH_feat_b &lt;= 0.5 AND SYNTH_feat_c &gt; 2",
        "otherwise",
        "default route",
        "PROVISIONAL",
        "Rulebook coverage (selection half): 0.750",
        "Certified coverage (selection half): 0.400",
    ):
        assert text in svg, text
    assert (
        svg.index("SYNTH_feat_a") < svg.index("SYNTH_feat_b") < svg.index("otherwise")
    )  # first-match order
    low = svg.lower()
    assert (
        "wilson" not in low
        and "ensemble" not in low
        and "$" not in svg
        and "\\" not in svg
    )
    assets = json.loads((card_build / "assets.json").read_text(encoding="ascii"))
    assert f"figures/{RC.ASSET}.svg" in assets["files"]
    prov = json.loads(
        (card_build / "number_provenance.json").read_text(encoding="ascii")
    )
    mine = [r for r in prov["rows"] if r["asset"] == RC.ASSET]
    assert mine and all(r["source"] in (SC.frozen(CELL), SC.cert(CELL)) for r in mine)
    out = tmp_path / "c3_only"  # no c5_primary release: no card is written
    build([FX.cxr_c3agg_release(tmp_path / "c3")], out, allow_synthetic=True)
    assert not any(p.name.startswith(RC.ASSET) for p in (out / "figures").iterdir())


def test_antecedent_wraps_at_and() -> None:
    names = [f"SYNTH_feature_{k} <= 0.{k}5" for k in range(6)]
    lines = _wrap_antecedent(" AND ".join(names))
    assert len(lines) > 1 and all(len(x) <= CARD_WRAP for x in lines)
    assert " ".join(lines) == " AND ".join(names)
    assert all(x.startswith("AND ") for x in lines[1:])


@pytest.mark.parametrize("which", ["frozen", "cert"])
def test_card_refuses_a_non_object_document(which: str) -> None:
    """Card review 212425Z NIT-1 (integrator 213545Z section 2 item 3): a named refusal, not an AttributeError."""
    d = docs()
    d[SC.frozen(CELL) if which == "frozen" else SC.cert(CELL)] = ["SYNTH"]
    with pytest.raises(RefuseError, match="must each be a JSON object"):
        RC.card(ledger(d), load_format(None))


def test_card_length_counts_are_counts_only() -> None:
    """NIT-3 (integrator 213545Z section 2 item 4, as amended by Claude main 213543Z): counts only; nothing is
    wrapped or refused."""
    zero = {"predicates_over_52_chars": 0, "labels_over_consequent_column": 0}
    assert card_length_counts(RC.Card(CELL, rows=[list(r) for r in ROWS])) == zero
    long_pred = "SYNTH_" + "x" * 50 + " <= 0.5"
    rows = [list(r) for r in ROWS]
    rows[0][1] = long_pred
    rows[1][1] = f"{long_pred} AND SYNTH_feat_c > 2"
    rows[2][2] = "SYNTH_a_very_long_class_label_that_overruns_the_tier_column"
    assert card_length_counts(RC.Card(CELL, rows=rows)) == {
        "predicates_over_52_chars": 2,
        "labels_over_consequent_column": 1,
    }


def test_build_summary_carries_the_card_counts(tmp_path: Path) -> None:
    summary = build(
        [FX.cxr_c3agg_release(tmp_path / "c3"), FX.cxr_c5_release(tmp_path / "c5")],
        tmp_path / "out",
        allow_synthetic=True,
    )
    assert summary["card_length_check"] == {
        "predicates_over_52_chars": 0,
        "labels_over_consequent_column": 0,
    }
    no_card = build(
        [FX.cxr_c3agg_release(tmp_path / "c3b")],
        tmp_path / "out2",
        allow_synthetic=True,
    )
    assert "card_length_check" not in no_card
