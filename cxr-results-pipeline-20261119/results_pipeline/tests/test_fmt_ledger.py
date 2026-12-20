"""Formatting and value-shape rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from results_pipeline import fmt as F
from results_pipeline.common import RefuseError
from results_pipeline.ledger import MISSING, NE, OK, Ledger, Ref, Slot, coerce


def test_rounding_half_up_and_signed_zero() -> None:
    f = F.load_format(None)
    assert F.number(0.8125, "prob", f) == "0.813"
    assert F.number(0.0004, "prob", f) == "0.000"
    assert F.number(-0.0004, "prob", f) == "0.000"
    assert F.number(-0.0125, "delta", f) == "$-$0.013"
    assert F.number(61.25, "hours", f) == "61.3"
    assert F.value_range(3, 3, "count", f) == "3"


def test_format_file_validation(tmp_path: Path) -> None:
    """Review M5: every bad --format-json is a refusal (exit 2), never a traceback."""
    p = tmp_path / "f.json"
    for bad in ({"colour": "x"}, {"decimals": {"prob": 9}}, {"interval": "{est} ({low})"}, {"minus": chr(0x2212)},
                ["not", "an", "object"]):
        p.write_text(json.dumps(bad), encoding="ascii")
        with pytest.raises(RefuseError, match="--format-json"):
            F.load_format(p)
    for text in ("{not json", '{"ne": "a", "ne": "b"}', '{"decimals": {"prob": NaN}}'):
        p.write_text(text, encoding="ascii")
        with pytest.raises(RefuseError, match="--format-json"):
            F.load_format(p)
    with pytest.raises(RefuseError, match="--format-json"):
        F.load_format(tmp_path / "absent.json")


@pytest.mark.parametrize(("raw", "status", "point"), [
    (0.5, OK, 0.5), (None, NE, None), ({"value": None, "ne": True}, NE, None),
    ({"status": "NE", "reason": "r"}, NE, None), ({"value": 0.2, "ci95": None, "interval_ne": True}, OK, 0.2),
    ({"patient_weighted": 0.3, "ci": [0.2, 0.4], "n": 3}, OK, 0.3), ({"value": None}, NE, None)])
def test_coerce_shapes(raw: object, status: str, point: float | None) -> None:
    n = coerce(raw)
    assert n.status == status and n.point == point


def test_coerce_refuses_unknown_shape() -> None:
    with pytest.raises(ValueError):
        coerce({"rho": 0.3})
    with pytest.raises(ValueError):
        coerce(True)
    for partial in ({"mean": 0.4}, {"mean": 0.4, "lower": 0.3}, {"lower": 0.3, "upper": 0.5}):   # all three or refuse
        with pytest.raises(ValueError):
            coerce(partial)


def test_coerce_chexlocalize_evaluation() -> None:
    """Integrator 214236Z ruling 4: {mean, lower, upper} -> point mean, interval [lower, upper]; n_rows, n_nan and
    full_sample_mean are never read; a null bound (a NaN replicate, written null) leaves the interval NE."""
    n = coerce({"lower": 0.35, "mean": 0.4, "upper": 0.45, "n_rows": 40, "n_nan": 2, "full_sample_mean": 0.41})
    assert (n.status, n.point, n.lo, n.hi, n.interval_ne) == (OK, 0.4, 0.35, 0.45, False)
    n = coerce({"lower": 0.35, "mean": 0.4, "upper": None})
    assert (n.status, n.point, n.lo, n.hi, n.interval_ne) == (OK, 0.4, None, None, True)
    assert coerce({"lower": None, "mean": None, "upper": None}).status == NE


def test_interval_ne_and_missing_pointer() -> None:
    led = Ledger({"s:a": {"x": {"value": 0.2, "ci95": None, "interval_ne": True}}}, {"s:a": "0" * 64},
                 F.load_format(None))
    r = led.resolve(Slot("k", "est", (Ref("s:a", "/x"),)), "t")
    assert r.status == OK and r.text == "0.200 (interval NE)"
    r = led.resolve(Slot("k2", "est", (Ref("s:a", "/y"),)), "t")
    assert r.status == MISSING and r.text is None
    r = led.resolve(Slot("k3", "est", (Ref("s:b", "/y"),)), "t")
    assert r.status == MISSING and "in no release" in r.reason


def test_declared_and_file_sha_slots() -> None:
    sha = "ab" * 32
    led = Ledger({"s:a": {"x": 1}}, {"s:a": sha}, F.load_format(None))
    r = led.resolve(Slot("d", "declared", text="none", reason="ruling R"), "t")
    assert r.status == OK and r.text == "none" and r.reason == "ruling R"
    assert led.rows[-1]["raw"] == "ruling R" and led.rows[-1]["how"] == "declared"
    r = led.resolve(Slot("d2", "declared", text="none"), "t")                  # no ruling: refused
    assert r.status == MISSING and "declared slot" in r.reason
    r = led.resolve(Slot("f", "file_sha", (Ref("s:a", ""),), reason="ruling D3"), "t")
    assert r.status == OK and r.text == "\\texttt{" + sha[:12] + "}"
    assert led.rows[-1]["sha256"] == sha and led.rows[-1]["source"] == "s:a"
    r = led.resolve(Slot("f2", "file_sha", (Ref("s:b", ""),)), "t")             # file in no release
    assert r.status == MISSING and r.text is None and "in no release" in r.reason
    bad = Ledger({"s:a": {}}, {"s:a": "XYZ"}, F.load_format(None))
    assert bad.resolve(Slot("f3", "file_sha", (Ref("s:a", ""),)), "t").status == MISSING


def test_criteria_print_form_ruling_e() -> None:
    crit = {"1_qualified_rules_for_both_classes": {"per_class": {"0": True, "1": False}, "met": False},
            "2_balanced_fidelity_lower_bound_ge_0.70": {"lower_bound": None, "met": False, "ne": True},
            "3_qualified_coverage": {"reported": {"value": None, "ne": True, "reason": "r"}, "threshold": None},
            "not_computed": {}}
    led = Ledger({"s:a": {"c": crit}}, {}, F.load_format(None))
    r = led.resolve(Slot("k", "criteria", (Ref("s:a", "/c"),), kind="share"), "t")
    assert r.text == "criterion 1: not met; criterion 2: not met (NE); criterion 3: NE"
    crit["1_qualified_rules_for_both_classes"] = {"ne": True}
    crit["3_qualified_coverage"]["reported"] = {"value": 0.25, "ci95": [0.2, 0.3]}
    r = led.resolve(Slot("k", "criteria", (Ref("s:a", "/c"),), kind="share"), "t")
    assert r.text == "criterion 1: NE; criterion 2: not met (NE); criterion 3: 0.250 (0.200 to 0.300)"
