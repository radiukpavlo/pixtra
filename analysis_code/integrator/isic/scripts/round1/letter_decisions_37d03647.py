
"""Evaluate the approved Round 1 criteria after the cutoff from pinned private inputs."""

import argparse
import csv
from decimal import Decimal
from io import StringIO
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

PRIVATE_ROOT = Path("__R1_R1_PRIVATE_WORK__")
CUTOFF_UTC = datetime(2026, 12, 20, 22, tzinfo=timezone.utc)
PILOT_FIELDS = ("fidelity", "balanced_fidelity", "qualified_coverage")
CELLS = ("cnxt-grid", "cnxt-gap", "rn50-grid", "rn50-gap")
BACKBONES = ("cnxt", "rn50")
HALF, MARGIN = 0.5, 0.10


class MissingValue(Exception):
    """A required criterion has no valid numeric input."""


class IndeterminateCount(Exception):
    """A valid range crosses a criterion that requires a single answer."""


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def numeric_slot(slots, key, field, *, missing_allowed=False):
    record = slots.get(key)
    if isinstance(record, dict) and record.get("ne") is False and finite(record.get(field)):
        return record[field]
    if missing_allowed:
        return None
    raise MissingValue(key)


def count_bounds(slots, key):
    entry = slots.get(key)
    if not isinstance(entry, dict) or entry.get("ne") is not False:
        raise MissingValue(key)
    lo, hi = entry.get("min", entry.get("est")), entry.get("max", entry.get("est"))
    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi:
        raise MissingValue(key)
    return lo, hi


def coverage_letter(est, lo, hi):
    if est < HALF:
        return "A" if hi < HALF else "A2"
    return "B" if lo > HALF else "B2"


def pilot_equal(pilot):
    checks = pilot.get("checks")
    return (pilot.get("per_rule_gate_agreement_records") is True
            and isinstance(checks, dict)
            and all(checks.get(field) is True for field in PILOT_FIELDS))


def positive_decisions(e5):
    count = e5.get("positive_decision_count")
    if type(count) is not int or count < 0:
        raise MissingValue("E5.positive_decision_count")
    return count > 0


def unit_check(e3, field, cutpoints, declared):
    unit = e3.get("units", {}).get("isic_primary", {}).get(field)
    if unit not in declared:
        return "STOP-UNIT " + field
    max_value, result = declared[unit]
    if not all(finite(x) and 0 <= x <= max_value for x in cutpoints):
        return "STOP-UNIT " + field
    return result


def select(slots, e1, e2, e3, e5, pilot, coverage, quote, load_e6):
    answers = []

    def result(item, thunk):
        try:
            decision = thunk()
        except MissingValue as issue:
            decision = "STOP-MISSING " + str(issue)
        except IndeterminateCount as issue:
            decision = "STOP-COUNT-RANGE " + str(issue)
        answers.append((item, decision))
        return decision

    def get(key, field="est", required=True):
        return numeric_slot(slots, key, field, missing_allowed=not required)

    def count_range(key):
        lo, hi = count_bounds(slots, key)
        return range(lo, hi + 1)

    def count_test(key, test):
        states = {test(value) for value in count_range(key)}
        if len(states) != 1:
            raise IndeterminateCount(key)
        return states.pop()

    def above(key, threshold):
        return get(key, "lo") > threshold

    def below(key, threshold):
        return get(key, "hi") < threshold

    def interval(key):
        lo, hi = get(key, "lo"), get(key, "hi")
        if lo > hi:
            raise MissingValue(key)
        return lo, hi

    def separate(g, h):
        g_lo, g_hi = interval(g)
        h_lo, h_hi = interval(h)
        if g_lo > h_hi:
            return "UP"
        if g_hi < h_lo:
            return "DOWN"
        return "OVER"

    def both(key_template, predicate, threshold):
        return all([predicate(key_template.format(b), threshold) for b in BACKBONES])

    def skill():
        scores = [get("isic-rho-oof-" + c.replace("-", "_")) for c in CELLS]
        return all(x < MARGIN for x in scores), all(x >= MARGIN for x in scores)

    def nl10():
        return any([get(f"r1-nlmap-{c}-oof-rho") >= MARGIN for c in CELLS])

    def wm():
        key = "r1-wmgap-{}-oof-rho-grid-minus-control"
        ranges = [interval(key.format(b)) for b in BACKBONES]
        return "UP" if all(lo > 0 for lo, _ in ranges) else "DOWN" if all(hi < 0 for _, hi in ranges) else "MIXED"

    def consist():
        return both("isic-diffrho-oof-{}", above, 0)

    def drstate():
        key = "isic-diffrho-oof-cnxt"
        lo, hi = interval(key)
        rn_lower = get("isic-diffrho-oof-rn50", "lo")
        return lo <= 0 <= hi and rn_lower > 0

    def tree_fid():
        return get("isic-fold-cart-fidelity-cnxt_grid") > get("isic-fold-fidelity-cnxt_grid")

    def pilot_eq():
        return pilot_equal(pilot)

    def v01():
        if consist():
            return "STOP-CONSIST"
        if not drstate():
            return "STOP-DRSTATE"
        low, _ = skill()
        up = wm() == "UP"
        if not low:
            return "F" if up else "E"
        return "ABCD"[2 * up + nl10()]

    def v021():
        outcomes = sum(above("isic-rho-oof-" + c.replace("-", "_"), 0) for c in CELLS)
        return "A" if outcomes == 0 else "C" if outcomes == 4 else "B"

    def v023():
        key = "r1-rulemetrics-cnxt-grid-oof-certified-coverage-nodefault"
        lo, hi = interval(key)
        return coverage_letter(get(key), lo, hi)

    def v03():
        _, n_hi = count_bounds(slots, "r1-rulemetrics-cnxt-grid-folds-tier-certified")
        k = e1.get("K")
        if type(k) is int and k >= 0:
            k_lo = k_hi = k
        elif isinstance(k, list) and len(k) == 5 and all(type(n) is int and n >= 0 for n in k):
            k_lo, k_hi = min(k), max(k)
        else:
            raise MissingValue("E1.K")
        row = 0 if n_hi == 0 else 1 if n_hi == 1 else 2
        column = 0 if k_hi == 0 else 1 if k_lo >= 1 else 2
        return (("E", "STOP", "STOP"), ("H", "G", "J"), ("C", "A", "F"))[row][column]

    abstract = result("V01", v01)
    result("V02.1", v021)
    result("V02.2", lambda: "B" if drstate() else "STOP-DRSTATE")
    coverage_result = result("V02.3", v023)
    v03_result = result("V03", v03)
    if coverage_result == "B" and v03_result not in ("A", "F", "G", "J"):
        if not v03_result.startswith("STOP"):
            answers[-1] = ("V03", "STOP-CONSIST")
        answers[-2] = ("V02.3", "STOP-CONSIST")
    result("V03.2", lambda: "B" if count_bounds(slots, "isic-fold-certified-cnxt_grid") == (1, 1) else "A")
    fidelity = "r1-rulemetrics-cnxt-grid-oof-balanced-fidelity"
    def v04():
        lo, hi = interval(fidelity)
        offset = 0 if lo > HALF else 4 if hi < HALF else 2
        greater = get(fidelity) > get("r1-rulemetrics-cnxt-grid-oof-one-r-balanced-fidelity")
        return "ABCDEF"[offset + (not greater)]
    result("V04", v04)

    isic, chest = e3["isic_primary"], e3["chest_primary"]
    i_ok = bool(isic) and all(len(row["printed_cells"]) == 5 for row in isic)
    c_ok = bool(chest) and all(len(row["printed_cells"]) == 6 for row in chest)
    i_rules = [row["printed_cells"][1] for row in isic]
    c_rules = [row["printed_cells"][1] for row in chest]

    def v05():
        if not i_ok:
            return "STOP-K0"
        nondefault = [r for r in isic if not r["default"]]
        if not nondefault:
            return "G"
        singles = [r for r in nondefault if r["nc"] == 1]
        default = isic[-1]
        if not singles:
            return "E" if 2 * default["m"] > default["n"] else "F"
        absent_neg = any(r["consequent"] == "neg" and re.search(r"\babsent\b", r["printed_cells"][1], re.I)
                         for r in singles)
        dominates = 2 * (default["m"] + sum(r["m"] for r in singles)) > default["n"]
        return "ABCD"[2 * (not absent_neg) + (not dominates)]
    result("V05", v05)

    def cutpoints(rows, feature):
        for row in rows:
            for condition in row["conditions"]:
                if feature in condition["feature"].lower():
                    if "cut_point" in condition:
                        yield condition["cut_point"]
                    else:
                        yield from condition.get("bounds", [])

    def check(item, passed, qualifier=""):
        answers.append((item, "PASS" if passed else "FAIL" + ((" " + qualifier) if qualifier else "")))

    fraction = re.compile(r"\d+/\d+")
    if not i_ok:
        answers.append(("V06.K0", "STOP-K0"))
    else:
        check("V06.K0", True)
        result("V06.K1", lambda: unit_check(e3, "area_unit", cutpoints(isic, "area"),
                                          {"lesion_area_share": (1, "PASS"),
                                           "percentage": (100, "FAIL percentage wording")}))
        result("V06.K2", lambda: unit_check(e3, "centroid_unit", cutpoints(isic, "centroid"),
                                          {"canvas_pixels": (512, "PASS"),
                                           "scaled_0_to_1": (1, "FAIL scaled wording")}))
        check("V06.K3", not any(re.search("periph", r, re.I) for r in i_rules))
        check("V06.K4", not any(re.search(r"=\s*\$?-?1\$?|=\s*0\b", r) for r in i_rules))
        check("V06.K5", not any(re.search(r"\bp(0[1-9]|1[0-9]|20)\b", r) for r in i_rules))
        zero = [row["printed_cells"][4] for row in isic if row["m"] == 0]
        qualifier = "use NE key" if zero and all(s == "NE" for s in zero) else \
            "use dash key" if zero and all(s == "---" for s in zero) else "PI check"
        check("V06.K6", not zero, qualifier)
        check("V06.K7", all(fraction.fullmatch(r["printed_cells"][3])
              and (fraction.fullmatch(r["printed_cells"][4]) or r["printed_cells"][4] in ("NE", "---"))
              for r in isic), "PI check")
        result("V06.K8", lambda: "PASS" if len({r["n"] for r in isic}) == 1 and
               count_test("isic-val-images", lambda n: n == isic[-1]["n"]) else "FAIL PI check")
        check("V06.K9", isic[-1]["printed_cells"][2].lower() in
              ("certified", "provisional", "uncertified", "ne"), "PI check")

    def v07():
        span = get("r1-span-cnxt-grid-oof-span") > get("r1-span-cnxt-grid-oof-null")
        template = "r1-span-cnxt-grid-oof-area-{}-absolute-logit-change"
        relation = separate(template.format("concept"), template.format("random"))
        return "ABCDEF"[3 * (not span) + ("UP", "DOWN", "OVER").index(relation)]
    span = result("V07", v07)

    def v08():
        pc_values = count_range("r1-rulemetrics-cxr-cnxt-grid-valsel-positive-rule-count")
        pf_values = count_range("r1-rulemetrics-cxr-cnxt-grid-valsel-positive-rule-fired-images")
        if len(pc_values) != 1:
            raise MissingValue("r1-rulemetrics-cxr-cnxt-grid-valsel-positive-rule-count")
        if len(pf_values) != 1:
            raise MissingValue("r1-rulemetrics-cxr-cnxt-grid-valsel-positive-rule-fired-images")
        pc, pf = pc_values[0], pf_values[0]
        dneg = e2.get("DNEG")
        if type(dneg) is not bool:
            raise MissingValue("E2.DNEG")
        posdec = positive_decisions(e5)
        if pc == 0 and pf:
            return "STOP"
        if pf:
            return ("B3" if pc == 1 else "B2") if pf == 1 else ("B1" if pc == 1 else "A")
        return "E" if not dneg else "F" if not posdec else "C" if pc else "D"
    result("V08", v08)

    if not c_ok:
        answers.append(("V09.C0", "STOP-C0"))
    else:
        check("V09.C0", True)
        tier = chest[-1]["printed_cells"][3]
        check("V09.C1", tier in ("---", ""), "use default-route wording" if tier.lower() == "default" else "PI check")
        flat = [cell for row in chest for cell in row["printed_cells"]]
        check("V09.C2", "---" in flat)
        check("V09.C3", any(re.search(r"\b(left|right)\b", r, re.I) for r in c_rules),
              "use L and R wording" if any(re.search(r"\b[LR]\b", r) for r in c_rules) else "remove laterality sentence")
        check("V09.C4", not any(re.search(r"zone|lobe", r, re.I) for r in c_rules))
        check("V09.C5", not any(re.search(r"area fraction|centroid|third", r, re.I) for r in c_rules), "PI check")
        check("V09.C6", "NE" in flat)
        check("V09.C7", all(fraction.fullmatch(row["printed_cells"][4]) for row in chest)
              and len({row["n"] for row in chest}) == 1, "PI check")
        check("V09.C8", all(row["m"] or row["printed_cells"][5] in ("NE", "---") for row in chest), "PI check")

    def low_family(choices):
        low, high = skill()
        return choices[0] if low else choices[2] if high else choices[1]

    result("V10.R2", lambda: ("B" if nl10() else "A") if skill()[0] else ("D" if skill()[1] else "C"))
    result("V10.R3", lambda: "STOP-CONSIST" if consist() else "B" if wm() == "UP" else "A")
    result("V10.R4", lambda: "KEEP" if both("diffAUROC-{}", below, 0) else "STOP")
    result("V10.R5", lambda: "STOP-TREE" if not tree_fid() else "STOP-PILOT" if not pilot_eq() else "KEEP")
    result("V10.R7", lambda: "ABCD"[2 * (not skill()[0]) +
           (not count_test("r1-alg2isic-cnxt-grid-gatefail-conditions", lambda n: n >= 1))])
    def v10r9():
        more_mass = above("isic-mass-lesion-diff-oof-cnxt_grid", 0)
        paired = [below(key, 0) for key in (
            "r1-pointing-isic-cnxt-grid-oof-lesion-gradcam-minus-exact-grid",
            "isic-attr-diff-mass-ig-cnxt_grid", "isic-attr-diff-mass-occlusion-cnxt_grid"
        )]
        return "B" if more_mass and all(paired) else "A"

    result("V10.R9", v10r9)
    result("V11.0", lambda: low_family("ABC"))
    nlp = "r1-nlmap-cnxt-grid-oof-rho-diff"
    def v111():
        lo, hi = interval(nlp)
        return "A" if lo > 0 else "B" if hi < 0 else "C"

    result("V11.1", v111)
    result("V11.2", lambda: {"UP": "A", "DOWN": "B", "MIXED": "C"}[wm()])
    result("V12.1", lambda: {"UP": "A", "DOWN": "B", "OVER": "C"}[
           separate("isic-abl-rho-oof-8x8-cnxt", "isic-rho-oof-cnxt_grid")])

    def v12b():
        groups = (list(range(9, 17)) + [19, 20], list(range(1, 9)) + [17, 18])
        estimates = [[v for i in indexes if (v := get(f"r1-perpattern-cnxt-grid-p{i:02}", "est", False)) is not None]
                     for indexes in groups]
        if not all(estimates):
            return "C"
        return "A" if median(estimates[0]) < median(estimates[1]) else "B"
    result("V12.2", v12b)

    def v13():
        mean, oof, test = (get(k) for k in ("r1-foldauc-cnxt-grid-mean",
                                           "isic-oof-auroc-mel-cnxt_grid", "isic-test-auroc-mel-cnxt_grid"))
        return "STOP" if test <= oof else "A" if mean <= oof else "B" if mean < test else "C"
    result("V13", v13)
    answers.append(("V14", span))

    def v15():
        zi = any([count_test(f"{arm}-{c}-folds-positive-rule-fires", lambda n: n < 5)
                  for c in CELLS for arm in ("r1-rulemetrics", "r1-alg2isic")])
        zc = any([count_test(f"r1-rulemetrics-cxr-{c}-valsel-positive-rule-fired-images", lambda n: n == 0)
                  for c in CELLS])
        return "ABCD"[zi + 2 * zc]
    result("V15", v15)

    def top(metric):
        tree, pilot, nested = (get(f"{arm}-oof-{metric}") for arm in
                               ("r1-tree-cnxt-grid", "r1-tree-cnxt-grid-pilot", "r1-alg2isic-cnxt-grid"))
        return tree > max(pilot, nested)

    result("V16", lambda: "STOP-TREE" if not tree_fid() else "STOP-PILOT" if not pilot_eq() else
           "ABCD"[2 * (not top("balanced-fidelity")) + (not top("certified-coverage"))])
    answers.append(("V17.1", abstract))
    result("V17.2", lambda: "KEEP" if tree_fid() else "STOP-TREE")
    for item in ("V18.1", "V18.2", "V18.3"):
        result(item, lambda: "A" if skill()[0] else "B")

    v19_summary, v19_quote = select_v19(slots, coverage, quote, load_e6)
    answers.extend((("V19.1", v19_summary), ("V19.2", v19_quote)))

    return "\n".join(f"{key} {answer}" for key, answer in answers) + "\n"


def pinned(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("input pin differs")
    return data



APPROVED_WORDINGS_SHA256 = "37d03647d647011cbcfe48e0b74fd258adc5fb9d78067f2f765c93bf7aa3ac8e"
COMMENT_PATH = Path("__R1_MANUSCRIPT_ROOT__/manuscript/journal/revision/r1/comments_numbered/R1_reviewer2_numbered.md")
COMMENT_SHA256 = "b122de868ea3e481ff59a9134c0270743c1dcbb48636e3751cfc20d5ea8b6ff6"
PROVENANCE_PATH = Path("__R1_RESULTS_PIPELINE_ROOT__/artifacts/rp_out/20261124T233119Z_ALL13_CIBR_CAP_STYLE_F5A/number_provenance.csv")
PROVENANCE_SHA256 = "853476d2014ce915bb5c871bd9e98d44c4682bdd9bed9dd2210f610484355894"
COUNT_STAGE = PRIVATE_ROOT / "values_stage_20261211T194709Z_s16_v19_certified" / "r1" / "values"
COUNT_PINS = {
    "r1_isic_default_gate_counts.tex": "2d19e2915d0f32d603bdf05b4b71c0ae2e437a45193285948c3d478629e3c771",
    "r1_isic_default_gate_certified_counts.tex": "600d3aa14a5887a2f3d98066812b47de1ac42ef2456fb5d804b84029c311478e",
}
E6_SHA256 = "f632c472e37a883c8aa73508e2d5f3995f63f113e3ec7c5a40791624642a1901"

FOLD_COVERAGE = "isic-fold-certcov-cnxt_grid"
TEST_COVERAGE = "isic-test-rb-qualcov-cnxt_grid"
NO_DEFAULT_COVERAGE = "r1-rulemetrics-cnxt-grid-oof-certified-coverage-nodefault"
BOUND_SUFFIX = "folds-default-gate-wilson-bound-met"
CERTIFIED_SUFFIX = "folds-default-gate-certified"
SOURCE_CELLS = tuple(cell.replace("-", "_") for cell in CELLS)
SLOT_COUNT = re.compile(r"(?m)^\\resultvalue\{([a-z0-9-]+)\}\{([0-9]+)\}$")
RENDERED = re.compile(r"([0-9]+(?:\.[0-9]+)?)(?: \[[^\]\r\n]+\])?")


def coverage_assets():
    assets = {f"isic-fold-certcov-{cell}": "results_values.tex" for cell in SOURCE_CELLS}
    assets.update({key: "results_values.tex"
                   for key in (TEST_COVERAGE, "isic-test-rb-coverage-cnxt_grid")})
    assets.update({f"{family}-{cell}": "results_values.tex"
                   for family in ("certcov-valsel", "rb-coverage-valsel") for cell in SOURCE_CELLS})
    for asset, fields in (
        ("supp_isic_rulebooks", ("certcov", "ft_test_qualcov", "ft_test_coverage")),
        ("supp_cxr_rulebooks", ("ens_coverage_overall", "ens_coverage_certified")),
    ):
        assets.update({f"{asset}:{cell}:{field}": asset for cell in SOURCE_CELLS for field in fields})
    return assets


def printed_proportion(text, key):
    match = RENDERED.fullmatch(text) if isinstance(text, str) else None
    if not match:
        raise MissingValue(key)
    proportion = Decimal(match[1])
    if not 0 <= proportion <= 1:
        raise MissingValue(key)
    return proportion


def candidate_rows(csv_text):
    """Find one point-estimate provenance record for each submitted coverage key."""
    assets = coverage_assets()
    rows = {}
    for row in csv.DictReader(StringIO(csv_text)):
        slot = row["slot"]
        if slot not in assets or row["asset"] != assets[slot]:
            continue
        pointer = row["pointer"]
        if pointer.endswith("_ci95"):
            continue
        if row["status"] != "OK" or not row["source"] or not pointer:
            raise MissingValue(slot)
        candidate = ((row["source"], pointer), printed_proportion(row["printed"], slot))
        if slot in rows and candidate != rows[slot]:
            raise ValueError("conflicting coverage point-estimate provenance")
        rows[slot] = candidate
    for key in assets:
        if key not in rows:
            raise MissingValue(key)
    return rows


def count_key(cell, suffix):
    return f"r1-rulemetrics-{cell}-{suffix}"


def add_pinned_counts(slots):
    for name, digest in COUNT_PINS.items():
        entries = SLOT_COUNT.findall(pinned(COUNT_STAGE / name, digest).decode("ascii"))
        if len(entries) != len(CELLS) + 1 or len(dict(entries)) != len(entries):
            raise ValueError("V19 count export shape")
        for key, token in entries:
            record = {"ne": False, "est": int(token)}
            if key in slots and count_bounds(slots, key) != (record["est"], record["est"]):
                raise ValueError("V19 count exports disagree")
            slots[key] = record


def v19_counts(slots, suffix):
    keys = [count_key(cell, suffix) for cell in ("isic", *CELLS)]
    counts = []
    for key in keys:
        lo, hi = count_bounds(slots, key)
        if lo != hi:
            raise MissingValue(key)
        counts.append(lo)
    return counts[0], counts[1:]


def coverage_matches(coverage, quote):
    if not isinstance(quote, Decimal) or not quote.is_finite() or not 0 <= quote <= 1:
        raise MissingValue("Comment-2.9-Q")
    by_pointer = {}
    for key in coverage_assets():
        if key not in coverage:
            raise MissingValue(key)
        source_pointer, estimate = coverage[key]
        aliases, previous = by_pointer.setdefault(source_pointer, (set(), estimate))
        if previous != estimate:
            raise ValueError("coverage aliases disagree at printed precision")
        aliases.add(key)
    return [aliases for aliases, estimate in by_pointer.values() if estimate == quote]


def select_v19(slots, coverage, quote, load_e6):
    """Evaluate the gates before either V19 letter, then separate the two decisions."""
    try:
        pooled, cells = v19_counts(slots, BOUND_SUFFIX)
        certified, certified_cells = v19_counts(slots, CERTIFIED_SUFFIX)
        if pooled != sum(cells):
            return ("STOP-V19-SUM",) * 2
        if certified != sum(certified_cells):
            return ("STOP-V19-SUM2",) * 2
        if certified > pooled or any(c > b for c, b in zip(certified_cells, cells)):
            return ("STOP-V19-ORDER",) * 2
        if certified_cells[0] == 0:
            entry = slots.get(NO_DEFAULT_COVERAGE)
            numeric_slot(slots, NO_DEFAULT_COVERAGE, "est")
            printed = printed_proportion(entry.get("printed"), NO_DEFAULT_COVERAGE)
            if FOLD_COVERAGE not in coverage:
                raise MissingValue(FOLD_COVERAGE)
            if coverage[FOLD_COVERAGE][1] != printed:
                return ("STOP-V19-SAME",) * 2
    except MissingValue as error:
        return ("STOP-MISSING " + str(error),) * 2

    general = "A" if pooled == 0 else "B1" if certified else "B2"
    try:
        matches = coverage_matches(coverage, quote)
        if len(matches) != 1:
            return general, "STOP"
        aliases = matches[0]
        if FOLD_COVERAGE in aliases and TEST_COVERAGE not in aliases:
            return general, "A" if cells[0] == 0 else "B1" if certified_cells[0] else "B2"
        if TEST_COVERAGE not in aliases or FOLD_COVERAGE in aliases:
            return general, "STOP"
        e6 = load_e6()
        qual, tq = e6.get("E6a"), e6.get("E6b")
        if type(qual) is not bool:
            raise MissingValue("E6a")
        if type(tq) is not bool:
            raise MissingValue("E6b")
        if qual != tq:
            return general, f"STOP-V19-QUAL E6a={'yes' if qual else 'no'} E6b={'yes' if tq else 'no'}"
        return general, "C" if qual else "D"
    except MissingValue as error:
        return general, "STOP-MISSING " + str(error)


HEADING = re.compile(r"(?m)^##\s+Comment\s+2\.9[ \t]*$")
NEXT_HEADING = re.compile(r"(?m)^##[ \t]+")
SENTENCE_END = re.compile(r"(?<=[.!?])(?=\s|$)")
NUMBER = re.compile(r"(?<![\w.])(?P<number>\d+(?:\.\d+)?)(?P<percent>\s*(?:\\?%|percent\b))?", re.I)


def parse_comment_quote(source):
    sections = HEADING.split(source)
    if len(sections) != 2:
        raise ValueError("Comment 2.9 heading is missing or ambiguous")
    body = NEXT_HEADING.split(sections[1], maxsplit=1)[0].strip()
    first_sentence = SENTENCE_END.split(body, maxsplit=1)[0]
    matches = [m for m in NUMBER.finditer(first_sentence) if m["percent"] or "." in m["number"]]
    if len(matches) != 1:
        raise ValueError("first-sentence coverage quote is missing or ambiguous")
    token = matches[0]
    value = Decimal(token["number"])
    if token["percent"]:
        value = value.scaleb(-2)
    if not 0 <= value <= 1:
        raise ValueError("coverage quote outside the proportion domain")
    return value


def read_comment_quote(path: Path, digest: str):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("numbered reviewer comment pin differs")
    return parse_comment_quote(data.decode("utf-8-sig"))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wordings", required=True, type=Path)
    parser.add_argument("--wordings-sha256", required=True)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if datetime.now(timezone.utc) < CUTOFF_UTC:
        parser.exit(1, "STOP cutoff has not passed\n")
    if any(not p.resolve().is_relative_to(PRIVATE_ROOT.resolve()) for p in (args.inputs, args.out)):
        parser.exit(1, "STOP private path boundary\n")
    if args.wordings_sha256 != APPROVED_WORDINGS_SHA256:
        parser.exit(1, "STOP unapproved wordings pin\n")
    pinned(args.wordings, APPROVED_WORDINGS_SHA256)
    manifest = json.loads(pinned(args.inputs / "INPUT_PINS.json", args.inputs_sha256))
    names = ("E0.json", "E1.json", "E2.json", "E3.json", "E5.json", "PILOT_EQ.json")
    if manifest["schema"] != "pixtra.r1.letter_inputs/2" or not set(names) <= set(manifest["files"]):
        raise ValueError("input manifest shape")
    inputs = [json.loads(pinned(args.inputs / name, manifest["files"][name])) for name in names]
    add_pinned_counts(inputs[0])
    try:
        coverage = candidate_rows(pinned(PROVENANCE_PATH, PROVENANCE_SHA256).decode("utf-8-sig"))
    except MissingValue as error:
        parser.exit(1, "STOP-MISSING " + str(error) + "\n")
    quote = read_comment_quote(COMMENT_PATH, COMMENT_SHA256)
    def load_e6():
        return json.loads(pinned(Path(__file__).with_name("E6.json"), E6_SHA256))

    decisions = select(*inputs, coverage, quote, load_e6)
    with args.out.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(decisions)
    print(decisions, end="")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        print("LETTER STOP " + type(error).__name__, file=sys.stderr)
        sys.exit(1)
