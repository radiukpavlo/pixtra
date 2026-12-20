"""PH-11 rule-list table bodies from the accepted ISIC and chest rulebooks."""

from __future__ import annotations

import argparse
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path
import sys

ISIC_SHA = "7853097c1d3ceef172b4b75c2e747605a0f9f7611846ba944348d621dc282378"
CXR_SHA = "a5e5ac97827d0c36af71f066c0be07a4edfc7a23e0e53e4784a957c3b65806c5"
FORMAT_SHA = "0b9007f0407ef22f027118cd8312996b11680129a3d0ef32c7e8f94528d0e9d3"
FIELDNAMES = ("asset", "place", "slot", "how", "status", "printed", "source", "pointer", "raw", "sha256")


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def condition(attribute, symbol, escape):
    label = escape(attribute["name"].replace("_", " "))
    if attribute["kind"] == "boolean":
        label = escape(attribute["name"].removesuffix("_present").replace("_", " "))
        return f"{label} " + {-1: "uncertain or unavailable", 0: "absent", 1: "present"}[symbol]
    cuts = attribute["cuts"]
    if symbol == -1:
        return f"{label} unavailable"
    if not 0 <= symbol <= len(cuts) or not cuts:
        raise ValueError("invalid continuous rule predicate")
    lower = f"{cuts[symbol - 1]!r} < " if symbol > 0 else ""
    upper = rf" \(\le\) {cuts[symbol]!r}" if symbol < len(cuts) else ""
    return f"{lower}{label}{upper}"


def isic_rows(ledger, fmt, escape):
    src = "isic1:results/validation_pass/VALIDATION_PASS_RESULTS.json"
    source = ledger.docs[src]
    asset = "supp_r1_isic_primary_rulebook"
    root = "/cells/cnxt_grid"
    primary = source["cells"]["cnxt_grid"]
    book = primary["rulebook"]
    rules = [*book["rules"], book["default"]]
    results = primary["validation_agreement"]["full_split"]
    n = int(source["n_images"])
    if n <= 0 or len(rules) != len(results) or sum(row["matched"] for row in results) != n:
        raise ValueError("ISIC rule route summary is not exhaustive")
    out = []
    for i, (rule, route) in enumerate(zip(rules, results, strict=True)):
        is_default = i == len(rules) - 1
        expected = "default" if is_default else rule["rule_id"]
        if route["rule"] != expected or route["consequent"] != rule["consequent"]:
            raise ValueError("ISIC route order differs")
        place = f"rule{i + 1}"
        rule_ptr = f"{root}/rulebook/default" if is_default else f"{root}/rulebook/rules/{i}"
        route_ptr = f"{root}/validation_agreement/full_split/{i}"
        conditions = []
        for position, field_name, symbol in rule.get("antecedents", []):
            attr = book["attributes"][position]
            if attr["name"] != field_name:
                raise ValueError("ISIC rule predicate registry differs")
            conditions.append(condition(attr, symbol, escape))
        statement = ("If " + " and ".join(conditions) + ", then " if conditions else "Otherwise, ") + {
            0: "not melanoma", 1: "melanoma"
        }[rule["consequent"]]
        tier = ("Default route" if is_default else
                "Qualified (descriptive)" if route["meets_tier_thresholds_descriptively"] else
                "Did not qualify (descriptive)")
        ledger.record_text(asset, place + "/order", src, rule_ptr, i, str(i + 1))
        ledger.record_text(asset, place + "/rule", src, rule_ptr, rule, statement)
        ledger.record_text(asset, place + "/qualification", src, route_ptr, route, tier)
        coverage, fidelity = displayed_rates(ledger, fmt, asset, place, src, route_ptr, "/n_images", n,
                                             agrees="agree", recorded_fidelity="agreement")
        out.append((str(i + 1), statement, escape(tier), coverage, fidelity))
    return out


def displayed_rates(ledger, fmt, asset, place, src, route_ptr, total_ptr, total,
                    *, agrees, recorded_fidelity, recorded_coverage=None):
    from results_pipeline.fmt import number
    from results_pipeline.ledger import Ref

    def read(field):
        present, raw, _ = ledger.lookup(Ref(src, route_ptr + "/" + field))
        if not present:
            raise ValueError("rule rate source member absent")
        return raw

    matched, correct = read("matched"), read(agrees)
    if type(matched) is not int or type(correct) is not int or not 0 <= correct <= matched <= total or total == 0:
        raise ValueError("invalid rule rate counts")
    shares = (matched / total, correct / matched if matched else None)
    if recorded_coverage is not None and not math.isclose(read(recorded_coverage), shares[0], abs_tol=1e-6):
        raise ValueError("recorded route coverage differs from its counts")
    estimate = read(recorded_fidelity)
    if (estimate is None) != (shares[1] is None) or (estimate is not None
            and not math.isclose(estimate, shares[1], abs_tol=1e-6)):
        raise ValueError("recorded rule fidelity differs from its counts")
    coverage = f"{number(shares[0], 'share', fmt)} ({matched}/{total})"
    fidelity = f"{number(shares[1], 'share', fmt)} ({correct}/{matched})" if matched else "NE (no matches)"
    for field, pointer, raw, shown in (
        ("coverage-numerator", route_ptr + "/matched", matched, coverage),
        ("coverage-denominator", total_ptr, total, coverage),
        ("fidelity-numerator", route_ptr + "/" + agrees, correct, fidelity),
        ("fidelity-denominator", route_ptr + "/matched", matched, fidelity),
    ):
        ledger.record_text(asset, place + "/" + field, src, pointer, raw, shown)
    return coverage, fidelity


def chest_condition(predicate):
    label = (predicate.get("display_name") or predicate["feature"]).replace("_", " ")
    op, v = predicate["op"], predicate["value"]
    if op == "==":
        if type(v) is bool:
            return f"{label} is " + ("present" if v else "absent")
        return f"{label} is {str(v).replace('_', ' ')}"
    unit = (" " + predicate["display_unit"]) if predicate.get("display_unit") else ""
    if op == "in":
        lower, upper = v
        return f"{label} is above {lower}{unit} and at most {upper}{unit}"
    word = {"<=": "at most", ">": "above", ">=": "at least"}[op]
    return f"{label} is {word} {v}{unit}"


def chest_rows(ledger, fmt, escape):
    from results_pipeline import rulebook_card, slots_cxr

    fr_src, ce_src = slots_cxr.frozen(rulebook_card.CARD_CELL), slots_cxr.cert(rulebook_card.CARD_CELL)
    frozen, cert = ledger.docs[fr_src], ledger.docs[ce_src]
    if cert["frozen_rules_sha256"] != ledger.shas[fr_src] or cert["partition"] != "validation_select":
        raise ValueError("chest certification does not bind the selection-half rulebook")
    pairs = rulebook_card._pairs(frozen, cert, fr_src, ce_src)
    n = cert["N"]
    if sum(route["valsel"]["matched"] for _, _, _, route in pairs) != n:
        raise ValueError("selection-half first routes are not exhaustive")
    labels = frozen["rulebook"]["class_labels"]
    asset = "supp_r1_cxr_primary_rulebook"
    rows = []
    for i, rule, ptr, route in pairs:
        rule_ptr = f"/rulebook/rules/{i}"
        place = f"rule{i + 1}"
        default = rule["is_default"]
        conditions = " and ".join(chest_condition(p) for p in rule["predicates"])
        decision = labels[str(rule["consequent"])]
        statement = f"Otherwise, {decision}." if default else f"If {conditions}, then {decision}."
        level = rule["level"]
        tier = "Default route" if default else route["tier"]
        for field, src, node, raw, shown in (
            ("order", ce_src, ptr + "/position", route["position"], str(i + 1)),
            ("rule", fr_src, rule_ptr, rule, statement),
            ("ladder-level", fr_src, rule_ptr + "/level", level, level or "--"),
            ("tier", ce_src, ptr + "/tier", route["tier"], tier),
        ):
            ledger.record_text(asset, place + "/" + field, src, node, raw, shown)
        coverage, fidelity = displayed_rates(ledger, fmt, asset, place, ce_src, ptr + "/valsel", "/N", n,
                                             agrees="correct", recorded_fidelity="precision",
                                             recorded_coverage="share_decided")
        rows.append((str(i + 1), escape(statement), escape(level or "--"), escape(tier), coverage, fidelity))
    return rows


def load_required(root, digest, keys):
    manifest = root / "RELEASE.json"
    if sha(manifest) != digest:
        raise ValueError("rulebook release digest differs")
    manifest = json.loads(manifest.read_bytes())
    required = {key.partition(":")[2]: key for key in keys}
    docs, hashes = {}, {}
    for member in manifest["files"]:
        name = member["path"]
        if name not in required:
            continue
        key = required[name]
        path = root / name
        data = path.read_bytes()
        if key in docs or len(data) != member["bytes"] or sha(path) != member["sha256"]:
            raise ValueError("rulebook member pin differs")
        docs[key], hashes[key] = json.loads(data), member["sha256"]
    if set(docs) != set(keys):
        raise ValueError("rulebook member missing")
    return docs, hashes


def run(args):
    sys.path.insert(0, str(args.pipeline))
    from results_pipeline import rulebook_card, slots_cxr, supp_tables
    from results_pipeline.fmt import load_format
    from results_pipeline.ledger import Ledger

    if sha(args.format) != FORMAT_SHA:
        raise ValueError("rulebook format pin differs")
    isic_docs, isic_shas = load_required(args.isic, ISIC_SHA, ["isic1:results/validation_pass/VALIDATION_PASS_RESULTS.json"])
    cell = rulebook_card.CARD_CELL
    cxr_docs, cxr_shas = load_required(args.cxr, CXR_SHA, [slots_cxr.frozen(cell), slots_cxr.cert(cell)])
    fmt = load_format(args.format)
    ledger = Ledger({**isic_docs, **cxr_docs}, {**isic_shas, **cxr_shas}, fmt)
    isic = isic_rows(ledger, fmt, supp_tables.tex_escape)
    chest = chest_rows(ledger, fmt, supp_tables.tex_escape)
    if not isic or not chest:
        raise ValueError("primary rulebook missing")
    args.out.mkdir()
    for name, rows in (("isic", isic), ("cxr", chest)):
        with (args.out / f"supp_r1_{name}_primary_rulebook.tex").open("x", encoding="ascii", newline="\n") as file:
            for row in rows:
                file.write(" & ".join(row) + r" \\" + "\n")
    with (args.out / "number_provenance.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger.rows)
    docs = {p.name: sha(p) for p in args.out.iterdir()}
    with (args.out / "COMPLETE.json").open("x", encoding="ascii", newline="\n") as file:
        json.dump({"files": docs, "isic_release_sha256": ISIC_SHA, "cxr_release_sha256": CXR_SHA},
                  file, sort_keys=True, indent=2)
        file.write("\n")
    print("PH-11 two rulebook bodies and source map OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("pipeline", "isic", "cxr", "format", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    try:
        run(p.parse_args())
    except Exception as error:
        print("PH-11 rulebook STOP: " + type(error).__name__, file=sys.stderr)
        sys.exit(1)
