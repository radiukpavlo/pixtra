"""Round 1 PH-1 recorded chest rules and ISIC across-fold structure."""

from __future__ import annotations

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys

ISIC_SHA = "7853097c1d3ceef172b4b75c2e747605a0f9f7611846ba944348d621dc282378"
CXR_SHA = "a5e5ac97827d0c36af71f066c0be07a4edfc7a23e0e53e4784a957c3b65806c5"
FORMAT_SHA = "0b9007f0407ef22f027118cd8312996b11680129a3d0ef32c7e8f94528d0e9d3"
ASSET = "r1_rulemetrics_supplement_values.tex"
FIELDS = ("asset", "place", "slot", "how", "status", "printed", "source", "pointer", "raw", "sha256")


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def export(args):
    sys.path.insert(0, str(args.pipeline))
    from results_pipeline import fmt
    from results_pipeline.build import combine
    from results_pipeline.common import CELLS
    from results_pipeline.ledger import Ledger, MISSING, NE, OK, Ref, Slot
    from results_pipeline.release import load_release
    from results_pipeline.slots_cxr import cert, frozen

    for p, pin in ((args.isic / "RELEASE.json", ISIC_SHA), (args.cxr / "RELEASE.json", CXR_SHA),
                   (args.format, FORMAT_SHA)):
        if sha(p) != pin:
            raise ValueError("recorded rule-metric pin differs")
    docs, shas, _ = combine([load_release(args.isic), load_release(args.cxr)])
    formatter = fmt.load_format(args.format)
    ledger = Ledger(docs, shas, formatter)
    values = {}

    def existing(key, src, pointer, ci=None, how="est"):
        interval = Ref(src, ci) if ci else None
        value = ledger.resolve(Slot(key, how, (Ref(src, pointer),), ci=interval, kind="share"), ASSET)
        if value.status == MISSING or value.text is None:
            raise ValueError("released metric pointer missing")
        values[key] = value.text

    def derived(key, anchors, number, kind):
        if number is None:
            printed = formatter["ne"]
        elif isinstance(number, tuple):
            printed = fmt.value_range(*number, kind, formatter)
        elif kind == "count":
            printed = fmt.integer(number, formatter)
        else:
            printed = fmt.number(number, kind, formatter)
        values[key] = printed
        for src, ptr, raw in anchors:
            ledger.rows.append({"asset": ASSET, "place": key, "slot": key, "how": "recorded_counts",
                                "status": NE if number is None else OK, "printed": printed, "source": src,
                                "pointer": ptr, "raw": raw, "sha256": shas[src]})

    for cell in CELLS:
        name = cell.replace("_", "-")
        base = f"r1-rulemetrics-cxr-{name}-valsel"
        src, fr = cert(cell), frozen(cell)
        d = docs[src]
        r = "/routes/overall"
        for metric, field in (("fidelity", "fidelity"), ("balanced-fidelity", "balanced_fidelity")):
            existing(f"{base}-{metric}", src, f"{r}/{field}", f"{r}/{field}_ci95")
        existing(f"{base}-default-share", src, "/routes/default/coverage", "/routes/default/coverage_ci95")
        rules = d["rules"]
        for label, n in (("negative", 0), ("positive", 1)):
            rec = d["routes"]["overall"]
            agreed, total = rec[f"agree_d{n}"], rec[f"n_d{n}"]
            derived(f"{base}-fidelity-{label}",
                    [(src, f"{r}/agree_d{n}", agreed), (src, f"{r}/n_d{n}", total)],
                    agreed / total if total else None, "share")
        for method, source in (("majority", "majority"), ("one-r", "one_r")):
            r = f"/baselines/{source}/routes/overall"
            for metric, field in (("fidelity", "fidelity"), ("balanced-fidelity", "balanced_fidelity")):
                existing(f"{base}-{method}-{metric}", src, f"{r}/{field}", f"{r}/{field}_ci95")
        frozen_rules = [row for row in docs[fr]["rulebook"]["rules"] if not row["is_default"]]
        if len(frozen_rules) != len(rules):
            raise ValueError("frozen and selection-half rule counts differ")
        conditions = [len(rule["names"]) for rule in frozen_rules]
        derived(f"{base}-nondefault-rule-count", [(src, "/n_rules", d["n_rules"])], len(rules), "count")
        derived(f"{base}-mean-conditions", [(fr, "/rulebook/rules/*/names", conditions)],
                sum(conditions) / len(conditions) if conditions else None, "share")
        positive = [row for row in rules if row["consequent"] == 1]
        derived(f"{base}-positive-rule-count", [(src, "/rules/*/consequent", [row["consequent"] for row in rules])],
                len(positive), "count")
        counts = [row["valsel"]["matched"] for row in positive]
        derived(f"{base}-positive-rule-fired", [(src, "/rules/*/valsel/matched", counts)],
                int(any(n > 0 for n in counts)), "count")
        for tier in ("CERTIFIED", "PROVISIONAL", "UNCERTIFIED"):
            matches = [row["tier"] == tier for row in rules]
            derived(f"{base}-tier-{tier.lower()}", [(src, "/rules/*/tier", [row["tier"] for row in rules])],
                    sum(matches), "count")

        isic = f"isic1:results/train_analysis/{cell}.json"
        folds = docs[isic]["folds"]
        if [fold["fold"] for fold in folds] != list(range(5)):
            raise ValueError("ISIC fold order differs")
        nums = [len(fold["rulebook"]["rules"]) for fold in folds]
        derived(f"r1-rulemetrics-{name}-folds-nondefault-rule-count",
                [(isic, "/folds/*/rulebook/rules", nums)], (min(nums), max(nums)), "count")
        for tier in ("CERTIFIED", "PROVISIONAL", "UNCERTIFIED"):
            n = [sum(row["tier"] == tier for row in fold["gate"] if row["rule"] != "default") for fold in folds]
            derived(f"r1-rulemetrics-{name}-folds-tier-{tier.lower()}",
                    [(isic, "/folds/*/gate", n)], (min(n), max(n)), "count")
        defaults = [fold["gate"][-1] for fold in folds]
        if any(entry["rule"] != "default" for entry in defaults):
            raise ValueError("ISIC fold gate default ordering differs")
        if all(entry["tier"] != "CERTIFIED" for entry in defaults):
            existing(f"r1-rulemetrics-{name}-oof-certified-coverage-nodefault", isic, "/rules/routes_heldout/qualified_coverage")

    if set(values) != {row["slot"] for row in ledger.rows}:
        raise ValueError("rule metric slot and source sets differ")
    args.out.mkdir()
    with (args.out / ASSET).open("x", encoding="ascii", newline="\n") as file:
        for key, value in sorted(values.items()):
            file.write(rf"\resultvalue{{{key}}}{{{value}}}" + "\n")
    with (args.out / "number_provenance.csv").open("x", encoding="ascii", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger.rows)
    with (args.out / "SLOT_NAMES.txt").open("x", encoding="ascii", newline="\n") as file:
        file.write("\n".join(sorted(values)) + "\n")
    with (args.out / "COMPLETE.json").open("x", encoding="ascii", newline="\n") as file:
        pins = {name: sha(args.out / name) for name in (ASSET, "number_provenance.csv", "SLOT_NAMES.txt")}
        json.dump({**pins, "value_asset": ASSET, "slots": len(values)}, file, indent=2, sort_keys=True)
        file.write("\n")
    print(f"PH-1 recorded rule metrics OK: {len(values)} slots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("pipeline", "isic", "cxr", "format", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    try:
        export(parser.parse_args())
    except Exception as error:
        print("PH-1 rule metrics STOP: " + type(error).__name__, file=sys.stderr)
        sys.exit(1)
