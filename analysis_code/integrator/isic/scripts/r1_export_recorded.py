"""Export Round 1 PH-1 and PH-9 items supported by the frozen ISIC aggregates."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

RELEASE_SHA = "7853097c1d3ceef172b4b75c2e747605a0f9f7611846ba944348d621dc282378"
FORMAT_SHA = "0b9007f0407ef22f027118cd8312996b11680129a3d0ef32c7e8f94528d0e9d3"
AMENDMENT_SHA = "0d9156bdea006eef45622b03ba659ecf942f6edbc79b9d71ba417b77567e5a9a"
ASSET = "r1_recorded_results_values.tex"
TIERS = ("CERTIFIED", "PROVISIONAL", "UNCERTIFIED")


def sha(path: Path) -> str:
    from hashlib import file_digest

    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def rule_shape(fold: dict) -> dict:
    rules = fold["rulebook"]["rules"]
    gate = fold["gate"]
    if len(gate) != len(rules) + 1 or gate[-1]["rule"] != "default":
        raise ValueError("invalid fold gate shape")
    if any(rule["rule_id"] != report["rule"] for rule, report in zip(rules, gate[:-1], strict=True)):
        raise ValueError("gate order differs from rule order")
    counts = Counter(row["tier"] for row in gate[:-1])
    if set(counts) - set(TIERS):
        raise ValueError("unknown fold gate tier")
    return {
        "nondefault-rule-count": (len(rules), "count", "rulebook/rules"),
        "mean-conditions": (
            sum(len(rule["antecedents"]) for rule in rules) / len(rules) if rules else None,
            "share",
            "rulebook/rules",
        ),
        "has-positive-rule": (
            int(any(rule["consequent"] == 1 for rule in rules)),
            "count",
            "rulebook/rules",
        ),
        **{f"tier-{tier.lower()}": (counts[tier], "count", "gate") for tier in TIERS},
    }


def emit(ledger, cells, targets, document, output: Path) -> None:
    from results_pipeline.fmt import integer, number
    from results_pipeline.ledger import MISSING, NE, OK, Ref, Slot

    emitted: dict[str, str] = {}
    for cell in cells:
        train = f"isic1:results/train_analysis/{cell}.json"
        test = "isic1:results/test_opening/TEST_RESULTS.json"
        test_root = f"/results/full_split/cells/{cell}/rules"
        stem = f"r1-rulemetrics-{cell.replace('_', '-')}"
        requests = []
        for sample, src, root, routes, baseline in (
            ("oof", train, "/rules", "routes_heldout", "baselines_heldout"),
            ("test-frozen", test, test_root, "routes", "baselines"),
        ):
            base = f"{stem}-{sample}"
            requests.extend(
                Slot(f"{base}-{key}", how, (Ref(src, f"{root}/{routes}/{field}"),), kind="share")
                for key, how, field in (
                    ("fidelity", "est", "fidelity"),
                    ("balanced-fidelity", "est", "balanced_fidelity"),
                    ("default-share", "one_minus", "coverage_by_rules"),
                )
            )
            requests.extend(
                Slot(f"{base}-{method.replace('_', '-')}-{field.replace('_', '-')}", "est",
                     (Ref(src, f"{root}/{baseline}/{method}/{field}"),), kind="share")
                for method in ("majority", "one_r")
                for field in ("fidelity", "balanced_fidelity")
            )
        requests.append(Slot(f"{stem}-test-frozen-qualified-coverage", "est",
                             (Ref(test, f"{test_root}/routes/qualified_coverage"),), kind="share"))
        requests.extend(
            Slot(f"r1-perpattern-{cell.replace('_', '-')}-p{index:02d}", "est",
                 (Ref(train, f"/rho_mae/targets/{target}/rho"),), kind="rho")
            for index, target in enumerate(targets, 1)
        )

        for request in requests:
            resolved = ledger.resolve(request, ASSET)
            if resolved.status == MISSING or resolved.text is None:
                raise ValueError("frozen slot pointer is missing")
            emitted[request.key] = resolved.text

        folds = document[train]["folds"]
        if [fold["fold"] for fold in folds] != list(range(5)):
            raise ValueError("frozen fold order differs")
        for pos, fold in enumerate(folds):
            for suffix, (value, kind, field) in rule_shape(fold).items():
                key = f"{stem}-fold{pos}-{suffix}"
                if value is None:
                    printed = ledger.fmt["ne"]
                elif kind == "count":
                    printed = integer(value, ledger.fmt)
                else:
                    printed = number(value, kind, ledger.fmt)
                ledger.rows.append({
                    "asset": ASSET, "place": key, "slot": key, "how": "fold_rule_structure",
                    "status": NE if value is None else OK, "printed": printed,
                    "source": train, "pointer": f"/folds/{pos}/{field}", "raw": value,
                    "sha256": ledger.shas[train],
                })
                emitted[key] = printed

    if set(emitted) != {row["slot"] for row in ledger.rows}:
        raise ValueError("slot/source-map sets differ")
    if any(not re.fullmatch(r"r1-(?:rulemetrics|perpattern)-[a-z0-9-]+", key) for key in emitted):
        raise ValueError("invalid slot key")

    lines = [rf"\resultvalue{{{key}}}{{{emitted[key]}}}" for key in sorted(emitted)]
    columns = ("asset", "place", "slot", "how", "status", "printed", "source", "pointer", "raw", "sha256")
    rows = sorted(ledger.rows, key=lambda row: (row["slot"], row["pointer"]))
    output.mkdir(parents=False, exist_ok=False)
    with (output / ASSET).open("x", encoding="ascii", newline="\n") as file:
        file.write("% Round 1 recorded aggregates. Input after the existing resultvalue definition.\n")
        file.write("\n".join(lines) + "\n")
    with (output / "number_provenance.csv").open("x", encoding="ascii", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (output / "SLOT_NAMES.txt").open("x", encoding="ascii", newline="\n") as file:
        file.write("\n".join(sorted(emitted)) + "\n")
    files = (ASSET, "number_provenance.csv", "SLOT_NAMES.txt")
    receipt = {name: sha(output / name) for name in files}
    receipt["amendment_sha256"] = AMENDMENT_SHA
    receipt["release_sha256"] = RELEASE_SHA
    receipt["format_sha256"] = FORMAT_SHA
    receipt["script_sha256"] = sha(Path(__file__))
    receipt["slots"] = len(emitted)
    with (output / "COMPLETE.json").open("x", encoding="ascii", newline="\n") as file:
        json.dump(receipt, file, sort_keys=True, indent=2)
        file.write("\n")
    print(f"OK: {len(emitted)} slot names and {len(rows)} provenance rows")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", required=True, type=Path)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--format", required=True, type=Path)
    parser.add_argument("--amendment", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.pipeline))
    from results_pipeline.build import combine
    from results_pipeline.common import CELLS, ISIC_PRESENCE_TARGETS, ISIC_RHO_TARGETS
    from results_pipeline.fmt import load_format
    from results_pipeline.ledger import Ledger
    from results_pipeline.release import load_release

    if sha(args.release / "RELEASE.json") != RELEASE_SHA:
        raise ValueError("release pin mismatch")
    if sha(args.format) != FORMAT_SHA or sha(args.amendment) != AMENDMENT_SHA:
        raise ValueError("format or amendment pin mismatch")
    release = load_release(args.release)
    if release.manifest_sha256 != RELEASE_SHA:
        raise ValueError("release changed during load")
    docs, shas, seeds = combine([release])
    if seeds != [1]:
        raise ValueError("unexpected seed scope")
    emit(Ledger(docs, shas, load_format(args.format)), CELLS,
         (*ISIC_RHO_TARGETS, *ISIC_PRESENCE_TARGETS), docs, args.out)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"STOP: {type(error).__name__}", file=sys.stderr)
        raise SystemExit(1) from None
