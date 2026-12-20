"""Export admitted Round 1 aggregate records through the standard value ledger."""

from __future__ import annotations

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys

FORMAT_SHA = "0b9007f0407ef22f027118cd8312996b11680129a3d0ef32c7e8f94528d0e9d3"
TRAIN_RECEIPT_SHA = "dadc198a8d340d8bd95ee4ce44b2869596ed6a9bfe1f315e3b1694323b9437d0"
HAM_RECEIPT_SHA = "ca12185bca8e525af1768b2d643a3b4bcbf511986c9d799e4328b9fad2c3fcc0"
CELLS = {"cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap"}
VARIANTS = {"grid", "matched-control", "standard-pooling",
            "grid-minus-matched-control", "matched-control-minus-standard-pooling"}
FIELDS = ("asset", "place", "slot", "how", "status", "printed", "source", "pointer", "raw", "sha256")


def sha(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def points(doc):
    if set(doc["cells"]) != CELLS or doc["source_receipt_sha256"] != TRAIN_RECEIPT_SHA:
        raise ValueError("unexpected ISIC pointing source")
    for cell, contents in doc["cells"].items():
        for region, block in contents["regions"].items():
            base = f"r1-pointing-isic-{cell.replace('_', '-')}-oof-{region.replace('_', '-')}"
            ref = f"/cells/{cell}/regions/{region}"
            for field in ("pointing", "paired"):
                for name in block[field]:
                    yield f"{base}-{name}", f"{ref}/{field}/{name}", "share" if field == "pointing" else "delta", True
            for method, modes in block["rank-agreement"].items():
                for mode in modes:
                    yield f"{base}-rank-{method}-{mode}", f"{ref}/rank-agreement/{method}/{mode}", "rho", True


def pooling(doc):
    if set(doc["backbones"]) != {"cnxt", "rn50"} or doc["source_receipt_sha256"] != TRAIN_RECEIPT_SHA:
        raise ValueError("unexpected control scope")
    for backbone, contents in doc["backbones"].items():
        for metric in ("auroc", "reconstruction-skill"):
            if set(contents[metric]) != VARIANTS:
                raise ValueError("control arm or contrast missing")
            for arm in contents[metric]:
                kind = "delta" if "-minus-" in arm else "prob" if metric == "auroc" else "rho"
                short = arm.replace("matched-control", "control").replace("standard-pooling", "gap")
                metric_name = "rho" if metric == "reconstruction-skill" else metric
                yield f"r1-wmgap-{backbone}-oof-{metric_name}-{short}", f"/backbones/{backbone}/{metric}/{arm}", kind, True


def ham(doc, intervals=False):
    cell_set = set(doc["cells"])
    if cell_set not in (CELLS, {"cnxt_grid", "cnxt_gap"}, {"rn50_grid", "rn50_gap"}) or doc["ham_receipt_sha256"] != HAM_RECEIPT_SHA:
        raise ValueError("unexpected HAM fidelity source")
    for cell, contents in doc["cells"].items():
        if set(contents["subsets"]) != {"non-linked", "full"}:
            raise ValueError("HAM cohort missing")
        for cohort in ("non-linked", "full"):
            for metric in ("fidelity", "balanced-fidelity"):
                suffix = "" if cohort == "non-linked" else "-full"
                key = f"r1-ham-{cell.replace('_', '-')}{suffix}-{metric}"
                if intervals:
                    key += "-with-ci"
                yield key, f"/cells/{cell}/subsets/{cohort}/{metric}", "share", intervals


def emit(doc, digest, formatter, out):
    from results_pipeline.ledger import Ledger, MISSING, Ref, Slot

    layouts = {
        "pixtra.r1.isic_pointing/1": ("r1_isic_pointing_values.tex", "ISIC_POINTING.json", 160, points),
        "pixtra.r1.width_matched_pooling/1": ("r1_width_matched_values.tex", "WIDTH_MATCHED_OOF.json", 20, pooling),
        "pixtra.r1.ham_rule_fidelity/1": ("r1_ham_rule_fidelity_values.tex", "HAM_RULE_FIDELITY.json", 4 * len(doc.get("cells", ())), ham),
        "pixtra.r1.ham_rule_fidelity_intervals/1": ("r1_ham_intervals_values.tex", "HAM_INTERVALS.json", 4 * len(doc.get("cells", ())), lambda record: ham(record, intervals=True)),
    }
    asset, file_name, count, layout = layouts[doc["schema"]]
    if doc["schema"] == "pixtra.r1.ham_rule_fidelity/1" and count != 16:
        backbone = next(iter(doc["cells"])).split("_", 1)[0]
        asset = f"r1_ham_{backbone}_fidelity_values.tex"
    source = f"isic1:r1/{file_name}"
    ledger = Ledger({source: doc}, {source: digest}, formatter)
    values = {}
    for name, pointer, kind, interval in layout(doc):
        if re.fullmatch(r"r1-[a-z0-9-]+", name) is None or name in values:
            raise ValueError("bad or duplicate slot name")
        resolved = ledger.resolve(Slot(name, "est", (Ref(source, pointer),), kind=kind, interval=interval), asset)
        if resolved.status == MISSING or resolved.text is None:
            raise ValueError("aggregate slot pointer is missing")
        values[name] = resolved.text
    if len(values) != count or set(values) != {row["slot"] for row in ledger.rows}:
        raise ValueError("aggregate slot count or ledger mismatch")

    out.mkdir()
    with (out / asset).open("x", encoding="ascii", newline="\n") as file:
        for name, value in sorted(values.items()):
            file.write(rf"\resultvalue{{{name}}}{{{value}}}" + "\n")
    with (out / "number_provenance.csv").open("x", encoding="ascii", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger.rows)
    with (out / "SLOT_NAMES.txt").open("x", encoding="ascii", newline="\n") as file:
        file.write("\n".join(sorted(values)) + "\n")
    with (out / "COMPLETE.json").open("x", encoding="ascii", newline="\n") as file:
        pins = {name: sha(out / name) for name in (asset, "number_provenance.csv", "SLOT_NAMES.txt")}
        json.dump({**pins, "value_asset": asset, "source_sha256": digest, "slots": count},
                  file, sort_keys=True, indent=2)
        file.write("\n")
    print(f"Round 1 aggregate values stage OK: {count} existing names")


def main():
    p = argparse.ArgumentParser()
    for option in ("pipeline", "format", "source", "out"):
        p.add_argument("--" + option, required=True, type=Path)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.pipeline))
    from results_pipeline.fmt import load_format

    if sha(args.source) != args.sha256 or sha(args.format) != FORMAT_SHA:
        raise ValueError("aggregate or format pin differs")
    emit(json.loads(args.source.read_bytes()), args.sha256, load_format(args.format), args.out)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("Round 1 aggregate export STOP: " + type(error).__name__, file=sys.stderr)
        sys.exit(1)
