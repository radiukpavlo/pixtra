"""Frozen ISIC rule counts: mean number of antecedents across fold rule lists."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys

CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
RELEASE = "7853097c1d3ceef172b4b75c2e747605a0f9f7611846ba944348d621dc282378"
ASSET = "r1_isic_rule_length_values.tex"


def run(args):
    sys.path[:0] = [str(Path(__file__).parent), str(args.pipeline)]
    from r1_rulebook_bodies import load_required
    from results_pipeline.fmt import load_format, number

    def sha(path):
        with path.open("rb") as f:
            return file_digest(f, "sha256").hexdigest()

    if sha(args.format) != "0b9007f0407ef22f027118cd8312996b11680129a3d0ef32c7e8f94528d0e9d3":
        raise ValueError("format digest differs")
    formatter = load_format(args.format)
    names = [f"isic1:results/train_analysis/{cell}.json" for cell in CELLS]
    docs, hashes = load_required(args.source, RELEASE, names)
    values, provenance = {}, []
    for cell, source in zip(CELLS, names, strict=True):
        folds = docs[source]["folds"]
        if [fold["fold"] for fold in folds] != list(range(5)):
            raise ValueError("fold set differs")
        rules = [[len(r["antecedents"]) for r in fold["rulebook"]["rules"]] for fold in folds]
        total = sum(map(len, rules))
        key = "r1-rulemetrics-" + cell.replace("_", "-") + "-folds-mean-conditions"
        value = sum(map(sum, rules)) / total if total else None
        shown = formatter["ne"] if value is None else number(value, "share", formatter)
        values[key] = shown
        provenance.append((ASSET, key, key, "pooled_nondefault_rules", "NE" if value is None else "OK", shown,
                           source, "/folds/*/rulebook/rules/*/antecedents", json.dumps(rules), hashes[source]))
    args.out.mkdir()
    with (args.out / ASSET).open("x", encoding="ascii", newline="\n") as f:
        for key, text in sorted(values.items()):
            f.write(rf"\resultvalue{{{key}}}{{{text}}}" + "\n")
    with (args.out / "number_provenance.csv").open("x", encoding="ascii", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("asset","place","slot","how","status","printed","source","pointer","raw","sha256"))
        writer.writerows(provenance)
    (args.out / "SLOT_NAMES.txt").write_text("\n".join(sorted(values)) + "\n", encoding="ascii", newline="\n")
    with (args.out / "COMPLETE.json").open("x", encoding="ascii", newline="\n") as f:
        files = {p.name: sha(p) for p in args.out.iterdir() if p.name != "COMPLETE.json"}
        json.dump({"files": files, "value_asset": ASSET}, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"PH-1 pooled antecedent structure OK: {len(values)} names")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("pipeline", "format", "source", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    try:
        run(parser.parse_args())
    except Exception as exc:
        print("PH-1 pooled rules STOP: " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
