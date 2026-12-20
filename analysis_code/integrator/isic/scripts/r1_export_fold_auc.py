"""Write the Round 1 folded AUROC slots through the existing results ledger."""

from __future__ import annotations

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys

FORMAT_SHA = "0b9007f0407ef22f027118cd8312996b11680129a3d0ef32c7e8f94528d0e9d3"
SOURCE_SHA = "dadc198a8d340d8bd95ee4ce44b2869596ed6a9bfe1f315e3b1694323b9437d0"
ASSET = "r1_fold_auc_values.tex"
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
ROWS = ("fold0", "fold1", "fold2", "fold3", "fold4", "mean")


def sha(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def export(doc, digest: str, formatter, out: Path) -> None:
    from results_pipeline.ledger import Ledger, MISSING, Ref, Slot

    if doc["schema"] != "pixtra.r1.fold_auroc/1" or doc["source_receipt_sha256"] != SOURCE_SHA:
        raise ValueError("analysis identity differs")
    if doc["scope"] != "heldout training folds" or set(doc["cells"]) != set(CELLS):
        raise ValueError("unexpected source scope")

    source = "isic1:r1/FOLD_AUROC.json"
    ledger = Ledger({source: doc}, {source: digest}, formatter)
    results = {}
    for cell in CELLS:
        if set(doc["cells"][cell]) != set(ROWS):
            raise ValueError("expected the five folds and the mean")
        for row in ROWS:
            key = f"r1-foldauc-{cell.replace('_', '-')}-{row}"
            slot = Slot(key, "est", (Ref(source, f"/cells/{cell}/{row}"),), interval=row != "mean")
            value = ledger.resolve(slot, ASSET)
            if value.status == MISSING or value.text is None:
                raise ValueError("slot source is missing")
            results[key] = value.text
    if len(results) != 24 or set(results) != {row["slot"] for row in ledger.rows}:
        raise ValueError("slot list differs from the source map")

    out.mkdir()
    with (out / ASSET).open("x", encoding="ascii", newline="\n") as file:
        for name, value in sorted(results.items()):
            file.write(rf"\resultvalue{{{name}}}{{{value}}}" + "\n")
    with (out / "number_provenance.csv").open("x", encoding="ascii", newline="") as file:
        fields = ("asset", "place", "slot", "how", "status", "printed", "source", "pointer", "raw", "sha256")
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger.rows)
    with (out / "SLOT_NAMES.txt").open("x", encoding="ascii", newline="\n") as file:
        file.write("\n".join(sorted(results)) + "\n")
    with (out / "COMPLETE.json").open("x", encoding="ascii", newline="\n") as file:
        files = (ASSET, "number_provenance.csv", "SLOT_NAMES.txt")
        pins = {name: sha(out / name) for name in files}
        json.dump({**pins, "source_sha256": digest, "format_sha256": FORMAT_SHA,
                   "exporter_sha256": sha(Path(__file__)), "slots": len(results)}, file, indent=2, sort_keys=True)
        file.write("\n")
    print("PH-9 values export OK")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", required=True, type=Path)
    parser.add_argument("--format", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.pipeline))
    from results_pipeline.fmt import load_format

    if sha(args.source) != args.sha256 or sha(args.format) != FORMAT_SHA:
        raise ValueError("source or format pin differs")
    export(json.loads(args.source.read_bytes()), args.sha256, load_format(args.format), args.out)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("PH-9 export STOP: " + type(error).__name__, file=sys.stderr)
        sys.exit(1)
