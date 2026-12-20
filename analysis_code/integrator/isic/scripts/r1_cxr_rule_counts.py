"""Expose the chest positive route support and permutation pair from frozen aggregates."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys

CELLS = ("cnxt_grid","cnxt_gap","rn50_grid","rn50_gap")
ASSET = "r1_cxr_rule_counts_values.tex"


def run(args):
    sys.path[:0] = [str(Path(__file__).parent), str(args.pipeline)]
    from r1_rulebook_bodies import load_required
    from results_pipeline import fmt, slots_cxr
    from results_pipeline.ledger import Ledger, Ref, Slot

    def sha(path):
        with path.open("rb") as f:
            return file_digest(f, "sha256").hexdigest()

    certs, hashes = load_required(args.cert, "a5e5ac97827d0c36af71f066c0be07a4edfc7a23e0e53e4784a957c3b65806c5",
                                  [slots_cxr.cert(cell) for cell in CELLS])
    factor, factor_hash = load_required(args.factorial,
        "84d55b9be96ea4cbcff3d3b67c3ccd032482b99d5e8c709292ab41d11f6bae41", [slots_cxr.FACT])
    if sha(args.format) != "0b9007f0407ef22f027118cd8312996b11680129a3d0ef32c7e8f94528d0e9d3":
        raise ValueError("format digest differs")
    fmt_data = fmt.load_format(args.format)
    ledger = Ledger({**certs, **factor}, {**hashes, **factor_hash}, fmt_data)
    values = {}
    for cell in CELLS:
        src = slots_cxr.cert(cell)
        book = certs[src]
        rows = book["rules"]
        matched = [r["valsel"]["matched"] for r in rows]
        if (book["partition"] != "validation_select" or len(rows) != book["n_rules"]
                or any(type(c) is not int or c < 0 for c in matched)
                or sum(matched) + book["default_rule"]["valsel"]["matched"] != book["N"]):
            raise ValueError("frozen first-match rule supports differ")
        support = [n for n, r in zip(matched, rows, strict=True) if r["consequent"] == 1]
        key = f"r1-rulemetrics-cxr-{cell.replace('_', '-')}-valsel-positive-rule-fired-images"
        values[key] = fmt.integer(sum(support), fmt_data)
        ledger.rows.append({"asset": ASSET, "place": key, "slot": key, "how": "sum_disjoint_positive_rule_routes",
                            "status": "OK", "printed": values[key], "source": src,
                            "pointer": "/rules/*/valsel/matched where consequent = 1", "raw": support,
                            "sha256": hashes[src]})
    slot = "r1-rulemetrics-cxr-cnxt-grid-oof-permutation-observed-fidelity"
    ptr = f"/permutation_control_diagnostics/rule_fidelity/cnxt_grid/{slots_cxr.PERM_FIDELITY_BOOK}/fid_cov/observed"
    value = ledger.resolve(Slot(slot, "est", (Ref(slots_cxr.FACT, ptr),), kind="share", interval=False), ASSET)
    if value.text is None:
        raise ValueError("recorded observed fidelity slot missing")
    values[slot] = value.text
    args.out.mkdir()
    with (args.out / ASSET).open("x", encoding="ascii", newline="\n") as f:
        for name, text in sorted(values.items()):
            f.write(rf"\resultvalue{{{name}}}{{{text}}}" + "\n")
    (args.out / "SLOT_NAMES.txt").write_text("\n".join(sorted(values)) + "\n", encoding="ascii", newline="\n")
    fields = ("asset", "place", "slot", "how", "status", "printed", "source", "pointer", "raw", "sha256")
    with (args.out / "number_provenance.csv").open("x", encoding="ascii", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(ledger.rows)
    with (args.out / "COMPLETE.json").open("x", encoding="ascii", newline="\n") as f:
        files = {p.name: sha(p) for p in args.out.iterdir() if p.name != "COMPLETE.json"}
        json.dump({"files": files, "value_asset": ASSET}, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"PH-1 chest frozen count and permutation pairing OK: {len(values)} names")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("pipeline","format","cert","factorial","out"):
        p.add_argument("--" + name, type=Path, required=True)
    try:
        run(p.parse_args())
    except Exception as exc:
        print("PH-1 frozen chest metrics STOP: " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
