"""Create a Round 1 values root from verified, immutable local-only deliveries."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
import sys

FIGURES = (
    "fig_attr_benchmark_isic.pdf",
    "fig_attr_benchmark_cxr.pdf",
    "fig_isic_cases_four_supplement.pdf",
)
TABLES = (
    "supp_isic_seeds.tex",
    "supp_isic_attr_benchmark.tex",
    "supp_isic_attr_paired.tex",
    "supp_cxr_attr_benchmark.tex",
    "supp_cxr_attr_paired.tex",
    "supp_cxr_chexlocalize.tex",
)
RECORDED_RUN = "recorded_20261211T123213Z"
FOLD_RUN = "fold_auc_20261211T124328Z"
DISPLAY_RUN = "recorded_pointing_displays_20261211T125349Z"
POINT_KEYS = re.compile(r"^\\resultvalue\{(r1-[a-z0-9-]+)\}\{")


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def verify_set(root, entries):
    pins = {}
    for folder, seal, rel, dest in entries:
        source = root / folder / rel
        receipt = root / folder / seal
        doc = json.loads(receipt.read_bytes())
        expected = doc.get("files", doc)[rel]
        if not re.fullmatch(r"[a-f0-9]{64}", expected) or sha(source) != expected:
            raise ValueError("source delivery member differs from its receipt")
        if dest in pins:
            raise ValueError("duplicate destination")
        pins[dest] = source, expected
    return pins


def stage(root, build, case_delivery, aggregate_deliveries, rulebook_delivery, amendment_delivery):
    entries = [
        (RECORDED_RUN, "COMPLETE.json", "r1_recorded_results_values.tex", "values/r1_recorded_results_values.tex"),
        (FOLD_RUN, "COMPLETE.json", "r1_fold_auc_values.tex", "values/r1_fold_auc_values.tex"),
        (DISPLAY_RUN, "PRIVATE_COMPLETE.json", "r1_pointing_recorded_values.tex", "values/r1_pointing_recorded_values.tex"),
        (RECORDED_RUN, "COMPLETE.json", "number_provenance.csv", "provenance/r1_recorded.csv"),
        (FOLD_RUN, "COMPLETE.json", "number_provenance.csv", "provenance/r1_fold_auc.csv"),
        (DISPLAY_RUN, "PRIVATE_COMPLETE.json", "pointing_number_provenance.csv", "provenance/r1_pointing.csv"),
        (DISPLAY_RUN, "PRIVATE_COMPLETE.json", "figure_number_provenance.csv", "provenance/r1_figures.csv"),
        (DISPLAY_RUN, "PRIVATE_COMPLETE.json", "table_number_provenance.csv", "provenance/r1_tables.csv"),
    ]
    for folder, names in (("figures", FIGURES), ("tables", TABLES)):
        for name in names:
            rel = f"{folder}/{name}"
            entries.append((DISPLAY_RUN, "PRIVATE_COMPLETE.json", rel, rel))
    values_deliveries = [RECORDED_RUN, FOLD_RUN, DISPLAY_RUN]
    if case_delivery is not None:
        for name in ("fig_isic_cases_two_main.pdf", "fig_isic_cases_two_main_credits.tex"):
            entries.append((case_delivery, "COMPLETE.json", name, f"figures/{name}"))
    if rulebook_delivery is not None:
        for name in ("supp_r1_isic_primary_rulebook.tex", "supp_r1_cxr_primary_rulebook.tex"):
            entries.append((rulebook_delivery, "COMPLETE.json", name, f"tables/{name}"))
        entries.append((rulebook_delivery, "COMPLETE.json", "number_provenance.csv", "provenance/r1_rulebooks.csv"))
    if amendment_delivery is not None:
        body = "supp_r1_amendment_log_rows.tex"
        entries.append((amendment_delivery, "COMPLETE.json", body, f"tables/{body}"))
        entries.append((amendment_delivery, "COMPLETE.json", "amendment_provenance.json",
                        "provenance/r1_amendment_provenance.json"))
    for folder in aggregate_deliveries:
        doc = json.loads((root / folder / "COMPLETE.json").read_bytes())
        asset = doc["value_asset"]
        if re.fullmatch(r"r1_[a-z0-9_]+_values\.tex", asset) is None:
            raise ValueError("unexpected aggregate value asset")
        entries += [
            (folder, "COMPLETE.json", asset, f"values/{asset}"),
            (folder, "COMPLETE.json", "number_provenance.csv", f"provenance/{asset.removesuffix('.tex')}.csv"),
        ]
        tables = list(doc.get("table_assets", []))
        if doc.get("table_asset") is not None:
            tables.append(doc["table_asset"])
        for table in tables:
            if re.fullmatch(r"supp_r1_[a-z0-9_]+_rows\.tex", table) is None:
                raise ValueError("unexpected aggregate table asset")
            entries.append((folder, "COMPLETE.json", table, f"tables/{table}"))
        values_deliveries.append(folder)
    pins = verify_set(root, entries)
    expected_keys = []
    for folder in values_deliveries:
        names_path = root / folder / "SLOT_NAMES.txt"
        seal = "PRIVATE_COMPLETE.json" if folder == DISPLAY_RUN else "COMPLETE.json"
        doc = json.loads((root / folder / seal).read_bytes())
        if sha(names_path) != doc.get("files", doc)["SLOT_NAMES.txt"]:
            raise ValueError("slot inventory digest differs")
        expected_keys.extend(names_path.read_text(encoding="ascii").splitlines())

    script = [r"\def\rOneOut{r1}"]
    actual_keys = []
    for rel, (source, _) in pins.items():
        if rel.startswith("values/"):
            for line in source.read_text(encoding="ascii").splitlines():
                if not line or line.startswith("%"):
                    continue
                match = POINT_KEYS.match(line)
                if match is None:
                    raise ValueError("invalid Round 1 values macro")
                actual_keys.append(match[1])
            script.append(r"\input{\rOneOut/" + rel + "}")
    if len(actual_keys) != len(set(actual_keys)) or sorted(actual_keys) != sorted(expected_keys):
        raise ValueError("duplicate or missing Round 1 slot")

    build.mkdir()
    out = build / "r1"
    out.mkdir()
    for rel, (source, expected) in pins.items():
        dest = out / rel
        dest.parent.mkdir(exist_ok=True)
        with source.open("rb") as original, dest.open("xb") as copy:
            shutil.copyfileobj(original, copy)
        if sha(dest) != expected:
            raise ValueError("staged member changed")
    (out / "r1_values_bind.tex").write_text("\n".join(script) + "\n", encoding="ascii", newline="\n")
    (out / "SLOT_NAMES.txt").write_text("\n".join(sorted(actual_keys)) + "\n", encoding="ascii", newline="\n")
    files = {p.relative_to(out).as_posix(): sha(p) for p in out.rglob("*") if p.is_file()}
    with (out / "PRIVATE_COMPLETE.json").open("x", encoding="ascii", newline="\n") as file:
        json.dump({"schema": "pixtra.r1.values_stage/1", "slots": len(actual_keys), "files": files},
                  file, indent=2, sort_keys=True)
        file.write("\n")
    print(f"Round 1 stage OK: {len(actual_keys)} names, {len(FIGURES) + int(case_delivery is not None)} PDFs and {sum(rel.startswith('tables/') for rel in pins)} table inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument('--case-delivery')
    parser.add_argument('--rulebook-delivery')
    parser.add_argument('--aggregate-delivery', action='append', default=[])
    parser.add_argument('--amendment-delivery')
    args = parser.parse_args()
    try:
        stage(args.root, args.out, args.case_delivery, args.aggregate_delivery, args.rulebook_delivery, args.amendment_delivery)
    except Exception as error:
        print("Round 1 stage STOP: " + type(error).__name__, file=sys.stderr)
        sys.exit(1)
