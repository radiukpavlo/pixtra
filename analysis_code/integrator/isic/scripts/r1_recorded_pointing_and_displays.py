"""Round 1 PH-2 frozen pointing slots and PH-11 display copies/split panels."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from hashlib import file_digest
import inspect
import json
from pathlib import Path
import sys

ISIC_RELEASE = "e3eaa0646ba91de39787a52a19c46f0f24e980ddb4758789ee37bdf37448dcd0"
CXR_RELEASE = "2ac53c8f3099b26b53d127b3a6d3bae523aa39b2893d86c403f03ad1066c42ab"
RP_ASSETS = "a66bf09cca12d8c34727dfd6916f9050bf62e5525010a136256e189a0adc91ae"
CASE_PDF = "f5140d1609e091a731dc77a1683d21ff3a86f028513b6936667d59b4fbf81d5b"
FORMAT_SHA = "0b9007f0407ef22f027118cd8312996b11680129a3d0ef32c7e8f94528d0e9d3"
ASSET = "r1_pointing_recorded_values.tex"
TABLES = ("supp_isic_seeds", "supp_isic_attr_benchmark", "supp_isic_attr_paired",
          "supp_cxr_attr_benchmark", "supp_cxr_attr_paired", "supp_cxr_chexlocalize")
FIELDS = ("asset", "place", "slot", "how", "status", "printed", "source", "pointer", "raw", "sha256")


def sha(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def load_pin(path: Path, pin: str) -> bytes:
    import hashlib

    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("pinned input differs")
    return data


def write_sources(path: Path, rows) -> None:
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render_split(figure_module, attr_rows, out: Path) -> None:
    function = figure_module.fig_attr_benchmark
    snippet = inspect.getsource(function)
    original = 'note = "(b) " + CXR_FIG_LABEL'
    if snippet.count(original) != 1:
        raise ValueError("expected the pinned Figure 4 study label")
    # Each output keeps the existing axes, figure settings, points and legend.
    separate = snippet.replace(original, 'note = "(b) " + CXR_FIG_LABEL if rows[0][0].startswith("(b)") else ""')
    namespace = dict(vars(figure_module))
    exec(compile(separate, "<PH-11 split aggregate renderer>", "exec"), namespace)
    split = namespace["fig_attr_benchmark"]
    for tag, row in attr_rows:
        produced = split([row], out / f"fig_attr_benchmark_{tag}", False)
        if out / f"fig_attr_benchmark_{tag}.pdf" not in produced:
            raise ValueError("missing Figure 4 panel PDF")


def run(args) -> None:
    sys.path.insert(0, str(args.pipeline))
    from results_pipeline import additions as ad, figures, supp_tables
    from results_pipeline.build import combine
    from results_pipeline.common import CELLS
    from results_pipeline.fmt import load_format
    from results_pipeline.ledger import Ledger, MISSING
    from results_pipeline.release import load_release

    release_dirs = (args.isic, args.cxr)
    for folder, pin in zip(release_dirs, (ISIC_RELEASE, CXR_RELEASE), strict=True):
        if sha(folder / "RELEASE.json") != pin:
            raise ValueError("attribution release pin differs")
    if sha(args.format) != FORMAT_SHA:
        raise ValueError("format pin differs")
    releases = [load_release(folder) for folder in release_dirs]
    if any(release.synthetic for release in releases):
        raise ValueError("expected accepted study releases")
    docs, shas, _ = combine(releases)
    ledger = Ledger(docs, shas, load_format(args.format))
    registry = {slot.key: slot for slot in ad.SLOTS}
    emitted, figure_payload = {}, []
    for tag, label in (("isic", "(a) ISIC 2017"), ("cxr", "(b) Chest radiographs")):
        for cell in CELLS:
            for kind, methods in (("method", ad.ATTR_METHODS), ("minus-exact", ad.ATTR_METHODS[1:])):
                diff = "" if kind == "method" else "diff-"
                for method in methods:
                    key = f"{tag}-attr-diff-point-{method}-{cell}" if diff else f"{tag}-attr-point-{method}-{cell}"
                    name = f"r1-pointing-{tag}-{cell.replace('_', '-')}-frozen-{method}"
                    if diff:
                        name += "-minus-exact"
                    slot = replace(ad.value_slot(registry[key]), key=name)
                    result = ledger.resolve(slot, ASSET)
                    if result.status == MISSING or result.text is None:
                        raise ValueError("pointing source is missing")
                    emitted[name] = result.text

    if len(emitted) != 72 or set(emitted) != {row["slot"] for row in ledger.rows}:
        raise ValueError("pointing source map differs")
    args.out.mkdir()
    with (args.out / ASSET).open("x", encoding="ascii", newline="\n") as file:
        for name, value in sorted(emitted.items()):
            file.write(rf"\resultvalue{{{name}}}{{{value}}}" + "\n")
    (args.out / "SLOT_NAMES.txt").write_text("\n".join(sorted(emitted)) + "\n", encoding="ascii", newline="\n")
    write_sources(args.out / "pointing_number_provenance.csv", ledger.rows)

    assets = json.loads(load_pin(args.rp / "assets.json", RP_ASSETS))
    saved = assets["files"]
    figure_dir = args.out / "figures"
    figure_dir.mkdir()
    case_pdf = load_pin(args.case_pdf, CASE_PDF)
    (figure_dir / "fig_isic_cases_four_supplement.pdf").write_bytes(case_pdf)
    fig_ledger = Ledger(docs, shas, ledger.fmt)
    for tag, label in (("isic", "(a) ISIC 2017"), ("cxr", "(b) Chest radiographs")):
        panel = {}
        for metric, head in supp_tables.ATTR_METRIC_HEADS:
            items = []
            for cell in CELLS:
                for method in ad.ATTR_METHODS:
                    slot = ad.value_slot(registry[f"{tag}-attr-{metric}-{method}-{cell}"])
                    value = fig_ledger.resolve(slot, f"fig_attr_benchmark_{tag}")
                    if value.status == MISSING:
                        raise ValueError("Figure 4 cell source is missing")
                    items.append((cell, method, value))
            panel[head] = items
        figure_payload.append((tag, (label, panel)))
    render_split(figures, figure_payload, figure_dir)
    write_sources(args.out / "figure_number_provenance.csv", fig_ledger.rows)

    table_dir = args.out / "tables"
    table_dir.mkdir()
    for name in TABLES:
        rel = f"tables/{name}.tex"
        (table_dir / f"{name}.tex").write_bytes(load_pin(args.rp / rel, saved[rel]))
    from io import StringIO

    text = load_pin(args.rp / "number_provenance.csv", saved["number_provenance.csv"]).decode("utf-8")
    table_rows = [row for row in csv.DictReader(StringIO(text)) if row["asset"] in TABLES]
    if set(TABLES) != {row["asset"] for row in table_rows}:
        raise ValueError("table provenance coverage differs")
    write_sources(args.out / "table_number_provenance.csv", table_rows)

    with (args.out / "PRIVATE_COMPLETE.json").open("x", encoding="ascii", newline="\n") as file:
        files = {p.relative_to(args.out).as_posix(): sha(p) for p in args.out.rglob("*") if p.is_file()
                 and p != args.out / "PRIVATE_COMPLETE.json"}
        json.dump({"files": files, "rp_assets": RP_ASSETS, "case_pdf": CASE_PDF}, file, sort_keys=True, indent=2)
        file.write("\n")
    print("PH-2 frozen pointing and PH-11 partial display delivery OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("pipeline", "isic", "cxr", "format", "rp", "case-pdf", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    try:
        run(parser.parse_args())
    except Exception as error:
        print("PH-2 or PH-11 STOP: " + type(error).__name__, file=sys.stderr)
        sys.exit(1)
