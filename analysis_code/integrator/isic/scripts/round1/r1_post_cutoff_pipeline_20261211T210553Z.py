"""Rehearse the Round 1 private fold-in and four-document proof pipeline."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic

PRIVATE = Path("__R1_R1_PRIVATE_WORK__")
JOURNAL = Path("__R1_MANUSCRIPT_ROOT__/manuscript/journal")
ISIC = Path("__R1_R1_INTEGRATOR_ROOT__/isic/scripts")
FROZEN_OUTPUT = Path("__R1_RESULTS_PIPELINE_ROOT__/artifacts/rp_out/20261124T233119Z_ALL13_CIBR_CAP_STYLE_F5A")
CUTOFF = datetime(2026, 12, 20, 22, tzinfo=timezone.utc)
OUTPUT_NAMES = {
    "P1": "r1_cxr_p1_rank_values.tex",
    "P2": "r1_cxr_p2_span_values.tex",
    "P7": "r1_cxr_p7_fidelity_intervals.tex",
}
PARTS = ("main", "supply", "main_clean", "supply_clean")
DEF = re.compile(rb"(?m)^\\resultvalue\{([a-zA-Z0-9._-]+)\}\{")
STAGE_RECEIPT = "PRIVATE_COMPLETE.json"


def sha(data):
    return sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError("input digest differs")
    return data


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def json_bytes(record):
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("ascii")


def require_private(path):
    path = path.resolve()
    if path == PRIVATE.resolve() or not path.is_relative_to(PRIVATE.resolve()):
        raise ValueError("outside private Round 1 root")
    return path


def rows(path):
    return path.read_bytes().splitlines()


def read_delivery(name, root, digest):
    root = require_private(root)
    manifest = json.loads(checked(root / "COMPLETE.json", digest))
    asset = OUTPUT_NAMES[name]
    names = {asset, "SLOT_NAMES.txt", "number_provenance.csv"}
    if set(manifest["files"]) != names:
        raise ValueError("delivery membership differs")
    deliver = {k: checked(root / k, v) for k, v in manifest["files"].items()}
    slots = DEF.findall(deliver[asset])
    if not slots or len(slots) != len(set(slots)) or set(slots) != set(deliver["SLOT_NAMES.txt"].splitlines()):
        raise ValueError("delivery slot index differs")
    return asset, deliver


def fold(stage, target, deliveries):
    for folder in ("provenance", "values"):
        if not (stage / folder).is_dir():
            raise ValueError("incomplete stage")
    receipt = json.loads((stage / STAGE_RECEIPT).read_bytes())
    if receipt["schema"] != "pixtra.r1.values_stage/1":
        raise ValueError("unsupported stage schema")
    files = receipt["files"]
    for rel, digest in files.items():
        source = (stage / rel).resolve(strict=True)
        if not source.is_relative_to(stage):
            raise ValueError("stage member outside root")
        write(target / rel, checked(source, digest))
    binding = target / "r1_values_bind.tex"
    bind = binding.read_bytes()
    known = set()
    for file in (target / "values").glob("*.tex"):
        known.update(DEF.findall(file.read_bytes()))
    appended = bytearray()
    for name, (asset, delivery) in sorted(deliveries.items()):
        slots = DEF.findall(delivery[asset])
        if known.intersection(slots):
            raise ValueError("fold-in would replace an existing slot")
        known.update(slots)
        for leaf, data in delivery.items():
            if leaf == asset:
                rel = "values/" + leaf
            else:
                rel = "provenance/" + name + "_" + leaf
            write(target / rel, data)
            files[rel] = sha(data)
        appended.extend(("\n\\input{\\rOneOut/values/" + asset + "}\n").encode("ascii"))
        receipt["slots"] += len(slots)
    bind += appended
    binding.write_bytes(bind)
    files["r1_values_bind.tex"] = sha(bind)
    body = json_bytes(receipt)
    write(target / STAGE_RECEIPT, body)
    return sha(body)


def call(argv, log, cwd=None):
    with log.open("xb") as stream:
        return subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, cwd=cwd, timeout=300).returncode


def import_pinned(name, path, pin):
    checked(path, pin)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(args):
    started = monotonic()
    out = require_private(args.out)
    base = require_private(args.previous)
    stage = require_private(base / "article" / "r1")
    checked(stage / STAGE_RECEIPT, args.stage_pin)
    script = JOURNAL / "scripts" / "build_article.ps1"
    valuesfree = JOURNAL / "scripts" / "lane_valuefree.tex"
    source_pins = {
        "main.tex": args.main_pin, "supply.tex": args.supply_pin,
        "main_clean.tex": sha((base / "article" / "main_clean.tex").read_bytes()),
        "supply_clean.tex": sha((base / "article" / "supply_clean.tex").read_bytes()),
        "references.bib": sha((base / "article" / "references.bib").read_bytes()),
    }
    for name, pin in source_pins.items():
        checked(JOURNAL / "article" / name, pin)
    checked(script, args.wrapper_pin)
    checked(valuesfree, args.prefix_pin)
    if args.mode == "build":
        if datetime.now(timezone.utc) < CUTOFF:
            raise ValueError("live build chain is cutoff-gated")
        if not args.delivery:
            raise ValueError("explicit complete delivery selection required")
        deliveries = {}
        for name, root, pin in args.delivery:
            if name in deliveries or name not in OUTPUT_NAMES:
                raise ValueError("unknown or duplicate delivery")
            deliveries[name] = read_delivery(name, Path(root), pin)
    else:
        if args.delivery:
            raise ValueError("rehearsal will only add a synthetic delivery")
        asset = "r1_rehearsal_fixture_values.tex"
        fixture = (b"\\typeout{R1-FOLD-IN-REHEARSAL}\n"
                   b"\\resultvalue{r1-rehearsal-fixture}{fixture}\n")
        deliveries = {"fixture": (asset, {asset: fixture, "SLOT_NAMES.txt": b"r1-rehearsal-fixture\n"})}
    out.mkdir()
    if args.mode == "rehearse":
        selector = require_private(args.selector)
        checked(selector, args.selector_pin)
        synthetic = subprocess.run(
            [sys.executable, "-B", str(selector), "--wordings", str(args.wordings),
             "--wordings-sha256", args.wordings_pin, "--inputs", str(out / "no-live-inputs"),
             "--inputs-sha256", "unused", "--out", str(out / "no-live-selection")],
            capture_output=True, timeout=30,
        )
        if synthetic.returncode != 1 or synthetic.stdout or synthetic.stderr.strip() != b"STOP cutoff has not passed":
            raise ValueError("live selector cutoff refusal differed")
        checked(args.wordings, args.wordings_pin)
        from decimal import Decimal
        sel = import_pinned("selector", selector, args.selector_pin)
        slots = {sel.NO_DEFAULT_COVERAGE: {"est": 0.2, "ne": False, "printed": "0.2"}}
        for cell in ("isic", *sel.CELLS):
            for suffix in (sel.BOUND_SUFFIX, sel.CERTIFIED_SUFFIX):
                slots[sel.count_key(cell, suffix)] = {"est": 0, "ne": False}
        candidates = {key: (("fixture", "/" + str(i)), Decimal("0.4"))
                      for i, key in enumerate(sel.coverage_assets())}
        candidates[sel.FOLD_COVERAGE] = (("fixture", "/fold"), Decimal("0.2"))
        candidates[sel.TEST_COVERAGE] = (("fixture", "/test"), Decimal("0.1"))
        if sel.select_v19(slots, candidates, Decimal("0.2"), lambda: {}) != ("A", "A"):
            raise ValueError("synthetic selector case failed")
        report = {"selector": "synthetic V19 PASS and live cutoff refusal PASS"}
    else:
        report = {}
    article = out / "article"
    article.mkdir()
    for folder in ("Definitions", "schematics"):
        shutil.copytree(base / "article" / folder, article / folder)
    for name, pin in source_pins.items():
        write(article / name, checked(JOURNAL / "article" / name, pin))
    write(out / "scripts" / script.name, checked(script, args.wrapper_pin))
    write(out / "scripts" / valuesfree.name, checked(valuesfree, args.prefix_pin))
    report["folded_stage_sha256"] = fold(stage, article / "r1", deliveries)

    tools = {name: shutil.which(name) for name in ("powershell.exe", "pdfinfo.exe", "pdftotext.exe")}
    if not all(tools.values()):
        raise ValueError("missing build or PDF tools")
    product = out / "build" / "article"
    documents = {}
    for doc in PARTS:
        status = call([tools["powershell.exe"], "-NoProfile", "-NonInteractive",
                       "-ExecutionPolicy", "Bypass", "-File", str(out / "scripts" / script.name),
                       "-Document", doc, "-WithValues"], out / (doc + "_driver.log"))
        if status:
            raise ValueError(f"{doc}: wrapper refused")
        log = (product / (doc + ".log")).read_text(encoding="utf-8", errors="replace")
        if args.mode == "rehearse" and log.count("R1-FOLD-IN-REHEARSAL") != 1:
            raise ValueError(f"{doc}: rehearsal fold-in marker absent or repeated")
        if "RESULTS-VALUES-NOT-FOUND" in log or "r1_values_bind.tex" not in log:
            raise ValueError(f"{doc}: value bindings missing")
        pdf = product / (doc + ".pdf")
        info = subprocess.run([tools["pdfinfo.exe"], str(pdf)], capture_output=True, text=True, check=True)
        documents[doc] = {
            "pages": int(re.search(r"^Pages:\s+(\d+)", info.stdout, re.M)[1]),
            "overflows": len(re.findall(r"^Overfull", log, re.M)),
            "undefined": len(re.findall(r"undefined on input line|There were undefined|multiply defined", log)),
            "unfilled": len(re.findall(r"Package slots Warning:", log)),
        }
    report["documents"] = documents
    for name, pin in source_pins.items():
        checked(JOURNAL / "article" / name, pin)
    checked(script, args.wrapper_pin)

    scanner = import_pinned("scan", ISIC / "r1_final_item8b.py", args.scan_pin)
    pages = {doc: scanner.active_page_text(product / (doc + "_clean.pdf"), tools["pdftotext.exe"])
             for doc in ("main", "supply")}
    exc, unresolved, defects = scanner.audit(pages, scanner.source_locations(article))
    inputs = set()
    for doc in ("main_clean", "supply_clean"):
        for raw in (product / (doc + ".fls")).read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw.startswith("INPUT "):
                continue
            path = Path(raw[6:].strip('"'))
            path = (article / path).resolve()
            if path.suffix == ".tex" and any(path.is_relative_to(root.resolve()) for root in (article / "r1", FROZEN_OUTPUT)):
                inputs.add(path)
    counts = Counter(dict.fromkeys(scanner.STEMS, 0))
    for path in inputs:
        counts.update(scanner.counts(path.read_text("utf-8")))
    report["item8b"] = {"inputs": len(inputs), "stems": dict(counts), "exceptions": exc,
                        "unresolved": unresolved, "pdf_defect_counts": defects}
    maps_script = ISIC / "r1_final_build_maps.py"
    checked(maps_script, args.map_pin)
    map_args = (("marked-main", "main"), ("marked-supplement", "supply"),
                ("clean-main", "main_clean"), ("clean-supplement", "supply_clean"))
    argv = [sys.executable, "-B", str(maps_script)]
    for flag, doc in map_args:
        argv.extend(("--" + flag, str(product / (doc + ".aux"))))
    argv.extend(("--output", str(out / "label-page.json"), "--number-map", str(out / "label-number.tsv")))
    status = call(argv, out / "maps_driver.log")
    report["maps"] = ({"state": "PASS", "number_rows": len(rows(out / "label-number.tsv"))}
                      if status == 0 else {"state": "STOP", "exit": status})
    report["clean_caps"] = (documents["main_clean"]["pages"] <= 30 and documents["supply_clean"]["pages"] <= 62)
    report["build"] = out.as_posix()
    report["wall_seconds"] = round(monotonic() - started, 2)
    write(out / "PRIVATE_REHEARSAL_SUMMARY.json", json_bytes(report))
    print(json.dumps(report))
    if status or not report["clean_caps"] or any(
        r["overflows"] or r["undefined"] or r["unfilled"] for r in documents.values()
    ):
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("rehearse", "build"))
    for flag in ("out", "previous", "selector", "wordings"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for flag in ("stage-pin", "main-pin", "supply-pin", "wrapper-pin", "prefix-pin", "scan-pin",
                 "map-pin", "selector-pin", "wordings-pin"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--delivery", nargs=3, action="append", metavar=("NAME", "DIRECTORY", "SHA256"))
    args = parser.parse_args()
    try:
        return run(args)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        reason = str(error) if type(error) is ValueError else type(error).__name__
        print("PIPELINE STOP " + reason, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

