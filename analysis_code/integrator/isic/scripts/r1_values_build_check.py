"""Private Round 1 manuscript values-build smoke check from a pinned source snapshot."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

DOCS = ("main", "supply")
PRIVATE_ROOT = Path("__R1_R1_PRIVATE_WORK__")
SOURCES = (
    "main.tex", "supply.tex", "main_clean.tex", "supply_clean.tex", "references.bib",
    "Definitions/journalnames.tex", "Definitions/logo-mdpi-eps-converted-to.pdf",
    "Definitions/logo-mdpi.eps", "Definitions/logo-orcid.pdf", "Definitions/logo-updates.eps",
    "Definitions/mdpi.bst", "Definitions/mdpi.cls", "Definitions/mdpi_apacite.bst",
    "Definitions/mdpi_apacite.sty", "Definitions/mdpi_chicago.bst",
    "schematics/chest_radiograph_schematic/figure_cxr_schematic.pdf",
    "schematics/figure01/figure01_pixtra_overview.pdf",
    "schematics/figure_s1/figure_s1_cohort_flow.pdf",
)
OPTIONAL = "schematics/figure01/figure01_pixtra_overview_r1.pdf"
ROOTS = {
    "rpout": "__R1_RESULTS_PIPELINE_ROOT__/artifacts/rp_out/20261124T233119Z_ALL13_CIBR_CAP_STYLE_F5A",
    "caserel": "__R1_COORDINATION_ROOT__/evidence/20261124-232830Z_RESULTS_RELEASE_ISIC_case_figure/results/case_figure",
    "selrel": "__R1_COORDINATION_ROOT__/evidence/20261124-223521Z_RESULTS_RELEASE_ISIC_a8_figure/results/a8_figure",
}


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read_source(document, source):
    text = (source / f"{document}.tex").read_text(encoding="utf-8")
    found = re.findall(r"(?m)^\\newcommand\{\\(rpout|caserel|selrel)\}\{([^{}]+)\}", text)
    expected = {k: v for k, v in ROOTS.items() if document == "supply" or k != "selrel"}
    if dict(found) != expected or len(found) != len(expected):
        raise ValueError("the working source references a different frozen asset root")
    if len(re.findall(r"(?m)^\\IfFileExists\{r1/r1_values_bind\.tex\}", text)) != 1:
        raise ValueError("the named Round 1 values binding is absent or duplicated")
    return text


def snapshot(source, values, target):
    for doc in DOCS:
        read_source(doc, source)
    files = (*SOURCES, OPTIONAL) if (source / OPTIONAL).is_file() else SOURCES
    pins = {rel: sha(source / rel) for rel in files}
    members = json.loads((values / "PRIVATE_COMPLETE.json").read_bytes())["files"]
    keep = {name: pin for name, pin in members.items()
            if name.startswith(("figures/", "tables/", "values/")) or name == "r1_values_bind.tex"}
    if not keep or any(".." in Path(name).parts or Path(name).is_absolute() for name in keep):
        raise ValueError("values stage manifest paths are invalid")
    target.mkdir()
    for root, prefix, inventory in ((source, Path(), pins), (values, Path("r1"), keep)):
        for name, pin in inventory.items():
            dest = target / prefix / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, dest)
            if sha(dest) != pin:
                raise ValueError("snapshot member differs")
    return {name: pin for name, pin in pins.items() if name in ("main.tex", "supply.tex", "references.bib")}


def call(argv, target, log):
    with (target / log).open("xb") as sink:
        p = subprocess.run(argv, cwd=target, stdout=sink, stderr=subprocess.STDOUT, check=False, timeout=300)
    if p.returncode:
        print(f"{log}: exit {p.returncode}", file=sys.stderr)
        raise RuntimeError("private TeX step failed")


def build(document, target, tex_bin):
    pdflatex = [str(tex_bin / "pdflatex.exe"), "-interaction=nonstopmode", "-halt-on-error",
                "-file-line-error", "-no-shell-escape", "-disable-installer", f"-jobname={document}", f"{document}_clean.tex"]
    call(pdflatex, target, f"{document}_pass1.txt")
    tex = (target / f"{document}.tex").read_text(encoding="utf-8")
    if r"\bibliography{" in tex:
        call([str(tex_bin / "bibtex.exe"), document], target, f"{document}_bibtex.txt")
    for i in range(2, 5):
        call(pdflatex, target, f"{document}_pass{i}.txt")
        log = (target / f"{document}.log").read_text(encoding="latin1")
        if i >= 3 and "Rerun to get" not in log and "Label(s) may have changed" not in log:
            break
    m = re.search(r"Output written on [^(]*\((\d+) pages?", log.replace("\n", " "))
    if m is None:
        raise ValueError("compiled page count missing")
    report = {
        "pages": int(m[1]), "last_pass": i, "pdf_sha256": sha(target / f"{document}.pdf"),
        "undefined": len(re.findall(r"(?im)^LaTeX Warning: (?:Reference|Citation).* undefined", log)),
        "pending_warnings": log.count("Package slots Warning:"),
        "overfull": log.count(r"Overfull \hbox") + log.count(r"Overfull \vbox"),
        "underfull": log.count(r"Underfull \hbox") + log.count(r"Underfull \vbox"),
    }
    print(document + " private build summary " + json.dumps({k: v for k, v in report.items() if k != "pdf_sha256"}))
    return report


def check_private_paths(values, out):
    root = PRIVATE_ROOT.resolve()
    for path in (values, out):
        resolved = path.resolve()
        if resolved == root or not resolved.is_relative_to(root):
            raise ValueError("values and build output must be descendants of the private Round 1 root")


def main(args):
    check_private_paths(args.values, args.out)
    source_pins = snapshot(args.source, args.values, args.out)
    bin_dir = Path(os.environ["LOCALAPPDATA"]) / "Programs/MiKTeX/miktex/bin/x64"
    if args.scratch_row_input_fix:
        path = args.out / "supply.tex"
        text = path.read_bytes()
        old = rb"\newcommand{\rOneRows}[1]{\IfFileExists{\rOneOut/tables/#1}{\input{\rOneOut/tables/#1}}"
        new = rb"\newcommand{\rOneRows}[1]{\IfFileExists{\rOneOut/tables/#1}{\@@input \rOneOut/tables/#1 }"
        if text.count(old) != 1:
            raise ValueError("source has different row-input macro")
        path.write_bytes(text.replace(old, new, 1))
        path = args.out / "main.tex"
        text = path.read_bytes()
        old = rb"\edef\rOneBody{\noexpand\@@input\rOneOut/tables/#1\noexpand\relax}"
        new = rb"\edef\rOneBody{\noexpand\@@input\space\rOneOut/tables/#1\space}"
        if text.count(old) != 1:
            raise ValueError("source has different cached row-input macro")
        path.write_bytes(text.replace(old, new, 1))
    report = {doc: build(doc, args.out, bin_dir) for doc in ("supply", "main")}
    with (args.out / "PRIVATE_BUILD_SUMMARY.json").open("x", encoding="ascii", newline="\n") as f:
        json.dump({"source_sha256": source_pins, "values_binding_sha256": sha(args.values / "r1_values_bind.tex"),
                   "documents": report, "scratch_row_input_fix": args.scratch_row_input_fix}, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "values", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--scratch-row-input-fix", action="store_true")
    try:
        main(p.parse_args())
    except Exception as exc:
        print("Round 1 private build STOP: " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
