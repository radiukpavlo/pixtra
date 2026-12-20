"""Assemble the clean submission bundle of the journal article and verify that it compiles on its own.

The bundle holds only what the editorial office needs: main.tex, supply.tex, references.bib, the MDPI
class folder Definitions/, the figure files that the two documents include, and main.pdf and supply.pdf.
Internal material (draw.io sources, provenance files, scan crops, evidence tables, notes) is left out.

The bundle carries no trace of the repository layout: the figures of the \\graphicspath folders are
gathered in one figures/ folder, the copied sources point \\graphicspath there, and the two PDFs are
compiled from the bundle itself, so the figure paths that pdfTeX records in them are the bundle's own.
The copied sources must pass the clean-source scan of qa/check_clean_source.py, may hold no remaining
\\pending{...} number or [PLACEHOLDER: ...] slot (qa/check_pending.py, house style NUM-6), and no source may
name a paper folder (paper1, paper2, ...).

The bundle is compiled in a scratch copy with pdflatex, bibtex and further pdflatex passes until the
cross-references settle (at most four); the script fails on any LaTeX or BibTeX error or warning, and on any overfull or underfull box.
The PDFs of that isolated build are the bundle's PDFs.

For the SuSy upload, which wants no supplementary file inside the manuscript package and all
supplementary files in one zip, the script also writes a manuscript package (main.tex, references.bib,
Definitions/, the figures of main.tex and main.pdf, compiled once more on its own) and a supplementary
package (supply.pdf).

Outputs (git-ignored): manuscript/journal/build/submission/<NAME>/ and <NAME>_submission.zip (the whole
bundle), <NAME>_manuscript/ and <NAME>_manuscript.zip (the main text only), and <NAME>_supplementary.zip.
The default NAME is the protocol name CXR-TRANS-AUDIT; pass --name once the framework name is decided.

The bundle freeze (bundle_freeze.py; F-5 option (b) widened by F-3, B-2 and B-3): the values file, tables and
figures that the documents read through \\rpout are copied from ONE named results-pipeline build folder into rp/, each
checked by SHA-256 against that folder's assets.json, and \\rpout points at rp; the supplement numbers that main.tex
cites as \\ref{S-...} are written as text from article/frozen_s_labels.json, after checks against main.tex, supply.tex
and the bundle's own supply build (supply is now built before main). Any mismatch fails closed. The folder and the
SHA-256 of its assets.json are named at the final freeze; --freeze-labels writes frozen_s_labels.json once, then.
<NAME>_rp_manifest.txt beside the bundle lists each copied rp file and the frozen store with their SHA-256.

Another manuscript folder (for example a copy of manuscript/journal/article for a later paper) is bundled
with --article-dir <folder> --name <bundle name>.

Run (from the repository root): python manuscript/journal/scripts/make_submission_bundle.py
    --rp-folder <pipeline build folder> --rp-assets-sha256 <sha256 of its assets.json> [--freeze-labels]
"""
from __future__ import annotations

import argparse
import filecmp
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "qa"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundle_freeze as BF
from check_clean_source import scan  # noqa: E402
from check_pending import slots  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
ART = REPO / "manuscript/journal/article"
OUT = REPO / "manuscript/journal/build/submission"
NAME = "CXR-TRANS-AUDIT"
DOCS = ("main", "supply")
BUILD_ORDER = ("supply", "main")                          # supply first: main's frozen numbers are checked against it
FIGURES = "figures/"
MIKTEX = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/MiKTeX/miktex/bin/x64"
GRAPHICSPATH = re.compile(r"\\graphicspath\{((?:\{[^}]*\})+)\}")
PAPER_FOLDER = re.compile(r"\bpaper[ _-]?\d+", re.I)


def included_figures(tex: str, art: Path) -> list[tuple[str, str]]:
    """(graphicspath folder, file name) of every \\includegraphics, resolved as LaTeX does; the \\rpout/ figures are
    the bundle freeze's (bundle_freeze.copy_rp) and are skipped here."""
    paths = GRAPHICSPATH.findall(tex)
    dirs = re.findall(r"\{([^}]*)\}", paths[0]) if paths else [""]
    out = []
    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        if name.startswith("\\rpout/"):
            continue
        for d in dirs:
            if (art / d / name).is_file():
                out.append((d, name))
                break
        else:
            raise FileNotFoundError(name)
    return out


def assemble(art: Path, name: str, rp_folder: Path, rp_sha256: str, *, freeze: bool = True,
             out: Path = OUT) -> tuple[Path, list[tuple[str, str]]]:
    """The bundle folder and the (name, sha256) of its copied rp files. With ``freeze`` (every run but
    --freeze-labels), main.tex carries the frozen supplement numbers (bundle_freeze.substitute)."""
    dest = out / name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copy2(art / "references.bib", dest / "references.bib")
    shutil.copytree(art / "Definitions", dest / "Definitions")
    texts = {doc: (art / f"{doc}.tex").read_bytes().decode("utf-8") for doc in DOCS}   # keeps the line endings
    if freeze:
        frozen = BF.load_frozen(art / BF.FROZEN_FILE)
        problems = BF.check_frozen(texts["main"], (art / "supply.tex").read_bytes(), frozen)
        if problems:
            raise BF.FreezeError("; ".join(problems))
        texts["main"] = BF.substitute(texts["main"], frozen)
    copied = BF.copy_rp(rp_folder, rp_sha256, BF.rp_files(*texts.values()), dest)
    for doc in DOCS:
        tex = BF.rewrite_rpout(texts[doc], doc)
        flat = bool(GRAPHICSPATH.search(tex))
        for d, fig in included_figures(tex, art):
            target = dest / (FIGURES if flat else "") / fig
            if target.exists() and not filecmp.cmp(art / d / fig, target, shallow=False):
                raise FileExistsError(f"{d}{fig}: another included figure has the same name")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(art / d / fig, target)
        if flat:
            tex = GRAPHICSPATH.sub(lambda _: "\\graphicspath{{" + FIGURES + "}}", tex)
        (dest / f"{doc}.tex").write_bytes(tex.encode("utf-8"))
    return dest, copied


def audit(dest: Path) -> list[str]:
    """Traces of the writing process or of the repository layout in the bundled sources."""
    problems = []
    for doc in DOCS:
        text = (dest / f"{doc}.tex").read_text(encoding="utf-8")
        problems += scan(text, f"{doc}.tex")
        pending, placeholders = slots(text)
        problems += [f"{doc}.tex:{n}: [pending number] \\pending{{...}} is still in the source" for n in pending]
        problems += [f"{doc}.tex:{n}: [placeholder] [PLACEHOLDER: ...] is still in the source" for n in placeholders]
    bib_pending, _ = slots((dest / "references.bib").read_text(encoding="utf-8"))
    problems += [f"references.bib:{n}: [pending field] \\pending{{...}} is still in an entry" for n in bib_pending]
    for path in (dest / "references.bib", *(dest / f"{doc}.tex" for doc in DOCS)):
        for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
            if PAPER_FOLDER.search(line):
                problems.append(f"{path.name}:{number}: [paper folder] {line.strip()[:110]}")
    return problems


def run(cmd: list[str], cwd: Path) -> None:
    env = dict(os.environ)
    if MIKTEX.is_dir():
        env["PATH"] = f"{MIKTEX}{os.pathsep}{env.get('PATH', '')}"
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed in {cwd} (exit {r.returncode})")


def compile_doc(work: Path, doc: str) -> tuple[list[str], str]:
    """pdflatex, bibtex and further passes in work/; the problems found and the page count."""
    problems = []
    pdflatex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{doc}.tex"]
    run(pdflatex, work)
    if "\\bibliography{" in (work / f"{doc}.tex").read_text(encoding="utf-8"):
        run(["bibtex", doc], work)
    for _ in range(4):                                    # a fresh build settles its references in 2-3 passes
        run(pdflatex, work)
        log = (work / f"{doc}.log").read_text(encoding="latin-1")
        if "Rerun to get" not in log:
            break
    for line in log.splitlines():
        if re.search(r"Warning|Overfull|Underfull|^!", line) and "infwarerr" not in line:
            problems.append(f"{doc}.log: {line.strip()}")
    blg = work / f"{doc}.blg"
    if blg.is_file():
        m = re.search(r"\(There (?:was|were) (\d+) (?:warning|error)", blg.read_text(encoding="latin-1"))
        if m:
            problems.append(f"{doc}.blg: {m.group(0)}")
    pages = re.search(r"Output written on .*?\((\d+) pages", log.replace("\n", ""))
    return problems, pages.group(1) if pages else "?"


def check(dest: Path, name: str, frozen: dict) -> list[str]:
    """Compile the bundle in a scratch copy, supply first; check the frozen supplement numbers against that supply
    build (bundle_freeze.check_numbers); on success, copy the two PDFs into the bundle."""
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / name
        shutil.copytree(dest, work)
        for doc in BUILD_ORDER:
            found, pages = compile_doc(work, doc)
            problems += found
            print(f"{doc}: {pages} pages in the isolated build")
            if doc == "supply":
                problems += BF.check_numbers((work / "supply.aux").read_text(encoding="latin-1"), frozen)
        if not problems:
            for doc in DOCS:
                shutil.copy2(work / f"{doc}.pdf", dest / f"{doc}.pdf")
    return problems


def manuscript_package(dest: Path, name: str) -> tuple[Path | None, list[str]]:
    """The main text on its own, as SuSy wants the manuscript upload (no supplementary file in it).

    main.tex, references.bib, Definitions/, the figures that main.tex includes and main.pdf, in
    <name>_manuscript/<name>/; it is compiled once more on its own before it is zipped.
    """
    tex = (dest / "main.tex").read_text(encoding="utf-8")
    root = OUT / f"{name}_manuscript"
    if root.exists():
        shutil.rmtree(root)
    pkg = root / name
    pkg.mkdir(parents=True)
    shutil.copytree(dest / "Definitions", pkg / "Definitions")
    rp = [f"{BF.RP_DIR}/{n}" for n in BF.rp_files(tex)]       # results_values.tex and main's rp figures
    for rel in ("main.tex", "references.bib", *(f"{d}{fig}" for d, fig in included_figures(tex, dest)), *rp):
        (pkg / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dest / rel, pkg / rel)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / name
        shutil.copytree(pkg, work)
        problems, pages = compile_doc(work, "main")
        print(f"main: {pages} pages in the isolated build of the manuscript package")
    if problems:
        return None, problems
    shutil.copy2(dest / "main.pdf", pkg / "main.pdf")
    return Path(shutil.make_archive(str(root), "zip", root_dir=root, base_dir=name)), []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--article-dir", type=Path, default=ART,
                        help="manuscript folder with main.tex, supply.tex, references.bib and Definitions/ "
                             "(default: manuscript/journal/article)")
    parser.add_argument("--name", default=NAME, help=f"bundle folder and zip name (default: {NAME})")
    parser.add_argument("--rp-folder", type=Path, required=True,
                        help="the results-pipeline build folder named at the final freeze")
    parser.add_argument("--rp-assets-sha256", required=True, help="the SHA-256 of that folder's assets.json")
    parser.add_argument("--freeze-labels", action="store_true",
                        help=f"write article/{BF.FROZEN_FILE} once from the supply build, then stop")
    args = parser.parse_args()
    art = args.article_dir.resolve()
    if args.freeze_labels:
        freeze_labels(art, args.name, args.rp_folder.resolve(), args.rp_assets_sha256)
        return
    for suffix in ("submission", "manuscript", "supplementary"):   # rebuilt from scratch: no stale zip survives
        stale = OUT / f"{args.name}_{suffix}.zip"
        if stale.exists():
            stale.unlink()
    try:
        dest, copied = assemble(art, args.name, args.rp_folder.resolve(), args.rp_assets_sha256)
    except BF.FreezeError as exc:
        print(f"bundle freeze: {exc}")
        sys.exit(1)
    frozen_path = art / BF.FROZEN_FILE
    (OUT / f"{args.name}_rp_manifest.txt").write_text(
        "".join(f"{sha}  {BF.RP_DIR}/{n}\n" for n, sha in copied)
        + f"{BF.sha256_bytes(frozen_path.read_bytes())}  article/{BF.FROZEN_FILE} (build input, not in the zip)\n",
        encoding="ascii", newline="\n")
    print(f"{len(copied)} rp files copied and checked; the supplement numbers frozen by label")
    problems = audit(dest) or check(dest, args.name, BF.load_frozen(frozen_path))
    if problems:
        print("\n".join(problems))
        sys.exit(1)
    archive = shutil.make_archive(str(OUT / f"{args.name}_submission"), "zip", root_dir=OUT, base_dir=args.name)
    files = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    print(f"{len(files)} files; clean sources; no errors or warnings; {archive}")
    manuscript, problems = manuscript_package(dest, args.name)
    if problems:
        print("\n".join(problems))
        sys.exit(1)
    count = sum(1 for p in manuscript.parent.joinpath(manuscript.stem, args.name).rglob("*") if p.is_file())
    print(f"manuscript package: {count} files; no errors or warnings; {manuscript}")
    supplementary = OUT / f"{args.name}_supplementary.zip"  # SuSy wants all supplementary files in one zip
    with zipfile.ZipFile(supplementary, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(dest / "supply.pdf", "supply.pdf")
    print(f"supplementary package: supply.pdf; {supplementary}")


def freeze_labels(art: Path, name: str, rp_folder: Path, rp_sha256: str) -> None:
    """--freeze-labels (once, at the final freeze): build supply from a bundle copy, keep the number of every label
    main.tex references (bundle_freeze.aux_numbers) and write article/frozen_s_labels.json. Refuses to replace a
    frozen store; prints the label count only."""
    path = art / BF.FROZEN_FILE
    if path.is_file() and json.loads(path.read_text(encoding="ascii")).get("labels") is not None:
        print(f"{BF.FROZEN_FILE} is already frozen; it is never replaced")
        sys.exit(1)
    dest, _ = assemble(art, f"{name}_freeze", rp_folder, rp_sha256, freeze=False)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / name
        shutil.copytree(dest, work)
        problems, pages = compile_doc(work, "supply")
        if problems:
            print("\n".join(problems))
            sys.exit(1)
        numbers = BF.aux_numbers((work / "supply.aux").read_text(encoding="latin-1"))
    shutil.rmtree(dest)
    main_tex = (art / "main.tex").read_text(encoding="utf-8")
    doc = BF.frozen_doc(BF.s_labels(main_tex), numbers, (art / "supply.tex").read_bytes())
    path.write_text(json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=True) + "\n", encoding="ascii",
                    newline="\n")
    print(f"{BF.FROZEN_FILE}: {len(doc['labels'])} labels frozen from a {pages}-page supply build")


if __name__ == "__main__":
    main()
