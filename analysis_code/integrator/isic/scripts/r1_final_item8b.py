"""Report FINAL 2115 stem counts and named exception locations, without emitting text."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import unicodedata

PRIVATE_ROOT = Path("__R1_R1_PRIVATE_WORK__")
STEMS = ("revis", "review", "rebuttal", "referee", "resubmi")
EXCEPTIONS = {
    "IRB heading": re.compile(r"\bInstitutional Review Board Statement\b", re.I),
    "CRediT role": re.compile(r"\bWriting\s*[-\u2010-\u2015]+\s*review and editing\b", re.I),
    "MDPI GenAI sentence": re.compile(
        r"\bThe authors have reviewed and edited the output and take full responsibility "
        r"for the content of this publication\.", re.I
    ),
    "Alain2017Understanding publisher": re.compile(r"\bOpenReview\.net\b", re.I),
}


def counts(value):
    folded = value.casefold()
    return {stem: folded.count(stem) for stem in STEMS}


def lines_matching(path, pattern):
    return [i for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            if not line.lstrip().startswith("%") and pattern.search(line)]


def source_locations(build):
    references = build / "references.bib"
    lines = references.read_text(encoding="utf-8").splitlines()
    entry = re.compile(r"^\s*@\w+\s*[{(]\s*Alain2017Understanding\s*,", re.I)
    bib_hits = []
    active = False
    for i, line in enumerate(lines, 1):
        if line.lstrip().startswith("@"):
            active = bool(entry.search(line))
        if active and re.search(r"\bpublisher\s*=\s*[{\"']?\s*OpenReview\.net\b", line, re.I):
            bib_hits.append(i)
    return {
        "IRB heading": ("Definitions/mdpi.cls", lines_matching(
            build / "Definitions/mdpi.cls", EXCEPTIONS["IRB heading"])),
        "CRediT role": ("main.tex", lines_matching(build / "main.tex", EXCEPTIONS["CRediT role"])),
        "MDPI GenAI sentence": ("main.tex", lines_matching(build / "main.tex", EXCEPTIONS["MDPI GenAI sentence"])),
        "Alain2017Understanding publisher": ("references.bib", bib_hits),
    }


def normal_pdf_text(value):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value)).strip()


def active_page_text(pdf, pdftotext):
    result = subprocess.run(
        [str(pdftotext), "-enc", "UTF-8", str(pdf), "-"],
        capture_output=True, check=True,
    )
    chunks = result.stdout.decode("utf-8").split("\f")
    if chunks and not chunks[-1].strip():
        chunks.pop()
    if not chunks:
        raise ValueError("empty PDF extraction")
    return [normal_pdf_text(chunk) for chunk in chunks]


def audit(pages, sources):
    removed = {document: [[] for _ in values] for document, values in pages.items()}
    accepted = []
    unresolved = []
    for name, pattern in EXCEPTIONS.items():
        hits = [(doc, i, match.span()) for doc, values in pages.items()
                for i, page in enumerate(values) for match in pattern.finditer(page)]
        source, lines = sources[name]
        if len(hits) != 1 or len(lines) != 1 or hits[0][0] != "main":
            unresolved.append(name)
            continue
        doc, index, match_span = hits[0]
        removed[doc][index].append(match_span)
        accepted.append({"exception": name, "document": doc, "page": index + 1, "source": source, "line": lines[0]})
    defects = []
    for doc, values in pages.items():
        for i, page in enumerate(values, 1):
            for lo, hi in sorted(removed[doc][i - 1], reverse=True):
                page = page[:lo] + " " + page[hi:]
            result = counts(page)
            if any(result.values()):
                defects.append({"document": doc, "page": i, "counts": result})
    return accepted, unresolved, defects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--tex-input", type=Path, action="append", required=True,
                        help="Named bind, values or table TeX input from the final build. Repeat as needed.")
    args = parser.parse_args()
    build = args.build.resolve()
    if not build.is_relative_to(PRIVATE_ROOT.resolve()):
        parser.exit(1, "STOP private build required\n")
    pdftotext = Path(os.environ["LOCALAPPDATA"]) / "Programs/MiKTeX/miktex/bin/x64/pdftotext.exe"
    pages = {doc: active_page_text(build / f"{doc}.pdf", pdftotext) for doc in ("main", "supply")}
    accepted, unresolved, defects = audit(pages, source_locations(build))
    tex_counts = Counter(dict.fromkeys(STEMS, 0))
    for path in set(args.tex_input):
        if path.suffix != ".tex":
            parser.exit(1, "STOP expected named TeX inputs\n")
        tex_counts.update(counts(path.read_text(encoding="utf-8")))
    passed = not (defects or unresolved or any(tex_counts.values()))
    print(json.dumps({"status": "PASS" if passed else "STOP", "exceptions": accepted,
                      "unresolved_exceptions": unresolved, "pdf_defect_counts": defects,
                      "tex_defect_counts": dict(tex_counts)}, indent=2))
    if not passed:
        parser.exit(1)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit("STOP item 8b " + type(error).__name__) from None
