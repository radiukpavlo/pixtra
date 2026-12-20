"""Export only label, printed number, and PDF page from four named final aux files."""

import argparse
import json
from pathlib import Path
import re

DOCUMENTS = ("marked-main", "marked-supplement", "clean-main", "clean-supplement")
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9:._/-]*")
NUMBER = re.compile(r"[A-Za-z0-9.()*/:+\-]*")
PAGE = re.compile(r"(?:[0-9]+|[ivxlcdmIVXLCDM]+)")


def group(line, start):
    """Return a top-level braced field and the offset after it."""
    if line[start:start + 1] != "{":
        raise ValueError("missing aux field")
    depth = 0
    for end in range(start, len(line)):
        char = line[end]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return line[start + 1:end], end + 1
    raise ValueError("unterminated aux field")


def label_map(lines):
    records = {}
    for line in lines:
        if line.startswith(r"\@input{"):
            raise ValueError("included auxiliary file requires an explicit map")
        if not line.startswith(r"\newlabel{"):
            continue
        label, offset = group(line, len(r"\newlabel"))
        if label.endswith(("@cref", "@page")):
            continue
        if not LABEL.fullmatch(label):
            raise ValueError("unexpected aux label syntax")
        if line[offset:offset + 1] != "{":
            raise ValueError("missing aux record")
        number, offset = group(line, offset + 1)
        page, _ = group(line, offset)
        if not NUMBER.fullmatch(number) or not PAGE.fullmatch(page):
            raise ValueError("unexpected aux number or page syntax")
        record = {"number": number, "page": page}
        if label in records and records[label] != record:
            raise ValueError("conflicting aux label records")
        records[label] = record
    if not records:
        raise ValueError("no labels found")
    return records



CROSS_REF_PREFIXES = ("tab:", "fig:", "sec:", "subsec:", "subsubsec:", "app:")


def number_rows(maps):
    def numbered(records):
        return {
            label: item["number"] for label, item in records.items()
            if label.startswith(CROSS_REF_PREFIXES) and item["number"]
        }

    numbers = {}
    for document in ("main", "supplement"):
        clean = numbered(maps[f"clean-{document}"])
        marked = numbered(maps[f"marked-{document}"])
        if marked != clean:
            raise ValueError("marked and clean cross-reference numbers differ")
        if numbers.keys() & clean.keys():
            raise ValueError("cross-reference label belongs to both documents")
        numbers.update(clean)
    if not numbers:
        raise ValueError("no numbered cross-references")
    return "".join(f"{label}\t{number}\n" for label, number in sorted(numbers.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for document in DOCUMENTS:
        parser.add_argument(f"--{document}", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--number-map", required=True, type=Path)
    args = parser.parse_args()
    paths = {name: getattr(args, name.replace("-", "_")).resolve() for name in DOCUMENTS}
    if len(set(paths.values())) != len(DOCUMENTS):
        parser.exit(1, "STOP: expected four distinct aux files\n")
    maps = {}
    for document, path in paths.items():
        try:
            with path.open(encoding="utf-8", errors="surrogateescape") as stream:
                maps[document] = label_map(stream)
        except (OSError, ValueError):
            parser.exit(1, f"STOP: invalid {document} aux input\n")
    try:
        rows = number_rows(maps)
    except ValueError as exc:
        parser.exit(1, f"STOP: {exc}\n")
    if args.number_map.resolve() == args.output.resolve() or args.output.exists() or args.number_map.exists():
        parser.exit(1, "STOP: output paths must be distinct and new\n")
    with args.output.open("x", encoding="ascii", newline="\n") as stream:
        json.dump(maps, stream, sort_keys=True, indent=2)
        stream.write("\n")
    with args.number_map.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(rows)


if __name__ == "__main__":
    main()
