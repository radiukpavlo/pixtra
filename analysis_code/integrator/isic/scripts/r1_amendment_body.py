"""Format the dated baseline and Round 1 amendment rows for the supplement."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys
import unicodedata
from textwrap import shorten

BASE_SHA = "e7381b17a5043bb7b703992d426fdb16bdef05ddaa141dccaa992e6a9ae22078"
BODY = "supp_r1_amendment_log_rows.tex"
DATE = re.compile(r"^\|\s*\d{4}-\d\d-\d\d")
SEPARATOR = re.compile(r"\s+\|\s+")
WORD_STEMS = re.compile(r"revis|review|rebuttal|referee|resubmi", re.IGNORECASE)
WORDING = {
    "post hoc, requested in review.": "post hoc analysis.",
    "manuscript review": "manuscript preparation",
    "revision of": "update to",
    "revisions": "updates",
    "revision": "update",
    "revising": "updating",
    "revised": "updated",
    "revises": "updates",
    "revise": "update",
    "revisited": "reconsidered",
    "revisiting": "reconsidering",
    "revisits": "reconsiders",
    "revisit": "reconsider",
    "reviewed": "checked",
    "reviews": "checks",
    "reviewing": "checking",
    "review": "check",
}
WORD_PATTERN = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(re.escape(word) for word in WORDING) + r")(?![A-Za-z])",
    re.IGNORECASE,
)


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def take(path, base=False):
    original = path.read_text(encoding="utf-8")
    header = next(line for line in original.splitlines() if line.startswith("| Date"))
    keys = SEPARATOR.split(header.strip("| ").strip())
    for lineno, line in enumerate(original.splitlines(), 1):
        if not DATE.match(line):
            continue
        values = SEPARATOR.split(line.strip("| ").strip())
        record = dict(zip(keys, values, strict=True))
        day = next(value for key, value in record.items() if key.startswith("Date"))
        if base:
            section = record["Section or file"]
            change = record["Change"]
            scope = record["Unblinded partitions at the time"]
        else:
            section = record["Item"]
            change = next(v for k, v in record.items() if k == "Change and fixed boundary" or
                          k == "Change" or k.startswith("Scope") or k.startswith("Inputs") or
                          k in {"Execution", "Sources and method", "Split and fit scope"})
            scope = record.get("Previously unblinded scope", "Previously admitted Round 1 inputs for this item")
            if record["Post hoc"].casefold() != "yes" or record["Reason"].casefold() not in {
                "requested in review", "post hoc analysis"
            }:
                raise ValueError("Round 1 amendment lacks its dated post hoc reason")
            change = "Post hoc, requested in review. " + change
        yield lineno, day, section, change, scope


def readable(text, tex_escape, refusal):
    # Retain the pipeline's escaping and spell out symbols it cannot typeset.
    pieces = []
    for char in unicodedata.normalize("NFC", text):
        try:
            escaped = tex_escape(char)
        except refusal:
            translit = unicodedata.normalize("NFKD", char).encode("ascii", "ignore").decode("ascii")
            escaped = tex_escape(translit or ("[" + unicodedata.name(char, f"U+{ord(char):04X}").lower() + "]"))
        pieces.append(escaped)
    return "".join(pieces)


def manuscript_wording(text):
    def replace(match):
        original = match[0]
        updated = WORDING[original.casefold()]
        if original.isupper():
            return updated.upper()
        return updated.capitalize() if original[0].isupper() else updated

    output = WORD_PATTERN.sub(replace, text)
    if WORD_STEMS.search(output):
        raise ValueError("amendment wording contains an unmapped stem")
    return output


def render(args):
    sys.path.insert(0, str(args.pipeline))
    from results_pipeline.common import RefuseError
    from results_pipeline.supp_tables import _wrap_tokens, tex_escape

    source = args.protocol / "amendments.md"
    if sha(source) != BASE_SHA:
        raise ValueError("baseline amendment digest differs")
    candidates = [source, *sorted(args.protocol.glob("amendments_round1_*.md"),
                                  key=lambda path: (path.name != "amendments_round1_20261211.md", path.name))]
    rows = []
    for path in candidates:
        for lineno, day, section, change, scope in take(path, base=path == source):
            rows.append((day, section, change, scope, path, lineno))
    rows.sort(key=lambda row: row[0])
    if not rows:
        raise ValueError("no dated protocol rows")
    args.out.mkdir()
    with (args.out / BODY).open("x", encoding="ascii", newline="\n") as file:
        for day, section, change, scope, _, _ in rows:
            change = shorten(" ".join(f"{section}: {change}".replace("`", "").split()), width=340, placeholder=" ...")
            scope = shorten(" ".join(scope.replace("`", "").split()), width=180, placeholder=" ...")
            cells = [_wrap_tokens(readable(manuscript_wording(cell), tex_escape, RefuseError))
                     for cell in (day, change, scope)]
            cells[1] = re.sub(r"\\_(?!\\allowbreak\{\})", lambda match: match[0] + r"\allowbreak{}", cells[1])
            file.write(" & ".join(cells) + r" \\" + "\n")
    with (args.out / "amendment_provenance.json").open("x", encoding="ascii", newline="\n") as file:
        json.dump([{"source": path.name, "line": lineno, "sha256": sha(path)}
                   for _, _, _, _, path, lineno in rows], file, indent=2, sort_keys=True)
        file.write("\n")
    with (args.out / "COMPLETE.json").open("x", encoding="ascii", newline="\n") as file:
        doc = {"files": {name: sha(args.out / name) for name in (BODY, "amendment_provenance.json")},
               "n_rows": len(rows), "scope": "abridged change wording, one row per dated source amendment"}
        json.dump(doc, file, indent=2, sort_keys=True)
        file.write("\n")
    print(f"PH-11 amendment body OK: {len(rows)} dated rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("protocol", "pipeline", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    try:
        render(parser.parse_args())
    except Exception as exc:
        print("PH-11 amendment body STOP: " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
