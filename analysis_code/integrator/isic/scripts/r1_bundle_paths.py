"""Rewrite Round 1 source roots in a fresh manuscript packaging export."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import re
import sys

ROOTS = {"rpout": "rp", "caserel": "case", "selrel": "selection", "rOneOut": "round1"}
DOCS = {"main": {"rpout", "caserel", "rOneOut"}, "supply": set(ROOTS)}
DEFINITION = re.compile(r"^\\(newcommand|providecommand)\{\\(rpout|caserel|selrel|rOneOut)\}\{([^{}\r\n]*)\}[ \t]*(?=\r?$)", re.M)
WORKSTATION_BIND = r"\IfFileExists{r1/r1_values_bind.tex}{\input{r1/r1_values_bind.tex}}{}"
PACKAGE_BIND = r"\input{round1/values.tex}"
LOCAL = re.compile(r"(?i)(?:(?<![0-9A-Z])[A-Z]:[/\\]|(?:^|[\s{])\\\\[^\s\\]+\\[^\s\\]+|cxr-coordination(?:[/\\]|$)|r1/r1_values_bind\.tex)")


def rewrite(text: str, document: str) -> str:
    expected = DOCS[document]
    seen = [match[2] for match in DEFINITION.finditer(text)]
    if len(seen) != len(expected) or set(seen) != expected:
        raise ValueError("source root macros have changed")
    if text.count(WORKSTATION_BIND) != 1:
        raise ValueError("values bind include has changed")
    text = text.replace(WORKSTATION_BIND, PACKAGE_BIND, 1)
    text = DEFINITION.sub(lambda match: "\\newcommand{\\" + match[2] + "}{" + ROOTS[match[2]] + "}", text)
    lines = [line for line in text.splitlines(keepends=True)
             if not (line.lstrip().startswith("%") and "r1/r1_values_bind.tex" in line)]
    out = "".join(lines)
    # A double backslash is also a LaTeX line break. Only flag drive-qualified
    # roots, explicit coordination roots and the previous local include here.
    for line in out.splitlines():
        if LOCAL.search(line):
            raise ValueError("a workstation path remains in the package source")
    return out


def write(args):
    staged = {}
    for name in DOCS:
        data = (args.source / f"{name}.tex").read_bytes()
        if sha256(data).hexdigest() != getattr(args, name + "_sha256"):
            raise ValueError("source pin differs")
        staged[name] = rewrite(data.decode("utf-8"), name).encode("utf-8")
    args.out.mkdir()
    for name, data in staged.items():
        with (args.out / f"{name}.tex").open("xb") as file:
            file.write(data)
    print("Round 1 package source roots rewritten in the fresh export")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("source", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for name in DOCS:
        parser.add_argument("--" + name + "-sha256", required=True)
    try:
        write(parser.parse_args())
    except Exception as exc:
        print("Round 1 package source roots STOP: " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
