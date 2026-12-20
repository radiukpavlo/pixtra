"""Shared helpers for the manuscript QA scripts (standard library only).

Every check module exposes ``check(ctx) -> Result`` and a ``main()`` that builds
``ctx`` from the command line. ``ctx`` is an ``argparse.Namespace`` with
``article_dir``, ``build_dir`` and ``docs`` plus the options of the check;
``run_qa.py`` passes one namespace holding the union of all options.

Relative ``--article-dir`` and ``--build-dir`` values are resolved against the
repository root, which is found from this file's location, so the scripts can
be run from any working directory.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ARTICLE_DIR = "manuscript/journal/article"
DEFAULT_BUILD_DIR = "manuscript/journal/build/article"

# Environments whose content is not running text.
FLOAT_ENVS = ("figure", "table", "algorithm", "longtable")
MATH_ENVS = ("equation", "align", "gather", "multline", "eqnarray")
NON_TEXT_ENVS = FLOAT_ENVS + MATH_ENVS + ("tabular", "tabularx")

# MDPI back-matter commands; the running text of the article ends at the first one.
BACK_MATTER = (
    r"\supplementary{", r"\authorcontributions{", r"\funding{", r"\institutionalreview{",
    r"\informedconsent{", r"\dataavailability{", r"\acknowledgments{", r"\conflictsofinterest{",
    r"\abbreviations{", r"\appendixtitles{", r"\reftitle{", r"\bibliography{", r"\end{document}",
)
REF_COMMANDS = ("ref", "eqref", "autoref", "cref", "Cref", "pageref", "nameref")


@dataclass
class Result:
    """Outcome of one check: a PASS/FAIL flag, a one-line reason and detail lines."""

    name: str
    ok: bool
    summary: str
    details: list[str] = field(default_factory=list)

    def line(self) -> str:
        return f"{'PASS' if self.ok else 'FAIL'}  {self.name}: {self.summary}"


# ----------------------------------------------------------------------------- CLI


def base_parser(description: str, doc_default: str | None = "both") -> argparse.ArgumentParser:
    """Parser with the common --article-dir, --build-dir and (optionally) --doc options."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--article-dir", default=DEFAULT_ARTICLE_DIR,
                        help=f"folder with the .tex and .bib sources (default {DEFAULT_ARTICLE_DIR})")
    parser.add_argument("--build-dir", default=DEFAULT_BUILD_DIR,
                        help=f"folder with the .log, .aux, .blg files (default {DEFAULT_BUILD_DIR})")
    if doc_default is not None:
        parser.add_argument("--doc", choices=("main", "supply", "both"), default=doc_default,
                            help=f"document(s) to check (default {doc_default})")
    return parser


def resolve_paths(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve the folders against the repository root and expand --doc into a list."""
    for name in ("article_dir", "build_dir"):
        path = Path(getattr(args, name))
        setattr(args, name, path if path.is_absolute() else REPO_ROOT / path)
    doc = getattr(args, "doc", "main")
    args.docs = ["main", "supply"] if doc == "both" else [doc]
    return args


def run_cli(check, parser: argparse.ArgumentParser) -> None:
    """Parse the command line, run ``check`` and exit 0 on PASS, 1 on FAIL."""
    result = check(resolve_paths(parser.parse_args()))
    for detail in result.details:
        print(f"  {detail}")
    print(result.line())
    sys.exit(0 if result.ok else 1)


def opt(ctx: argparse.Namespace, name: str, default=None):
    """Option value from ``ctx``, or ``default`` when the option is not defined."""
    value = getattr(ctx, name, None)
    return default if value is None else value


# ----------------------------------------------------------------------------- files


def read_text(path: Path) -> str:
    """Read a source (UTF-8) or a TeX output file (Latin-1 fallback)."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def tex_path(ctx: argparse.Namespace, doc: str) -> Path:
    return ctx.article_dir / f"{doc}.tex"


def build_file(ctx: argparse.Namespace, doc: str, suffix: str) -> Path:
    return ctx.build_dir / f"{doc}{suffix}"


# ----------------------------------------------------------------------------- LaTeX text


def comment_start(line: str) -> int:
    """Index of the first unescaped % in a line, or -1."""
    for match in re.finditer("%", line):
        backslashes = len(line[:match.start()]) - len(line[:match.start()].rstrip("\\"))
        if backslashes % 2 == 0:
            return match.start()
    return -1


def strip_comments(text: str) -> str:
    """Remove % comments; keeps the line structure so line numbers stay valid."""
    lines = []
    for line in text.split("\n"):
        i = comment_start(line)
        lines.append(line if i < 0 else line[:i])
    return "\n".join(lines)


def comments(text: str) -> list[tuple[int, str]]:
    """(line number, comment text without the leading %) for every comment."""
    found = []
    for number, line in enumerate(text.split("\n"), 1):
        i = comment_start(line)
        if i >= 0:
            found.append((number, line[i + 1:]))
    return found


def braced(text: str, start: int) -> tuple[str, int]:
    """Content of the balanced {...} group opening at ``text[start]`` and the index after it."""
    assert text[start] == "{", text[start:start + 20]
    depth, i = 0, start
    while i < len(text):
        char = text[i]
        if char == "\\":
            i += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
        i += 1
    raise ValueError(f"unbalanced braces after offset {start}")


def command_args(text: str, name: str) -> list[tuple[int, str, int]]:
    """(start, argument, end) of every ``\\name[opt]{argument}`` in ``text``."""
    found = []
    for match in re.finditer(r"\\" + name + r"\*?\s*(?:\[[^\]]*\])?\s*\{", text):
        argument, end = braced(text, match.end() - 1)
        found.append((match.start(), argument, end))
    return found


def env_pattern(names) -> re.Pattern:
    """Pattern for whole environments; group 1 is the base name, group 2 the content."""
    alternatives = "|".join(names)
    return re.compile(r"\\begin\{(" + alternatives + r")\*?\}(.*?)\\end\{\1\*?\}", re.S)


def remove_envs(text: str, names=NON_TEXT_ENVS) -> str:
    """Replace whole environments by a blank so they no longer count as text."""
    return env_pattern(names).sub(" ", text)


def body_offset(text: str) -> int:
    """Offset just after \\begin{document} (0 if absent)."""
    i = text.find(r"\begin{document}")
    return 0 if i < 0 else i + len(r"\begin{document}")


def document_body(text: str) -> str:
    """Text between \\begin{document} and \\end{document}."""
    return text[body_offset(text):].split(r"\end{document}", 1)[0]


def running_body(text: str) -> str:
    """Document body up to the first back-matter command (the article's running text)."""
    body = document_body(text)
    cut = min((body.find(marker) for marker in BACK_MATTER if marker in body), default=len(body))
    return body[:cut]


def abstract(text: str) -> str:
    """Argument of \\abstract{...} (MDPI puts it in the preamble), or ''."""
    found = command_args(strip_comments(text), "abstract")
    return found[0][1] if found else ""


def section_text(text: str, title: str) -> str:
    """Running text of the first \\section whose title starts with ``title``, up to the next section."""
    body = running_body(strip_comments(text))
    match = re.search(r"\\section\*?\{" + re.escape(title), body)
    if not match:
        return ""
    rest = body[match.end():]
    nxt = re.search(r"\\section\*?\{", rest)
    return rest[:nxt.start()] if nxt else rest


def ref_targets(text: str) -> list[tuple[int, str]]:
    """(offset, label) of every \\ref-like reference, in text order; lists are split."""
    pattern = re.compile(r"\\(?:" + "|".join(REF_COMMANDS) + r")\*?\{([^}]*)\}")
    targets = []
    for match in pattern.finditer(text):
        for label in match.group(1).split(","):
            if label.strip():
                targets.append((match.start(), label.strip()))
    return targets


def count_words(text: str) -> int:
    """Word count of LaTeX running text: inline math counts as one word, commands and keys as none.

    Escaped characters and accents stay inside their word, so "M\\&Ms-1" is one word, as in a word processor.
    """
    text = re.sub(r"\\([&%#_])", r"\1", text)
    text = re.sub(r"\\['\"`^~=.]\{?([A-Za-z])\}?", r"\1", text)
    text = re.sub(r"(?<!\\)\$[^$]*\$", " X ", text)
    text = re.sub(r"\\(?:cite|ref|eqref|label|url|includegraphics|" + "|".join(REF_COMMANDS)
                  + r")\*?(?:\[[^\]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    text = re.sub(r"[{}~\\]", " ", text)
    return len([word for word in text.split() if re.search(r"[A-Za-z0-9]", word)])


def line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


# ----------------------------------------------------------------------------- TeX outputs


def aux_labels(aux_text: str) -> dict[str, dict[str, str]]:
    """Labels of a hyperref .aux: name -> number, page, title, anchor, kind (in file order)."""
    labels = {}
    for match in re.finditer(r"\\newlabel\{([^}]*)\}\{", aux_text):
        name = match.group(1)
        if name.endswith("@cref"):
            continue
        content, _ = braced(aux_text, match.end() - 1)
        groups, i = [], 0
        while i < len(content) and len(groups) < 4:
            if content[i] == "{":
                group, i = braced(content, i)
                groups.append(group)
            else:
                i += 1
        groups += [""] * (4 - len(groups))
        anchor = groups[3]
        labels[name] = {"number": groups[0], "page": groups[1], "title": groups[2],
                        "anchor": anchor, "kind": anchor.split(".", 1)[0]}
    return labels


def log_page_count(log_text: str) -> int | None:
    """Page count from 'Output written on X (N pages' in a TeX log (lines may wrap)."""
    match = re.search(r"Output written on .*?\((\d+) pages?", log_text.replace("\n", ""))
    return int(match.group(1)) if match else None
