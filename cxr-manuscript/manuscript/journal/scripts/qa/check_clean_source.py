"""Check that the .tex sources carry no traces of the writing process.

A submitted source is read by editors and typesetters, so neither its text nor
its % comments may contain:
  * provenance comments ("% src: ...") or placeholders (TODO, FIXME, TBD,
    XXX, MISSING:);
  * mentions of an owner, the PI or principal investigator, or of agents (contrast or therapeutic agents and
    "agent-based" are allowed), writing stages W1 to W9 or "writing pass",
    a blueprint, the knowledge_base, or house-style rule IDs such as LTX-2
    and CLM-3;
  * internal file names and paths: .csv, .json, .yaml/.yml, .parquet, .md,
    configs/, artifacts/ or "run:";
  * commented-out code, i.e. a comment that starts with a LaTeX command
    (%\\begin{tabular}, % \\includegraphics...) or contains \\begin{ or \\end{;
  * word or page budgets in comments ("at most 200 words", "word limit").
Banner comments in plain words are fine.

Usage:
    python manuscript/journal/scripts/qa/check_clean_source.py [--doc main|supply|both]
"""

from __future__ import annotations

import re

from qa_common import Result, base_parser, comment_start, read_text, run_cli, tex_path

RULE_PREFIXES = "ABB|ALG|BIB|BLD|CIT|CLM|CPE|CSE|EQ|FLT|GOV|LANG|LET|LTX|NUM|PRES|REV|SRC|STAT|XREF"
ALLOWED_AGENTS = r"(?<!contrast )(?<!imaging )(?<!therapeutic )(?<!chemical )(?<!chelating )(?<!biological )"
PATTERNS = {  # category -> pattern searched in both comments and text
    "placeholder": re.compile(r"\b(?:TODO|FIXME|TBD|XXX)\b|MISSING:"),
    "owner": re.compile(r"\bowners?\b|\bprincipal investigators?\b", re.I),
    "PI": re.compile(r"\bPIs?\b"),
    "agent": re.compile(ALLOWED_AGENTS + r"\b(?:sub-?)?agents?\b(?!-based)", re.I),
    "writing stage": re.compile(r"\bW[1-9]\b|\bwriting (?:stage|pass)(?:es)?\b", re.I),
    "blueprint": re.compile(r"\bblueprints?\b", re.I),
    "knowledge base": re.compile(r"knowledge\\?_base", re.I),
    "rule ID": re.compile(r"\b(?:" + RULE_PREFIXES + r")-\d+\b"),
    "internal file": re.compile(r"\.(?:csv|json|ya?ml|parquet|md)\b|\b(?:configs|artifacts)/|\brun:", re.I),
}
SOURCE_COMMENT = re.compile(r"^\s*src:", re.I)
COMMENTED_CODE = re.compile(r"^\s*\\[a-zA-Z@]|\\(?:begin|end)\{")
BUDGET_COMMENT = re.compile(r"\b(?:at most|at least|up to|max(?:imum)?|about)\s+[\d,]+\s+(?:words|pages)\b"
                            r"|\b(?:word|page) (?:budget|limit|count)s?\b", re.I)


def scan(text: str, name: str) -> list[str]:
    """One line per finding: file:line: [category] excerpt."""
    found = []
    for number, line in enumerate(text.split("\n"), 1):
        i = comment_start(line)
        code, comment = (line, "") if i < 0 else (line[:i], line[i + 1:])
        hits = [category for category, pattern in PATTERNS.items()
                if pattern.search(code) or pattern.search(comment)]
        if SOURCE_COMMENT.search(comment):
            hits.append("source comment")
        if COMMENTED_CODE.search(comment):
            hits.append("commented-out code")
        if BUDGET_COMMENT.search(comment):
            hits.append("word budget")
        found += [f"{name}:{number}: [{category}] {line.strip()[:110]}" for category in hits]
    return found


def check(ctx) -> Result:
    problems = []
    for doc in ctx.docs:
        path = tex_path(ctx, doc)
        problems += scan(read_text(path), path.name)
    summary = f"{len(problems)} finding(s)" if problems else "no process traces, internal files or commented-out code"
    return Result("clean source", not problems, summary, problems)


def main() -> None:
    run_cli(check, base_parser(__doc__.splitlines()[0]))


if __name__ == "__main__":
    main()
