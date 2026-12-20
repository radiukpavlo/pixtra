"""Count the slots that still wait for the freeze records or for drafting.

Until the results freeze exists, every number in the LaTeX sources is written as
\\pending{<what it is and which frozen record it comes from>}, and prose that is
not written yet as [PLACEHOLDER: ...] (house style NUM-6). This check counts
both kinds in main.tex and supply.tex, outside comments, and the \\pending
fields of references.bib (an entry that waits for its volume or pages).

  * Draft mode (--draft): the counts are reported and the check passes, so the
    rest of the QA suite can run on a skeleton or a partial draft.
  * Final mode (default): any remaining slot fails the check. A submission
    build, and make_submission_bundle.py, need zero.

Usage:
    python manuscript/journal/scripts/qa/check_pending.py [--doc main|supply|both] [--draft]
"""

from __future__ import annotations

import re

from qa_common import Result, base_parser, line_of, read_text, run_cli, strip_comments, tex_path

PENDING = re.compile(r"\\pending\s*\{")
PLACEHOLDER = re.compile(r"\[PLACEHOLDER:")
DEFINITION = re.compile(r"\\(?:re)?newcommand\*?\{?\\pending\}?")


def slots(text: str) -> tuple[list[int], list[int]]:
    """Line numbers of the \\pending{} uses (the macro definition excluded) and of the [PLACEHOLDER: ...] slots."""
    src = strip_comments(text)
    defined = {m.start() for m in DEFINITION.finditer(src)}
    pending = [line_of(src, m.start()) for m in PENDING.finditer(src)
               if not any(0 <= m.start() - d < 40 for d in defined)]
    placeholders = [line_of(src, m.start()) for m in PLACEHOLDER.finditer(src)]
    return pending, placeholders


def check(ctx) -> Result:
    draft = bool(getattr(ctx, "draft", False))
    counts, details = [], []
    total = 0
    for doc in ctx.docs:
        pending, placeholders = slots(read_text(tex_path(ctx, doc)))
        total += len(pending) + len(placeholders)
        counts.append(f"{doc} {len(pending)} \\pending, {len(placeholders)} [PLACEHOLDER]")
        if not draft:  # one line per source line, with its count
            for kind, lines in (("\\pending number", pending), ("[PLACEHOLDER] text", placeholders)):
                for n in sorted(set(lines)):
                    count = lines.count(n)
                    details.append(f"{doc}.tex:{n}: {count} {kind}{'s' if count > 1 else ''}")
    bib = ctx.article_dir / "references.bib"
    if bib.is_file():
        pending, _ = slots(read_text(bib))
        total += len(pending)
        counts.append(f"references.bib {len(pending)} \\pending")
        if not draft:
            details += [f"references.bib:{n}: \\pending field" for n in sorted(set(pending))]
    mode = "draft mode, reported only" if draft else "final mode"
    summary = "; ".join(counts) + f" ({mode})"
    return Result("pending slots", draft or total == 0, summary, details)


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--draft", action="store_true", help="report the slots without failing")
    run_cli(check, parser)


if __name__ == "__main__":
    main()
