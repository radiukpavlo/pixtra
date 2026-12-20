"""Round 1 two-case Figure 5 using the same admitted four-case record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace
import sys

RENDERER = "4093b9fa805e8487ad7232c34ad7229c700ee29e2405eb524bb8c1f54e8ed7f0"
STYLE = "29a63277457342e211844a55205a8522d578d1ad1cb41f84cd2491522589cfe4"
RULE = "7ef5dbc5546dd290fe025ee743fe0749ea151234754255b6ae95971d3b4723bd"
LICENCES = "6290b08ef74eed611f902ca02259e0fe19effb8b47ab00062c41775b0c2aa1f4"
SELECTION = "e8b7b4d085e2fa1b0123c48ac16c820cd354cfb5be9ec45c81eebb6dd0ff4a41"
PANELS = "9f4602e429dfc0782f504e897ef61af141b40abcbcc7aa893fa5326ddbe80826"
PDF_WIDTH_MM = 120.0


def pair(available, order, correct):
    yes = next((name for name in order if name in available and name in correct), None)
    no = next((name for name in order if name in available and name not in correct), None)
    if yes is None or no is None:
        raise ValueError("registered selection does not provide a valid pair")
    return yes, no


def render_board(base, inp, chosen):
    style = base.S
    left = (PDF_WIDTH_MM - base.CARD_W) / 2
    top = 1.0
    gap = 2.0
    legend_start = top + 2 * base.CARD_H + gap + 3.0
    height = legend_start + 11.8
    with style.style("pixtra-r1-two-case"):
        fig, cv = style.figure_mm(PDF_WIDTH_MM, height)
        for number, name in enumerate(chosen):
            base._case_card(fig, cv, left, top + number * (base.CARD_H + gap),
                            name, inp["panels"], inp["sel"]["cases"][name])
        base._legend(cv, 1.0, legend_start, [
            ("key", "diverging", base.HEAT_LABEL["grid"]),
            ("key", "positive", base.HEAT_LABEL["gradcam"]),
        ], PDF_WIDTH_MM - 1.0)
        base._legend(cv, 1.0, legend_start + 3, [
            ("swatch", base._swatch_pattern, "pattern regions"),
            ("swatch", lambda c, x, y: c.add_patch(base.Rectangle(
                (x, y - 1.0), 2.6, 2.0, fc=style.TINT, ec=style.GRID, lw=style.STROKE["thin"])),
             "not a rule attribute"),
            ("swatch", lambda c, x, y: c.add_patch(base.Rectangle(
                (x, y - 1.0), 2.6, 2.0, fc=style.WHITE, ec=base.AMBER, lw=style.STROKE["strong"])),
             "condition of the rule that fired"),
        ], PDF_WIDTH_MM - 1.0)
        abbr = [f"{a} {words}" for a, words in (base.PATTERN_ABBR[p] for p in base.AD.PATTERNS)]
        for i, items in enumerate((abbr[:2], abbr[2:])):
            base._legend(cv, 1.0, legend_start + 6 + 3 * i, [
                ("text", None, ("Features: " if i == 0 else "") + ", ".join(items)),
            ], PDF_WIDTH_MM - 1.0)
        return base._bytes(fig)


def escape_tex(text):
    subs = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&",
            "%": r"\%", "#": r"\#", "_": r"\_", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return re.sub(r"[\\{}$&%#_~^]", lambda m: subs[m[0]], text)


def run(args):
    import hashlib

    for file, expected in (("case_figure_render.py", RENDERER), ("pixtra_style.py", STYLE)):
        if hashlib.sha256((args.export / file).read_bytes()).hexdigest() != expected:
            raise ValueError("case renderer input differs")
    sys.path.insert(0, str(args.export))
    import case_figure_render as base

    if pair(("a", "b", "c"), ("c", "b", "a"), {"a", "c"}) != ("c", "b"):
        raise ValueError("synthetic selection order differs")
    inp = base.load_inputs(SimpleNamespace(rule=str(args.rule), table=str(args.table),
                                          selection=str(args.selection), panels=str(args.panels),
                                          expect_rule_sha256=RULE, expect_table_sha256=LICENCES,
                                          expect_selection_sha256=SELECTION))
    if inp["panels_sha"] != PANELS:
        raise ValueError("panel archive differs from the accepted pin")
    chosen = pair(inp["chosen"], base.CF.STRATA, base.AGREE)
    pdf, svg = render_board(base, inp, chosen)
    text = base.caption(inp).splitlines()
    captions = [next(line for line in text[1:] if line.startswith(f"({base.LETTER[name]}) ")) for name in chosen]

    args.out.mkdir()
    with (args.out / "fig_isic_cases_two_main.pdf").open("xb") as file:
        file.write(pdf)
    with (args.out / "fig_isic_cases_two_main.svg").open("xb") as file:
        file.write(svg)
    with (args.out / "fig_isic_cases_two_main_credits.tex").open("x", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(escape_tex(line) for line in captions) + "\n")
    doc = {"schema": "pixtra.r1.case_board_two/1", "selection_sha256": SELECTION, "panels_sha256": PANELS,
           "policy": "first correct and first incorrect available in the registered panel order",
           "width_mm": PDF_WIDTH_MM, "files": {
               path.name: hashlib.sha256(path.read_bytes()).hexdigest()
               for path in args.out.iterdir()
           }}
    with (args.out / "COMPLETE.json").open("x", encoding="ascii", newline="\n") as file:
        json.dump(doc, file, sort_keys=True, indent=2)
        file.write("\n")
    print("PH-11 two-case display OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("export", "rule", "table", "selection", "panels", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    try:
        run(p.parse_args())
    except Exception as error:
        print("PH-11 display STOP: " + type(error).__name__, file=sys.stderr)
        sys.exit(1)
