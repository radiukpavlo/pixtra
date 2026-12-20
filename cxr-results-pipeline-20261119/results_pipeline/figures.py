"""Pixel-free draft figures (proposals; Manuscript_2 accepts or declines them) and the deferred ISIC overlay stub.

* F-A ``fig_grid_minus_gap``: grid-minus-GAP contrasts with their 95 % intervals, CXR (rho, core AUROC) and ISIC
  (rho, out of fold), one row per backbone and quantity; a missing or NE value is written as text, never drawn.
* F-B ``fig_isic_seeds``: per-seed values of rho_ISIC (out of fold) per cell, with the seed-1 primary marked.
* Figure 3 (Manuscript_2 155500Z; lane 155206Z section 1), two files so that a one-study build still writes its
  own panel: ``fig_isic_rho`` (rho_ISIC per cell, out of fold primary, the full test split as the second marker)
  and ``fig_cxr_rho`` (the preliminary CXR geometry rho per cell, out of fold, c3agg ``h1_rho``); 95 % intervals;
  an NE (or missing) cell is a labelled gap, never drawn.
* ``fig_cxr_rulebook_card`` (Manuscript_2 175428Z section 3; integrator 210331Z): the primary cell's rulebook
  card, text only (rows from ``rulebook_card.card``).
* Figure 4 ``fig_attr_benchmark`` (plan 150434Z section 2.1; Manuscript_2 135854Z section 2): the attribution
  benchmark, (a) ISIC and (b) CXR, from the existing addition slots only.
* Figure 6a ``fig_cxr_grids`` (plan 150434Z section 2.2; PI FINAL 1655 item 16; D47): the primary cell's mean
  exact-grid and Grad-CAM 4x4 maps from AGGREGATE_GRIDS.json only, on an empty canvas.
* ``render_isic_overlay_panels``: deferred (rulings X8/D7); it refuses.

Figures 3, 4, 6a and 6b are drawn in the visual language of Figures 1 and 2 (``pixtra_style``, a byte-identical copy
of the revision lane's pixtra_style_20261124.py; FIGURES_DOSSIER_20261124.md sections 1.11, 2.1, 2.2 and 2.4; Claude
main 203215Z): Century Gothic at 6.24 pt or more, built at the printed size (no tight bounding box), the Figure 1-2
palette by role. Style only: the same slots and inputs, the same status words and every test-pinned string verbatim.
The draft figures F-A and F-B keep the earlier house style. Output is deterministic: a fixed SVG hash salt, no dates in
SVG or PDF metadata, ASCII text only (the Greek rho is drawn as an outline, never as text).
"""

from __future__ import annotations

import io
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from . import pixtra_style as S
from .common import PRIMARY_CELL, RefuseError
from .ledger import NOT_RUN, OK, Resolved
from .rulebook_card import (
    CARD_LABEL,
    CARD_NOTE,
    COLUMNS,
    DEFAULT_ANTECEDENT,
    DEFAULT_TIER,
    Card,
)

PALETTE = {"blue_main": "#0F4D92", "red_strong": "#B64342", "teal": "#42949E", "neutral": "#CFCECE",
           "grey_text": "#555555"}
RC = {"svg.hashsalt": "results_pipeline", "svg.fonttype": "none", "pdf.fonttype": 42, "axes.unicode_minus": False,
      "font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
      "axes.linewidth": 0.8, "legend.frameon": False, "path.simplify": False}


def _save(fig, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    svg, pdf = stem.with_suffix(".svg"), stem.with_suffix(".pdf")
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", metadata={"Date": None}, bbox_inches="tight", pad_inches=0.05)
    svg.write_bytes(buf.getvalue().replace(b"\r\n", b"\n"))      # the SVG writer uses os.linesep on Windows
    fig.savefig(pdf, format="pdf", metadata={"CreationDate": None, "ModDate": None}, bbox_inches="tight",
                pad_inches=0.05)
    plt.close(fig)
    return [svg, pdf]


# ------------------------------------------------------------------------------------------------ PIXTRA style
FIG3_MM = (67.9, 44.0)        # each Figure 3 subfloat: 0.49 x 138.6 mm wide, the present printed height (dossier 2.1)
FIG4_MM = (S.FULL_W_MM, 61.0)  # Figure 4, no taller than now (dossier 2.2)
FIG6A_W_MM = 70.2             # Figure 6a, 0.38 x 184.7 mm; the height follows the content (dossier 2.4, design 6A)
FIG6B_W_MM = 110.8            # Figure 6b, 0.60 x 184.7 mm; the height follows the number of rule lines
LINE_MM = S.SIZE["label"] * S.LINE_HEIGHT * S.PT_MM     # one 6.24 pt text line, about 2.64 mm
SYNTH_TEXT = "SYNTHETIC - not a result."
RHO = chr(0x3C1)              # drawn as an outline by S.rich, so the SVG stays ASCII (dossier 1.11 rule 7)
CELL_PARTS = {"cnxt_grid": ("ConvNeXt", "grid"), "cnxt_gap": ("ConvNeXt", "GAP"), "rn50_grid": ("ResNet", "grid"),
              "rn50_gap": ("ResNet", "GAP")}      # display names of main.tex:299 (dossier 1.11 rule 8)


def _display(cell: str) -> str:
    parts = CELL_PARTS.get(cell)
    if parts is None:
        return cell
    return f"{parts[0]} {parts[1]}" + (" (primary)" if cell == PRIMARY_CELL else "")


def _plain(cell: str) -> str:
    """Figure 3's display name without "(primary)", for the printed headers of 6a and 6b (PI look verdict,
    revision lane 211820Z; Claude main 212104Z: the data keys and CARD_NOTE stay unchanged)."""
    parts = CELL_PARTS.get(cell)
    return cell if parts is None else f"{parts[0]} {parts[1]}"


def _save_printed(fig, stem: Path) -> list[Path]:
    """As :func:`_save`, but at the printed size: no tight bounding box, so nothing is rescaled (dossier 1.11 rule 2)."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    svg, pdf = stem.with_suffix(".svg"), stem.with_suffix(".pdf")
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", metadata={"Date": None})
    svg.write_bytes(buf.getvalue().replace(b"\r\n", b"\n"))      # the SVG writer uses os.linesep on Windows
    fig.savefig(pdf, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return [svg, pdf]


def _text(cv, x: float, y: float, s: str, size: float | None = None, color: str = S.INK, weight: str = "normal",
          ha: str = "left"):
    """One line on the mm canvas, vertically centred on ``y``."""
    return cv.text(x, y, s, ha=ha, va="center_baseline", fontsize=size or S.SIZE["label"], fontweight=weight,
                   color=color, zorder=5)


def _wrap_units(units: list[str], width_mm: float, weight: str = "normal") -> list[str]:
    """Greedy lines of whole units (a word, or a phrase that must stay on one line, such as a status label), measured
    in Century Gothic at 6.24 pt. A unit wider than the line stands alone on its line."""
    lines: list[str] = []
    cur = ""
    for u in units:
        cand = f"{cur} {u}" if cur else u
        if cur and S.text_width_mm(cand, S.SIZE["label"], weight) > width_mm:
            lines.append(cur)
            cur = u
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def _math_label(cv, cx: float, y: float, runs: list[tuple[str, str]]) -> None:
    """An axis title centred on ``cx`` with its baseline at ``y``, drawn as outlines: flags "i" italic, "s" subscript
    (same size, baseline 0.7 mm lower, so nothing prints below 6.24 pt)."""
    widths = [S.text_width_mm(t, S.SIZE["label"]) / 1.02 for t, _fl in runs]
    x = cx - sum(widths) / 2
    first = len(cv.patches)
    for (t, fl), w in zip(runs, widths, strict=True):
        S.rich(cv, x, y + (0.7 if "s" in fl else 0.0), [(t, fl.replace("s", ""))], color=S.INK)
        x += w
    for p in cv.patches[first:]:        # S.rich leaves zorder 1, under a card body (zorder 2): lift the outlines
        p.set_zorder(5)


def fig_grid_minus_gap(rows: list[tuple[str, str, Resolved]], stem: Path, synthetic: bool) -> list[Path]:
    """``rows``: (group, label, resolved delta slot), drawn top to bottom."""
    with matplotlib.rc_context(RC):
        fig, ax = plt.subplots(figsize=(4.6, 0.38 * len(rows) + 0.9))
        ys = list(range(len(rows)))[::-1]
        for y, (group, label, r) in zip(ys, rows, strict=True):
            color = PALETTE["blue_main"] if group == "CXR" else PALETTE["teal"]
            if r.status == OK and r.point is not None:
                if r.lo is not None and r.hi is not None:
                    ax.plot([r.lo, r.hi], [y, y], color=color, linewidth=1.4, solid_capstyle="butt")
                ax.plot([r.point], [y], marker="o", markersize=4, color=color, linestyle="none")
            else:
                ax.text(0.0, y, f"  {r.status}", va="center", ha="left", fontsize=7, color=PALETTE["grey_text"])
        ax.axvline(0.0, color=PALETTE["neutral"], linewidth=0.8, zorder=0)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{g}: {lab}" for g, lab, _ in rows])
        ax.set_xlabel("Grid minus GAP (95% interval)")
        if synthetic:
            ax.set_title("SYNTHETIC - not a result", fontsize=8, color=PALETTE["red_strong"])
        return _save(fig, stem)


def fig_isic_seeds(series: dict[str, list[tuple[int, Resolved]]], stem: Path, synthetic: bool) -> list[Path]:
    """``series``: cell -> [(seed, resolved rho)], one column per cell."""
    with matplotlib.rc_context(RC):
        fig, ax = plt.subplots(figsize=(4.0, 2.4))
        cells = list(series)
        for x, cell in enumerate(cells):
            notes = []
            for seed, r in series[cell]:
                if r.status == OK and r.point is not None:
                    ax.plot([x], [r.point], marker="o" if seed == 1 else "s", markersize=5 if seed == 1 else 3.5,
                            color=PALETTE["blue_main"] if seed == 1 else PALETTE["teal"], linestyle="none")
                else:
                    # a producer status word (not run, evaluation failed, ...) or the ledger status (NE, MISSING)
                    notes.append(f"seed {seed}: {r.text if r.status == NOT_RUN and r.text else r.status}")
            if notes:                                 # review L1: one stacked label per cell, never overprinted
                ax.annotate("\n".join(notes), (x, 0.0), xycoords=("data", "axes fraction"),
                            fontsize=6, ha="center", va="bottom", color=PALETTE["grey_text"])
        ax.set_xticks(range(len(cells)))
        ax.set_xticklabels(cells)
        ax.set_xlim(-0.6, len(cells) - 0.4)
        ax.set_ylabel("rho_ISIC, out of fold")
        ax.plot([], [], marker="o", color=PALETTE["blue_main"], linestyle="none", label="seed 1 (primary)")
        ax.plot([], [], marker="s", color=PALETTE["teal"], linestyle="none", label="seeds 2-3 (sensitivity)")
        ax.legend(loc="best", fontsize=7)
        if synthetic:
            ax.set_title("SYNTHETIC - not a result", fontsize=8, color=PALETTE["red_strong"])
        return _save(fig, stem)


CXR_FIG_LABEL = "Preliminary, single seed, development-stage."
ISIC_FIG_LABEL = "Exploratory, not pre-registered."


def _split_legend(cv, x_right: float, yc: float, names: list[str]) -> None:
    """The Figure 3 fill key, right-aligned in the card header: filled marker = the first series, open = the second."""
    items = [(n, k == 0) for k, n in enumerate(names[:2])]
    widths = [2.4 + S.text_width_mm(n) for n, _f in items]
    x = x_right - sum(widths) - 2.4 * (len(items) - 1)
    for (name, filled), w in zip(items, widths, strict=True):
        cv.plot([x + 1.0], [yc], ls="none", marker="o", ms=4.2, mfc=S.INK2 if filled else S.WHITE,
                mec=S.WHITE if filled else S.INK2, mew=0.6 if filled else 0.9, zorder=5)
        _text(cv, x + 2.4, yc, name)
        x += w + 2.4


def _rho_forest(series: dict[str, list[tuple[str, Resolved]]], stem: Path, synthetic: bool, title: str, label: str,
                xlabel: list[tuple[str, str]]) -> list[Path]:
    """``series``: cell -> [(marker name, resolved rho)], one row per cell (top to bottom in the given order);
    several markers per cell are offset vertically. A value that is not OK is written as its status word in a neutral
    pill, never drawn. Dossier 2.1: one stage-2 card (the transition of Figure 1), the status label verbatim under the
    header, colour by readout and marker by backbone (pixtra_style.CELL_STYLE), filled = the first series (out of
    fold), open = the second (the test split), the zero line with its note, rho drawn as an outline."""
    names = list(dict.fromkeys(n for rows in series.values() for n, _ in rows))
    w, h = FIG3_MM
    with S.style(RC["svg.hashsalt"]):
        fig, cv = S.figure_mm(w, h)
        body = S.card(cv, 0.3, 0.3, w - 1.0, h - 1.0, 2, title)
        if len(names) > 1:
            _split_legend(cv, w - 0.7 - S.PAD, 0.3 + S.BAND / 2, names)
        y = body + 0.5
        for line in _wrap_units(([SYNTH_TEXT] if synthetic else []) + [label], w - 1.0 - 2 * S.PAD):
            _text(cv, 0.3 + S.PAD, y + LINE_MM / 2, line, color=S.INK2)
            y += LINE_MM
        ax_x0, ax_x1 = 0.3 + S.PAD + 17.0, w - 0.7 - S.PAD - 1.0
        ax_y0, ax_y1 = y + 1.6, h - 0.7 - 7.4             # tick labels and the axis title below the axes
        ax = S.axes_mm(fig, ax_x0, ax_y0, ax_x1 - ax_x0, ax_y1 - ax_y0)
        ys = list(range(len(series)))[::-1]
        for y_band in ys[1::2]:                               # zebra bands behind rows 2 and 4
            ax.axhspan(y_band - 0.5, y_band + 0.5, color=S.APPLY_WASH, lw=0, zorder=0)
        for y_row, (cell, rows) in zip(ys, series.items(), strict=True):
            _name, color, marker = S.CELL_STYLE.get(cell, (cell, S.INK2, "o"))
            notes = []
            for j, (name, r) in enumerate(rows):
                yy = y_row + (0.14 if len(rows) > 1 and j == 0 else -0.14 if len(rows) > 1 else 0.0)
                if r.status == OK and r.point is not None:
                    S.ci(ax, yy, r.lo, r.point, r.hi, color, marker, filled=names.index(name) == 0)
                else:
                    notes.append(f"{name}: {r.status}")
            if notes:                               # a labelled gap: the status word, never a drawn value
                S.not_estimable(ax, y_row, "; ".join(notes))
        S.zero_line(ax, "v", note="training mean")
        ax.set_yticks(ys)
        ax.set_yticklabels([_display(c).replace(" (", "\n(") for c in series])
        ax.set_ylim(-0.5, len(series) - 0.5)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="x", color=S.GRID, lw=S.STROKE["thin"])
        ax.set_axisbelow(True)
        _math_label(cv, (ax_x0 + ax_x1) / 2, h - 0.7 - 1.3, xlabel)
        return _save_printed(fig, stem)


def fig_isic_rho(series: dict[str, list[tuple[str, Resolved]]], stem: Path, synthetic: bool) -> list[Path]:
    """Figure 3 (a): per cell, isic-rho-oof-<cell> (out of fold) and isic-rho-test-<cell> (full test split)."""
    return _rho_forest(series, stem, synthetic, "ISIC 2017", ISIC_FIG_LABEL,
                       [(RHO, "i"), ("ISIC", "s"), (" (95% interval)", "")])


def fig_cxr_rho(series: dict[str, list[tuple[str, Resolved]]], stem: Path, synthetic: bool) -> list[Path]:
    """Figure 3 (b): per cell, geom-<cell> (out of fold), the c3agg h1_rho."""
    return _rho_forest(series, stem, synthetic, "Chest radiographs", CXR_FIG_LABEL,
                       [("Geometry ", ""), (RHO, "i"), (", out of fold (95% interval)", "")])


CARD_X = (0.0, 0.06, 0.52, 0.66, 0.81, 0.92)          # column left edges (axes fraction), rulebook_card.COLUMNS
CARD_WRAP = 52                                        # antecedent characters per line (wrapped at " AND ")


def _wrap_antecedent(text: str) -> list[str]:
    lines, cur = [], ""
    for i, part in enumerate(text.split(" AND ")):
        piece = part if i == 0 else "AND " + part
        if cur and len(cur) + 1 + len(piece) > CARD_WRAP:
            lines.append(cur)
            cur = piece
        else:
            cur = f"{cur} {piece}" if cur else piece
    lines.append(cur)
    return lines


CARD_FIGSIZE_W, CARD_AXES = 7.0, (0.02, 0.02, 0.96, 0.96)
CARD_FONTSIZE = 7


def card_length_counts(card: Card) -> dict[str, int]:
    """Card review 212425Z NIT-3, integrator 213545Z section 2 item 4 as amended (Claude main 213543Z l.19-20):
    counts only, never strings or positions; nothing is wrapped or refused. ``predicates_over_52_chars``: single
    antecedent predicates longer than CARD_WRAP characters (they cannot be wrapped at " AND "); and
    ``labels_over_consequent_column``: consequent labels whose rendered width (same font, size and axes as the card)
    passes the left edge of the Tier column. A count above 0 is reported to the integrator."""
    preds = sum(1 for row in card.rows for p in row[1].split(" AND ") if len(p) > CARD_WRAP)
    over = 0
    with matplotlib.rc_context(RC):
        fig = plt.figure(figsize=(CARD_FIGSIZE_W, 1.0))
        try:
            ax = fig.add_axes(CARD_AXES)
            renderer = fig.canvas.get_renderer()
            col_px = (CARD_X[3] - CARD_X[2]) * ax.get_window_extent(renderer).width
            for row in card.rows:
                t = ax.text(0.0, 0.5, row[2], fontsize=CARD_FONTSIZE, ha="left", va="center",
                            transform=ax.transAxes)
                over += int(float(t.get_window_extent(renderer).width) > col_px)   # a plain int (JSON summary)
                t.remove()
        finally:
            plt.close(fig)
    return {"predicates_over_52_chars": preds, "labels_over_consequent_column": over}


def _wrap_antecedent_mm(text: str, width_mm: float) -> list[str]:
    """As :func:`_wrap_antecedent` (breaks only at " AND ", each new line starting with "AND"), but by the printed
    width in Century Gothic at 6.24 pt instead of CARD_WRAP characters (dossier 2.4, the first height remedy)."""
    lines, cur = [], ""
    for i, part in enumerate(text.split(" AND ")):
        piece = part if i == 0 else "AND " + part
        cand = f"{cur} {piece}" if cur else piece
        if cur and S.text_width_mm(cand) > width_mm:
            lines.append(cur)
            cur = piece
        else:
            cur = cand
    lines.append(cur)
    return lines


def _tier_key(word: str) -> str | None:
    """The Figure 1 tier of a recorded tier word (the word itself is printed unchanged), or None (a neutral pill)."""
    if word == DEFAULT_TIER:
        return "default"
    key = word.strip().lower()
    return key if key in S.TIER else None


def _tier_badge_width(word: str) -> float:
    return 2.8 + S.text_width_mm(word) + 1.2 if _tier_key(word) else S.text_width_mm(word) + 2.4


def _tier_badge(cv, x: float, y: float, word: str) -> float:
    """A tier chip with its icon (pixtra_style.chip), or the word in a neutral pill when it names no Figure 1 tier."""
    key = _tier_key(word)
    if key is not None:
        return S.chip(cv, x, y, word, key)
    w = S.text_width_mm(word) + 2.4
    S.rounded(cv, x, y, w, 3.0, r=1.5, fc=S.WHITE, ec=S.INK2, lw=S.STROKE["box"], z=4)
    _text(cv, x + w / 2, y + 1.5, word, ha="center")
    return w


def fig_cxr_rulebook_card(card: Card, stem: Path, synthetic: bool) -> list[Path]:
    """The primary cell's rulebook card (rulebook_card.py; Manuscript_2 175428Z section 3): one row per rule in
    first-match order, then the footer. Text only; every cell is the printed text from the ledger, unchanged.
    Dossier 2.4 design 6A (b): a Figure 1 card-4 rule card (amber header with the rulebook icon, the label and note
    verbatim under it); per rule a rounded row with the rank in a disc, bold IF and THEN, the antecedent wrapped at
    " AND " by its printed width, the tier as a chip with its icon and the recorded word, coverage and fidelity
    right-aligned; the default row with the default fill and outline of Figure 1; the footer lines as TINT tiles."""
    w = FIG6B_W_MM
    with S.style(RC["svg.hashsalt"]):
        x0, x1 = 0.3 + S.PAD, w - 0.7 - S.PAD                       # the inner area of the card
        pre, _, post = CARD_NOTE.partition("{cell}")              # "Primary cell ConvNeXt grid;" stays one unit
        words = post.split(" ")
        sub = _wrap_units(([SYNTH_TEXT] if synthetic else []) + [CARD_LABEL] +
                          [pre + _plain(card.cell) + words[0]] + words[1:], x1 - x0)
        kw_w = max(S.text_width_mm(k, weight="bold") for k in ("IF", "THEN")) + 0.8
        then_w = S.text_width_mm("THEN", weight="bold") + 0.8
        cov_w = max([S.text_width_mm(COLUMNS[4], weight="bold")] + [S.text_width_mm(r[4]) for r in card.rows])
        fid_w = max([S.text_width_mm(COLUMNS[5], weight="bold")] + [S.text_width_mm(r[5]) for r in card.rows])
        tier_w = max([S.text_width_mm(COLUMNS[3], weight="bold")] + [_tier_badge_width(r[3]) for r in card.rows])
        fid_r = x1 - 0.8
        cov_r = fid_r - fid_w - 2.0
        tier_x = cov_r - cov_w - 2.0 - tier_w
        disc_cx = x0 + 0.8 + 1.5
        kw_x = x0 + 0.8 + 3.0 + 1.0
        a_x = kw_x + kw_w
        a_w = tier_x - 1.6 - a_x
        layout = []
        for row in card.rows:
            lines = _wrap_antecedent_mm(row[1], a_w)
            inline = S.text_width_mm(lines[-1]) + 1.6 + then_w + S.text_width_mm(row[2]) <= a_w
            row_h = max((len(lines) + (0 if inline else 1)) * LINE_MM, 3.0) + 0.9
            layout.append((row, row[1] == DEFAULT_ANTECEDENT, lines, inline, row_h))
        foot = [f"{label} (selection half): {text}" for label, text in card.footer]
        foot_w = [S.text_width_mm(t) + 2.4 for t in foot]
        one_line = sum(foot_w) + 1.6 * max(len(foot) - 1, 0) <= x1 - x0
        foot_h = (3.2 if foot else 0.0) if one_line else len(foot) * 3.2 + (len(foot) - 1) * 0.6
        h = (0.3 + S.BAND + 0.8 + len(sub) * LINE_MM + 0.8 + LINE_MM + 0.4 + sum(r[-1] for r in layout) +
             0.7 * max(len(layout) - 1, 0) + 1.2 + foot_h + 1.2 + 0.7)
        fig, cv = S.figure_mm(w, h)
        y = S.card(cv, 0.3, 0.3, w - 1.0, h - 1.0, 4, "Ordered rulebook", icon_name="rulebook") + 0.8
        for line in sub:
            _text(cv, x0, y + LINE_MM / 2, line, color=S.INK2)
            y += LINE_MM
        y += 0.8
        yc = y + LINE_MM / 2                                        # the headers of the right-hand columns
        _text(cv, tier_x, yc, COLUMNS[3], weight="bold", color=S.INK2)
        _text(cv, cov_r, yc, COLUMNS[4], weight="bold", color=S.INK2, ha="right")
        _text(cv, fid_r, yc, COLUMNS[5], weight="bold", color=S.INK2, ha="right")
        y += LINE_MM + 0.4
        for row, default, lines, inline, row_h in layout:          # first-match order, as recorded
            S.rounded(cv, x0, y, x1 - x0, row_h, r=S.RADIUS["row"], fc=S.DEFAULT_ROW_FILL if default else S.WHITE,
                      ec=S.TIER["default"] if default else S.INK2, lw=S.STROKE["thin"], z=4)
            c0 = y + 0.45 + LINE_MM / 2
            S.disc(cv, disc_cx, c0, row[0], S.INK2, d=3.0)
            if not default:
                _text(cv, kw_x, c0, "IF", weight="bold")
            for k, line in enumerate(lines):
                _text(cv, a_x, c0 + k * LINE_MM, line)
            if inline:
                tx, ty, cx = a_x + S.text_width_mm(lines[-1]) + 1.6, c0 + (len(lines) - 1) * LINE_MM, None
            else:
                tx, ty, cx = kw_x, c0 + len(lines) * LINE_MM, a_x
            _text(cv, tx, ty, "THEN", weight="bold")
            _text(cv, tx + then_w if cx is None else cx, ty, row[2])
            _tier_badge(cv, tier_x, c0 - 1.5, row[3])
            _text(cv, cov_r, c0, row[4], ha="right")
            _text(cv, fid_r, c0, row[5], ha="right")
            y += row_h + 0.7
        y += 1.2 - (0.7 if layout else 0.0)
        fx, fy = x0, y
        for t, tw in zip(foot, foot_w, strict=True):
            S.rounded(cv, fx, fy, tw, 3.2, r=S.RADIUS["card"], fc=S.TINT, z=4)
            _text(cv, fx + 1.2, fy + 1.6, t)
            fx, fy = (fx + tw + 1.6, fy) if one_line else (fx, fy + 3.2 + 0.6)
        return _save_printed(fig, stem)


POST_HOC_FIG_LABEL = "Exploratory, post hoc."
# dossier 2.2, the "highlight" scheme (Q3, the default until the PI answers): the exact attribution in teal, the four
# other methods in graded neutrals with distinct marker shapes (pixtra_style.METHOD_STYLE); (marker, size pt, CI pt)
ATTR_METHOD_STYLE = tuple((m, S.METHOD_STYLE[m][0], S.METHOD_STYLE[m][1])
                          for m in ("exact", "gradcam", "gradcampp", "ig", "occlusion"))
ATTR_MARK = {m: (S.METHOD_STYLE[m][2], 4.8 if m == "exact" else 3.6, 1.0 if m == "exact" else 0.8)
             for m, _l, _c in ATTR_METHOD_STYLE}
ATTR_MASS_HEAD = "Mass share"                      # supp_tables.ATTR_METRIC_HEADS (supp_tables.py:360)
TAB_LETTER_MM = 3.8                                # the panel letter at the top of a lane tab
AttrPanel = dict[str, list[tuple[str, str, Resolved]]]   # metric heading -> [(cell, method, resolved slot)]


def _lane(label: str) -> tuple[str, str]:
    """("(a) ISIC 2017") -> ("a", "ISIC 2017"): the panel letter and the study name of a Figure 4 row label."""
    m = re.fullmatch(r"\((\w)\)\s*(.+)", label)
    return (m[1], m[2]) if m else ("", label)


def _tab_lines(name: str, avail_mm: float) -> list[str]:
    """The rotated lane-tab text in bold: the first of capitals on one line, capitals on two lines (split at the space
    nearest the middle), the name as given on one line, then on two lines, whose longest line fits ``avail_mm``."""
    def split(text: str) -> list[str]:
        spaces = [i for i, ch in enumerate(text) if ch == " "]
        if not spaces:
            return [text]
        cut = min(spaces, key=lambda i: abs(i - len(text) / 2))
        return [text[:cut], text[cut + 1:]]
    options = [[name.upper()], split(name.upper()), [name], split(name)]
    for lines in options:
        if max(S.text_width_mm(t, weight="bold") for t in lines) <= avail_mm:
            return lines
    return options[-1]


def _lane_tab(cv, x: float, y: float, w: float, h: float, letter: str, lines: list[str]) -> None:
    """A Figure 1 lane tab (fig01_gen.py:288-290): INK fill, the panel letter on top, the study name rotated."""
    S.rounded(cv, x, y, w, h, r=S.RADIUS["card"], fc=S.INK, z=4)
    top = y + 0.4
    if letter:
        _text(cv, x + w / 2, top + 1.6, letter, size=S.SIZE["zone"], color=S.WHITE, weight="bold", ha="center")
        top += TAB_LETTER_MM
    cy = (top + y + h - 0.4) / 2
    for k, line in enumerate(lines):
        cv.text(x + w / 2 + (k - (len(lines) - 1) / 2) * LINE_MM, cy, line, rotation=90, ha="center", va="center",
                fontsize=S.SIZE["label"], fontweight="bold", color=S.WHITE, zorder=5)


def _attr_legend(cv, x: float, yc: float, draw: bool = True) -> float:
    """One legend line, exact first (dossier 2.2): marker and name per method. Returns its width (mm)."""
    x_start = x
    for m, name, color in ATTR_METHOD_STYLE:
        marker, ms, _lw = ATTR_MARK[m]
        if draw:
            cv.plot([x + 1.0], [yc], ls="none", marker=marker, ms=ms, mfc=color, mec=S.WHITE, mew=0.5, zorder=5)
            _text(cv, x + 2.4, yc, name)
        x += 2.4 + S.text_width_mm(name) + 3.0
    return x - x_start - 3.0


def _attr_panel(ax, items: list[tuple[str, str, Resolved]]) -> list[str]:
    """One metric panel: per cell, the five methods side by side (zebra bands per cell); a value that is not OK is
    its format word in a neutral pill (one pill per cell when every method of the cell has the same word)."""
    keys = [m for m, _l, _c in ATTR_METHOD_STYLE]
    step = len(keys) + 1
    cells = list(dict.fromkeys(c for c, _m, _r in items))
    for q in range(1, len(cells), 2):
        ax.axvspan(q * step - 1, (q + 1) * step - 1, color=S.APPLY_WASH, lw=0, zorder=0)
    gaps: dict[str, list[tuple[int, str]]] = {}
    for c, meth, r in items:
        k = keys.index(meth)
        x = cells.index(c) * step + k
        color = ATTR_METHOD_STYLE[k][2]
        marker, ms, lw = ATTR_MARK[meth]
        z = 5 if meth == "exact" else 3                            # the exact attribution on top
        if r.status == OK and r.point is not None:
            if r.lo is not None and r.hi is not None:
                ax.plot([x, x], [r.lo, r.hi], color=color, lw=lw, solid_capstyle="butt", zorder=z)
            ax.plot([x], [r.point], ls="none", marker=marker, ms=ms, mfc=color, mec=S.WHITE, mew=0.5, zorder=z + 1)
        else:   # the format word (NIT-1, review 143841Z: NE, "not run"); MISSING has none: its status
            gaps.setdefault(c, []).append((x, r.text if r.text is not None else str(r.status)))
    for c, gl in gaps.items():
        if len(gl) == len(keys) and len({wd for _x, wd in gl}) == 1:
            S.not_estimable(ax, cells.index(c) * step + (len(keys) - 1) / 2, gl[0][1], orient="v")
        else:
            for x, wd in gl:
                S.not_estimable(ax, x, wd, orient="v")
    ax.set_xlim(-1, len(cells) * step - 1)
    ax.set_xticks([])
    ax.yaxis.set_major_locator(MaxNLocator(3))
    return cells


def _cell_labels(ax, cells: list[str]) -> None:
    """Under the lowest row: the readout under each cell group, the backbone once under its run of groups."""
    step = len(ATTR_METHOD_STYLE) + 1
    mid = (len(ATTR_METHOD_STYLE) - 1) / 2
    pitch = S.SIZE["label"] * S.LINE_HEIGHT
    kw = {"xycoords": ("data", "axes fraction"), "textcoords": "offset points", "ha": "center", "va": "top",
          "fontsize": S.SIZE["label"], "color": S.INK}
    runs: list[list[int]] = []
    for q, c in enumerate(cells):
        bb, ro = CELL_PARTS.get(c, ("", c))
        ax.annotate(ro, (q * step + mid, 0.0), xytext=(0, -2.0), **kw)
        if bb and runs and CELL_PARTS.get(cells[runs[-1][-1]], ("", ""))[0] == bb:
            runs[-1].append(q)
        else:
            runs.append([q])
    for run in runs:
        bb = CELL_PARTS.get(cells[run[0]], ("", ""))[0]
        if bb:
            ax.annotate(bb, ((run[0] + run[-1]) * step / 2 + mid, 0.0), xytext=(0, -2.0 - pitch), **kw)


def fig_attr_benchmark(rows: list[tuple[str, AttrPanel | None]], stem: Path, synthetic: bool) -> list[Path]:
    """Figure 4 (Manuscript_2 135854Z section 2): one row of panels per study ((a) ISIC, (b) CXR), one panel per
    metric; per cell, the five methods side by side with their 95% intervals. Every point is an existing addition
    slot (``resolved``); a value that is not OK is written as its status word, never drawn. A study without its
    attribution release (None) is one labelled empty row. Dossier 2.2: lane tabs per study, the status labels
    verbatim (a pill and a note), TEAL_WASH column headers, the highlight scheme, cell names under the lowest row."""
    metrics = next((list(p) for _lab, p in rows if p is not None), [])
    n_m = max(len(metrics), 1)
    w, h = FIG4_MM
    with S.style(RC["svg.hashsalt"]):
        fig, cv = S.figure_mm(w, h)
        x, y = 0.3, 0.3
        if synthetic:
            _text(cv, x, y + 1.7, SYNTH_TEXT, weight="bold")
            x += S.text_width_mm(SYNTH_TEXT, weight="bold") + 1.6
        x += S.pill(cv, x, y, POST_HOC_FIG_LABEL, color=S.INK2) + 1.6
        note = "(b) " + CXR_FIG_LABEL
        _text(cv, x, y + 1.7, note, color=S.INK2)
        x += S.text_width_mm(note) + 4.4
        legend_w = _attr_legend(cv, 0.0, 0.0, draw=False)
        if x + legend_w > w - 0.3:                                  # no room beside the labels: its own line
            y += 3.4 + 0.6
        _attr_legend(cv, w - 0.3 - legend_w, y + 1.7)
        head_y = y + 3.4 + 1.0
        top = head_y + S.BAND + 0.8
        bottom, gap_r = 6.2, 1.6                                    # two lines of cell names; the gap between rows
        row_h = (h - 0.3 - bottom - top - gap_r * (len(rows) - 1)) / len(rows)
        lanes = [_lane(label) for label, _p in rows]
        avail = row_h - 0.8 - TAB_LETTER_MM
        tabs = [_tab_lines(name, avail) for _letter, name in lanes]
        tab_w = 4.0 + (LINE_MM if any(len(t) > 1 for t in tabs) else 0.0)
        x0, gap_p = 0.3 + tab_w + 1.2 + 3.0 + 6.0, 7.2             # tab, gap, y title, tick labels
        pw = (w - 0.3 - x0 - gap_p * (n_m - 1)) / n_m
        lefts = [x0 + j * (pw + gap_p) for j in range(n_m)]
        for j, metric in enumerate(metrics):
            S.rounded(cv, lefts[j], head_y, pw, S.BAND, fc=S.TEAL_WASH, z=1)
            tx = lefts[j] + 1.0
            if j == 0:                                              # the target icon of "Exact attribution"
                S.icon(cv, "target", tx + 1.6, head_y + S.BAND / 2, 3.2, S.TEAL_DARK, S.TEAL_WASH)
                tx += 4.2
            _text(cv, tx, head_y + S.BAND / 2, metric, size=S.SIZE["title"], color=S.TEAL_DARK, weight="bold")
        lowest: tuple[list[Any], list[str]] | None = None
        for i, ((label, panel), (letter, name), tab) in enumerate(zip(rows, lanes, tabs, strict=True)):
            ry = top + i * (row_h + gap_r)
            _lane_tab(cv, 0.3, ry, tab_w, row_h, letter, tab)
            if panel is None:
                _text(cv, lefts[0], ry + row_h / 2, f"{label}: no attribution release", color=S.INK2)
                continue
            axes, cells = [], []
            for j, metric in enumerate(metrics):
                ax = S.axes_mm(fig, lefts[j], ry, pw, row_h)
                cells = _attr_panel(ax, panel[metric])
                if j == 0 and metric == ATTR_MASS_HEAD:             # the mass target of the study
                    up = name.upper()
                    target = "on the lesion" if "ISIC" in up else "in the boxes" if "CHEST" in up or "CXR" in up else ""
                    if target:
                        ax.set_ylabel(target, color=S.INK2, labelpad=1.5)
                axes.append(ax)
            lowest = (axes, cells)
        if lowest is not None:
            for ax in lowest[0]:
                _cell_labels(ax, lowest[1])
        return _save_printed(fig, stem)


GRIDS_CELL = "cnxt_grid"                            # Figure 6a: the primary cell only (Manuscript_2 135854Z section 3)
GRIDS_PANELS = (("exact_grid", "Exact grid"), ("gradcam", "Grad-CAM"))
GRIDS_FIELD = "mean_normalised_positive_4x4"


def grids_matrices(grids_doc: Any) -> dict[str, list[list[float]] | None]:
    """The two mean 4x4 maps of ``GRIDS_CELL`` from the AGGREGATE_GRIDS.json document ONLY (s18_attrib_benchmark.py
    at fca2bc5 l.347-354: /cells/<cell>/{exact_grid,gradcam}/mean_normalised_positive_4x4, row 0 at the top; null when
    no map had positive mass). An NE cell or a null map gives None (printed NE); anything that is not a 4x4 of
    finite numbers refuses the build."""
    cell = grids_doc.get("cells", {}).get(GRIDS_CELL) if isinstance(grids_doc, dict) else None
    if not isinstance(cell, dict):
        raise RefuseError(f"fig_cxr_grids: AGGREGATE_GRIDS.json has no /cells/{GRIDS_CELL}")
    out: dict[str, list[list[float]] | None] = {}
    for key, _label in GRIDS_PANELS:
        if cell.get("status") == "NE":
            out[key] = None
            continue
        block = cell.get(key)
        if not isinstance(block, dict) or GRIDS_FIELD not in block:
            raise RefuseError(f"fig_cxr_grids: /cells/{GRIDS_CELL}/{key}/{GRIDS_FIELD} is missing")
        m = block[GRIDS_FIELD]
        if m is None:
            out[key] = None
            continue
        ok = (isinstance(m, list) and len(m) == 4 and all(isinstance(r, list) and len(r) == 4 for r in m) and
              all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for r in m for v in r))
        if not ok:
            raise RefuseError(f"fig_cxr_grids: /cells/{GRIDS_CELL}/{key}/{GRIDS_FIELD} is not a 4x4 of finite numbers")
        out[key] = [[float(v) for v in r] for r in m]
    return out


def fig_cxr_grids(matrices: dict[str, list[list[float]] | None], n: dict[str, Resolved], stem: Path,
                  synthetic: bool) -> list[Path]:
    """Figure 6a (plan 150434Z section 2.2; PI FINAL 1655 item 16; D47): the mean exact-grid and Grad-CAM 4x4 maps of
    the primary cell on an empty canvas, one shared colour scale and its bar; no image, identifier or per-image map.
    ``matrices`` comes from :func:`grids_matrices` only; ``n`` holds the reviewed grids-n slots per panel. A None map
    is the word NE in an empty panel, never drawn."""
    present = [m for m in matrices.values() if m is not None]
    vmax = max((max(max(r) for r in m) for m in present), default=1.0)
    vmax = vmax if vmax > 0 else 1.0
    # dossier 2.4 design 6A (a): two 4x4 canvases as Figure 2 panel 2 without an image (no radiograph, D47), framed
    # in TEAL (exact grid, PIXTRA's path) or INK2 (Grad-CAM, the comparator), a header chip each with "(n = N)"
    # verbatim, the positive half of the Figure 1-2 heat key on ONE shared scale, the notes as INK2 lines on top
    w, side, gap = FIG6A_W_MM, 27.0, 6.0
    with S.style(RC["svg.hashsalt"]):
        inner = w - 2 * S.PAD
        notes = (_wrap_units([POST_HOC_FIG_LABEL, CXR_FIG_LABEL], inner) +
                 _wrap_units(([SYNTH_TEXT] if synthetic else []) + [f"{_plain(GRIDS_CELL)}; 4x4 canvas cells,",
                                                                    "row 0 at the top"], inner))
        h = 0.6 + len(notes) * LINE_MM + 1.0 + 3.2 + 0.8 + side + 2.0 + 1.8 + 6.0 + 0.6
        fig, cv = S.figure_mm(w, h)
        y = 0.6
        for line in notes:
            _text(cv, S.PAD, y + LINE_MM / 2, line, color=S.INK2)
            y += LINE_MM
        y += 1.0
        x_left = (w - 2 * side - gap) / 2
        im = None
        for i, (key, label) in enumerate(GRIDS_PANELS):
            ax_x = x_left + i * (side + gap)
            edge = S.TEAL if key == "exact_grid" else S.INK2
            r = n[key]
            chip = f"{label} (n = {r.text if r.status == OK and r.text else r.status})"
            cw = S.text_width_mm(chip) + 2.4
            S.rounded(cv, ax_x + side / 2 - cw / 2, y, cw, 3.2, r=1.6, fc=S.WHITE, ec=edge, lw=S.STROKE["box"], z=4)
            _text(cv, ax_x + side / 2, y + 1.6, chip, ha="center")
            ax = S.axes_mm(fig, ax_x, y + 3.2 + 0.8, side, side)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(edge)
                sp.set_linewidth(S.STROKE["frame"])
            ax.set_xlim(0, 4)
            ax.set_ylim(4, 0)                                  # row 0 at the top, as the producer's rows_are
            m = matrices[key]
            if m is None:
                S.not_estimable(ax, 2, "NE")
                continue
            im = ax.imshow(m, cmap=S.CMAP_POSITIVE, vmin=0.0, vmax=vmax, origin="upper", extent=(0, 4, 4, 0),
                           interpolation="nearest")
            for k in (1, 2, 3):                                # the 4x4 canvas cell boundaries
                ax.axhline(k, color=S.WHITE, linewidth=S.STROKE["box"])
                ax.axvline(k, color=S.WHITE, linewidth=S.STROKE["box"])
        y += 3.2 + 0.8 + side + 2.0
        if im is not None:
            cax = S.axes_mm(fig, x_left, y, 2 * side + gap, 1.8)
            cb = fig.colorbar(im, cax=cax, orientation="horizontal")
            cb.outline.set_edgecolor(S.RULE)
            cb.outline.set_linewidth(S.STROKE["thin"])
            cb.set_label("Mean normalised positive attribution", color=S.INK2, labelpad=1.0)
            cb.ax.tick_params(length=1.5, width=S.STROKE["thin"])
        return _save_printed(fig, stem)


def render_isic_overlay_panels(*_args: object, **_kwargs: object) -> None:
    """The A.8 overlay panels (selected CC0/CC BY images x four cells, held-out maps, pattern regions).

    Deferred by rulings X8/D7 (134220Z): the ISIC lane proposes who produces the overlay inputs. This lane never
    reads per-image maps; until a ruling, this stub refuses."""
    raise NotImplementedError("ISIC overlay panels are deferred (integrator rulings X8/D7, 20261119-134220Z)")
