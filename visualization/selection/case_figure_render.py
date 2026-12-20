#!/usr/bin/env python3
"""Step P3 of the ISIC case figure (PI FINAL 1655 item 15; route (a); integrator 154000Z; PI FINAL 1741): on the PC,
the lane renders the outcome-stratified case figure and builds the case_figure release in the results pipeline's
layout. Two modes, each create-only:

``render`` (default): inputs, each equal to its pin before anything else is read: the rule record, the licence table
(validated against the rule), the P2 selection (bound to that rule and table) and the P2 panel npz (bound by the
selection's ``panels_sha256``; at most 4 rows, the selected ones). Every selected image must be exactly its
licence-table entry with an eligible licence. It writes into an EMPTY new release folder EXACTLY
``results/case_figure/fig_isic_cases.pdf``, ``results/case_figure/fig_isic_cases.svg`` and
``results/case_figure/CASE_FIGURE_RECORD.json``, and a LOCAL caption draft strictly under the records root
(``--caption-out``; no agent opens it). The release folder must be ``<evidence>/<stamp>_RESULTS_RELEASE_ISIC_case_figure``.
The figure is Design 5B of the figures dossier (evidence/revision_lane_20261122/FIGURES_DOSSIER_20261124.md section
2.3; Claude main 20261124-203215Z section 3, which lifts the earlier "panel letters only" rule): a 2 x 2 board of
case cards placed by label and out-of-fold prediction, so those words appear on the figure. The record (the pipeline's case_figure contract; integrator 161430Z, 161536Z,
161737Z) carries ``label`` "Exploratory, post hoc.", ``rule_record_sha256``, ``selection_record_sha256``, the flat
``fold_record_sha256`` and ``map_array_sha256``, both figure files (``outputs``, ``figure_sha256``), the dated
amendment row and the reviewed plan. Each panel has outcome, source, split, licence (SPDX), isic_id, attribution,
retrieved_utc, label, prediction and heldout_fold; each missing stratum is in ``empty_strata`` with its ruled
disposition, code and walked count (the record only).

``release``: after Claude main's check, writes ``RELEASE.json`` (pipeline schema ``results_pipeline.release/1``;
study isic2017, point case_figure, seed 1) into the folder, which must hold exactly the three files bound by the
record; ``--pass-note`` must read ``requests/<stamp>_<name>.md (sha256 <hex>)``.

``--figure a8`` (Supplement Figure S4; PI FINALs 20261120-1931, 20261122-1120 section 4 and 20261122-1130): the same
two modes for the frozen A.8 selection (pinned record, the P2 ``--a8`` selection and panel npz): every image of the
record in the ruled order, the held-out Grad-CAM of the four cells and the exact grid of the two grid cells, seed 1;
release folder ``<evidence>/<stamp>_RESULTS_RELEASE_ISIC_a8_figure`` with exactly
``results/a8_figure/fig_isic_selection.pdf``, ``.svg`` and ``A8_FIGURE_RECORD.json``; RELEASE.json point a8_figure.
Pre-specified, outcome-independent (plan A.8). In the revised supplement this is Figure S2, drawn TRANSPOSED (dossier
section 2.6): images as columns in diagnosis bands, maps as rows grouped by cell.

Both figures use the visual language of Figures 1 and 2 (``pixtra_style.py``, a byte-identical copy of
evidence/revision_lane_20261122/pixtra_style_20261124.py): Century Gothic at 6.24 pt or more, built at the printed
width (184.6 mm), no tight bounding box. A missing font file refuses the render (no silent fallback).

No agent views the figure; the output is words only. Exploratory, post hoc.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import re
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
if str(ISIC) not in sys.path:
    sys.path.insert(0, str(ISIC))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pixtra_style as S
from isic2017 import adapter as AD
from isic2017 import case_figure as CF
from isic2017.common import now_utc
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle

DIR = "results/case_figure"
PDF, SVG, RECORD = "fig_isic_cases.pdf", "fig_isic_cases.svg", "CASE_FIGURE_RECORD.json"
RECORD_SCHEMA = "isic2017.case_figure_record/3"
PANEL_KEYS = ("canvas", "lesion64", "pattern64", "gradcam16", "grid4", "features", "symbols")
LETTER = dict(zip(CF.STRATA, "abcd", strict=True))
OUTCOME_WORDS = {"TP": ("melanoma", "melanoma"), "FN": ("melanoma", "not melanoma"),
                 "FP": ("not melanoma", "melanoma"), "TN": ("not melanoma", "not melanoma")}
SPDX = {"CC-0": "CC0-1.0", "CC-BY": "CC-BY-4.0"}
NOTICE = "resized, padded to the square canvas, overlays added"
MAPS = {"A": "the stored held-out arrays gradcam_heldout.npy and grid_contrib_heldout.npy of each image's own "
             "outer-fold fit (PI FINAL 1741), verified through fit.fold_records"}
EMPTY_TEXT = {"empty": "no eligible CC0/CC BY image", "no_candidates": "no eligible CC0/CC BY image",
              "unreachable": "no usable licence answer before an eligible image"}     # integrator 161536Z MEDIUM-3
CC_BY_URL = "https://creativecommons.org/licenses/by/4.0/"
REPO = ISIC.parent
EVIDENCE_ROOT = "__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/evidence"
RECORDS_ROOT = "__PIXTRA_DRIVE_ROOT_82179DA17054__/isic2017-data/records"
COORDINATION_ROOT = "__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination"
RELEASE_NAME = re.compile(r"\d{8}-\d{6}Z_RESULTS_RELEASE_ISIC_case_figure")
PASS_NOTE = re.compile(r"requests/\d{8}-\d{6}Z_[A-Za-z0-9_.-]+\.md \(sha256 [0-9a-f]{64}\)")
# Figure S4 (``--figure a8``; PI FINALs 20261120-1931 and 20261122-1130): the frozen A.8 selection, four cells, seed 1
A8_DIR = "results/a8_figure"
A8_PDF, A8_SVG, A8_RECORD = "fig_isic_selection.pdf", "fig_isic_selection.svg", "A8_FIGURE_RECORD.json"
A8_RECORD_SCHEMA = "isic2017.a8_figure_record/1"
A8_RELEASE_NAME = re.compile(r"\d{8}-\d{6}Z_RESULTS_RELEASE_ISIC_a8_figure")
A8_LABEL = "Pre-specified, outcome-independent (plan A.8)."
A8_WORDS = {"melanoma": "melanoma", "seborrheic_keratosis": "seborrheic keratosis", "nevus": "nevus"}
A8_ROW_KEYS = ("canvas", "pattern64")


class RenderRefused(RuntimeError):
    """A pin, binding, licence or folder that does not hold: nothing is written."""


def _pinned(path: str, expect: str, what: str) -> bytes:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expect:
        raise RenderRefused(f"the {what} differs from its pin")
    return raw


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_inputs(a) -> dict:
    rule, rule_sha = CF.load_rule(a.rule, a.expect_rule_sha256)
    table = json.loads(_pinned(a.table, a.expect_table_sha256, "licence table"))
    by_id = CF.validate_table(table, rule, rule_sha)
    sel = json.loads(_pinned(a.selection, a.expect_selection_sha256, "selection"))
    if sel.get("schema") != CF.SELECTION_SCHEMA or sel.get("rule_sha256") != rule_sha or \
            sel.get("licence_table_sha256") != a.expect_table_sha256:
        raise RenderRefused("the selection is not bound to this rule and licence table")
    pdata = Path(a.panels).read_bytes()
    if _sha(pdata) != sel.get("panels_sha256"):
        raise RenderRefused("the panel file is not the one the selection binds")
    strata = sel.get("strata") or {}
    if set(strata) != set(CF.STRATA):
        raise RenderRefused("the selection does not have the four strata")
    chosen = [s for s in CF.STRATA if strata[s]["selected"] is not None]
    for s in chosen:
        e = strata[s]["selected"]
        t = by_id.get(e.get("isic_id"))
        if t is None or t["outcome"] != "eligible" or any(e[k] != t[k] for k in CF.SELECTED_KEYS):
            raise RenderRefused(f"stratum {s}: the selected image is not an eligible licence-table entry")
        if e["copyright_license"] not in SPDX:
            raise RenderRefused(f"stratum {s}: a licence outside CC-0 / CC-BY")
        if strata[s]["disposition"] != "selected" or s not in sel.get("cases", {}):
            raise RenderRefused(f"stratum {s}: inconsistent selection")
    with np.load(io.BytesIO(pdata), allow_pickle=False) as z:
        if set(z.files) != {f"{s}_{k}" for s in chosen for k in PANEL_KEYS}:
            raise RenderRefused("the panel file does not hold exactly the selected rows")
        panels = {k: z[k] for k in z.files}
    if sel.get("maps_source") not in MAPS:
        raise RenderRefused("the selection's maps source is not the ruled one (stored held-out arrays)")
    for key in ("fold_complete_receipts_sha256", "fold_records_sha256", "map_inputs_sha256"):
        if not sel.get(key):
            raise RenderRefused(f"the selection does not bind {key}")
    return {"rule_sha": rule_sha, "table_sha": a.expect_table_sha256, "sel": sel, "sel_sha": a.expect_selection_sha256,
            "panels_sha": sel["panels_sha256"], "panels": panels, "chosen": chosen}


# ------------------------------------------- the look of Figures 1 and 2 (pixtra_style; figures dossier 20261124)
PT, TITLE, LETTER_PT = S.SIZE["label"], S.SIZE["title"], S.SIZE["zone"]     # 6.24, 6.80, 7.37 pt (printed)
LINE = PT * S.LINE_HEIGHT * S.PT_MM                                        # baseline pitch of 6.24 pt text (mm)
GAP = 0.8                                                                  # mm between image tiles
VIOLET, VIOLET_TINT = S.STAGE[3]                  # decoded features and pattern regions (stage 3, Figures 1-2)
AMBER = S.STAGE[4][0]                             # the rulebook (stage 4)
PATTERN_CMAP = LinearSegmentedColormap.from_list("isic_pattern", [VIOLET_TINT, VIOLET])
LESION_CMAP = LinearSegmentedColormap.from_list("isic_lesion", [S.WHITE, S.INK2])
ALPHA = {"lesion": 0.55, "pattern": 0.45, "gradcam": 0.60, "grid": 0.62}   # grid: Figure 2's opacity over the image
HEAT_LABEL = {"grid": "exact grid, held out, per-image scale", "gradcam": "Grad-CAM, held out, per-image scale"}
MINUS = chr(0x2212)                # drawn as an outline by pixtra_style (the SVG text stays ASCII)


def _uint8(img: np.ndarray) -> np.ndarray:
    return img if img.dtype == np.uint8 else np.clip(img, 0, 255).astype(np.uint8)


def _fit(s: str, w: float, size: float = PT, weight: str = "normal") -> str:
    """Fixed words must fit their place at the printed size (the fit rule of fig01_gen.py); else nothing is
    written."""
    if S.text_width_mm(s, size, weight) > w:
        raise RenderRefused("a figure label does not fit its place")
    return s


def _wrap(s: str, w: float, size: float = PT, weight: str = "normal", max_lines: int = 2) -> list[str]:
    lines: list[str] = []
    for word in s.split(" "):
        _fit(word, w, size, weight)
        trial = f"{lines[-1]} {word}" if lines else word
        if lines and S.text_width_mm(trial, size, weight) <= w:
            lines[-1] = trial
        else:
            lines.append(word)
    if len(lines) > max_lines:
        raise RenderRefused("a figure label does not fit its place")
    return lines


def _stack(cv, x: float, y_last: float, lines: list[str], color: str = S.INK, weight: str = "normal",
           ha: str = "center", size: float = PT) -> None:
    """Lines whose LAST baseline is y_last (mm), stacked upwards."""
    for k, line in enumerate(reversed(lines)):
        cv.text(x, y_last - k * size * S.LINE_HEIGHT * S.PT_MM, line, ha=ha, va="baseline", fontsize=size,
                fontweight=weight, color=color)


def _tile(fig, x: float, y: float, s: float, img: np.ndarray, frame: str = S.RULE, lw: float = S.STROKE["box"]):
    """An image tile of s x s mm at (x, y) mm, image extent (0, w, h, 0), framed."""
    h, w = img.shape[:2]
    ax = S.axes_mm(fig, x, y, s, s)
    ax.imshow(img, interpolation="nearest", extent=(0, w, h, 0))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(frame)
        sp.set_linewidth(lw)
    return ax


def _layer(ax, img: np.ndarray, layer, cmap, alpha: float, clim=None) -> None:
    """A map over the image; each map keeps its own per-image scale, as before."""
    im = ax.imshow(layer, cmap=cmap, alpha=alpha, extent=(0, img.shape[1], img.shape[0], 0), interpolation="nearest")
    if clim is not None:
        im.set_clim(*clim)


def _outline(ax, img: np.ndarray, mask, color: str, halo: str | None, lw: float = 0.7) -> None:
    """The 0.5 contour of a mask, on the image's own coordinates (white line with a thin INK halo for the lesion)."""
    m = np.asarray(mask, dtype=float)
    if not (np.nanmin(m) < 0.5 < np.nanmax(m)):
        return
    h, w = img.shape[:2]
    xs = (np.arange(m.shape[1]) + 0.5) * w / m.shape[1]
    ys = (np.arange(m.shape[0]) + 0.5) * h / m.shape[0]
    cs = ax.contour(xs, ys, m, levels=[0.5], colors=[color], linewidths=lw)
    if halo:
        cs.set_path_effects([pe.Stroke(linewidth=lw + 0.6, foreground=halo), pe.Normal()])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)


def _exact_grid(ax, img: np.ndarray, g: np.ndarray) -> None:
    """The exact grid as Figure 2 panel 2: diverging heat key, symmetric per-image limits, white cell lines."""
    lim = float(np.nanmax(np.abs(g))) or 1.0
    _layer(ax, img, g, S.CMAP_DIVERGING, ALPHA["grid"], (-lim, lim))
    h, w = img.shape[:2]
    for k in range(1, g.shape[0]):
        ax.axhline(k * h / g.shape[0], color=S.WHITE, lw=S.STROKE["box"])
    for k in range(1, g.shape[1]):
        ax.axvline(k * w / g.shape[1], color=S.WHITE, lw=S.STROKE["box"])


def _pattern(ax, img: np.ndarray, pat: np.ndarray) -> None:
    p = pat.max(axis=0) if pat.ndim == 3 else pat
    _layer(ax, img, np.ma.masked_less_equal(p, 0), PATTERN_CMAP, ALPHA["pattern"])
    _outline(ax, img, (p > 0).astype(float), VIOLET, None, lw=0.5)


def _key_w(kind: str, label: str) -> float:
    """Width (mm) of pixtra_style.heat_key with this label."""
    sym = MINUS if kind == "diverging" else "0"
    n = 5 if kind == "diverging" else 3
    return (S.text_width_mm(sym) + S.text_width_mm("+")) / 1.02 + 0.6 + n * 2.2 + 0.6 + 1.6 + S.text_width_mm(label)


def _swatch_pattern(cv, x: float, yc: float) -> None:
    cv.add_patch(Rectangle((x, yc - 1.0), 2.6, 2.0, fc=VIOLET, alpha=ALPHA["pattern"], ec="none"))
    cv.add_patch(Rectangle((x, yc - 1.0), 2.6, 2.0, fc="none", ec=VIOLET, lw=0.5))


def _legend(cv, x: float, yc: float, items: list, right: float) -> None:
    """One legend line (Figure 1: marker and word pairs 4.4 mm apart); refuses when it is wider than the figure."""
    for kind, arg, label in items:
        if kind == "key":
            S.heat_key(cv, x, yc - 0.9, arg, label)
            x += _key_w(arg, label)
        elif kind == "text":
            cv.text(x, yc, label, ha="left", va="center_baseline", fontsize=PT, color=S.INK2)
            x += S.text_width_mm(label)
        else:
            arg(cv, x, yc)
            x += 3.6
            cv.text(x, yc, label, ha="left", va="center_baseline", fontsize=PT, color=S.INK2)
            x += S.text_width_mm(label)
        if x > right:
            raise RenderRefused("the legend does not fit the figure width")
        x += 4.4


def _bytes(fig) -> tuple[bytes, bytes]:
    pdf, svg = io.BytesIO(), io.BytesIO()
    fig.savefig(pdf, format="pdf", metadata={"CreationDate": None, "ModDate": None, "Producer": None})
    fig.savefig(svg, format="svg", metadata={"Date": None})
    plt.close(fig)
    return pdf.getvalue(), svg.getvalue()


# ------------------------------------------- Figure 5, Design 5B: the 2 x 2 case board (dossier section 2.3)
OUTCOME_TITLE = {"TP": "true positive (TP)", "FN": "false negative (FN)", "FP": "false positive (FP)",
                 "TN": "true negative (TN)"}
BOARD = {"TP": (0, 0), "FN": (0, 1), "FP": (1, 0), "TN": (1, 1)}      # (row = label, column = prediction)
AXIS_WORDS = (OUTCOME_WORDS["TP"][0], OUTCOME_WORDS["TN"][0])        # row 0 / column 0 = melanoma (one source)
AGREE = ("TP", "TN")                       # agreement cards: TEAL_WASH header; disagreement: APPLY_WASH, INK2 outline
BOARD_W, BOARD_H = S.FULL_W_MM, 114.0      # the present figure prints about 114.8 mm tall at this width
BOARD_LEFT = BOARD_TOP = 7.4               # axis titles "Label" (left) and "Out-of-fold prediction" (top)
GUT = 2.4
CARD_W, CARD_H = (BOARD_W - BOARD_LEFT - GUT - 0.4) / 2, 48.4
TILE, THUMB, TEAL_GAP, VIOLET_GAP = 17.0, 14.0, 9.6, 12.4     # the gaps hold "readout" and "cut-points," at 6.24 pt
CELL_W, CELL_H = 4.0, 2.9                  # one decoded-feature cell
PATTERN_ABBR = {"pigment_network": ("PN", "pigment network"), "negative_network": ("NN", "negative network"),
                "streaks": ("ST", "streaks"), "milia_like_cysts": ("MC", "milia-like cysts")}
MEASURE_WORD = {"present": "present", "area_in_lesion": "area", "centroid_x": "centroid x",
                "centroid_y": "centroid y", "peripheral_share": "periphery"}
# the consequent as its class word (PI look verdict, revision lane 20261124-211820Z; Claude main 211937Z s2 and
# 212617Z s2): read from OUTCOME_WORDS, the prediction word of TP (decision 1) and TN (decision 0); any other code is
# refused
CLASS_WORD = {1: OUTCOME_WORDS["TP"][1], 0: OUTCOME_WORDS["TN"][1]}


def _feature(name: str) -> tuple[str, str]:
    """A decoded feature is <pattern>_<measure> of the adapter registry (analysis.RULE_TARGETS); else refused."""
    for p in AD.PATTERNS:
        if name.startswith(p + "_") and name[len(p) + 1:] in AD.PATTERN_TARGET_SUFFIXES:
            return p, name[len(p) + 1:]
    raise RenderRefused("a decoded feature outside the pattern registry")


def _feature_words(name: str) -> str:
    p, m = _feature(name)
    return f"{PATTERN_ABBR[p][0]} {MEASURE_WORD[m]}"


def _card(cv, x: float, y: float, w: float, h: float, outline: str, tint: str, dashed: bool = False,
          body: str = S.WHITE) -> None:
    """A Figure 1 card: tinted header band over the body, 0.57 pt outline, 0.5 mm radius, soft shadow; dashed =
    nothing shown (an empty stratum)."""
    S.rounded(cv, x, y, w, h, fc=tint, shadow=not dashed, z=1)
    S.rounded(cv, x, y + S.BAND, w, h - S.BAND, fc=body, z=2)
    cv.add_patch(Rectangle((x, y + S.BAND), w, 2 * S.RADIUS["card"], fc=body, ec="none", zorder=2))
    S.rounded(cv, x, y, w, h, fc="none", ec=outline, lw=S.STROKE["box"], ls=S.DASH if dashed else "-", z=3)
    cv.plot([x, x + w], [y + S.BAND, y + S.BAND], color=outline, lw=S.STROKE["thin"], zorder=3,
            solid_capstyle="butt")


def _card_title(cv, x: float, y: float, s: str) -> None:
    S.panel_label(cv, x + 0.4, y + 0.4, LETTER[s])
    cv.text(x + 5.0, y + S.BAND / 2, _fit(OUTCOME_TITLE[s], CARD_W - 6.0, TITLE, "bold"), ha="left",
            va="center_baseline", fontsize=TITLE, fontweight="bold", color=S.INK, zorder=4)


def _flow(cv, x: float, y: float, w: float, tokens: list[tuple[str, bool]], y_max: float) -> float:
    """The rule as words (bold IF / AND / THEN), wrapped at w mm from baseline y; returns the next baseline.
    Refuses when a term is wider than the card or the text runs past y_max (nothing is written)."""
    space = S.text_width_mm("a a") - S.text_width_mm("aa")
    lines: list[list[tuple[str, bool, float]]] = []
    used = 0.0
    for t, bold in tokens:
        tw = S.text_width_mm(t, PT, "bold" if bold else "normal")
        if tw > w:
            raise RenderRefused("a rule term does not fit its card")
        if lines and used + space + tw <= w:
            lines[-1].append((t, bold, tw))
            used += space + tw
        else:
            lines.append([(t, bold, tw)])
            used = tw
    for line in lines:
        if y > y_max:
            raise RenderRefused("the rule does not fit its card")
        xx = x
        for t, bold, tw in line:
            cv.text(xx, y, t, ha="left", va="baseline", fontsize=PT, fontweight="bold" if bold else "normal",
                    color=S.INK, zorder=4)
            xx += tw + space
        y += LINE
    return y


def _rule_block(cv, x: float, y: float, w: float, y_max: float, names: list, syms: list, fired: dict) -> None:
    """Decoded features as a pattern x measure grid of their codes (amber outline: a condition of the rule that
    fired; tint: not a rule attribute), then the rule that fired and its gate tier as recorded."""
    codes = {_feature(n): int(v) for n, v in zip(names, syms, strict=False)}
    cond = {_feature(c["attribute"]) for c in fired["antecedents"]}
    yb = y + 0.8 * LINE
    cv.text(x, yb, "decoded features", ha="left", va="baseline", fontsize=PT, fontweight="bold", color=VIOLET,
            zorder=4)
    label_w = w - len(AD.PATTERNS) * CELL_W
    x0 = x + label_w
    yb += LINE
    for j, p in enumerate(AD.PATTERNS):
        cv.text(x0 + (j + 0.5) * CELL_W, yb, _fit(PATTERN_ABBR[p][0], CELL_W), ha="center", va="baseline",
                fontsize=PT, fontweight="bold", color=S.INK2, zorder=4)
    yc = yb + 0.8
    for i, m in enumerate(AD.PATTERN_TARGET_SUFFIXES):
        ry = yc + i * CELL_H
        cv.text(x, ry + CELL_H / 2, _fit(MEASURE_WORD[m], label_w - 0.6), ha="left", va="center_baseline",
                fontsize=PT, color=S.INK, zorder=4)
        for j, p in enumerate(AD.PATTERNS):
            cx = x0 + j * CELL_W
            have = (p, m) in codes
            cv.add_patch(Rectangle((cx, ry), CELL_W, CELL_H, fc=S.WHITE if have else S.TINT, ec=S.GRID,
                                   lw=S.STROKE["thin"], zorder=3))
            if have:
                cv.text(cx + CELL_W / 2, ry + CELL_H / 2, str(codes[(p, m)]), ha="center", va="center_baseline",
                        fontsize=PT, color=S.INK, zorder=4)
            if (p, m) in cond:
                cv.add_patch(Rectangle((cx + 0.25, ry + 0.25), CELL_W - 0.5, CELL_H - 0.5, fc="none", ec=AMBER,
                                       lw=S.STROKE["strong"], zorder=5))
    yb = yc + len(AD.PATTERN_TARGET_SUFFIXES) * CELL_H + 0.8 + 0.8 * LINE
    cv.text(x, yb, "rule that fired", ha="left", va="baseline", fontsize=PT, fontweight="bold", color=AMBER, zorder=4)
    tokens = [(f"{fired['rule']}:", False)]
    for k, c in enumerate(fired["antecedents"]):
        tokens += [("IF" if k == 0 else "AND", True), (f"{_feature_words(c['attribute'])} = {c['symbol']}", False)]
    if not fired["antecedents"]:
        tokens.append(("(default rule)", False))
    if int(fired["consequent"]) not in CLASS_WORD:
        raise RenderRefused("a rule consequent outside the binary melanoma decision")
    tokens += [("THEN", True), (CLASS_WORD[int(fired["consequent"])], False)]
    yb = _flow(cv, x, yb + LINE, w, tokens, y_max)
    tier, word = str(fired["gate_tier"]).lower(), str(fired["gate_tier"])
    lead = S.text_width_mm("gate tier") + 1.0
    chip_w = (2.8 + S.text_width_mm(word) + 1.2) if tier in S.TIER else (S.text_width_mm(word, PT, "bold") + 3.0)
    cx, top = x + lead, yb - 0.8 * LINE - 0.3
    cv.text(x, top + 1.5, "gate tier", ha="left", va="center_baseline", fontsize=PT, color=S.INK2, zorder=4)
    if lead + chip_w > w:                  # the chip goes on its own line under "gate tier"
        cx, top = x, top + LINE + 0.6
    if top + 3.0 > y_max + 1.0 or chip_w > w:
        raise RenderRefused("the gate tier does not fit its card")
    if tier in S.TIER:
        S.chip(cv, cx, top, word, tier)
    else:
        S.pill(cv, cx, top, word, color=S.INK2, h=3.0)


def _case_card(fig, cv, x: float, y: float, s: str, P: dict, case: dict) -> None:
    agree = s in AGREE
    _card(cv, x, y, CARD_W, CARD_H, S.TEAL_DARK if agree else S.INK2, S.TEAL_WASH if agree else S.APPLY_WASH)
    _card_title(cv, x, y, s)
    img = _uint8(P[f"{s}_canvas"])
    x1 = x + S.PAD
    x2 = x1 + TILE + TEAL_GAP
    xr = x2 + TILE + VIOLET_GAP
    yt = y + S.BAND + 3.4
    for xx, word in ((x1, "image"), (x2, "exact grid")):
        cv.text(xx + TILE / 2, yt - 0.8, _fit(word, TILE), ha="center", va="baseline", fontsize=PT, color=S.INK)
    _outline(_tile(fig, x1, yt, TILE, img), img, P[f"{s}_lesion64"], S.WHITE, S.INK)
    _exact_grid(_tile(fig, x2, yt, TILE, img, S.TEAL, S.STROKE["frame"]), img, P[f"{s}_grid4"])
    ym = yt + 0.62 * TILE                  # Figure 2's arrows: 0.85 pt, the colour of the next step, label above
    S.arrow(cv, (x1 + TILE + 0.6, ym), (x2 - 0.6, ym), color=S.TEAL, lw=S.STROKE["frame"])
    _stack(cv, x1 + TILE + TEAL_GAP / 2, ym - 1.0, [_fit(t, TEAL_GAP - 0.4) for t in ("grid", "readout")], S.TEAL)
    S.arrow(cv, (x2 + TILE + 0.6, ym), (xr - 0.6, ym), color=VIOLET, lw=S.STROKE["frame"])
    _stack(cv, x2 + TILE + VIOLET_GAP / 2, ym - 1.0,
           [_fit(t, VIOLET_GAP - 0.4) for t in ("transition,", "cut-points,", "rulebook")], VIOLET)
    yth = yt + TILE + 1.0 + 2 * LINE
    step = THUMB + (2 * TILE + TEAL_GAP - 3 * THUMB) / 2
    for k, word in enumerate(("lesion mask", "pattern regions", "Grad-CAM")):
        _stack(cv, x1 + k * step + THUMB / 2, yth - 0.8, _wrap(word, THUMB), S.INK)
    ax = _tile(fig, x1, yth, THUMB, img)
    _layer(ax, img, np.ma.masked_less_equal(P[f"{s}_lesion64"], 0), LESION_CMAP, ALPHA["lesion"])
    _outline(ax, img, P[f"{s}_lesion64"], S.WHITE, S.INK)
    _pattern(_tile(fig, x1 + step, yth, THUMB, img), img, P[f"{s}_pattern64"])
    _layer(_tile(fig, x1 + 2 * step, yth, THUMB, img), img, P[f"{s}_gradcam16"], S.CMAP_POSITIVE, ALPHA["gradcam"])
    _rule_block(cv, xr, y + S.BAND + 0.8, x + CARD_W - S.PAD - xr, y + CARD_H - S.PAD - 0.6,
                case.get("symbol_attributes", []), P[f"{s}_symbols"].tolist(), case["fired"])


def _empty_card(cv, x: float, y: float, s: str, disposition: str) -> None:
    """An empty stratum keeps its place: a dashed card with its letter, its outcome and the ruled sentence."""
    _card(cv, x, y, CARD_W, CARD_H, S.INK2, S.APPLY_WASH, dashed=True, body=S.APPLY_WASH)
    _card_title(cv, x, y, s)
    text = f"No {s} panel: {EMPTY_TEXT[disposition]} under the declared rule; nothing is substituted."
    lines = _wrap(text, CARD_W - 4 * S.PAD, max_lines=3)
    _stack(cv, x + CARD_W / 2, y + S.BAND + (CARD_H - S.BAND) / 2 + 0.8 + (len(lines) - 1) * LINE / 2, lines,
           S.INK2)


def render(inp: dict) -> tuple[bytes, bytes]:
    """Figure 5 as (pdf bytes, svg bytes); deterministic (no dates, fixed SVG hash salt). Design 5B (dossier section
    2.3): a 2 x 2 board of case cards placed by label (rows) and out-of-fold prediction (columns), TP (a) top left,
    FN (b) top right, FP (c) bottom left, TN (d) bottom right. Each card follows Figure 2 for one image: the image
    with its lesion outline, the held-out exact grid (teal arrow "grid readout"), then the violet arrow to the
    decoded features and the rule that fired with its gate tier; under them the lesion mask, the pattern regions and
    the held-out Grad-CAM. Every map keeps its per-image scale. An empty stratum keeps its place with the ruled
    sentence. Built at the printed width, 184.6 x 114.0 mm."""
    chosen, P, sel = inp["chosen"], inp["panels"], inp["sel"]
    with S.style("isic2017-case-figure"):
        fig, cv = S.figure_mm(BOARD_W, BOARD_H)
        span_w, span_h = 2 * CARD_W + GUT, 2 * CARD_H + GUT
        cv.text(BOARD_LEFT + span_w / 2, 2.9, _fit("Out-of-fold prediction", span_w, TITLE, "bold"), ha="center",
                va="baseline", fontsize=TITLE, fontweight="bold", color=S.INK)
        cv.text(2.0, BOARD_TOP + span_h / 2, _fit("Label", span_h, TITLE, "bold"), ha="center", va="center",
                rotation=90, fontsize=TITLE, fontweight="bold", color=S.INK)
        for k, word in enumerate(AXIS_WORDS):
            cv.text(BOARD_LEFT + k * (CARD_W + GUT) + CARD_W / 2, 6.3, _fit(word, CARD_W), ha="center",
                    va="baseline", fontsize=PT, color=S.INK)
            cv.text(5.4, BOARD_TOP + k * (CARD_H + GUT) + CARD_H / 2, _fit(word, CARD_H), ha="center", va="center",
                    rotation=90, fontsize=PT, color=S.INK)
        for s in CF.STRATA:
            r, c = BOARD[s]
            x, y = BOARD_LEFT + c * (CARD_W + GUT), BOARD_TOP + r * (CARD_H + GUT)
            if s in chosen:
                _case_card(fig, cv, x, y, s, P, sel["cases"][s])
            else:
                _empty_card(cv, x, y, s, sel["strata"][s]["disposition"])
        y0 = BOARD_TOP + span_h + 1.0 + 1.4
        _legend(cv, BOARD_LEFT, y0, [("key", "diverging", HEAT_LABEL["grid"]),
                                     ("key", "positive", HEAT_LABEL["gradcam"]),
                                     ("swatch", _swatch_pattern, "pattern regions")], BOARD_W - 0.4)
        abbr = ", ".join(f"{a} {words}" for a, words in (PATTERN_ABBR[p] for p in AD.PATTERNS))
        _legend(cv, BOARD_LEFT, y0 + 2.9, [
            ("text", None, f"Features: {abbr}"),
            ("swatch", lambda c, x, yc: c.add_patch(Rectangle((x, yc - 1.0), 2.6, 2.0, fc=S.TINT, ec=S.GRID,
                                                              lw=S.STROKE["thin"])), "not a rule attribute"),
            ("swatch", lambda c, x, yc: c.add_patch(Rectangle((x, yc - 1.0), 2.6, 2.0, fc=S.WHITE, ec=AMBER,
                                                              lw=S.STROKE["strong"])),
             "condition of the rule that fired")], BOARD_W - 0.4)
        return _bytes(fig)


def _credit(e: dict) -> str:
    """The per-image credit (Q2 verified, integrator 160426Z): CC BY 4.0 with its link and the modification notice;
    CC0 needs no licence credit (an empty attribution in the record)."""
    if e["copyright_license"] == "CC-BY":
        return f"{e['attribution']}, CC BY 4.0 ({CC_BY_URL}); {NOTICE}"
    return ""


def caption(inp: dict) -> str:
    """The LOCAL caption draft, records folder only (integrator 161634Z/161737Z: no agent opens, quotes or
    summarises it; the manuscript caption is built by the results pipeline from the record)."""
    sel, lines = inp["sel"], []
    lines.append("Exploratory, post hoc. Outcome-stratified ISIC 2017 training cases, cnxt_grid (ConvNeXt-T, 4x4 "
                 "grid head), seed 1; each image decided and mapped by the outer-fold fit in which it was held out. "
                 "Columns: image; lesion mask; superpixel-derived pattern regions; Grad-CAM; exact grid attribution; "
                 "decoded features (rulebook symbols); the rule that fired, with its gate tier.")
    for s in inp["chosen"]:
        truth, pred = OUTCOME_WORDS[s]
        e = sel["strata"][s]["selected"]
        lines.append(f"({LETTER[s]}) {s}: label {truth}, out-of-fold prediction {pred}, held-out fold "
                     f"{sel['cases'][s]['fold']}. Image: ISIC Archive {e['isic_id']}, {_credit(e) or 'CC0'}.")
    for s in CF.STRATA:
        if s not in inp["chosen"]:
            lines.append(f"No {s} panel: {EMPTY_TEXT[sel['strata'][s]['disposition']]} under the declared rule; "
                         "nothing is substituted.")
    return "\n".join(lines) + "\n"


def _flat(sel: dict) -> tuple[dict, dict]:
    """MEDIUM-1 (integrator 161430Z): the pipeline's flat maps of every fold record and map array the P2 job read."""
    folds = sorted(sel["fold_records_sha256"])
    if len(sel["fold_complete_receipts_sha256"]) != len(folds):
        raise RenderRefused("the fold receipts and the fold records do not cover the same folds")
    fr = {}
    for k, f in enumerate(folds):
        fr[f"{f}/decision_record.json"] = sel["fold_records_sha256"][f]["decision_record_sha256"]
        fr[f"{f}/rulebook.json"] = sel["fold_records_sha256"][f]["rulebook_sha256"]
        fr[f"{f}/complete_receipt"] = sel["fold_complete_receipts_sha256"][k]
    ma = {f"{f}/{name}": h for f in sorted(sel["map_inputs_sha256"])
          for name, h in sorted(sel["map_inputs_sha256"][f].items())}
    return fr, ma


def record(inp: dict, pdf: bytes, svg: bytes, amendment_row: str, plan: str) -> dict:
    sel = inp["sel"]
    panels = []
    for s in inp["chosen"]:
        e = sel["strata"][s]["selected"]
        truth, pred = OUTCOME_WORDS[s]
        panels.append({"outcome": s, "source": "isic2017", "split": "train", "licence": SPDX[e["copyright_license"]],
                       "isic_id": e["isic_id"], "attribution": _credit(e), "retrieved_utc": e["retrieved_utc"],
                       "label": truth, "prediction": pred, "heldout_fold": int(sel["cases"][s]["fold"])})
    empty = [{"outcome": s, "disposition": EMPTY_TEXT[sel["strata"][s]["disposition"]],
              "code": sel["strata"][s]["disposition"], "n_walked": int(sel["strata"][s]["n_walked"])}
             for s in CF.STRATA if s not in inp["chosen"]]
    if sorted([p["outcome"] for p in panels] + [x["outcome"] for x in empty]) != sorted(CF.STRATA):
        raise RenderRefused("the panels and empty_strata do not name each outcome exactly once")
    fr, ma = _flat(sel)
    return {"schema": RECORD_SCHEMA, "created_utc": now_utc(), "label": "Exploratory, post hoc.",
            "amendment_row": amendment_row, "plan": plan,
            "rule_record_sha256": inp["rule_sha"], "selection_record_sha256": inp["sel_sha"],
            "licence_table_sha256": inp["table_sha"], "panels_npz_sha256": inp["panels_sha"],
            "cell": CF.CELL, "seed": CF.SEED, "maps_source": MAPS[sel["maps_source"]],
            "fold_record_sha256": fr, "map_array_sha256": ma,
            "panels": panels, "empty_strata": empty, "modification_notice": NOTICE,
            "outputs": {PDF: _sha(pdf), SVG: _sha(svg)}, "figure_sha256": {"pdf": _sha(pdf), "svg": _sha(svg)},
            "patterns": list(AD.PATTERNS)}


def _inside(p: Path, base: Path) -> bool:
    try:
        p.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def guard_paths(a, release_name: re.Pattern = RELEASE_NAME) -> tuple[Path, Path]:
    """LOW-1 and MEDIUM-4: the release folder is an EMPTY direct child of the evidence root named
    <stamp>_RESULTS_RELEASE_ISIC_case_figure (Figure S4: ..._a8_figure); the caption is a new file in an existing
    folder STRICTLY under the records root (P2's guard_out rule), never under the coordination repository, the clone
    or the release folder."""
    out, cap = Path(a.out_dir), Path(a.caption_out)
    evidence, records = Path(a.evidence_root), Path(a.records_root)
    if not out.is_dir() or any(out.iterdir()):
        raise RenderRefused("the release folder must exist and be empty")
    if out.resolve().parent != evidence.resolve() or not release_name.fullmatch(out.name):
        raise RenderRefused("the release folder is not <evidence>/<stamp>_RESULTS_RELEASE_ISIC_<point>")
    if cap.exists() or not cap.parent.is_dir():
        raise RenderRefused("the caption path must be new, in an existing folder")
    if not _inside(cap.parent, records) or cap.parent.resolve() == records.resolve():
        raise RenderRefused("the caption folder is not a folder under the records root")
    if any(_inside(cap, b) for b in (Path(a.coordination_root), REPO, out)):
        raise RenderRefused("the caption path is inside the coordination repository, the clone or the release")
    return out, cap


def run_render(a) -> bytes:
    out, cap = guard_paths(a)
    if not a.amendment_row.strip() or not a.plan.strip():
        raise RenderRefused("--amendment-row and --plan must name the dated row and the reviewed plan")
    inp = load_inputs(a)
    pdf, svg = render(inp)
    rec = CF.record_bytes(record(inp, pdf, svg, a.amendment_row, a.plan))
    text = caption(inp)
    d = out / DIR
    d.mkdir(parents=True)
    for name, data in ((PDF, pdf), (SVG, svg), (RECORD, rec)):
        with open(d / name, "xb") as fh:
            fh.write(data)
    with open(cap, "x", encoding="ascii", newline="\n") as fh:
        fh.write(text)
    return rec


RELEASE_RULE = ("PI FINAL 20261120-1655 item 15 and FINAL 20261120-1741 (stored held-out maps); Claude main 151043Z "
                "route (a) conditions; integrator 20261120-154000Z: exactly the PDF, the SVG and CASE_FIGURE_RECORD.json, "
                "which binds the selection rule record, the licence table, the selection, the fold records, the map "
                "arrays and both figure files.")
A8_RELEASE_RULE = ("PI FINALs 20261120-1931 items 1-2, 20261122-1120 section 4 and 20261122-1130 (Figure S4: the frozen "
                   "A.8 selection record, four cells, seed 1, all images of the record; stored held-out maps, FINAL "
                   "20261120-1741): exactly the PDF, the SVG and A8_FIGURE_RECORD.json, which binds the A.8 record, "
                   "the admission witness, the selection, each cell's fold records and map arrays and both figure "
                   "files.")


def run_release(a, figure: str = "case") -> bytes:
    out = Path(a.out_dir)
    d, names, point, rule = ((A8_DIR, (A8_PDF, A8_SVG, A8_RECORD), "a8_figure", A8_RELEASE_RULE) if figure == "a8"
                             else (DIR, (PDF, SVG, RECORD), "case_figure", RELEASE_RULE))
    if not PASS_NOTE.fullmatch(a.pass_note or ""):
        raise RenderRefused("--pass-note must read 'requests/<stamp>_<name>.md (sha256 <hex>)'")
    have = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    want = sorted(f"{d}/{n}" for n in names)
    if have != want:
        raise RenderRefused("the release folder does not hold exactly the three figure files")
    rec = json.loads((out / d / names[2]).read_bytes())
    for n in names[:2]:
        if rec["outputs"].get(n) != _sha((out / d / n).read_bytes()):
            raise RenderRefused("a figure file differs from the record")
    files = [{"path": p, "bytes": (out / p).stat().st_size, "sha256": _sha((out / p).read_bytes())} for p in want]
    man = {"schema": "results_pipeline.release/1", "study": "isic2017", "point": point, "seed": 1,
           "synthetic": False, "created_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "release_rule": rule, "pass_note": a.pass_note, "files": files}
    data = (json.dumps(man, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")
    with open(out / "RELEASE.json", "xb") as fh:
        fh.write(data)
    return data


# --------------------------------------- Figure S4 (``--figure a8``): the frozen A.8 selection, four cells, seed 1
def a8_map_keys(cell: str) -> tuple[str, ...]:
    return (f"{cell}_gradcam16", f"{cell}_grid4") if cell.endswith("_grid") else (f"{cell}_gradcam16",)


def load_inputs_a8(a) -> dict:
    """The A.8 record (pinned), the P2 selection (pinned, bound to that record, rows equal to the record's rows in
    the ruled order) and the panel npz (bound by the selection; exactly the rows' panels)."""
    a8, a8_sha = CF.load_a8_record(a.a8_record, a.expect_a8_sha256)
    rows = CF.a8_rows(a8)
    sel = json.loads(_pinned(a.selection, a.expect_selection_sha256, "selection"))
    if sel.get("schema") != CF.A8_SELECTION_SCHEMA or sel.get("a8_record_sha256") != a8_sha:
        raise RenderRefused("the selection is not bound to this A.8 record")
    if sel.get("cells") != list(CF.A8_CELLS) or sel.get("seed") != CF.SEED or sel.get("maps_source") not in MAPS:
        raise RenderRefused("the selection's cells, seed or maps source are not the ruled ones")
    want_rows = [{k: x[k] for k in ("key", "stratum", "slot", "rank", "image")} for x in rows]
    if sel.get("rows") != want_rows or set(sel.get("cases") or {}) != {x["key"] for x in rows}:
        raise RenderRefused("the selection's rows are not the A.8 record's rows in the ruled order")
    for x in rows:
        if x["image"]["copyright_license"] not in SPDX:
            raise RenderRefused(f"row {x['key']}: a licence outside CC-0 / CC-BY")
        case = sel["cases"][x["key"]]
        if set(case.get("decisions") or {}) != set(CF.A8_CELLS) or \
                any(v not in (0, 1) for v in case["decisions"].values()):
            raise RenderRefused(f"row {x['key']}: not one 0/1 decision per cell")
    pdata = Path(a.panels).read_bytes()
    if _sha(pdata) != sel.get("panels_sha256"):
        raise RenderRefused("the panel file is not the one the selection binds")
    keys = {f"{x['key']}_{k}" for x in rows for k in (*A8_ROW_KEYS, *(m for c in CF.A8_CELLS for m in a8_map_keys(c)))}
    with np.load(io.BytesIO(pdata), allow_pickle=False) as z:
        if set(z.files) != keys:
            raise RenderRefused("the panel file does not hold exactly the record's rows")
        panels = {k: z[k] for k in z.files}
    per_cell = sel.get("per_cell") or {}
    if set(per_cell) != set(CF.A8_CELLS):
        raise RenderRefused("the selection does not bind every cell")
    for cell in CF.A8_CELLS:
        for key in ("cell_file_sha256", "fold_complete_receipts_sha256", "fold_records_sha256", "map_inputs_sha256"):
            if not per_cell[cell].get(key):
                raise RenderRefused(f"the selection does not bind {cell} {key}")
    for key in ("admission_witness_sha256", "analyze_train_receipt_sha256"):
        if not sel.get(key):
            raise RenderRefused(f"the selection does not bind {key}")
    return {"a8_sha": a8_sha, "sel": sel, "sel_sha": a.expect_selection_sha256, "panels_sha": sel["panels_sha256"],
            "panels": panels, "rows": rows}


def _pred(v: int) -> str:
    return "melanoma" if int(v) == 1 else "not melanoma"


# ------------------------------------------- Figure S2 (``--figure a8``), transposed (dossier section 2.6)
S2_CELLS = ("cnxt_grid", "rn50_grid", "cnxt_gap", "rn50_gap")     # row groups: the grid cells first, then GAP
CELL_NAME = {"cnxt_grid": "ConvNeXt grid (primary)", "cnxt_gap": "ConvNeXt GAP", "rn50_grid": "ResNet grid",
             "rn50_gap": "ResNet GAP"}                             # display names of main.tex (dossier rule 8)
S2_MAX_H = 164.0                   # 0.66 \textheight
S2_LEFT, S2_TOP = 33.1, 11.8       # cell tabs and row names at the left; diagnosis bands and letters on top
S2_TAB_W = 15.5
S2_WORDS_MAX = 6                   # with 6 images or fewer the prediction words are printed under each map


def _mark(ax, img: np.ndarray, t: float, melanoma: bool) -> None:
    """The prediction mark in the tile's top right corner: filled dot = predicted melanoma, open ring = predicted
    not melanoma (INK; no colour carries the prediction)."""
    h, w = img.shape[:2]
    ax.add_patch(Circle((w - 1.4 * w / t, 1.4 * h / t), 0.9 * w / t, fc=S.INK if melanoma else S.WHITE,
                        ec=S.WHITE if melanoma else S.INK, lw=0.4 if melanoma else S.STROKE["box"], zorder=5))


def _legend_mark(melanoma: bool):
    def draw(cv, x: float, yc: float) -> None:
        cv.add_patch(Circle((x + 1.3, yc), 0.9, fc=S.INK if melanoma else S.WHITE, ec=S.WHITE if melanoma else S.INK,
                            lw=0.4 if melanoma else S.STROKE["box"]))
    return draw


def render_a8(inp: dict) -> tuple[bytes, bytes]:
    """Figure S2 (the code's "Figure S4") as (pdf bytes, svg bytes); deterministic. Transposed: one COLUMN per image
    of the record in the ruled order (letters a, b, ...), under one band per diagnosis; one ROW per map: the image,
    its pattern regions, then per cell (ConvNeXt grid, ResNet grid: Grad-CAM and exact grid; ConvNeXt GAP, ResNet
    GAP: Grad-CAM) with teal tabs for the grid cells and gray tabs for the GAP cells. Each map carries the cell's
    out-of-fold prediction: as words when the record has 6 images or fewer and the words fit, else as a corner mark
    with a legend. Built at 184.6 mm wide and at most 164 mm tall."""
    rows, P, sel = inp["rows"], inp["panels"], inp["sel"]
    if set(S2_CELLS) != set(CF.A8_CELLS):
        raise RenderRefused("the figure's cells are not the ruled four")
    n = max(len(rows), 1)
    lines = [("image", None, None), ("pattern regions", None, None),
             *(("Grad-CAM" if m.endswith("gradcam16") else "exact grid", c, m) for c in S2_CELLS
               for m in a8_map_keys(c))]
    n_maps = sum(1 for _, c, _ in lines if c)
    avail = S.FULL_W_MM - S2_LEFT - 0.4

    def layout(words: bool) -> tuple[float, float, float]:
        extra = LINE if words else 0.0
        bottom = 1.0 + (1 if words else 2) * 2.9 + 0.6
        t = min((avail + GAP) / n - GAP,
                (S2_MAX_H - S2_TOP - bottom - len(lines) * GAP - n_maps * extra) / len(lines))
        return t, extra, bottom

    words = len(rows) <= S2_WORDS_MAX
    t, extra, bottom = layout(words)
    if words and S.text_width_mm(_pred(0)) > t:      # the words do not fit the tile: the corner marks instead
        words = False
        t, extra, bottom = layout(False)
    x0 = S2_LEFT + (avail - (n * (t + GAP) - GAP)) / 2
    tops, y = [], S2_TOP
    for _, c, _ in lines:
        tops.append(y)
        y += t + (extra if c else 0.0) + GAP
    height = y - GAP + bottom
    with S.style("isic2017-a8-figure"):
        fig, cv = S.figure_mm(S.FULL_W_MM, height)
        k = 0                              # one band per run of a diagnosis
        while k < len(rows):
            e = k
            while e + 1 < len(rows) and rows[e + 1]["stratum"] == rows[k]["stratum"]:
                e += 1
            bx, bw = x0 + k * (t + GAP), (e - k + 1) * (t + GAP) - GAP
            S.rounded(cv, bx, 0.4, bw, 5.8, fc=S.TINT, ec=S.RULE, lw=S.STROKE["box"], z=2)
            band = _wrap(A8_WORDS[rows[k]["stratum"]], bw - 1.0)
            _stack(cv, bx + bw / 2, 3.3 + 0.8 + (len(band) - 1) * LINE / 2, band, S.INK)
            k = e + 1
        for r in range(len(rows)):
            cv.text(x0 + r * (t + GAP) + t / 2, S2_TOP - 1.2, chr(ord("a") + r), ha="center", va="baseline",
                    fontsize=LETTER_PT, fontweight="bold", color=S.INK)
        for c in S2_CELLS:                 # cell tabs (Figure 1 lane tabs; colour = readout, as in Figure 3)
            idx = [i for i, (_, cc, _) in enumerate(lines) if cc == c]
            ty, th = tops[idx[0]], tops[idx[-1]] + t + extra - tops[idx[0]]
            S.rounded(cv, 0.4, ty, S2_TAB_W, th, r=0.6, fc=S.TEAL if c.endswith("_grid") else S.INK2, z=2)
            horizontal = S.text_width_mm(max(CELL_NAME[c].split(), key=lambda t: S.text_width_mm(t)), PT, "bold") > th - 1.0
            tab = _wrap(CELL_NAME[c], (S2_TAB_W if horizontal else th) - 1.0, weight="bold")
            cv.text(0.4 + S2_TAB_W / 2, ty + th / 2, "\n".join(tab), ha="center", va="center", rotation=0 if horizontal else 90,
                    fontsize=PT, fontweight="bold", color=S.WHITE, linespacing=S.LINE_HEIGHT, zorder=4)
        for i, (word, c, m) in enumerate(lines):
            name = _wrap(word, S2_LEFT - 0.8 - (0.4 + S2_TAB_W + 0.6))
            _stack(cv, S2_LEFT - 0.8, tops[i] + t / 2 + 0.8 + (len(name) - 1) * LINE / 2, name, S.INK, ha="right")
            for r, x in enumerate(rows):
                key = x["key"]
                img = _uint8(P[f"{key}_canvas"])
                xx = x0 + r * (t + GAP)
                exact = m is not None and m.endswith("grid4")
                ax = _tile(fig, xx, tops[i], t, img, S.TEAL if exact else S.RULE,
                           S.STROKE["frame"] if exact else S.STROKE["box"])
                if i == 1:
                    _pattern(ax, img, P[f"{key}_pattern64"])
                elif exact:
                    _exact_grid(ax, img, P[f"{key}_{m}"])
                elif m is not None:
                    _layer(ax, img, P[f"{key}_{m}"], S.CMAP_POSITIVE, ALPHA["gradcam"])
                if c is not None:
                    pred = int(sel["cases"][key]["decisions"][c])
                    if words:
                        cv.text(xx + t / 2, tops[i] + t + 0.8 * LINE, _fit(_pred(pred), t), ha="center",
                                va="baseline", fontsize=PT, color=S.INK2)
                    else:
                        _mark(ax, img, t, pred == 1)
        y0 = height - bottom + 1.0 + 1.4
        _legend(cv, 0.4, y0, [("key", "diverging", HEAT_LABEL["grid"]), ("key", "positive", HEAT_LABEL["gradcam"]),
                              ("swatch", _swatch_pattern, "pattern regions")], S.FULL_W_MM - 0.4)
        if not words:
            _legend(cv, 0.4, y0 + 2.9, [("swatch", _legend_mark(True), "predicted melanoma"),
                                        ("swatch", _legend_mark(False), "predicted not melanoma")],
                    S.FULL_W_MM - 0.4)
        return _bytes(fig)


def caption_a8(inp: dict) -> str:
    """The LOCAL caption draft of Figure S4 (records folder only; no agent opens it): the image credits by row."""
    lines = [("Pre-specified, outcome-independent (plan A.8). ISIC 2017 training images of the frozen selection record, "
              "each with the held-out Grad-CAM of the four cells and the exact grid of the two grid cells, seed 1.")]
    for r, x in enumerate(inp["rows"]):
        e = x["image"]
        lines.append(f"({chr(ord('a') + r)}) {A8_WORDS[x['stratum']]}, {x['slot']} {x['rank']}. Image: ISIC Archive "
                     f"{e['isic_id']}, {_credit(e) or 'CC0'}.")
    return "\n".join(lines) + "\n"


def record_a8(inp: dict, pdf: bytes, svg: bytes, amendment_row: str, plan: str) -> dict:
    sel, panels = inp["sel"], []
    for x in inp["rows"]:
        e, case = x["image"], sel["cases"][x["key"]]
        panels.append({"row": x["key"], "stratum": x["stratum"], "slot": x["slot"], "rank": int(x["rank"]),
                       "source": "isic2017", "split": "train", "licence": SPDX[e["copyright_license"]],
                       "isic_id": e["isic_id"], "attribution": _credit(e), "retrieved_utc": e["retrieved_utc"],
                       "label": A8_WORDS[x["stratum"]],
                       "prediction": {c: _pred(case["decisions"][c]) for c in CF.A8_CELLS},
                       "heldout_fold": int(case["fold"])})
    fr, ma = {}, {}
    for cell in CF.A8_CELLS:
        f_cell, m_cell = _flat(sel["per_cell"][cell])
        fr.update({f"{cell}/{k}": v for k, v in f_cell.items()})
        ma.update({f"{cell}/{k}": v for k, v in m_cell.items()})
    return {"schema": A8_RECORD_SCHEMA, "created_utc": now_utc(), "label": A8_LABEL,
            "amendment_row": amendment_row, "plan": plan,
            "a8_record_sha256": inp["a8_sha"], "admission_witness_sha256": sel["admission_witness_sha256"],
            "selection_record_sha256": inp["sel_sha"], "panels_npz_sha256": inp["panels_sha"],
            "analyze_train_receipt_sha256": sel["analyze_train_receipt_sha256"],
            "cells": list(CF.A8_CELLS), "seed": CF.SEED, "maps_source": MAPS[sel["maps_source"]],
            "fold_record_sha256": fr, "map_array_sha256": ma, "panels": panels, "modification_notice": NOTICE,
            "outputs": {A8_PDF: _sha(pdf), A8_SVG: _sha(svg)}, "figure_sha256": {"pdf": _sha(pdf), "svg": _sha(svg)},
            "patterns": list(AD.PATTERNS)}


def run_render_a8(a) -> bytes:
    out, cap = guard_paths(a, A8_RELEASE_NAME)
    if not a.amendment_row.strip() or not a.plan.strip():
        raise RenderRefused("--amendment-row and --plan must name the dated row and the reviewed plan")
    inp = load_inputs_a8(a)
    pdf, svg = render_a8(inp)
    rec = CF.record_bytes(record_a8(inp, pdf, svg, a.amendment_row, a.plan))
    text = caption_a8(inp)
    d = out / A8_DIR
    d.mkdir(parents=True)
    for name, data in ((A8_PDF, pdf), (A8_SVG, svg), (A8_RECORD, rec)):
        with open(d / name, "xb") as fh:
            fh.write(data)
    with open(cap, "x", encoding="ascii", newline="\n") as fh:
        fh.write(text)
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ISIC case figure and Figure S4, step P3: render on the PC, then the "
                                             "release manifest")
    ap.add_argument("--mode", choices=("render", "release"), default="render")
    ap.add_argument("--figure", choices=("case", "a8"), default="case")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--evidence-root", default=EVIDENCE_ROOT)
    ap.add_argument("--records-root", default=RECORDS_ROOT)
    ap.add_argument("--coordination-root", default=COORDINATION_ROOT)
    for k in ("rule", "expect-rule-sha256", "table", "expect-table-sha256", "selection", "expect-selection-sha256",
              "panels", "caption-out", "amendment-row", "plan", "pass-note", "a8-record", "expect-a8-sha256"):
        ap.add_argument(f"--{k}", default=None)
    a = ap.parse_args(argv)
    try:
        if a.mode == "render" and a.figure == "a8":
            if None in (a.a8_record, a.expect_a8_sha256, a.selection, a.expect_selection_sha256, a.panels,
                        a.caption_out, a.amendment_row, a.plan) or \
                    any(v is not None for v in (a.rule, a.expect_rule_sha256, a.table, a.expect_table_sha256)):
                raise RenderRefused("Figure S4 needs the A.8 record, the selection, the panels, their pins, "
                                    "--caption-out, --amendment-row and --plan, and no rule or licence table")
            data = run_render_a8(a)
            print(f"A8_FIGURE_RENDER_OK files 3 record_sha256 {_sha(data)}")
        elif a.mode == "render":
            if None in (a.rule, a.expect_rule_sha256, a.table, a.expect_table_sha256, a.selection,
                        a.expect_selection_sha256, a.panels, a.caption_out, a.amendment_row, a.plan):
                raise RenderRefused("render needs every input, its pin, --caption-out, --amendment-row and --plan")
            data = run_render(a)
            print(f"CASE_FIGURE_RENDER_OK files 3 record_sha256 {_sha(data)}")
        elif a.figure == "a8":
            data = run_release(a, "a8")
            print(f"A8_FIGURE_RELEASE_OK release_json_sha256 {_sha(data)}")
        else:
            data = run_release(a)
            print(f"CASE_FIGURE_RELEASE_OK release_json_sha256 {_sha(data)}")
    except (RenderRefused, CF.CaseFigureError, OSError, ValueError, KeyError) as exc:
        print(f"CASE_FIGURE_RENDER_REFUSED {type(exc).__name__}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
