"""pixtra_style: the visual language of Figures 1 and 2, for the matplotlib data figures (proposal, 24 Nov 2026).

Every value comes from the draw.io generators of Figures 1 and 2 (schematics/figure01/fig01_gen.py,
fig01_icons.py and schematics/chest_radiograph_schematic/cxr_schematic_gen.py), where 1 px = 0.1 mm printed.
Sizes here are printed points (pt) or millimetres (mm). Build each figure at its PRINTED size and include it at
exactly that width (no bbox_inches="tight"), so that nothing is rescaled and 6.2 pt stays 6.2 pt.

ASCII rule of the results pipeline (figures.py header; tests read the SVG as ASCII): every text element stays
ASCII. Greek letters and the true minus are drawn as outlines with glyph()/rich(), never as text.
No data are read here; nothing in this module is a result.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import matplotlib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Rectangle,
)
from matplotlib.path import Path as MPath
from matplotlib.textpath import TextPath, text_to_path
from matplotlib.transforms import Affine2D

# ---------------------------------------------------------------- units and printed widths
MM = 1 / 25.4                 # inches per millimetre
PT_MM = 25.4 / 72             # millimetres per point
FULL_W_MM = 184.6             # \linewidth inside adjustwidth{-\extralength}{0cm} (MDPI: 138.6 + 46.1 mm)
TEXT_W_MM = 138.6             # \linewidth of the text block (21.0 cm - 5.87 cm - 1.27 cm)


def px(n: float) -> float:
    """Figure 1 pixels to printed points (1 px = 0.1 mm)."""
    return n * 0.1 / PT_MM


# ---------------------------------------------------------------- palette (fig01_gen.py:35-42, cxr_schematic_gen.py:25-30)
INK, INK2, RULE, GRID, TINT, WHITE = "#24292F", "#57606A", "#C4CCD4", "#E1E6EB", "#F3F5F7", "#FFFFFF"
REF = "#6E7781"               # neutral marks (scripts/schematics/tokens.py)
TEAL, TEAL_DARK, TEAL_LIGHT = "#008FA8", "#015B6C", "#57BCD5"
TEAL_WASH, APPLY_WASH = "#EAF5F8", "#F5F7F9"
STAGE = {1: (TEAL_DARK, TEAL_WASH), 2: ("#1F6FB5", "#E3EEF9"), 3: ("#6E56A6", "#ECE7F6"),
         4: ("#A8690A", "#FBEFD5"), 5: ("#2E7D32", "#E2F1E0")}          # (strong, tint) per Figure 1 stage
TIER = {"certified": "#3E9B37", "provisional": "#B0569B", "uncertified": "#8C959F", "default": "#E8A317"}
DEFAULT_ROW_FILL = "#FFF8E8"                                            # the default-rule row (fig01_gen.py:470)
STATE_FILL = {"present": "#CFC4E8", "absent": "#D8DEE4", "uncertain": WHITE}
HEAT = {"B": "#01628E", "b": "#7FB1C7", "n": "#E9E9E9", "r": "#CB9C85", "R": "#963A0B"}

ROLE = {
    "text": INK, "text_secondary": INK2, "outline": RULE, "hairline": GRID, "band": TINT, "background": WHITE,
    "grid_readout": TEAL, "pooled_readout": INK2,              # Figure 1: grid branch teal, pooled comparator gray
    "exact_attribution": TEAL_DARK, "fit_wash": TEAL_WASH, "apply_wash": APPLY_WASH,
    "encoder": STAGE[1][0], "transition": STAGE[2][0], "states": STAGE[3][0],
    "rulebook": STAGE[4][0], "certification": STAGE[5][0], "banner": INK,
}
# data marks derived from the roles (proposal): colour = readout, marker = backbone, fill = split
CELL_STYLE = {"cnxt_grid": ("ConvNeXt grid", TEAL, "o"), "cnxt_gap": ("ConvNeXt GAP", INK2, "o"),
              "rn50_grid": ("ResNet grid", TEAL, "s"), "rn50_gap": ("ResNet GAP", INK2, "s")}
METHOD_STYLE = {"exact": ("Exact (grid or CAM)", TEAL, "o"), "gradcam": ("Grad-CAM", INK, "D"),
                "gradcampp": ("Grad-CAM++", INK2, "s"), "ig": ("Integrated gradients", REF, "^"),
                "occlusion": ("Occlusion", "#8C959F", "v")}

# attribution colour maps: the "-  R r n b B  +" key of Figures 1 and 2 (fig01_gen.py:377-379)
CMAP_DIVERGING = LinearSegmentedColormap.from_list("pixtra_div", [HEAT[k] for k in "RrnbB"])
CMAP_POSITIVE = LinearSegmentedColormap.from_list("pixtra_pos", [TINT, HEAT["b"], HEAT["B"]])

# ---------------------------------------------------------------- type, strokes, radii (Figure 1 px -> pt / mm)
FONT = "Century Gothic"
FONT_FILES = ("GOTHIC.TTF", "GOTHICB.TTF", "GOTHICI.TTF", "GOTHICBI.TTF")
SIZE = {"zone": px(26), "title": px(24), "label": px(22), "min": px(22)}   # 7.37, 6.80, 6.24 pt
SIZE = {role: size * 1.292 for role, size in SIZE.items()}
LINE_HEIGHT = 1.2
STROKE = {"hair": px(0.8), "thin": px(1.2), "lane": px(1.5), "box": px(2.0), "strong": px(2.5), "frame": px(3.0)}
DASH = (0, (5, 4))            # draw.io dashPattern 5 4, scaled by the line width (as mxGraph does)
RADIUS = {"card": 0.5, "zone": 0.6, "row": 0.3}   # mm; draw.io absoluteArcSize radius = arcSize / 2
GUTTER = 4.2                  # mm between stage cards (fig01_gen.py:428-477)
PAD = 1.2                     # mm inner text padding of a card (x + 12 px)
BAND = 4.4                    # mm header band of a stage card (y + 44 px)


def register_fonts(font_dir: str | None = None) -> None:
    """Register Century Gothic; refuse (no silent fallback) when a file is missing."""
    d = font_dir or os.environ.get("PIXTRA_FONT_DIR", "__PIXTRA_DRIVE_ROOT_82179DA17054__/Windows/Fonts")
    for f in FONT_FILES:
        p = os.path.join(d, f)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"pixtra_style: font file missing: {p}")
        font_manager.fontManager.addfont(p)


def rc(hashsalt: str) -> dict:
    return {
        "font.family": FONT, "font.size": SIZE["label"], "text.color": INK,
        "axes.titlesize": SIZE["title"], "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.labelsize": SIZE["label"], "axes.labelcolor": INK, "axes.edgecolor": INK2,
        "axes.linewidth": STROKE["box"], "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": STROKE["thin"],
        "xtick.labelsize": SIZE["label"], "ytick.labelsize": SIZE["label"], "xtick.color": INK2,
        "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.major.width": STROKE["box"], "ytick.major.width": STROKE["box"],
        "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
        "legend.frameon": False, "legend.fontsize": SIZE["label"], "legend.handletextpad": 0.3,
        "lines.linewidth": 1.0, "lines.markersize": 4.2, "lines.scale_dashes": True,
        "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": hashsalt, "axes.unicode_minus": False,
        "path.simplify": False, "savefig.pad_inches": 0.0, "figure.facecolor": WHITE,
    }


@contextmanager
def style(hashsalt: str, font_dir: str | None = None):
    register_fonts(font_dir)
    with matplotlib.rc_context(rc(hashsalt)):
        yield


def figure_mm(w_mm: float, h_mm: float):
    """A figure at its printed size, with a full-size canvas axes in mm (origin top left, y down)."""
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    cv = fig.add_axes((0, 0, 1, 1), zorder=-1)
    cv.set_xlim(0, w_mm)
    cv.set_ylim(h_mm, 0)
    cv.set_axis_off()
    fig.canvas_mm = (w_mm, h_mm)
    return fig, cv


def axes_mm(fig, x: float, y: float, w: float, h: float, **kw):
    """Data axes placed in mm from the top left of the figure."""
    fw, fh = fig.canvas_mm
    return fig.add_axes((x / fw, 1 - (y + h) / fh, w / fw, h / fh), **kw)


def save(fig, stem: str) -> list[str]:
    """Deterministic SVG and PDF at the printed size (no tight bounding box, no dates)."""
    out = []
    for ext, meta in (("svg", {"Date": None}), ("pdf", {"CreationDate": None, "ModDate": None, "Producer": None})):
        p = f"{stem}.{ext}"
        fig.savefig(p, format=ext, metadata=meta)
        out.append(p)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- text helpers
def _fp(weight="normal", style="normal", size=None) -> FontProperties:
    return FontProperties(family=FONT, weight=weight, style=style, size=size or SIZE["label"])


def text_width_mm(s: str, size: float = SIZE["label"], weight: str = "normal") -> float:
    w, _h, _d = text_to_path.get_text_width_height_descent(s, _fp(weight, size=size), ismath=False)
    return w * PT_MM * 1.02            # the 1.02 safety factor of fig01_gen.py:122


def rich(cv, x: float, y: float, runs, size: float = SIZE["label"], color: str = INK, ha: str = "left") -> float:
    """Draw runs [(text, flags)] as outlines on the mm canvas (flags: "b", "i"); y is the baseline.
    Use it for Greek letters and the minus sign so that the SVG stays ASCII. Returns the width in mm."""
    widths = [text_width_mm(t, size, "bold" if "b" in fl else "normal") / 1.02 for t, fl in runs]
    x0 = x - (sum(widths) if ha == "right" else sum(widths) / 2 if ha == "center" else 0.0)
    for (t, fl), w in zip(runs, widths):
        tp = TextPath((0, 0), t, size=size, prop=_fp("bold" if "b" in fl else "normal",
                                                     "italic" if "i" in fl else "normal", size))
        path = Affine2D().scale(PT_MM, -PT_MM).translate(x0, y).transform_path(tp)
        cv.add_patch(PathPatch(path, fc=color, ec="none", lw=0))
        x0 += w
    return sum(widths)


def glyph(cv, x: float, y: float, s: str, size: float = SIZE["label"], color: str = INK, italic: bool = False,
          ha: str = "left") -> float:
    return rich(cv, x, y, [(s, "i" if italic else "")], size, color, ha)


# ---------------------------------------------------------------- shapes on the mm canvas
def rounded(cv, x, y, w, h, r=RADIUS["card"], fc=WHITE, ec="none", lw=STROKE["box"], ls="-", shadow=False, z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls,
                       zorder=z)
    if shadow:   # a soft drop shadow, close to draw.io shadow=1
        p.set_path_effects([pe.SimplePatchShadow(offset=(0.8, -1.0), shadow_rgbFace=INK, alpha=0.14), pe.Normal()])
    cv.add_patch(p)
    return p


def disc(cv, cx, cy, label, color, d=3.8, size=SIZE["label"]):
    """The numbered disc of Figures 1 and 2: 38 px, stage colour, white bold numeral."""
    cv.add_patch(Circle((cx, cy), d / 2, fc=color, ec="none", zorder=4))
    cv.text(cx, cy, str(label), ha="center", va="center_baseline", fontsize=size, fontweight="bold", color=WHITE,
            zorder=5)


def card(cv, x, y, w, h, stage, title, number=None, icon_name=None, band=BAND, size=SIZE["title"]):
    """A stage card (fig01_gen.py:228-244): tinted header band, white body, outline and rule in the stage colour,
    optional numbered disc and icon. Returns the y of the body top (mm)."""
    color, tint = STAGE[stage]
    rounded(cv, x, y, w, h, fc=tint, shadow=True, z=1)
    rounded(cv, x, y + band, w, h - band, fc=WHITE, z=2)
    cv.add_patch(Rectangle((x, y + band), w, min(2 * RADIUS["card"], h - band), fc=WHITE, ec="none", zorder=2))
    rounded(cv, x, y, w, h, fc="none", ec=color, lw=STROKE["box"], z=3)
    cv.plot([x, x + w], [y + band, y + band], color=color, lw=STROKE["thin"], zorder=3, solid_capstyle="butt")
    tx = x + PAD
    if number is not None:
        disc(cv, x + 1.0 + 1.6, y + band / 2, number, color, d=3.2)
        tx = x + 5.0
    cv.text(tx, y + band / 2, title, ha="left", va="center_baseline", fontsize=size, fontweight="bold", color=INK,
            zorder=4)
    if icon_name:
        icon(cv, icon_name, x + w - 1.0 - 1.6, y + band / 2, 3.2, color, tint)
    return y + band


def panel_label(cv, x, y, letter, style="tab"):
    """Panel letter. "tab": white bold letter on an INK rounded tab (the lane-tab language of fig01_gen.py:288);
    "plain": bold lowercase letter in INK (MDPI style)."""
    if style == "tab":
        rounded(cv, x, y, 3.6, 3.6, r=0.6, fc=INK, z=6)
        cv.text(x + 1.8, y + 1.8, letter, ha="center", va="center_baseline", fontsize=SIZE["zone"],
                fontweight="bold", color=WHITE, zorder=7)
    else:
        cv.text(x, y, letter, ha="left", va="top", fontsize=SIZE["zone"], fontweight="bold", color=INK, zorder=7)


def pill(cv, x, y, s, filled=False, color=TEAL_DARK, h=3.4, size=SIZE["label"]):
    """A status pill (fig01_gen.py:316-318 filled; 409-412 outlined). Returns its width (mm)."""
    w = text_width_mm(s, size, "bold") + 3.0
    rounded(cv, x, y, w, h, r=h / 2, fc=color if filled else WHITE, ec="none" if filled else color,
            lw=STROKE["box"], z=4)
    cv.text(x + w / 2, y + h / 2, s, ha="center", va="center_baseline", fontsize=size, fontweight="bold",
            color=WHITE if filled else color, zorder=5)
    return w


def chip(cv, x, y, word, tier, h=3.0, size=SIZE["label"]):
    """A tier chip (fig01_gen.py:274-281): pill with the tier colour outline, tier icon and the word in INK.
    `word` is printed as given (ledger text stays unchanged). Returns its width (mm)."""
    col = TIER[tier]
    w = 2.8 + text_width_mm(word, size) + 1.2
    rounded(cv, x, y, w, h, r=h / 2, fc=WHITE, ec=col, lw=STROKE["box"], z=4)
    tier_icon(cv, tier, x + 0.6 + 0.9, y + h / 2, 1.8)
    cv.text(x + 2.8, y + h / 2, word, ha="left", va="center_baseline", fontsize=size, color=INK, zorder=5)
    return w


def banner(cv, y, w, left, right="", h=4.6):
    """The dark banner of Figure 2 (cxr_schematic_gen.py:217-222): INK band, white bold uppercase left, RULE right."""
    cv.add_patch(Rectangle((0, y), w, h, fc=INK, ec="none", zorder=6))
    cv.text(2.4, y + h / 2, left.upper(), ha="left", va="center_baseline", fontsize=SIZE["label"],
            fontweight="bold", color=WHITE, zorder=7)
    if right:
        cv.text(w - 2.4, y + h / 2, right, ha="right", va="center_baseline", fontsize=SIZE["label"], color=RULE,
                zorder=7)


def arrow(cv, p0, p1, color=INK, lw=STROKE["box"], dashed=False):
    """A connector with a filled block head (fig01_gen.py:65-69)."""
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=0.45,head_width=0.22", mutation_scale=lw * 4.0,
                        color=color, lw=lw, ls=DASH if dashed else "-", shrinkA=0, shrinkB=0, zorder=3)
    cv.add_patch(a)


def heat_key(cv, x, y, kind="diverging", label="share of the logit", cell=(2.2, 1.8)):
    """The "-  R r n b B  +" key of Figures 1 and 2 (cxr_schematic_gen.py:158-162); kind "positive" shows n b B."""
    keys = "RrnbB" if kind == "diverging" else "nbB"
    w, h = cell
    xx = x
    if kind == "diverging":
        xx += glyph(cv, xx, y + h * 0.85, "\u2212", SIZE["label"], INK) + 0.6
    else:
        xx += glyph(cv, xx, y + h * 0.85, "0", SIZE["label"], INK) + 0.6
    for k in keys:
        cv.add_patch(Rectangle((xx, y), w, h, fc=HEAT[k], ec=WHITE, lw=px(1), zorder=4))
        xx += w
    xx += 0.6
    xx += glyph(cv, xx, y + h * 0.85, "+", SIZE["label"], INK) + 1.6
    if label:
        cv.text(xx, y + h / 2, label, ha="left", va="center_baseline", fontsize=SIZE["label"], color=INK2)


# ---------------------------------------------------------------- data marks
def ci(ax, pos, lo, est, hi, color, marker="o", filled=True, orient="h", z=3, ms=4.2):
    """Point estimate with its 95% CI: butt-capped whisker (1.0 pt) and a marker with a white halo (filled) or a
    white face (open, e.g. the second split). Draws nothing for a missing value; use not_estimable() instead."""
    if lo is not None and hi is not None:
        xs, ys = ([lo, hi], [pos, pos]) if orient == "h" else ([pos, pos], [lo, hi])
        ax.plot(xs, ys, color=color, lw=1.0, solid_capstyle="butt", zorder=z)
    if est is not None:
        xy = ([est], [pos]) if orient == "h" else ([pos], [est])
        ax.plot(*xy, ls="none", marker=marker, ms=ms, mfc=color if filled else WHITE, mec=WHITE if filled else color,
                mew=0.6 if filled else 0.9, zorder=z + 1)


def not_estimable(ax, pos, word="not estimable", orient="h", at=0.5):
    """A labelled gap (the status word in a neutral pill), never a drawn value."""
    xy = (at, pos) if orient == "h" else (pos, at)
    coords = ("axes fraction", "data") if orient == "h" else ("data", "axes fraction")
    ax.annotate(word, xy, xycoords=coords, ha="center", va="center", fontsize=SIZE["label"], color=INK2,
                bbox={"boxstyle": "round,pad=0.25,rounding_size=0.6", "fc": WHITE, "ec": RULE, "lw": STROKE["box"]},
                zorder=5, rotation=0 if orient == "h" else 90)


def zero_line(ax, orient="v", note=None):
    """The reference line at zero (INK2, 0.57 pt), with an optional short note at its top."""
    if orient == "v":
        ax.axvline(0.0, color=INK2, lw=STROKE["box"], zorder=1)
        if note:
            ax.annotate(note, (0.0, 1.0), xycoords=("data", "axes fraction"), xytext=(1.5, 0),
                        textcoords="offset points", ha="left", va="top", fontsize=SIZE["label"], color=INK2)
    else:
        ax.axhline(0.0, color=INK2, lw=STROKE["box"], zorder=1)


def zebra(ax, n, orient="h", color=APPLY_WASH):
    """Alternate light bands behind groups 0..n-1 (every second group)."""
    for k in range(1, n, 2):
        (ax.axhspan if orient == "h" else ax.axvspan)(k - 0.5, k + 0.5, color=color, lw=0, zorder=0)


# ---------------------------------------------------------------- icons (transcribed from fig01_icons.py, 48-unit box)
def _icon_tf(cx, cy, s):
    return Affine2D().scale(s / 48.0).translate(cx - s / 2, cy - s / 2)


def _ipath(cv, verts, codes, tf, fc="none", ec=INK, sw=3.0, s=4.0, z=6):
    lw = sw * s / 48.0 / PT_MM
    cv.add_patch(PathPatch(tf.transform_path(MPath(verts, codes)), fc=fc, ec=ec, lw=lw, capstyle="round",
                           joinstyle="round", zorder=z))


def _lines(cv, segs, tf, c, sw, s):
    for (a, b) in segs:
        _ipath(cv, [a, b], [MPath.MOVETO, MPath.LINETO], tf, ec=c, sw=sw, s=s)


def _rrect(cv, x, y, w, h, r, tf, fc, ec, sw, s):
    lw = sw * s / 48.0 / PT_MM
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                       transform=tf + cv.transData, zorder=6)
    cv.add_patch(p)


def _circle(cv, x, y, r, tf, fc, ec, sw, s):
    lw = sw * s / 48.0 / PT_MM
    cv.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, transform=tf + cv.transData, zorder=6))


C4, L, M, Z = MPath.CURVE4, MPath.LINETO, MPath.MOVETO, MPath.CLOSEPOLY


def icon(cv, name, cx, cy, s, c, t=WHITE):
    """Icons of Figure 1 at size s mm, centred at (cx, cy): grid, target, rulebook, shield, derm, chest, states."""
    tf = _icon_tf(cx, cy, s)
    if name == "grid":
        _rrect(cv, 6, 6, 36, 36, 2, tf, t, c, 3, s)
        for (x, y) in ((15, 15), (24, 24)):
            _rrect(cv, x, y, 9, 9, 0.01, tf, c, "none", 0, s)
        _lines(cv, [((v, 6), (v, 42)) for v in (15, 24, 33)] + [((6, v), (42, v)) for v in (15, 24, 33)], tf, c, 2, s)
    elif name == "target":
        _circle(cv, 24, 24, 14, tf, t, c, 3, s)
        _circle(cv, 24, 24, 5, tf, c, "none", 0, s)
        _lines(cv, [((24, 4), (24, 12)), ((24, 36), (24, 44)), ((4, 24), (12, 24)), ((36, 24), (44, 24))], tf, c, 3, s)
    elif name == "rulebook":
        _rrect(cv, 9, 6, 30, 36, 4, tf, t, c, 3, s)
        for y in (16, 24, 32):
            _circle(cv, 16, y, 2.6, tf, c, "none", 0, s)
            _lines(cv, [((22, y), (33, y))], tf, c, 2.5, s)
    elif name == "shield":
        v = [(24, 5), (40, 11), (40, 23), (40, 33), (33, 40), (24, 43), (15, 40), (8, 33), (8, 23), (8, 11), (24, 5)]
        _ipath(cv, v, [M, L, L, C4, C4, C4, C4, C4, C4, L, Z], tf, fc=t, ec=c, sw=3, s=s)
        _ipath(cv, [(16, 24), (22, 30), (32, 18)], [M, L, L], tf, ec=c, sw=4, s=s)
    elif name == "derm":
        _circle(cv, 20, 20, 14, tf, t, c, 3, s)
        v = [(14, 21), (13, 15), (19, 12), (24, 15), (29, 17), (28, 24), (23, 26), (18, 28), (15, 26), (14, 21)]
        _ipath(cv, v, [M, C4, C4, C4, C4, C4, C4, C4, C4, C4], tf, fc=c, ec="none", sw=0, s=s)
        _lines(cv, [((31, 31), (43, 43))], tf, c, 5, s)
    elif name == "chest":   # a pictogram, not a radiograph (fig01_icons.py:99-103)
        _rrect(cv, 6, 5, 36, 38, 4, tf, t, c, 2.5, s)
        for v in ([(21, 14), (15, 16), (12, 23), (12, 34), (12, 37), (15, 36), (21, 33), (21, 14)],
                  [(27, 14), (33, 16), (36, 23), (36, 34), (36, 37), (33, 36), (27, 33), (27, 14)]):
            _ipath(cv, v, [M, C4, C4, C4, C4, C4, C4, Z], tf, fc=c, ec="none", sw=0, s=s)
        _lines(cv, [((24, 9), (24, 21))], tf, c, 2.5, s)
    elif name == "states":
        _lines(cv, [((4, 24), (44, 24))], tf, c, 2, s)
        _circle(cv, 9, 24, 6.5, tf, WHITE, c, 2.5, s)
        _circle(cv, 24, 24, 6.5, tf, WHITE, c, 2.5, s)
        _ipath(cv, [(24, 17.5), (27.6, 17.5), (30.5, 20.4), (30.5, 24), (30.5, 27.6), (27.6, 30.5), (24, 30.5),
                    (24, 17.5)], [M, C4, C4, C4, C4, C4, C4, Z], tf, fc=c, ec="none", sw=0, s=s)
        _circle(cv, 39, 24, 6.5, tf, c, c, 2.5, s)
    else:
        raise KeyError(name)


def tier_icon(cv, tier, cx, cy, d=1.8):
    """Tier icons of Figure 1 (fig01_icons.py:110-124): check, half disc, cross, arrow."""
    c = TIER[tier]
    s = d * 16 / 15
    tf = Affine2D().scale(s / 16.0).translate(cx - s / 2, cy - s / 2)

    def seg(pts, sw=2.0):
        cv.add_patch(PathPatch(tf.transform_path(MPath(pts, [M] + [L] * (len(pts) - 1))), fc="none", ec=WHITE,
                               lw=sw * s / 16 / PT_MM, capstyle="round", joinstyle="round", zorder=7))
    if tier == "provisional":
        cv.add_patch(Circle((cx, cy), 6.5 * s / 16, fc=WHITE, ec=c, lw=2 * s / 16 / PT_MM, zorder=6))
        v = [(8, 1.5), (11.6, 1.5), (14.5, 4.4), (14.5, 8), (14.5, 11.6), (11.6, 14.5), (8, 14.5), (8, 1.5)]
        cv.add_patch(PathPatch(tf.transform_path(MPath(v, [M, C4, C4, C4, C4, C4, C4, Z])), fc=c, ec="none",
                               zorder=7))
        return
    cv.add_patch(Circle((cx, cy), 7.5 * s / 16, fc=c, ec="none", zorder=6))
    if tier == "certified":
        seg([(4.4, 8.3), (7, 10.8), (11.7, 5.6)])
    elif tier == "uncertified":
        seg([(5, 5), (11, 11)])
        seg([(11, 5), (5, 11)])
    else:
        seg([(4, 8), (11, 8)])
        seg([(8.5, 5), (11.5, 8), (8.5, 11)])
