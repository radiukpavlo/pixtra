"""Figure 1 of the article, simplified draft (D13): the PIXTRA overview diagram, generated as a draw.io file.

Canvas: W x H px (see below), printed at the full text width of 184.6 mm. Body text is 28 px, so the smallest printed
text is about 8 pt; titles are 30 px and the panel titles 33 px. Every text line is measured with the Century Gothic
metrics and must fit its box; the script stops otherwise. Text cells must not overlap one another.
The drawing shows no study image and no study value: the chest picture on the input canvas and under the map is a
drawing, and the icons are drawn in fig01_icons.py.
The stage numbers follow the five method steps of the text: 1 grid activations, 2 logit and exact map, 3 transition,
4 states and ordered rules, 5 certification.
Simplified from fig01_gen.py (round 6): the feature-map stack, the block-means label, the two-box pooled branch, the
lane tabs, the data and report lines, the per-column freeze locks and the five-box apply lane are gone; one comparator
box, one freeze band, one apply strip and a two-item legend remain.

Usage: python fig01_r2_gen.py <out.drawio>
Export: drawio -x -f pdf --crop -o out.pdf out.drawio ; drawio -x -f png -s 2 -o out.png out.drawio
"""
import html
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ttfmetrics import Font  # noqa: E402
from fig01_icons import icon, tier_icon, chest, uri  # noqa: E402

FONTS = {
    "": Font("__PIXTRA_DRIVE_ROOT_82179DA17054__/Windows/Fonts/GOTHIC.TTF"),
    "b": Font("__PIXTRA_DRIVE_ROOT_82179DA17054__/Windows/Fonts/GOTHICB.TTF"),
    "i": Font("__PIXTRA_DRIVE_ROOT_82179DA17054__/Windows/Fonts/GOTHICI.TTF"),
    "bi": Font("__PIXTRA_DRIVE_ROOT_82179DA17054__/Windows/Fonts/GOTHICBI.TTF"),
}
FAMILY = "Century Gothic"
FB, FT, FZ = 28, 30, 33  # body text, box and card titles, panel title
MIN_FS = FB
LH = 1.2
LB = FB * LH  # height of one body line
W = 1826
ZL, ZR = 6, W - 6  # left and right edges of the panels, zones and strips

# tokens (scripts/schematics/tokens.py)
INK, INK2, RULE, GRID, TINT, WHITE = "#24292F", "#57606A", "#C4CCD4", "#E1E6EB", "#F3F5F7", "#FFFFFF"
TEAL, TEAL_DARK, TEAL_WASH, APPLY_WASH = "#008FA8", "#015B6C", "#EAF5F8", "#F5F7F9"
TEAL_LIGHT = "#57BCD5"
TIER = {"certified": "#3E9B37", "provisional": "#B0569B", "uncertified": "#8C959F", "default": "#E8A317"}
HEAT = {"B": "#01628E", "b": "#7FB1C7", "n": "#E9E9E9", "r": "#CB9C85", "R": "#963A0B"}
# one colour for each stage: (strong, tint). Stages 1 and 2 (the grid-readout classifier) share the teal of PIXTRA;
# stage 4 keeps the purple of the named states, so the features B of stage 3 carry it too.
STAGE = {1: (TEAL_DARK, TEAL_WASH), 2: (TEAL_DARK, TEAL_WASH), "A": (TEAL_DARK, TEAL_WASH),
         3: ("#1F6FB5", "#E3EEF9"), 4: ("#6E56A6", "#ECE7F6"), 5: ("#2E7D32", "#E2F1E0")}

root = ET.Element("root")
ET.SubElement(root, "mxCell", id="0")
ET.SubElement(root, "mxCell", id="1", parent="0")
_ids = set()
_texts = []
_rects = []   # every cell that carries text: (name, x, y, w, h)
LABELS = []   # (name, plain text) of every text cell, in drawing order
FAILS = []


def _id(name):
    assert name not in _ids and name not in ("0", "1"), name
    _ids.add(name)
    return name


def vertex(name, x, y, w, h, style, value=""):
    c = ET.SubElement(root, "mxCell", id=_id(name), value=value, style=style, vertex="1", parent="1")
    ET.SubElement(c, "mxGeometry", x=str(round(x, 2)), y=str(round(y, 2)), width=str(round(w, 2)),
                  height=str(round(h, 2)), **{"as": "geometry"})
    return c


def line(name, pts, color=INK, sw=2.0, arrow=True, dashed=False, end_size=6):
    st = "html=1;rounded=0;strokeWidth=%s;strokeColor=%s;" % (sw, color)
    st += ("endArrow=block;endFill=1;endSize=%d;" % end_size) if arrow else "endArrow=none;"
    if dashed:
        st += "dashed=1;dashPattern=5 4;"
    c = ET.SubElement(root, "mxCell", id=_id(name), value="", style=st, edge="1", parent="1")
    g = ET.SubElement(c, "mxGeometry", relative="1", **{"as": "geometry"})
    ET.SubElement(g, "mxPoint", x=str(round(pts[0][0], 2)), y=str(round(pts[0][1], 2)), **{"as": "sourcePoint"})
    ET.SubElement(g, "mxPoint", x=str(round(pts[-1][0], 2)), y=str(round(pts[-1][1], 2)), **{"as": "targetPoint"})
    if len(pts) > 2:
        a = ET.SubElement(g, "Array", **{"as": "points"})
        for p in pts[1:-1]:
            ET.SubElement(a, "mxPoint", x=str(round(p[0], 2)), y=str(round(p[1], 2)))


# ---------------------------------------------------------------- text
def runs_of(item):
    """A line is a str or a list of runs; a run is a str or (text, flags)."""
    if isinstance(item, str):
        return [(item, "")]
    out = []
    for r in item:
        out.append((r, "") if isinstance(r, str) else (r[0], r[1]))
    return out


def run_width(text, flags, fs):
    key = "".join(k for k in "bi" if k in flags)
    f = FONTS[key]
    for ch in text:
        assert f.has(ch) or ch == " ", ("missing glyph", repr(ch), text)
    return f.width(text, fs)


def line_width(runs, fs):
    return sum(run_width(t, fl, fs) for t, fl in runs)


def tw(lines, fs=FB, sizes=None):
    """Width of the widest line, with the 2 % margin of the fit check."""
    return max(line_width(runs_of(ln), sizes[k] if sizes else fs) for k, ln in enumerate(lines)) * 1.02


def wrap(runs, fs, maxw):
    """Greedy word wrap that keeps the flags of each run. Returns a list of lines (lists of runs)."""
    words = []  # (text, flags, glue): glue is True when the word follows the previous one without a space
    prev_space = True
    for t, fl in runs_of(runs):
        parts = t.split(" ")
        for i, p in enumerate(parts):
            if p == "":
                continue
            glue = (i == 0 and not t.startswith(" ") and bool(words) and not prev_space)
            words.append((p, fl, glue))
        prev_space = t.endswith(" ")
    lines, cur = [], []

    def width_of(seq):
        return sum(run_width(("" if (k == 0 or g) else " ") + t, fl, fs) for k, (t, fl, g) in enumerate(seq))

    for wd in words:
        trial = cur + [wd]
        if cur and width_of(trial) * 1.02 > maxw and not wd[2]:
            lines.append(cur)
            cur = [wd]
        else:
            cur = trial
    if cur:
        lines.append(cur)
    out = []
    for seq in lines:
        out.append([(("" if (k == 0 or g) else " ") + t, fl) for k, (t, fl, g) in enumerate(seq)])
    return out


def to_html(lines, fs, sizes=None):
    parts = []
    for k, ln in enumerate(lines):
        s = ""
        for t, fl in runs_of(ln):
            core = t.strip(" ")
            lead = " " * (len(t) - len(t.lstrip(" ")))
            trail = " " * (len(t) - len(t.rstrip(" "))) if core else ""
            e = html.escape(core, quote=False)
            if "b" in fl:
                e = "<b>" + e + "</b>"
            if "i" in fl:
                e = "<i>" + e + "</i>"
            s += lead.replace(" ", "&nbsp;") + e + trail.replace(" ", "&nbsp;")
        if sizes and sizes[k] != fs:
            s = '<span style="font-size:%dpx">%s</span>' % (sizes[k], s)
        parts.append(s)
    return "<br>".join(parts)


def plain(lines):
    return " / ".join(" ".join("".join(t for t, _ in runs_of(ln)).split()) for ln in lines)


def check_fit(name, lines, fs, w, h, sizes=None, pad=0):
    tot = 0.0
    for k, ln in enumerate(lines):
        f = sizes[k] if sizes else fs
        assert f >= MIN_FS, (name, "font below the minimum", f)
        lw = line_width(runs_of(ln), f) * 1.02
        if lw > w - 2 * pad + 0.5:
            FAILS.append((name, "line too wide", round(lw), w - 2 * pad, ln))
        tot += f * LH
    if tot > h + 0.5:
        FAILS.append((name, "text too tall", round(tot), h))
    _texts.append((name, len(lines), round(tot), h))
    LABELS.append((name, plain(lines)))
    return tot


def text(name, x, y, w, h, lines, fs=FB, color=INK, align="left", valign="top", sizes=None):
    check_fit(name, lines, fs, w, h, sizes)
    _rects.append((name, x, y, w, h))
    st = ("text;html=1;whiteSpace=nowrap;spacing=0;strokeColor=none;fillColor=none;fontFamily=%s;fontSize=%d;"
          "fontColor=%s;align=%s;verticalAlign=%s;" % (FAMILY, fs, color, align, valign))
    vertex(name, x, y, w, h, st, to_html(lines, fs, sizes))


def box(name, x, y, w, h, lines=None, fs=FB, color=INK, fill=WHITE, stroke=INK, sw=2.0, dashed=False, arc=10,
        sizes=None, pad=10, valign="middle", shadow=False, shift=0):
    """shift: the text is centred to the right of the corner badge (draw.io spacingLeft)."""
    st = ("rounded=1;absoluteArcSize=1;arcSize=%d;html=1;whiteSpace=nowrap;spacing=0;fillColor=%s;strokeColor=%s;"
          "strokeWidth=%s;fontFamily=%s;fontSize=%d;fontColor=%s;align=center;verticalAlign=%s;"
          % (arc, fill, stroke, sw, FAMILY, fs, color, valign))
    if shift:
        st += "spacingLeft=%d;" % shift
    if dashed:
        st += "dashed=1;dashPattern=5 4;"
    if shadow:
        st += "shadow=1;"
    val = ""
    if lines:
        check_fit(name, lines, fs, w - shift, h, sizes, pad)
        _rects.append((name, x, y, w, h))
        val = to_html(lines, fs, sizes)
    vertex(name, x, y, w, h, st, val)


def rect(name, x, y, w, h, fill, stroke="none", sw=1.0, dashed=False, arc=0):
    st = "html=1;fillColor=%s;strokeColor=%s;strokeWidth=%s;" % (fill, stroke, sw)
    st += ("rounded=1;absoluteArcSize=1;arcSize=%d;" % arc) if arc else "rounded=0;"
    if dashed:
        st += "dashed=1;dashPattern=5 4;"
    vertex(name, x, y, w, h, st)


def ellipse(name, x, y, w, h, fill, stroke="none", sw=1.0, lines=None, fs=FB, color=WHITE):
    st = ("ellipse;html=1;whiteSpace=nowrap;spacing=0;fillColor=%s;strokeColor=%s;strokeWidth=%s;fontFamily=%s;"
          "fontSize=%d;fontColor=%s;align=center;verticalAlign=middle;" % (fill, stroke, sw, FAMILY, fs, color))
    val = ""
    if lines:
        check_fit(name, lines, fs, w, h)
        _rects.append((name, x, y, w, h))
        val = to_html(lines, fs)
    vertex(name, x, y, w, h, st, val)


def disc(name, x, y, n, color=INK):
    ellipse(name, x, y, 38, 38, color, lines=[[(str(n), "b")]], fs=FB)


def image(name, x, y, w, h, data, opacity=None):
    st = "shape=image;html=1;imageAspect=0;aspect=fixed;image=%s;" % data
    if opacity is not None:
        st += "opacity=%d;" % opacity
    vertex(name, x, y, w, h, st)


def badge(name, bx, by, icon_name, color, tint=WHITE):
    """A round icon badge centred at (bx, by), set on the top-left corner of a box."""
    ellipse(name + "_b", bx - 23, by - 23, 46, 46, WHITE, color, 2.5)
    image(name + "_i", bx - 15, by - 15, 30, 30, icon(icon_name, color, tint))


def card(name, x, y, w, h, n, title, icon_name, fs=FT):
    """A stage card: a header band in the colour of the stage, a numbered disc, the title and the icon of the stage."""
    color, tint = STAGE[n]
    vertex(name + "_shadow", x, y, w, h, "rounded=1;absoluteArcSize=1;arcSize=10;html=1;fillColor=%s;strokeColor=none;"
           "shadow=1;" % tint)
    rect(name + "_body", x, y + 44, w, h - 44, WHITE, arc=10)
    rect(name + "_sq", x, y + 54, w, 20, WHITE)
    vertex(name, x, y, w, h, "rounded=1;absoluteArcSize=1;arcSize=10;html=1;fillColor=none;strokeColor=%s;"
           "strokeWidth=2;" % color)
    line(name + "_rule", [(x, y + 54), (x + w, y + 54)], color, 1.2, arrow=False)
    if isinstance(n, int):
        disc(name + "_disc", x + 10, y + 8, n, color)
        tx = x + 58
    else:
        tx = x + 14
    text(name + "_title", tx, y + 9, w - (tx - x) - 54, 36, [[(title, "b")]], fs, INK, valign="middle")
    image(name + "_icon", x + w - 50, y + 8, 38, 38, icon(icon_name, color, tint))


def card_min(title):
    """Narrowest card that holds its disc, its title and its icon."""
    return 58 + math.ceil(tw([[(title, "b")]], FT)) + 54


def panel(name, x0, x1, n, title, icon_name):
    """A numbered panel of the top row (stages 1 and 2). Returns the right end of its title."""
    vertex(name, x0, OY, x1 - x0, Z1B - OY, "rounded=1;absoluteArcSize=1;arcSize=12;html=1;fillColor=%s;"
           "gradientColor=%s;gradientDirection=south;strokeColor=%s;strokeWidth=2;" % (TEAL_WASH, WHITE, TEAL))
    disc(name + "_disc", x0 + 12, OY + 9, n, STAGE[n][0])
    t = [[(title, "b")]]
    tt = math.ceil(tw(t, FZ)) + 4
    text(name + "_title", x0 + 62, OY + 8, tt, 40, t, FZ, INK, valign="middle")
    image(name + "_icon", x1 - 50, OY + 8, 38, 38, icon(icon_name, STAGE[n][0], STAGE[n][1]))
    return x0 + 62 + tt


def grid(name, x, y, w, h, nx, ny, color, sw=1.0):
    for i in range(1, nx):
        xx = round(x + w * i / nx, 2)
        line("%s_v%d" % (name, i), [(xx, y), (xx, y + h)], color, sw, arrow=False)
    for j in range(1, ny):
        yy = round(y + h * j / ny, 2)
        line("%s_h%d" % (name, j), [(x, yy), (x + w, yy)], color, sw, arrow=False)


def lock(name, cx, cy, color=INK):
    image(name, cx - 14, cy - 16, 28, 28, icon("lock", color, WHITE if color != WHITE else INK))


def marker(name, x, y, kind, body, maxw, fs=FB):
    """A square marker and a note: kind 'new' (new in PIXTRA) or 'old' (inherited). Returns the height."""
    if kind == "new":
        rect(name + "_m", x, y + 7, 20, 20, TEAL)
        col = TEAL_DARK
    else:
        rect(name + "_m", x + 1, y + 8, 18, 18, WHITE, INK2, 2)
        col = INK2
    lines = wrap(body, fs, maxw - 30)
    hh = len(lines) * fs * LH
    text(name + "_t", x + 30, y, min(maxw - 30, math.ceil(tw(lines, fs)) + 4), hh + 1, lines, fs, col)
    return hh


CHIP_H = 36


def chip_w(word):
    return round(30 + run_width(word, "", FB) * 1.02 + 8)


def chip(name, x, y, word):
    col = TIER[word]
    w = chip_w(word)
    rect(name + "_bg", x, y, w, CHIP_H, WHITE, col, 2, arc=18)
    image(name + "_dot", x + 6, y + 8, 20, 20, tier_icon(word, col))
    text(name + "_t", x + 30, y + 1, w - 34, CHIP_H - 2, [word], FB, INK, valign="middle")
    return w


# ---------------------------------------------------------------- vertical plan
OY = 6                        # top of the two panels of the top row
CY1 = OY + 140                # axis of the main flow of the top row
PS = 140                      # the drawn input canvas
Z1B = CY1 + 188               # bottom of the top row
TRUNK_Y = Z1B + 25            # trunk from the row of A to matrix A
Z2 = Z1B + 50                 # middle row: matrix A and stages 3 to 5
CT, CH = Z2 + 10, 244
Z2B = CT + CH + 10
BY, BH = Z2B + 10, 44         # freeze band
AY, AH = BY + BH + 10, 56     # apply strip
LY = AY + AH + 10             # legend
H = LY + 42

rect("background", 0, 0, W, H, WHITE)

# ---------------------------------------------------------------- top row: horizontal plan
PX = ZL + 22                  # input canvas
PCX = PX + PS / 2
BBX, BBW = PX + PS + 38, 222  # backbone
SPLIT = BBX + BBW + 30        # the comparator branch leaves the main flow here
GNX, GNW, SHIFT = SPLIT + 28, 276, 22
BKX, BKS = GNX + GNW + 32, 100   # 4 x 4 activation grid (front sheet)
NAR, ARC = 10, 16             # one row of A: 10 cells
ARX = BKX + BKS + 14 + 30
ARW = NAR * ARC
P1R = ARX + ARW + 16          # right edge of panel 1
P2L = P1R + 26                # left edge of panel 2
GHX, GHW = P2L + 24, 330      # grid head
HMS = 120                     # exact map
HMX = ZR - 14 - (HMS / 2 + 71)
LGX = (GHX + GHW + HMX) / 2 - 40
ARROW2 = (HMX - GHX - GHW - 80) / 2
if ARROW2 < 32:
    FAILS.append(("panel 2 arrows too short", ARROW2))
TX = ARX + ARC * 7 + ARC / 2                # the trunk leaves the row of A here

# ---------------------------------------------------------------- panel 1: grid activations
p1_end = panel("panel1", ZL, P1R, 1, "Grid activations", "grid")
pw = math.ceil(run_width("PIXTRA starts at the pixels", "b", FB) * 1.02) + 4
rect("canvas_start_bg", p1_end + 24, OY + 9, pw + 32, 38, TEAL_DARK, arc=19)
text("canvas_start", p1_end + 40, OY + 11, pw, 34, [[("PIXTRA starts at the pixels", "b")]], FB, WHITE,
     valign="middle")
if p1_end + 24 + pw + 32 > P1R - 60:
    FAILS.append(("ribbon runs into the panel icon", p1_end + pw))

vertex("canvas_shadow", PX, CY1 - PS / 2, PS, PS, "rounded=0;html=1;fillColor=%s;strokeColor=none;shadow=1;" % WHITE)
image("canvas_shape", PX, CY1 - PS / 2, PS, PS, uri(chest(PS)))
grid("canvas_grid", PX, CY1 - PS / 2, PS, PS, 4, 4, WHITE, 1.6)
rect("canvas", PX, CY1 - PS / 2, PS, PS, "none", TEAL, 3)
cl = ["512 \u00d7 512 canvas, 4 \u00d7 4 grid"]
CLW = math.ceil(tw(cl)) + 4
CLY = CY1 + PS / 2 + 6
text("canvas_label", PX, CLY, CLW, LB + 1, cl, FB, INK)
cn = ["schematic drawing,", "not a radiograph"]
text("canvas_note", PX, CLY + LB + 1, math.ceil(tw(cn)) + 4, 2 * LB + 1, cn, FB, INK2)
if CLY + 3 * LB + 2 > Z1B - 4:
    FAILS.append(("canvas labels run out of panel 1", CLY + 3 * LB))
if PX + CLW > SPLIT - 20:
    FAILS.append(("canvas label runs into the comparator branch", PX + CLW))

box("backbone", BBX, CY1 - 56, BBW, 112, [[("Backbone", "b")], "ConvNeXt-Tiny", "or ResNet-50"], FB,
    sizes=[FT, FB, FB], shadow=True)
badge("backbone_badge", BBX + 2, CY1 - 56, "net", INK, TINT)

box("gridneck", GNX, CY1 - 48, GNW, 96, [[("Grid bottleneck", "b")], "32 channels"], FB,
    stroke=TEAL, sw=2.5, sizes=[FT, FB], shadow=True, shift=SHIFT)
badge("gridneck_badge", GNX + 2, CY1 - 48, "grid", TEAL_DARK, TEAL_WASH)

rect("blocks_back", BKX + 14, CY1 - BKS / 2 - 14, BKS, BKS, WHITE, TEAL, 1.2)
rect("blocks_mid", BKX + 7, CY1 - BKS / 2 - 7, BKS, BKS, WHITE, TEAL, 1.2)
rect("blocks", BKX, CY1 - BKS / 2, BKS, BKS, WHITE, TEAL, 2)
grid("blocks_grid", BKX, CY1 - BKS / 2, BKS, BKS, 4, 4, TEAL, 1.2)

al = [["one row of ", ("A", "b")]]
ALW = math.ceil(tw(al)) + 4
text("arow_label", ARX + ARW / 2 - ALW / 2, CY1 - 18 - 4 - 36, ALW, 36, al, FB, INK, align="center",
     valign="bottom")
for k in range(NAR):
    fill = TEAL_LIGHT if k in (1, 4, 5, 8) else (TEAL_WASH if k in (2, 7) else WHITE)
    rect("arow_%d" % k, ARX + ARC * k, CY1 - 18, ARC, 36, fill, TEAL, 1.2)

# comparator: one dashed box under the grid bottleneck, fed from the backbone
cmp_lines = [[("Comparator", "b")], ["standard pooling (GAP), CAM head"]]
CMW = math.ceil(tw(cmp_lines)) + 24
CMY, CMH = CY1 + 48 + 24, 2 * LB + 14
CYL = CMY + CMH / 2
box("comparator", GNX, CMY, CMW, CMH, cmp_lines, FB, color=INK2, stroke=INK2, sw=1.5, dashed=True)
if GNX + CMW > TX - 24:
    FAILS.append(("comparator runs into the trunk", GNX + CMW, TX))
if CMY + CMH > Z1B - 8:
    FAILS.append(("comparator runs out of panel 1", CMY + CMH))

line("a_canvas_backbone", [(PX + PS + 2, CY1), (BBX, CY1)])
line("a_backbone_gridneck", [(BBX + BBW, CY1), (GNX, CY1)])
line("a_split_comparator", [(SPLIT, CY1 + 4), (SPLIT, CYL), (GNX, CYL)], INK2, dashed=True)
ellipse("split_dot", SPLIT - 4, CY1 - 4, 8, 8, INK)
line("a_gridneck_blocks", [(GNX + GNW, CY1), (BKX, CY1)], TEAL)
line("a_blocks_arow", [(BKX + BKS + 14, CY1), (ARX, CY1)], TEAL)

# ---------------------------------------------------------------- panel 2: logit and exact map
panel("panel2", P2L, ZR, 2, "Logit and exact map", "target")
head_lines = [[("Grid head", "b")]] + wrap("a weight per channel and position", FB, GHW - 20)
GHH = FT * LH + (len(head_lines) - 1) * LB + 14
box("gridhead", GHX, CY1 - GHH / 2, GHW, GHH, head_lines, FB, stroke=TEAL, sw=2.5,
    sizes=[FT] + [FB] * (len(head_lines) - 1), shadow=True)
badge("gridhead_badge", GHX + 2, CY1 - GHH / 2, "sigma", TEAL_DARK, TEAL_WASH)
ellipse("logit", LGX, CY1 - 40, 80, 80, WHITE, INK, 2, [["logit"]], FB, INK)

HMY = CY1 - HMS / 2
vertex("heat_shadow", HMX, HMY, HMS, HMS, "rounded=0;html=1;fillColor=%s;strokeColor=none;shadow=1;" % WHITE)
image("heat_chest", HMX, HMY, HMS, HMS, uri(chest(HMS)))
heat = "nnrn" "nBbn" "rbBn" "nnnn"
HC = HMS / 4
for k, ch in enumerate(heat):
    vertex("heat_%d" % k, HMX + HC * (k % 4), HMY + HC * (k // 4), HC, HC,
           "rounded=0;html=1;fillColor=%s;strokeColor=%s;strokeWidth=1.5;opacity=%d;"
           % (HEAT[ch], WHITE, 55 if ch == "n" else 82))
rect("heat_frame", HMX, HMY, HMS, HMS, "none", INK, 2)
KY = HMY + HMS + 4
KCX = HMX + HMS / 2
text("heat_minus", KCX - 45 - 2 - 24, KY, 24, 34, ["\u2212"], FB, INK, align="center", valign="middle")
for k, ch in enumerate("RrnbB"):
    rect("heat_key_%d" % k, KCX - 45 + 18 * k, KY + 9, 18, 16, HEAT[ch], WHITE, 1)
text("heat_plus", KCX + 45 + 2, KY, 24, 34, ["+"], FB, INK, align="center", valign="middle")

ATY = CY1 + GHH / 2 + 14
ATW = KCX - 71 - 16 - GHX
ath = marker("attr", GHX, ATY, "new", "position-specific head: the logit minus its bias splits exactly over the 16 grid positions", ATW)
if ATY + ath > Z1B - 8:
    FAILS.append(("attribution note runs out of panel 2", ATY + ath))

line("a_arow_head", [(ARX + ARW, CY1), (GHX, CY1)], TEAL)
line("a_head_logit", [(GHX + GHW, CY1), (LGX, CY1)], INK)
line("a_logit_map", [(LGX + 80, CY1), (HMX, CY1)], TEAL)

# ---------------------------------------------------------------- middle row: matrix A and stages 3 to 5
XA0, XEND = ZL + 10, ZR - 10
WA = max(190, card_min("Matrix A") - 44)
SEGP = 12
seg_words = (("absent", "#D8DEE4"), ("uncertain", WHITE), ("present", "#CFC4E8"))
SEGW = sum(math.ceil(run_width(wd, "", FB) * 1.02) + SEGP for wd, _ in seg_words)
rows4 = [
    ([("1", "b"), "   IF \u2026 AND \u2026 THEN class"], INK2),
    ([("\u2026", "b"), "   IF \u2026 THEN class"], INK2),
    (["default rule"], TIER["default"]),
]
W3 = max(card_min("Transition T"), 400)
W4 = max(card_min("States and ordered rules"), 24 + SEGW, 40 + math.ceil(tw([rows4[0][0]])) + 1)
CHIPS = ("certified", "provisional", "uncertified")
W5 = max(card_min("Certification"), 24 + sum(chip_w(c) for c in CHIPS) + 2 * 6)
GAP2 = (XEND - XA0 - (WA + W3 + W4 + W5)) / 3
if GAP2 > 60:                 # extra width goes to the cards with prose
    extra = 3 * (GAP2 - 60)
    W3 += extra / 2
    W5 += extra / 2
    GAP2 = 60
if GAP2 < 40:
    FAILS.append(("middle row too wide", GAP2))
XA = XA0
X3 = XA + WA + GAP2
X4 = X3 + W3 + GAP2
X5 = X4 + W4 + GAP2
ACX = XA + WA / 2

# trunk: the row of A becomes the activation matrix of the audit
line("a_trunk", [(TX, CY1 + 18), (TX, TRUNK_Y), (ACX, TRUNK_Y), (ACX, CT)], INK, 2.5)
cw0 = math.ceil(run_width("SEMTRA and CARDIA-X start here", "b", FB) * 1.02) + 4
rect("corridor_bg", ACX + 40, TRUNK_Y - 19, cw0 + 32, 38, WHITE, INK2, 2, arc=19)
text("corridor_old", ACX + 56, TRUNK_Y - 17, cw0, 34, [[("SEMTRA and CARDIA-X start here", "b")]], FB,
     INK2, valign="middle")
if ACX + 40 + cw0 + 32 > TX - 40:
    FAILS.append(("corridor ribbon too long for the trunk", ACX + cw0))

rect("zone2", ZL, Z2, ZR - ZL, Z2B - Z2, TINT, RULE, 1.5, arc=12)
CY2 = CT + CH / 2 + 10
BODY = CT + 66
MK = CT + CH - 46             # the marker row at the foot of a card

# matrix A
card("amatrix", XA, CT, WA, CH, "A", "Matrix A", "matrix")
for r in range(5):
    for c in range(8):
        v = (r * 5 + c * 3 + (r * c) % 4) % 7
        fill = TEAL_LIGHT if v in (0,) else (TEAL_WASH if v in (2, 5) else WHITE)
        rect("am_%d_%d" % (r, c), XA + (WA - 160) / 2 + 20 * c, CT + 68 + 18 * r, 20, 18, fill, TEAL, 1)
text("amatrix_note", XA, CT + 168, WA, 2 * LB + 1, ["one row", "per image"], FB, INK2, align="center")
if CT + 168 + 2 * LB > CT + CH - 4:
    FAILS.append(("matrix A note too tall",))

# stage 3: transition
card("card3", X3, CT, W3, CH, 3, "Transition T", "transition")
h3 = marker("s3_old", X3 + 12, BODY, "old", ["features ", ("B", "b"), " reconstructed from ", ("A", "b")], W3 - 24)
GW, GP = 42, 90
gx0 = X3 + (W3 - (2 * GP + GW)) / 2
GY = round((BODY + h3 + MK) / 2 - GW / 2)
if GY < BODY + h3 + 6 or GY + GW > MK - 6:
    FAILS.append(("card 3 glyphs collide", GY))
for k, (lab, col, fl) in enumerate([("A", TEAL_DARK, TEAL_WASH), ("T", STAGE[3][0], STAGE[3][1]),
                                    ("B", STAGE[4][0], STAGE[4][1])]):
    box("s3_g%d" % k, gx0 + GP * k, GY, GW, GW, [[(lab, "b")]], FB, fill=fl, stroke=col, sw=2, arc=6, pad=2)
line("s3_ga", [(gx0 + GW, GY + GW / 2), (gx0 + GP, GY + GW / 2)])
line("s3_gb", [(gx0 + GP + GW, GY + GW / 2), (gx0 + 2 * GP, GY + GW / 2)])
marker("s3_new", X3 + 12, MK, "new", "cross-fitted", W3 - 24)

# stage 4: named states and the ordered rulebook
card("card4", X4, CT, W4, CH, 4, "States and ordered rules", "rulebook")
SB = CT + 70
sx = X4 + (W4 - SEGW) / 2
for k, (wd, fl) in enumerate(seg_words):
    w = math.ceil(run_width(wd, "", FB) * 1.02) + SEGP
    box("s4_bar_%d" % k, sx, SB, w, 38, [wd], FB, fill=fl, stroke=INK2, sw=1.2, arc=0, pad=2)
    if k:
        line("s4_cut%d" % k, [(sx, SB - 8), (sx, SB + 46)], STAGE[4][0], 2.5, arrow=False)
    sx += w
RY0, RH, RS = SB + 38 + 14, 34, 38
for k, (ln, col) in enumerate(rows4):
    ry = RY0 + RS * k
    rect("s4_row%d" % k, X4 + 10, ry, W4 - 20, RH, "#FFF8E8" if k == 2 else WHITE, col, 2 if k == 2 else 1.2, arc=6)
    if k == 2:
        rect("s4_row2_m", X4 + 20, ry + 7, 20, 20, TEAL)
        text("s4_row2_t", X4 + 50, ry, W4 - 70, RH, [ln], FB, INK, valign="middle")
    else:
        text("s4_row%d_t" % k, X4 + 20, ry, W4 - 40, RH, [ln], FB, INK, valign="middle")
if RY0 + 2 * RS + RH > CT + CH - 6:
    FAILS.append(("card 4 rows run out of the card", RY0 + 2 * RS + RH))

# stage 5: certification
card("card5", X5, CT, W5, CH, 5, "Certification", "shield")
l5 = wrap("rules are tested on held-out images", FB, W5 - 24)
text("s5_body", X5 + 12, BODY, W5 - 24, len(l5) * LB + 1, l5, FB, INK)
CY5 = round((BODY + len(l5) * LB + MK) / 2 - CHIP_H / 2)
cx = X5 + 12
for k, wd in enumerate(CHIPS):
    cx += chip("s5_c%d" % (k + 1), cx, CY5, wd) + 6
if cx - 6 > X5 + W5 - 10:
    FAILS.append(("card 5 chips too wide", cx, X5 + W5))
if CY5 < BODY + len(l5) * LB + 4 or CY5 + CHIP_H > MK - 4:
    FAILS.append(("card 5 chips collide", CY5))
marker("s5_new", X5 + 12, MK, "new", "tiers from held-out agreement", W5 - 24)

line("a_A_T", [(XA + WA, CY2), (X3, CY2)])
line("a_T_S", [(X3 + W3, CY2), (X4, CY2)])
line("a_S_C", [(X4 + W4, CY2), (X5, CY2)])

# ---------------------------------------------------------------- freeze band
rect("freeze_band", 0, BY, W, BH, INK, INK, 1.5)
lock("freeze_lock", XA0 + 20, BY + 22, WHITE)
fz = [[("FREEZE: ", "b"), "encoders, transitions, cut-points, rulebooks, tiers"]]
text("freeze_t", XA0 + 46, BY + 5, math.ceil(tw(fz)) + 4, 34, fz, FB, WHITE, valign="middle")

# ---------------------------------------------------------------- apply strip
rect("apply", ZL, AY, ZR - ZL, AH, APPLY_WASH, INK2, 1.5, dashed=True, arc=12)
items = [
    ("held", [["Held-out image"]]),
    ("frozen", [["frozen pipeline"]]),
    ("match", [["first matching rule"]]),
    ("route", [[("route: ", "b"), "the deciding rule and its tier (or the default rule)"]]),
]
iw = [math.ceil(tw(ln)) + 24 for _, ln in items]
ARR = min(90, (ZR - ZL - 28 - sum(iw)) / 3)
if ARR < 36:
    FAILS.append(("apply strip too long", ARR))
x = ZL + 14
for k, ((key, ln), w) in enumerate(zip(items, iw)):
    box("ap_" + key, x, AY + 8, w, AH - 16, ln, FB, fill=WHITE, stroke=INK, sw=1.5, arc=8)
    if k:
        line("ap_a%d" % k, [(x - ARR, AY + AH / 2), (x, AY + AH / 2)], INK, 2, dashed=True)
    x += w + ARR

# ---------------------------------------------------------------- legend
marker("leg_new", ZL + 10, LY, "new", "new in PIXTRA", 420)
x = ZL + 10 + 30 + run_width("new in PIXTRA", "", FB) * 1.02 + 44
marker("leg_old", x, LY, "old", "inherited", 300)

# ---------------------------------------------------------------- checks: overlapping text cells
for i in range(len(_rects)):
    n1, x1, y1, w1, h1 = _rects[i]
    for j in range(i + 1, len(_rects)):
        n2, x2, y2, w2, h2 = _rects[j]
        if x1 < x2 + w2 - 1 and x2 < x1 + w1 - 1 and y1 < y2 + h2 - 1 and y2 < y1 + h1 - 1:
            FAILS.append(("text cells overlap", n1, n2))
for nm, x_, y_, w_, h_ in _rects:
    if x_ < 0 or y_ < 0 or x_ + w_ > W or y_ + h_ > H:
        FAILS.append(("text cell outside the canvas", nm))

# ---------------------------------------------------------------- write
mx = ET.Element("mxfile", host="drawio", version="26.0.0")
dg = ET.SubElement(mx, "diagram", name="Figure 1", id="figure01")
gm = ET.SubElement(dg, "mxGraphModel", dx="0", dy="0", grid="0", gridSize="10", guides="1", tooltips="1", connect="1",
                   arrows="1", fold="1", page="1", pageScale="1", pageWidth=str(W), pageHeight=str(H), math="0",
                   shadow="0")
gm.append(root)
ET.indent(mx, space=" ")
for f in FAILS:
    print("FIT FAILURE:", f)
assert not FAILS, "layout check failed"
out = sys.argv[1]
with open(out, "w", encoding="UTF-8", errors="xmlcharrefreplace", newline="\n") as fh:  # LF on every platform
    fh.write("<?xml version='1.0' encoding='UTF-8'?>\n")
    ET.ElementTree(mx).write(fh, encoding="unicode")
sys.stdout.reconfigure(encoding="utf-8")
nums = sorted(set(re.findall(r"\d+", " ".join(t for _, t in LABELS))), key=int)
print("cells:", len(_ids), "| text cells:", len(LABELS), "| canvas:", W, "x", H, "| print: 184.6 x %.1f mm"
      % (H * 184.6 / W), "| written:", out)
print("panel 2 arrows", round(ARROW2, 1), "| middle row WA W3 W4 W5 gap =", WA, round(W3), W4, round(W5), round(GAP2, 1),
      "| strip arrows", round(ARR, 1), "| numbers in labels:", nums)
for nm, t in LABELS:
    print("LABEL", nm, "|", t)
