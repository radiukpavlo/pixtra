"""Figure S1 of the supplement: the cohort flow, generated as a draw.io file in the family of Figures 1 and 2.

PI FINAL 20261124-2214: Figure S1 is redrawn with the generator of Figures 1-2, in their style, with no count and no
value in the drawing. Canvas: 1830 px wide for a printed width of 184.6 mm (1 px = 0.1009 mm), so the smallest text,
28 px, prints at 8.0 pt (PI FINAL 20261212-1222: smallest printed text about 8 pt; same content, larger text, reflowed).
Every text line is measured with the Century Gothic metrics and must fit its box; the script stops otherwise.
Every label restates a label of figures/spec/figure_s1.yaml or the key table of supply.tex (fig:s_flow). The letters
a-k key exactly the rows of that table, whose counts are result slots, so the drawing holds no count. No label holds
a digit except the dataset name "ISIC 2017". No image is drawn: the only pictures are pictograms of fig01_icons.py.

Usage: python figure_s1_gen.py [<out.drawio>]   (default: figure_s1_cohort_flow.drawio beside this script)
Source checks: FIGURE_S1_SPEC=<figure_s1.yaml> and SUPPLY_TEX=<supply.tex>; when unset, the repository layout is tried
(../../figures/spec/figure_s1.yaml and ../../supply.tex from this folder); a check that finds no file says "skipped".
Needs fig01_icons.py and ttfmetrics.py (unchanged copies from the Figure 1 folder) in the same folder.
Helpers copied from fig01_gen.py (round 5, 577 lines): FONTS 23-28, tokens 35-36, _id 52-55, vertex 58-62,
line 65-77, runs_of 81-88, run_width 91-96, line_width 99-100, to_html 135-152, check_fit 155-167, text 170-174
(plus the digit check), rect 193-198, ellipse 201-208 (plus the digit check), image 215-219, lock 256-257, the
writer 563-576. set_card adapts card 228-244; disc adapts disc 211-212 (INK, 36 px).
"""
import html
import os
import re
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ttfmetrics import Font  # noqa: E402
from fig01_icons import icon  # noqa: E402

FONTS = {
    "": Font("__PIXTRA_DRIVE_ROOT_82179DA17054__/Windows/Fonts/GOTHIC.TTF"),
    "b": Font("__PIXTRA_DRIVE_ROOT_82179DA17054__/Windows/Fonts/GOTHICB.TTF"),
    "i": Font("__PIXTRA_DRIVE_ROOT_82179DA17054__/Windows/Fonts/GOTHICI.TTF"),
    "bi": Font("__PIXTRA_DRIVE_ROOT_82179DA17054__/Windows/Fonts/GOTHICBI.TTF"),
}
FAMILY = "Century Gothic"
W = 1830
H_MAX = round(1.10 * 846 / 1330.08 * W)  # at most 1.10 times the printed height of the 1846 px drawing
FS_BODY, FS_TITLE, FS_ZONE = 28, 31, 33  # were 22, 24 and 26 px; 28 px on 1830 px prints at 8.0 pt
MIN_FS = FS_BODY
LH = 1.2
ALLOWED_NAME = "ISIC 2017"  # the only digits a label may hold, and only as this exact dataset name

# tokens of Figures 1-2 (fig01_gen.py:35-36)
INK, INK2, RULE, GRID, TINT, WHITE = "#24292F", "#57606A", "#C4CCD4", "#E1E6EB", "#F3F5F7", "#FFFFFF"
TEAL, TEAL_DARK, TEAL_WASH, APPLY_WASH = "#008FA8", "#015B6C", "#EAF5F8", "#F5F7F9"
# source pills: ISIC 2017 in the TEAL_DARK pill of Figure 1; the chest radiograph sources keep the colours of the
# present Figure S1 (figure_s1.py:116-118: CheXpert INK2, PadChest-GR and RSNA the PARTITION blues "development" and
# "external" of scripts/schematics/tokens.py:68-72), which encode the order of exposure (figures dossier 2.5)
DEV, EXT = "#6DA7EC", "#184F95"
# cards: the ISIC 2017 zone in the colours of stage 1 (teal), the chest radiograph zone neutral
ZONE_CARD = {"isic": (TEAL_DARK, TEAL_WASH), "cxr": (INK2, GRID)}

# ---------------------------------------------------------------- labels (keys of figures/spec/figure_s1.yaml)
SPEC = {
    "isic_tab": ("ISIC 2017", "dermoscopy; exploratory"),
    "cxr_tab": ("Chest radiographs", "preliminary; sealed sets dashed"),
    "isic": ("ISIC 2017",), "chexpert": ("CheXpert",), "padchest": ("PadChest-GR",), "rsna": ("RSNA",),
    "isic_train_title": ("Training split",), "isic_train_body": ("grouped by near-duplicate links",),
    "isic_folds_title": ("Outer folds",), "isic_folds_body": ("held-out fold; selection and gate roles",),
    "isic_val_title": ("Validation split",), "isic_val_body": ("official split",),
    "isic_cal_title": ("Full-train calibration",), "isic_cal_body": ("temperatures, thresholds, decoders",),
    "isic_test_title": ("Test split",), "isic_test_body": ("official split",),
    "isic_eval_title": ("Test evaluation",), "isic_eval_body": ("opened once, after the freeze",),
    "chx_train_title": ("Training split",), "chx_train_body": ("images stay on the workstation",),
    "chx_pre_title": ("Backbone pretraining",), "chx_pre_body": ("pretraining only",),
    "pc_train_title": ("Training split",), "pc_train_body": ("current frontal studies of adults",),
    "pc_folds_title": ("Outer folds",), "pc_folds_body": ("patient-grouped development set",),
    "pc_val_title": ("Validation split",), "pc_val_body": ("divided by a salted patient hash",),
    "pc_sel_title": ("Selection half",), "pc_sel_body": ("preliminary rule assessment",),
    "pc_gate_title": ("Gate half",), "pc_gate_body": ("sealed, not opened",),
    "pc_test_title": ("Test split",), "pc_test_body": ("preregistered held-out, sealed",),
    "pc_int_title": ("Internal test set",), "pc_int_body": ("registered confirmatory analysis",),
    "rsna_set_title": ("Pneumonia annotations",), "rsna_set_body": ("adults, by source metadata",),
    "rsna_ext_title": ("External cohort",), "rsna_ext_body": ("transport analysis; sealed",),
}
# the legend replaces the yaml footnote ("Letters key the counts in the table below the figure; dashed with a lock:
# sealed, not opened."), in the wording of the figures dossier 2.5; the caption of supply.tex says the same
LEGEND = ("letter = count in the table below", "dashed card with a lock = sealed, not opened")
# the key table under the drawing (supply.tex, fig:s_flow): letter, card, Set column
KEYS = (("a", "isic_train", "ISIC 2017 training split"), ("b", "isic_folds", "ISIC 2017 outer folds"),
        ("c", "isic_val", "ISIC 2017 validation split"), ("d", "isic_test", "ISIC 2017 test split"),
        ("e", "chx_train", "CheXpert training split"), ("f", "pc_train", "PadChest-GR training split"),
        ("g", "pc_folds", "PadChest-GR outer folds"), ("h", "pc_sel", "PadChest-GR selection half"),
        ("i", "pc_gate", "PadChest-GR gate half"), ("j", "pc_test", "PadChest-GR test split"),
        ("k", "rsna_set", "RSNA"))
KEY_OF = {card: letter for letter, card, _ in KEYS}
SEALED = {"pc_gate", "pc_test", "pc_int", "rsna_set", "rsna_ext"}
USED = set()


def T(key):
    USED.add(key)
    return SPEC[key][0]


root = ET.Element("root")
ET.SubElement(root, "mxCell", id="0")
ET.SubElement(root, "mxCell", id="1", parent="0")
_ids = set()
_texts = []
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
    ET.SubElement(g, "mxPoint", x=str(pts[0][0]), y=str(pts[0][1]), **{"as": "sourcePoint"})
    ET.SubElement(g, "mxPoint", x=str(pts[-1][0]), y=str(pts[-1][1]), **{"as": "targetPoint"})
    if len(pts) > 2:
        a = ET.SubElement(g, "Array", **{"as": "points"})
        for p in pts[1:-1]:
            ET.SubElement(a, "mxPoint", x=str(p[0]), y=str(p[1]))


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
    return tot


def no_digits(name, lines):
    """ASCII only, and no digit except in the exact name "ISIC 2017" (as figure_s1.py:52-59): no count, no date."""
    s = "".join(t for ln in lines for t, _ in runs_of(ln))
    if any(ord(ch) > 127 for ch in s):
        FAILS.append((name, "text is not ASCII"))
    if re.search(r"\d", s.replace(ALLOWED_NAME, "")):
        FAILS.append((name, "a digit outside the name " + ALLOWED_NAME))


def text(name, x, y, w, h, lines, fs=FS_BODY, color=INK, align="left", valign="top", sizes=None):
    no_digits(name, lines)
    check_fit(name, lines, fs, w, h, sizes)
    st = ("text;html=1;whiteSpace=nowrap;spacing=0;strokeColor=none;fillColor=none;fontFamily=%s;fontSize=%d;"
          "fontColor=%s;align=%s;verticalAlign=%s;" % (FAMILY, fs, color, align, valign))
    vertex(name, x, y, w, h, st, to_html(lines, fs, sizes))


def rect(name, x, y, w, h, fill, stroke="none", sw=1.0, dashed=False, arc=0):
    st = "html=1;fillColor=%s;strokeColor=%s;strokeWidth=%s;" % (fill, stroke, sw)
    st += ("rounded=1;absoluteArcSize=1;arcSize=%d;" % arc) if arc else "rounded=0;"
    if dashed:
        st += "dashed=1;dashPattern=5 4;"
    vertex(name, x, y, w, h, st)


def ellipse(name, x, y, w, h, fill, stroke="none", sw=1.0, lines=None, fs=FS_BODY, color=WHITE):
    st = ("ellipse;html=1;whiteSpace=nowrap;spacing=0;fillColor=%s;strokeColor=%s;strokeWidth=%s;fontFamily=%s;"
          "fontSize=%d;fontColor=%s;align=center;verticalAlign=middle;" % (fill, stroke, sw, FAMILY, fs, color))
    val = ""
    if lines:
        no_digits(name, lines)
        check_fit(name, lines, fs, w, h)
        val = to_html(lines, fs)
    vertex(name, x, y, w, h, st, val)


def image(name, x, y, w, h, data, opacity=None):
    st = "shape=image;html=1;imageAspect=0;aspect=fixed;image=%s;" % data
    if opacity is not None:
        st += "opacity=%d;" % opacity
    vertex(name, x, y, w, h, st)


LOCK = 32  # was 28 px, grown with the text


def lock(name, cx, cy, color=INK, halo=None, size=LOCK):
    image(name, cx - size / 2, cy - size / 2 - 2, size, size, icon("lock", color, WHITE if color != WHITE else INK))


# ---------------------------------------------------------------- components of this figure
DISC = 36  # was 32 px: holds a 28 px letter


def disc(name, x, y, letter, d=DISC):
    """A letter key: an INK disc with a white bold letter (a count in the table, never a stage number)."""
    ellipse(name, x, y, d, d, INK, lines=[[(letter, "b")]], fs=FS_BODY)


# the header band and the rule of the Figure 1 card (fig01_gen.py:231-237); were 96, 44 and 54 px
CARD_H, BAND, RULE_Y = 98, 46, 54


def set_card(name, x, y, w, zone, key=None, sealed=False):
    """A split or analysis-set card after card() (fig01_gen.py:228-244): a tinted header band, the letter key in an
    INK disc where the set has a row in the key table, a bold FS_TITLE px title and a one-line body. A sealed set has a
    dashed outline (5 4), the apply-lane wash as its body, no shadow, and a lock in the icon slot."""
    color, tint = ZONE_CARD[zone]
    body = APPLY_WASH if sealed else WHITE
    vertex(name + "_shadow", x, y, w, CARD_H, "rounded=1;absoluteArcSize=1;arcSize=10;html=1;fillColor=%s;"
           "strokeColor=none;%s" % (tint, "" if sealed else "shadow=1;"))
    rect(name + "_body", x, y + BAND, w, CARD_H - BAND, body, arc=10)
    rect(name + "_sq", x, y + RULE_Y, w, 20, body)
    vertex(name, x, y, w, CARD_H, "rounded=1;absoluteArcSize=1;arcSize=10;html=1;fillColor=none;strokeColor=%s;"
           "strokeWidth=2;%s" % (color, "dashed=1;dashPattern=5 4;" if sealed else ""))
    line(name + "_rule", [(x, y + RULE_Y), (x + w, y + RULE_Y)], color, 1.2, arrow=False)
    if key:
        disc(name + "_key", x + 10, y + 8, key)
        tx = x + 10 + DISC + 10
    else:
        tx = x + 14
    # Century Gothic sits low in its line box: the title box ends 2 px inside the band, and the body box is centred
    # 3.5 px above the middle of the body, so that ascenders and descenders keep the same space to the rule and edge
    text(name + "_title", tx, y + 6, w - (tx - x) - 58, BAND - 8, [[(T(name + "_title"), "b")]], FS_TITLE, INK,
         valign="middle")
    if sealed:
        lock(name + "_lock", x + w - 32, y + 29, INK)
    text(name + "_text", x + 12, y + RULE_Y + 1, w - 24, CARD_H - RULE_Y - 8, [T(name + "_body")], FS_BODY, INK,
         valign="middle")


def _lum(c):
    v = []
    for i in (1, 3, 5):
        u = int(c[i:i + 2], 16) / 255
        v.append(u / 12.92 if u <= 0.03928 else ((u + 0.055) / 1.055) ** 2.4)
    return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]


def on(fill):
    """White text on a dark pill, INK on a light one (contrast with white of at least 4.5, else INK)."""
    return WHITE if 1.05 / (_lum(fill) + 0.05) >= 4.5 else INK


def pill(name, x, cy, key, fill):
    """A source pill as the TEAL_DARK pill of Figure 1 (fig01_gen.py:316-318). Returns its right edge."""
    label = T(key)
    pw = run_width(label, "b", FS_BODY) * 1.02
    rect(name + "_bg", x, cy - 21, pw + 40, 42, fill, arc=18)  # was 36 px high, 18 px side pads; same corners
    text(name, x + 20, cy - 19, pw + 4, 34, [[(label, "b")]], FS_BODY, on(fill), valign="middle")
    return x + pw + 40


def zone_header(name, x, y, icon_name, color, key):
    """The pictogram of the zone, its bold FS_ZONE px title and its status in INK2 (yaml isic_tab or cxr_tab)."""
    title, status = SPEC[key]
    USED.add(key)
    image(name + "_icon", x + 14, y + 9, 38, 38, icon(icon_name, color, WHITE))  # was 34 px
    tw = run_width(title, "b", FS_ZONE) * 1.02
    text(name + "_title", x + 62, y + 8, tw + 4, 40, [[(title, "b")]], FS_ZONE, INK, valign="middle")
    sw = run_width(status, "", FS_BODY) * 1.02
    text(name + "_status", x + 62 + tw + 24, y + 8, sw + 4, 40, [status], FS_BODY, INK2, valign="middle")


def dot(name, x, y):
    ellipse(name, x - 4, y - 4, 8, 8, INK)  # a split point (fig01_gen.py:397)


# ---------------------------------------------------------------- layout
# lane decision after the first view: the three chest radiograph sources take the neutral INK2 of Figures 1-2
PILLS = {"isic": TEAL_DARK, "chexpert": INK2, "padchest": INK2, "rsna": INK2}
PILL_X = 22
TRUNK_X = round(PILL_X + max(run_width(SPEC[k][0], "b", FS_BODY) * 1.02 + 40 for k in PILLS) + 24)
COL2_X = TRUNK_X + 36
GAP = 110
COLW = (W - 20 - COL2_X - GAP) // 2
COL3_X = COL2_X + COLW + GAP
XM = COL2_X + COLW + GAP // 2
PITCH, HEAD = CARD_H + 10, 58  # were CARD_H + 14 and 56
ZPAD = 12  # space under the last card of a zone; was 16
Z1_Y = 2
R1 = [Z1_Y + HEAD + PITCH * i for i in range(3)]
Z1_H = HEAD + 2 * PITCH + CARD_H + ZPAD
Z2_Y = Z1_Y + Z1_H + 10
R2 = [Z2_Y + HEAD + PITCH * i for i in range(6)]
Z2_H = HEAD + 5 * PITCH + CARD_H + ZPAD
LY = Z2_Y + Z2_H + 12
H = LY + DISC + 8
assert H <= H_MAX, ("canvas too tall", H)


def mid(y):
    return y + CARD_H / 2


def card_at(cid, col, y, zone):
    set_card(cid, COL2_X if col == 2 else COL3_X, y, COLW, zone, KEY_OF.get(cid), cid in SEALED)


def source(key, rows, dashed):
    """The pill of a source feeds its split cards through a trunk; dashed branches are drawn first, so that a solid
    branch covers the shared part (as figure_s1.py:78-89)."""
    cy = mid(rows[0])
    xe = pill("src_" + key, PILL_X, cy, key, PILLS[key])
    for i in sorted(range(len(rows)), key=lambda k: not dashed[k]):
        pts = [(round(xe, 2), cy)]
        if i:
            pts += [(TRUNK_X, cy), (TRUNK_X, mid(rows[i]))]
        pts.append((COL2_X, mid(rows[i])))
        line("k_%s_%d" % (key, i), pts, INK, 2.0, dashed=dashed[i])
    for i in range(len(rows) - 1):
        dot("k_%s_dot%d" % (key, i), TRUNK_X, mid(rows[i]))


def flow(name, y_from, y_to, dashed=False):
    pts = [(COL2_X + COLW, mid(y_from))]
    if y_to != y_from:
        pts += [(XM, mid(y_from)), (XM, mid(y_to))]
    pts.append((COL3_X, mid(y_to)))
    line(name, pts, INK, 2.0, dashed=dashed)


rect("background", 0, 0, W, H, WHITE)

# ---------------------------------------------------------------- zone 1: ISIC 2017 (exploratory)
vertex("zone_isic", 2, Z1_Y, W - 4, Z1_H, "rounded=1;absoluteArcSize=1;arcSize=12;html=1;fillColor=%s;"
       "gradientColor=%s;gradientDirection=south;strokeColor=%s;strokeWidth=2;" % (TEAL_WASH, WHITE, TEAL))
zone_header("zone_isic", 2, Z1_Y, "derm", TEAL_DARK, "isic_tab")
for cid, col, r in (("isic_train", 2, 0), ("isic_folds", 3, 0), ("isic_val", 2, 1), ("isic_cal", 3, 1),
                    ("isic_test", 2, 2), ("isic_eval", 3, 2)):
    card_at(cid, col, R1[r], "isic")
source("isic", R1, [False, False, False])
flow("k_isic_folds", R1[0], R1[0])
flow("k_isic_cal", R1[1], R1[1])
flow("k_isic_eval", R1[2], R1[2])

# ---------------------------------------------------------------- zone 2: chest radiographs (preliminary)
rect("zone_cxr", 2, Z2_Y, W - 4, Z2_H, TINT, RULE, 1.5, arc=12)
zone_header("zone_cxr", 2, Z2_Y, "chest", INK, "cxr_tab")
for cid, col, r in (("chx_train", 2, 0), ("chx_pre", 3, 0), ("pc_train", 2, 1), ("pc_folds", 3, 1),
                    ("pc_val", 2, 2), ("pc_sel", 3, 2), ("pc_gate", 3, 3), ("pc_test", 2, 4), ("pc_int", 3, 4),
                    ("rsna_set", 2, 5), ("rsna_ext", 3, 5)):
    card_at(cid, col, R2[r], "cxr")
source("chexpert", [R2[0]], [False])
source("padchest", [R2[1], R2[2], R2[4]], [False, False, True])
source("rsna", [R2[5]], [True])
flow("k_chx_pre", R2[0], R2[0])
flow("k_pc_folds", R2[1], R2[1])
flow("k_pc_gate", R2[2], R2[3], dashed=True)
flow("k_pc_sel", R2[2], R2[2])
dot("k_pc_val_dot", XM, mid(R2[2]))
flow("k_pc_int", R2[4], R2[4], dashed=True)
flow("k_rsna_ext", R2[5], R2[5], dashed=True)

# ---------------------------------------------------------------- legend (one line, as fig01_gen.py:545-561)
x = PILL_X
disc("leg_key", x, LY, "a")
w1 = run_width(LEGEND[0], "", FS_BODY) * 1.02
text("leg_key_t", x + DISC + 10, LY, w1 + 4, DISC, [LEGEND[0]], FS_BODY, INK, valign="middle")
x += DISC + 10 + w1 + 48
rect("leg_sealed", x, LY + 2, 64, 32, APPLY_WASH, INK2, 2, dashed=True, arc=10)  # was 56 x 28 px
image("leg_lock", x + 19, LY + 5, 26, 26, icon("lock", INK, WHITE))  # was 22 px
w2 = run_width(LEGEND[1], "", FS_BODY) * 1.02
text("leg_sealed_t", x + 76, LY, w2 + 4, DISC, [LEGEND[1]], FS_BODY, INK, valign="middle")
x += 76 + w2
assert x < W - 10, ("legend too wide", x)


# ---------------------------------------------------------------- source checks
def find(env, *rel):
    p = os.environ.get(env) or os.path.join(HERE, *rel)
    return p if os.path.isfile(p) else None


# lane decision: this label drops the record word of the yaml ("bound to a freeze receipt"); names are compared
# without case, because the drawing writes CheXpert and PadChest-GR as the key table does
REWORDED = {"isic_eval_body"}


def check_spec():
    """Every label is in the line of its key in figure_s1.yaml, and every yaml label but the footnote is drawn."""
    path = find("FIGURE_S1_SPEC", "..", "..", "figures", "spec", "figure_s1.yaml")
    if not path:
        return "skipped (no figure_s1.yaml; set FIGURE_S1_SPEC)"
    rows = {}
    for ln in open(path, encoding="utf-8"):
        m = re.match(r"\s+([a-z_]+):\s+\{lines:", ln)
        if m:
            rows[m.group(1)] = ln.split("source:")[0]
    for key, strings in SPEC.items():
        if key in REWORDED:
            continue
        for s in strings:
            if key not in rows or s.lower() not in rows[key].lower():
                FAILS.append(("spec", key, "label not in figure_s1.yaml", s))
    for key in sorted(set(rows) - set(SPEC) - {"footnote"}):
        FAILS.append(("spec", key, "yaml label not drawn"))
    return "passed (%d yaml labels)" % len(SPEC)


def check_keys():
    """The letters key exactly the rows of the table under the figure, and the sealed rows are the dashed cards."""
    path = find("SUPPLY_TEX", "..", "..", "supply.tex")
    if not path:
        return "skipped (no supply.tex; set SUPPLY_TEX)"
    m = re.search(r"figure_s1_cohort_flow\.pdf\}(.*?)\\label\{fig:s_flow\}", open(path, encoding="utf-8").read(),
                  re.S)
    if not m:
        FAILS.append(("keys", "figure block fig:s_flow not found in supply.tex"))
        return "failed"
    rows = {}
    for ln in m.group(1).splitlines():
        r = re.match(r"\s*([a-z]) & ([^&]+?) & (.*)$", ln)
        if r:
            rows[r.group(1)] = (r.group(2).strip(), r.group(3).strip().startswith("Sealed, not opened"))
    if sorted(rows) != [k for k, _, _ in KEYS]:
        FAILS.append(("keys", "letters differ from the table", sorted(rows)))
    for k, card, name in KEYS:
        if k in rows and rows[k][0] != name:
            FAILS.append(("keys", k, "set differs from the table", name))
        if k in rows and rows[k][1] != (card in SEALED):
            FAILS.append(("keys", k, "sealed state differs from the table"))
    return "passed (%d rows)" % len(rows)


spec_state, key_state = check_spec(), check_keys()
for key in sorted(set(SPEC) - USED):
    FAILS.append(("spec", key, "label defined but not drawn"))

# ---------------------------------------------------------------- write
mx = ET.Element("mxfile", host="drawio", version="26.0.0")
dg = ET.SubElement(mx, "diagram", name="Figure S1", id="figure_s1")
gm = ET.SubElement(dg, "mxGraphModel", dx="0", dy="0", grid="0", gridSize="10", guides="1", tooltips="1", connect="1",
                   arrows="1", fold="1", page="1", pageScale="1", pageWidth=str(W), pageHeight=str(H), math="0",
                   shadow="0")
gm.append(root)
ET.indent(mx, space=" ")
for f in FAILS:
    print("FIT FAILURE:", f)
assert not FAILS, "text does not fit, or a label or key check failed"
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figure_s1_cohort_flow.drawio")
with open(out, "w", encoding="UTF-8", errors="xmlcharrefreplace", newline="\n") as fh:  # LF on every platform
    fh.write("<?xml version='1.0' encoding='UTF-8'?>\n")
    ET.ElementTree(mx).write(fh, encoding="unicode")
print("spec check:", spec_state, "| key table check:", key_state)
print("cells:", len(_ids), "| text blocks checked:", len(_texts), "| canvas:", W, "x", H, "px =", W / 10, "x", H / 10,
      "mm | written:", out)
print("fit checks passed")
