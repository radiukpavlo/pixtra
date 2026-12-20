"""Chest radiograph schematic of the article, generated as a draw.io file (PI FINAL 20261123-2203).

One outside CC0 image (not study data) is shown on the square input canvas with a hand-drawn 4 x 4 grid; a schematic
attribution and a schematic rule follow. Nothing here is model output: the coloured cells repeat the fixed pattern of
Figure 1, and the features and the rule are placeholders. No model was run for this figure.

Usage: python cxr_schematic_gen.py <outside image .jpg> <out.drawio>
   or: python cxr_schematic_gen.py <earlier figure_cxr_schematic.drawio> <out.drawio>
In the second form the image is carried over from the earlier drawing as it is stored there (the data string of cell
p1_img is copied, never decoded, and its box gives the aspect ratio), so the drawing can be regenerated without the
image file. Needs fig01_icons.py and ttfmetrics.py of the Figure 1 folder (path given by the environment variable
FIG01_DIR).

Text sizes (PI FINAL 20261212-1315): 28 px for labels and 30 px for titles on a page 1836 px wide, which prints at
about 8 pt at the full text width. The wording, the boxes, the arrows and the image are those of the first version;
only the text size and the layout needed to fit it changed. The file is written with LF line endings.
"""
import base64
import html
import os
import struct
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.environ.get("FIG01_DIR", os.path.dirname(os.path.abspath(__file__))))
from ttfmetrics import Font  # noqa: E402
from fig01_icons import icon, tier_icon  # noqa: E402

FONTS = {"": Font("__PIXTRA_DRIVE_ROOT_82179DA17054__/Windows/Fonts/GOTHIC.TTF"), "b": Font("__PIXTRA_DRIVE_ROOT_82179DA17054__/Windows/Fonts/GOTHICB.TTF")}
FAMILY = "Century Gothic"
W, H = 1836, 646
LH = 1.2
FS, FT = 28, 30    # label and title sizes in px
INK, INK2, RULE, TINT, WHITE = "#24292F", "#57606A", "#C4CCD4", "#F3F5F7", "#FFFFFF"
TEAL, TEAL_DARK, TEAL_WASH = "#008FA8", "#015B6C", "#EAF5F8"
VIOLET, VIOLET_TINT = "#6E56A6", "#ECE7F6"
AMBER, AMBER_TINT = "#A8690A", "#FBEFD5"
TIER = {"certified": "#3E9B37", "provisional": "#B0569B", "uncertified": "#8C959F"}
HEAT = {"B": "#01628E", "b": "#7FB1C7", "n": None, "r": "#CB9C85", "R": "#963A0B"}

root = ET.Element("root")
ET.SubElement(root, "mxCell", id="0")
ET.SubElement(root, "mxCell", id="1", parent="0")
_ids, FAILS, _boxes = set(), [], []


def vertex(name, x, y, w, h, style, value=""):
    assert name not in _ids, name
    _ids.add(name)
    if x < -0.01 or y < -0.01 or x + w > W + 0.01 or y + h > H + 0.01:
        FAILS.append((name, "outside the page", round(x, 1), round(y, 1), round(w, 1), round(h, 1)))
    c = ET.SubElement(root, "mxCell", id=name, value=value, style=style, vertex="1", parent="1")
    ET.SubElement(c, "mxGeometry", x=str(round(x, 2)), y=str(round(y, 2)), width=str(round(w, 2)),
                  height=str(round(h, 2)), **{"as": "geometry"})


def line(name, pts, color=INK, sw=2.0, arrow=True):
    assert name not in _ids, name
    _ids.add(name)
    st = "html=1;rounded=0;strokeWidth=%s;strokeColor=%s;" % (sw, color)
    st += "endArrow=block;endFill=1;endSize=6;" if arrow else "endArrow=none;"
    c = ET.SubElement(root, "mxCell", id=name, value="", style=st, edge="1", parent="1")
    g = ET.SubElement(c, "mxGeometry", relative="1", **{"as": "geometry"})
    ET.SubElement(g, "mxPoint", x=str(pts[0][0]), y=str(pts[0][1]), **{"as": "sourcePoint"})
    ET.SubElement(g, "mxPoint", x=str(pts[-1][0]), y=str(pts[-1][1]), **{"as": "targetPoint"})


def width(runs, fs):
    tot = 0.0
    for t, fl in runs:
        f = FONTS["b" if "b" in fl else ""]
        for ch in t:
            assert f.has(ch) or ch == " ", ("missing glyph", repr(ch))
        tot += f.width(t, fs)
    return tot * 1.02


def runs_of(item):
    return [(item, "")] if isinstance(item, str) else [((r, "") if isinstance(r, str) else r) for r in item]


def text(name, x, y, w, h, lines, fs=FS, color=INK, align="left", valign="top"):
    assert fs >= FS
    parts, widest = [], 0.0
    for ln in lines:
        rs = runs_of(ln)
        widest = max(widest, width(rs, fs))
        if width(rs, fs) > w + 0.5:
            FAILS.append((name, "line too wide", round(width(rs, fs)), w))
        parts.append("".join(("<b>%s</b>" if "b" in fl else "%s") % html.escape(t, quote=False).replace("  ", " &nbsp;")
                             for t, fl in rs))
    if len(lines) * fs * LH > h + 0.5:
        FAILS.append((name, "text too tall", len(lines) * fs * LH, h))
    # the ink of the text inside its box, for the overlap check at the end
    tx = x if align == "left" else x + w - widest if align == "right" else x + (w - widest) / 2
    th = len(lines) * fs * LH
    ty = y if valign == "top" else y + (h - th) / 2
    _boxes.append((name, tx, ty, widest, th))
    vertex(name, x, y, w, h, "text;html=1;whiteSpace=nowrap;spacing=0;strokeColor=none;fillColor=none;fontFamily=%s;"
           "fontSize=%d;fontColor=%s;align=%s;verticalAlign=%s;" % (FAMILY, fs, color, align, valign), "<br>".join(parts))


def rect(name, x, y, w, h, fill, stroke="none", sw=1.0, arc=0, opacity=None, shadow=False):
    st = "html=1;fillColor=%s;strokeColor=%s;strokeWidth=%s;" % (fill, stroke, sw)
    st += ("rounded=1;absoluteArcSize=1;arcSize=%d;" % arc) if arc else "rounded=0;"
    if opacity is not None:
        st += "opacity=%d;" % opacity
    if shadow:
        st += "shadow=1;"
    vertex(name, x, y, w, h, st)


def image(name, x, y, w, h, data):
    vertex(name, x, y, w, h, "shape=image;html=1;imageAspect=0;image=%s;" % data)


def disc(name, x, y, n, color):
    vertex(name, x, y, 38, 38, "ellipse;html=1;fillColor=%s;strokeColor=none;fontFamily=%s;fontSize=%d;fontColor=%s;"
           "fontStyle=1;align=center;verticalAlign=middle;" % (color, FAMILY, FS, WHITE), str(n))


def jpeg_size(b):
    i = 2
    while i < len(b):
        m, n = b[i + 1], struct.unpack(">H", b[i + 2:i + 4])[0]
        if m in (0xC0, 0xC1, 0xC2):
            hh, ww = struct.unpack(">HH", b[i + 5:i + 9])
            return ww, hh
        i += 2 + n
    raise ValueError("no size")


def carried_image(path):
    """The image string and the box of cell p1_img of an earlier drawing; the string is copied, never decoded."""
    for c in ET.parse(path).getroot().iter("mxCell"):
        if c.get("id") == "p1_img":
            st, g = c.get("style"), c.find("mxGeometry")
            k = st.index("image=") + len("image=")
            # width over height to four decimals, so that a drawing made from this drawing is the same again
            return st[k:st.index(";", k)], round(float(g.get("width")) / float(g.get("height")), 4), 1.0
    raise ValueError("no cell p1_img in " + path)


if sys.argv[1].lower().endswith(".drawio"):
    JPG, iw, ih = carried_image(sys.argv[1])
    assert JPG.startswith("data:image/jpeg,"), "unexpected image string"
else:
    raw = open(sys.argv[1], "rb").read()
    iw, ih = jpeg_size(raw)
    JPG = "data:image/jpeg," + base64.b64encode(raw).decode("ascii")

rect("background", 0, 0, W, H, WHITE)
S = 412            # side of the square canvas on the drawing
TOP = 86
GAP = 154          # space between the panels, for the arrows and their labels
pw, ph = (S * iw / ih, S) if ih >= iw else (S, S * ih / iw)   # letterbox: the long side fills the canvas


def canvas(key, x, dim):
    rect(key + "_shadow", x, TOP, S, S, "#000000", shadow=True)
    image(key + "_img", x + (S - pw) / 2, TOP + (S - ph) / 2, pw, ph, JPG)
    if dim:
        rect(key + "_dim", x, TOP, S, S, WHITE, opacity=35)


def grid(key, x, color, sw):
    for k in range(1, 4):
        line("%s_v%d" % (key, k), [(x + S * k / 4, TOP), (x + S * k / 4, TOP + S)], color, sw, arrow=False)
        line("%s_h%d" % (key, k), [(x, TOP + S * k / 4), (x + S, TOP + S * k / 4)], color, sw, arrow=False)
    rect(key + "_frame", x, TOP, S, S, "none", TEAL, 3)


# ---------------------------------------------------------------- panel 1: the input canvas
X1 = 58
X2 = X1 + S + GAP
X3 = X2 + S + GAP
disc("p1_disc", X1, 30, 1, TEAL_DARK)
text("p1_title", X1 + 50, 30, 380, 38, [[("Input canvas", "b")]], FT, INK, valign="middle")
canvas("p1", X1, False)
grid("p1_grid", X1, WHITE, 2)
text("p1_note", X1 + S / 2 - 254, TOP + S + 10, 508, 68,
     ["512 \u00d7 512 canvas with zero padding;", "4 \u00d7 4 grid of 128-pixel blocks"], FS, INK, align="center")

# ---------------------------------------------------------------- panel 2: the attribution on the grid
disc("p2_disc", X2, 30, 2, TEAL_DARK)
text("p2_title", X2 + 50, 30, 412, 38, [[("Exact attribution on the grid", "b")]], FT, INK, valign="middle")
canvas("p2", X2, True)
heat = "nnrn" "nBbn" "rbBn" "nnnn"          # the fixed schematic pattern of Figure 1
for k, ch in enumerate(heat):
    if HEAT[ch]:
        rect("p2_heat_%d" % k, X2 + (S / 4) * (k % 4), TOP + (S / 4) * (k // 4), S / 4, S / 4, HEAT[ch], opacity=62)
grid("p2_grid", X2, WHITE, 2)
KX = X2 + 4                                 # the key row is as wide as the canvas
text("p2_minus", KX, TOP + S + 10, 22, 34, ["\u2212"], FS, INK, align="center", valign="middle")
for k, ch in enumerate("RrnbB"):
    rect("p2_key_%d" % k, KX + 28 + 22 * k, TOP + S + 18, 22, 18, HEAT[ch] or "#E9E9E9", WHITE, 1)
text("p2_plus", KX + 144, TOP + S + 10, 22, 34, ["+"], FS, INK, align="center", valign="middle")
text("p2_keyt", KX + 174, TOP + S + 10, 234, 34, ["share of the logit"], FS, INK2, valign="middle")
text("p2_note", X2 + S / 2 - 262, TOP + S + 46, 524, 34, ["one value for each of the 16 positions"], FS, INK,
     align="center")

# ---------------------------------------------------------------- panel 3: named features and the rule
PW = W - X1 - X3   # the right margin equals the left one
FH, RH = 206, 256  # heights of the two cards
disc("p3_disc", X3, 30, 3, VIOLET)
text("p3_title", X3 + 50, 30, 440, 38, [[("Named features and the rule", "b")]], FT, INK, valign="middle")
# decoded features
rect("f_card_shadow", X3, TOP, PW, FH, VIOLET_TINT, arc=10, shadow=True)
rect("f_card_body", X3, TOP + 48, PW, FH - 48, WHITE, arc=10)
rect("f_card_sq", X3, TOP + 54, PW, 20, WHITE)
rect("f_card", X3, TOP, PW, FH, "none", VIOLET, 2, arc=10)
line("f_card_rule", [(X3, TOP + 54), (X3 + PW, TOP + 54)], VIOLET, 1.2, arrow=False)
text("f_title", X3 + 16, TOP + 8, 420, 38, [[("Decoded features, as states", "b")]], FT, INK, valign="middle")
image("f_icon", X3 + PW - 52, TOP + 8, 38, 38, icon("states", VIOLET, VIOLET_TINT))
STATE = {"present": "#CFC4E8", "absent": "#D8DEE4", "uncertain": WHITE}
for k, (feat, st) in enumerate((("feature 1", "present"), ("feature 2", "absent"), ("feature 3", "uncertain"))):
    yy = TOP + 66 + 46 * k
    text("f_%d_name" % k, X3 + 20, yy, 260, 36, [feat], FS, INK, valign="middle")
    sw_ = round(width([(st, "")], FS)) + 28
    rect("f_%d_pill" % k, X3 + 300, yy, sw_, 36, STATE[st], INK2, 1.2, arc=18)
    text("f_%d_state" % k, X3 + 314, yy, sw_ - 28, 36, [st], FS, INK, valign="middle")
# the rule
RY = TOP + FH + 20
rect("r_card_shadow", X3, RY, PW, RH, AMBER_TINT, arc=10, shadow=True)
rect("r_card_body", X3, RY + 48, PW, RH - 48, WHITE, arc=10)
rect("r_card_sq", X3, RY + 54, PW, 20, WHITE)
rect("r_card", X3, RY, PW, RH, "none", AMBER, 2, arc=10)
line("r_card_rule", [(X3, RY + 54), (X3 + PW, RY + 54)], AMBER, 1.2, arrow=False)
text("r_title", X3 + 16, RY + 8, 420, 38, [[("Rule that fired", "b")]], FT, INK, valign="middle")
image("r_icon", X3 + PW - 52, RY + 8, 38, 38, icon("rulebook", AMBER, AMBER_TINT))
text("r_body", X3 + 20, RY + 66, PW - 40, 102,
     [[("IF", "b"), " feature 1 is present"], [("AND", "b"), " feature 2 is absent"],
      [("THEN", "b"), " the core finding is predicted"]], FS, INK)
text("r_tier_t", X3 + 20, RY + 172, 200, 34, ["tier of the rule:"], FS, INK2, valign="middle")
cx = X3 + 20
for word in ("certified", "provisional", "uncertified"):
    tw = round(width([(word, "")], FS))
    cw = 30 + tw + 12
    rect("r_chip_%s" % word, cx, RY + 210, cw, 36, WHITE, TIER[word], 2, arc=18)
    image("r_chip_%s_i" % word, cx + 6, RY + 219, 18, 18, tier_icon(word, TIER[word]))
    text("r_chip_%s_t" % word, cx + 28, RY + 211, tw + 4, 34, [word], FS, INK, valign="middle")
    cx += cw + 8
if cx > X3 + PW - 8:
    FAILS.append(("tier chips too wide", cx))

# ---------------------------------------------------------------- arrows between the panels
AYc = TOP + S / 2
line("a_12", [(X1 + S + 14, AYc), (X2 - 14, AYc)], TEAL_DARK, 3)
text("a_12_t", X1 + S + 4, AYc - 78, GAP - 8, 68, ["grid", "readout"], FS, TEAL_DARK, align="center")
line("a_23", [(X2 + S + 14, AYc), (X3 - 14, AYc)], VIOLET, 3)
text("a_23_t", X2 + S + 4, AYc - 112, GAP - 8, 102, ["transition,", "cut-points,", "rulebook"], FS, VIOLET,
     align="center")

# ---------------------------------------------------------------- banner
BY = H - 52
rect("banner", 0, BY, W, 52, INK)
text("banner_t", 20, BY + 8, 640, 36, [[("SCHEMATIC ILLUSTRATION, NOT MODEL OUTPUT", "b")]], FS, WHITE, valign="middle")
text("banner_c", W - 20 - 1122, BY + 8, 1122, 36,
     ["outside image, not study data: Mikael H\u00e4ggstr\u00f6m, Wikimedia Commons, CC0 1.0"], FS, RULE, align="right",
     valign="middle")

# ---------------------------------------------------------------- checks: no two texts overlap
for i, (na, ax, ay, aw, ah) in enumerate(_boxes):
    for nb, bx, by, bw, bh in _boxes[i + 1:]:
        if ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah:
            FAILS.append(("texts overlap", na, nb))

mx = ET.Element("mxfile", host="drawio", version="26.0.0")
dg = ET.SubElement(mx, "diagram", name="Chest radiograph schematic", id="cxrschematic")
gm = ET.SubElement(dg, "mxGraphModel", dx="0", dy="0", grid="0", gridSize="10", guides="1", tooltips="1", connect="1",
                   arrows="1", fold="1", page="1", pageScale="1", pageWidth=str(W), pageHeight=str(H), math="0",
                   shadow="0")
gm.append(root)
for f in FAILS:
    print("FIT FAILURE:", f)
assert not FAILS, "text does not fit"
with open(sys.argv[2], "w", encoding="UTF-8", errors="xmlcharrefreplace", newline="\n") as fh:  # LF on every platform
    fh.write("<?xml version='1.0' encoding='UTF-8'?>\n")
    ET.ElementTree(mx).write(fh, encoding="unicode")
print("cells:", len(_ids), "| texts checked:", len(_boxes), "| canvas:", W, "x", H, "| image box", round(pw, 2), "x",
      round(ph, 2), "| written:", sys.argv[2])
