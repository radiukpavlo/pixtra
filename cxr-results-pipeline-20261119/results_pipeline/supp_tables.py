"""Supplementary tables (LaTeX booktabs and Markdown). The main-text tables need no file: they already reference
``\\resultslot`` keys, which ``results_values.tex`` fills.

Every numeric cell is a :class:`~results_pipeline.ledger.Slot` resolved through the ledger (so it is in the provenance
map with its table and row); text cells copied from a release (target names, NE reasons, figure sources) are logged
with :meth:`Ledger.record_text`.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from . import additions as AD
from . import contracts as K
from . import eligible_cxr as EC
from . import seeds_isic as SI
from .common import (
    CELLS,
    CXR_CORE_HEAD,
    GRID_CELLS,
    ISIC,
    ISIC_HEADS,
    ISIC_LESION_TARGETS,
    ISIC_PATTERNS,
    ISIC_PRESENCE_TARGETS,
    ISIC_RHO_FAMILIES,
    ISIC_RHO_TARGETS,
    ISIC_VARIANTS,
    POST_HOC_LABEL,
    PRIMARY_CELL,
    RAND_LAST,
    RefuseError,
    isic_target_family,
    resolve,
)
from .ledger import NOT_RUN, Ledger, Ref, Slot
from .slots_cxr import ENS_RECEIPT, FACT, GVG, ens
from .slots_isic import src as isrc
from .slots_isic import train as itrain

CXR_LABEL = "Preliminary, single seed, development-stage."
ISIC_LABEL = "Exploratory, not pre-registered."
_TEX = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}
# Non-ASCII text (review M1: ISIC archive attributions) -> LaTeX accent commands on the NFD decomposition, or a
# named symbol; any other character refuses the build (atomic: nothing is written).
_ACCENTS = {chr(0x300): "`", chr(0x301): "'", chr(0x302): "^", chr(0x303): "~", chr(0x304): "=", chr(0x306): "u",
            chr(0x307): ".", chr(0x308): '"', chr(0x30A): "r", chr(0x30B): "H", chr(0x30C): "v", chr(0x327): "c",
            chr(0x328): "k"}
_SYMBOLS = {chr(0xA0): "~", chr(0xA9): r"\textcopyright{}", chr(0xAE): r"\textregistered{}",
            chr(0x2122): r"\texttrademark{}", chr(0xDF): r"\ss{}", chr(0xF8): r"\o{}", chr(0xD8): r"\O{}",
            chr(0xE6): r"\ae{}", chr(0xC6): r"\AE{}", chr(0x153): r"\oe{}", chr(0x152): r"\OE{}",
            chr(0x142): r"\l{}", chr(0x141): r"\L{}", chr(0x131): r"\i{}", chr(0x2013): "--", chr(0x2014): "---",
            chr(0x2018): "`", chr(0x2019): "'", chr(0x201C): "``", chr(0x201D): "''", chr(0xB7): r"\textperiodcentered{}"}


def _tex_char(c: str) -> str:
    if c.isascii():
        return _TEX.get(c, c)
    if c in _SYMBOLS:
        return _SYMBOLS[c]
    base, *marks = unicodedata.normalize("NFD", c)
    if base.isascii() and base.isalpha() and marks and all(m in _ACCENTS for m in marks):
        out = r"\i" if base == "i" else (r"\j" if base == "j" else base)
        for m in marks:
            out = f"\\{_ACCENTS[m]}{{{out}}}"
        return out
    raise RefuseError(f"no LaTeX form for the character U+{ord(c):04X} ({unicodedata.name(c, 'unnamed')}) in a "
                      "copied text; nothing is written")


def tex_escape(text: str) -> str:
    # fix-check LOW-2: NFC first, so a decomposed letter plus combining mark prints like its precomposed form
    return "".join(_tex_char(c) for c in unicodedata.normalize("NFC", text))


def md_escape(text: str) -> str:
    """Copied text for a Markdown cell: ASCII, with ``|`` replaced and every other character as an HTML entity."""
    text = unicodedata.normalize("NFC", text).replace("|", "/")
    return "".join(c if c.isascii() else f"&#x{ord(c):X};" for c in text)


@dataclass
class Table:
    name: str
    caption: str
    header: list[str]
    rows: list[list[str]] = field(default_factory=list)   # cells already LaTeX-safe
    md_rows: dict[int, list[str]] = field(default_factory=dict)   # row index -> Markdown cells of copied text
    long: bool = False                    # a longtable that breaks across pages (needs the longtable package)
    post_hoc: bool = False                # holds a PI FINAL 1655 addition: its caption must carry POST_HOC_LABEL
    wrap_tokens: bool = False             # copied text: break points inside long tokens (see _wrap_tokens)


def require_post_hoc_label(t: Table) -> None:
    """LOW-1 (review 155901Z): a table that prints any PI FINAL 1655 addition carries "Exploratory, post hoc." in its
    caption; otherwise nothing is written."""
    if t.post_hoc and POST_HOC_LABEL not in t.caption:
        raise RefuseError(f"{t.name}: a table with an addition result must carry {POST_HOC_LABEL!r} in its caption")


def _cell(led: Ledger, asset: str, place: str, slot: Slot) -> str:
    r = led.resolve(slot, asset, place)
    return r.text if r.text is not None else "MISSING"


def _md_text(cell: str) -> str:
    return (cell.replace("$-$", "-").replace(r"\textbf{", "").replace("}", "").replace("\\", "")
            .replace("|", "/"))


UNDERSCORE_BREAK = r"\_\hspace{0pt}"   # a break and hyphenation point after an escaped underscore
WIDE_TABLE = 8   # from this many columns the table is set in \scriptsize with a narrower column gap


def _layout(n: int) -> tuple[str, str]:
    """Manuscript_2 163641Z section 2 (r30 rev4: six overfull boxes, all from plain l columns): n equal, ragged-right
    paragraph columns that together fill the line width, so a long header or cell wraps instead of running into the
    margin; the first word of a cell may hyphenate (hspace{0pt}). Needs only the array package. Returns (font and
    gap setting, column specification)."""
    font = r"\scriptsize\setlength{\tabcolsep}{3pt}" if n >= WIDE_TABLE else r"\footnotesize"
    width = rf"\dimexpr(\linewidth-{2 * n}\tabcolsep)/{n}\relax"
    return font, (r">{\raggedright\arraybackslash\hspace{0pt}}p{" + width + "}") * n


def _breakable(cell: str) -> str:
    """Let a long identifier (pigment_network_area_in_lesion) break, and hyphenate, after each underscore."""
    return cell.replace(r"\_", UNDERSCORE_BREAK)


TOKEN_BREAK = r"\allowbreak{}"   # a break point with no glue (copied-text tables only)
TOKEN_LONG = 12                  # a letter or digit run longer than this (wider than a column) is split ...
TOKEN_RUN = 8                    # ... with a break point every TOKEN_RUN characters; shorter words stay whole
# a TeX control sequence (kept whole), a long letter or digit run, or a separator after which a line may break
_TOKEN = re.compile(rf"(\\[A-Za-z]+|\\.)|([A-Za-z0-9]{{{TOKEN_LONG + 1},}})|(-+|[:/.,;])")


def _wrap_tokens(cell: str) -> str:
    """Integrator 213545Z section 2 item 2 (Manuscript_2 213451Z: 2 Overfull boxes in supp_isic_figsources): copied
    text such as a credit line, URL or timestamp may hold a token wider than its column. Allow a break after a hyphen
    run, colon, slash, period, comma or semicolon, and every TOKEN_RUN characters inside a letter or digit run longer
    than TOKEN_LONG.
    Control sequences (accents, escaped characters) are kept whole. The printed characters do not change."""
    def sub(m: re.Match[str]) -> str:
        if m.group(1):
            return m.group(1)
        if m.group(2):
            run = m.group(2)
            return TOKEN_BREAK.join(run[i:i + TOKEN_RUN] for i in range(0, len(run), TOKEN_RUN))
        return m.group(3) + TOKEN_BREAK
    return _TOKEN.sub(sub, cell)


def _cells(t: Table, cells: list[str]) -> list[str]:
    return [_breakable(_wrap_tokens(c) if t.wrap_tokens else c) for c in cells]


def render_latex(t: Table, synthetic: bool) -> str:
    require_post_hoc_label(t)
    banner ="% SYNTHETIC: built from synthetic test inputs; not a result\n" if synthetic else ""
    font, cols = _layout(len(t.header))
    head = " & ".join(r"\textbf{" + _breakable(h) + "}" for h in t.header) + r" \\"
    if t.long:                            # breaks across pages; the header repeats on every page
        lines = [banner + f"% {t.name} -- generated by results_pipeline; do not edit (needs \\usepackage{{longtable}})",
                 r"\begingroup" + font,
                 r"\begin{longtable}{" + cols + "}",
                 r"\caption{" + t.caption + "}",
                 r"\label{tab:" + t.name + r"}\\",
                 r"\toprule", head, r"\midrule", r"\endfirsthead",
                 r"\toprule", head, r"\midrule", r"\endhead",
                 r"\bottomrule", r"\endlastfoot"]
        lines += [" & ".join(_cells(t, r)) + r" \\" for r in t.rows]
        lines += [r"\end{longtable}", r"\endgroup"]
        return "\n".join(lines) + "\n"
    lines = [banner + f"% {t.name} -- generated by results_pipeline; do not edit",
             r"\begin{table}[!ht]",
             r"\caption{" + t.caption + "}",
             r"\label{tab:" + t.name + "}",
             r"\centering" + font,
             r"\begin{tabular}{" + cols + "}",
             r"\toprule", head, r"\midrule"]
    lines += [" & ".join(_cells(t, r)) + r" \\" for r in t.rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def render_markdown(t: Table, synthetic: bool) -> str:
    require_post_hoc_label(t)
    out = []
    if synthetic:
        out.append("**SYNTHETIC: built from synthetic test inputs; not a result**\n")
    out.append(f"Table {t.name}. {_md_text(t.caption)}\n")
    out.append("| " + " | ".join(_md_text(h) for h in t.header) + " |")
    out.append("|" + "---|" * len(t.header))
    out += ["| " + " | ".join(t.md_rows[i] if i in t.md_rows else [_md_text(c) for c in r]) + " |"
            for i, r in enumerate(t.rows)]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------ CXR
def cxr_pointing(led: Ledger) -> Table:
    t = Table("supp_cxr_pointing", CXR_LABEL + " Localization of the held-out core positives with official boxes, "
              "per cell: patient-weighted means with 95\\% patient-cluster bootstrap intervals; the exact grid "
              "attribution exists only in the grid cells; randomized = after cascading randomization of the head "
              "and the last stage.",
              ["Cell", "Images", "Pointing, Grad-CAM", "Pointing, exact grid", "Centroid error, Grad-CAM",
               "Centroid error, exact grid", "Mass share, Grad-CAM", "Mass share, exact grid", "Centre baseline",
               "Randomized, Grad-CAM", "Randomized, exact grid"])
    for c in CELLS:
        cp = f"/cells/{c}"
        ne = (Ref(GVG, cp),)
        rne = (*ne, Ref(GVG, f"{cp}/randomisation_control/{RAND_LAST}"))
        grid = c in GRID_CELLS

        def m(col: str, ptr: str, kind: str = "share", nes: tuple = ne, cell: str = c) -> str:
            return _cell(led, t.name, f"{cell}/{col}", Slot(f"{t.name}:{cell}:{col}", "est", (Ref(GVG, ptr),),
                                                            kind=kind, ne_at=nes))

        na = "n/a"
        t.rows.append([
            tex_escape(c),
            _cell(led, t.name, f"{c}/images", Slot(f"{t.name}:{c}:images", "est", (Ref(GVG, f"{cp}/n_images"),),
                                                    kind="count", ne_at=ne)),
            m("gradcam_pixel_hit", f"{cp}/metrics/gradcam_pixel_hit"),
            m("grid_cell_hit", f"{cp}/metrics/grid_cell_hit") if grid else na,
            m("gradcam_centroid_err", f"{cp}/metrics/gradcam_centroid_err", "calib"),
            m("grid_centroid_err", f"{cp}/metrics/grid_centroid_err", "calib") if grid else na,
            m("gradcam_mass_share", f"{cp}/metrics/gradcam_mass_share"),
            m("grid_mass_share", f"{cp}/metrics/grid_mass_share") if grid else na,
            m("centre", f"{cp}/baseline_centre/pixel_hit"),
            m("rand_gradcam", f"{cp}/randomisation_control/{RAND_LAST}/randomised/gradcam_pixel_hit", nes=rne),
            m("rand_grid", f"{cp}/randomisation_control/{RAND_LAST}/randomised/grid_cell_hit", nes=rne)
            if grid else na,
        ])
    return t


def cxr_eligible_only(led: Ledger) -> Table:
    """PI FINAL 0736 decision 4: the s09 eligible-only rho per cell (or the fixed sentence for the empty form), the
    families used in producer order ("none" for the empty form) and the per-target eligibility counts (folds of 5)."""
    cols = {"box_union_fraction": "Union", "box_centroid_x": "Centroid x", "box_centroid_y": "Centroid y",
            "box_band_top_fraction": "Band top", "box_band_middle_fraction": "Band middle",
            "box_band_bottom_fraction": "Band bottom"}
    t = Table("supp_cxr_eligible_only", CXR_LABEL + " Eligible-only primary aggregate: targets eligible in all five "
              "folds; counts are folds of 5 in which each target was eligible; not metric values.",
              ["Cell", "Eligible-only $\\rho$ (95\\% CI)", "Families used", *cols.values()])
    for c in CELLS:
        rho = EC.rho_text(led, c, t.name, f"{c}/rho")
        present, b = EC.block(led, c)
        if not present:
            t.rows.append([tex_escape(c), "MISSING", *(["MISSING"] * (1 + len(cols)))])
            led.record_text(t.name, f"{c}/counts", EC.src(c), EC.BLOCK, None, "MISSING", status="MISSING")
            continue
        fams = ", ".join(b["families"]) or "none"                 # validated by rho_text (EC.check_block)
        led.record_text(t.name, f"{c}/families", EC.src(c), f"{EC.BLOCK}/families", b["families"], fams)
        counts = []
        for tg in cols:
            n = b["eligible_in_all_folds"][tg]
            led.record_text(t.name, f"{c}/{tg}", EC.src(c), f"{EC.BLOCK}/eligible_in_all_folds/{tg}", n, str(n))
            counts.append(str(n))
        t.rows.append([tex_escape(c), rho.text or "MISSING", tex_escape(fams), *counts])
    return t


def cxr_aux_auroc(led: Ledger) -> Table:
    doc = led.docs.get(FACT, {})
    heads: set[str] = set()
    for c in CELLS:
        found, aph = resolve(doc, f"/cells/{c}/auroc_per_head")
        if found and isinstance(aph, dict):
            heads |= set(aph)
    t = Table("supp_cxr_aux_auroc", CXR_LABEL + " AUROC of every head, out of fold on the development set, with "
              "95\\% patient-cluster bootstrap intervals; the core head first.", ["Head", *map(tex_escape, CELLS)])
    for h in sorted(heads, key=lambda x: (x != CXR_CORE_HEAD, x)):
        t.rows.append([tex_escape(h), *(
            _cell(led, t.name, f"{h}/{c}", Slot(f"{t.name}:{h}:{c}", "est",
                                                (Ref(FACT, f"/cells/{c}/auroc_per_head/{h}/auroc"),),
                                                Ref(FACT, f"/cells/{c}/auroc_per_head/{h}/auroc_ci")))
            for c in CELLS)])
    return t


CHEXLOC_METHOD_NAMES = {"exact": "Exact grid", "gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++",
                        "ig": "Integrated gradients", "occlusion": "Occlusion"}
# (header, producer field, view rule, leaf for the patient-bootstrap block); the primary first, then the secondary
# setting and the sensitivity view beside it (PI FINAL 2344; integrator 214619Z section 2)
CHEXLOC_COLUMNS = (("mIoU, setting A (primary)", "A_iou", "all", None), ("Hit rate", "hit", "all", None),
                   ("Mass share", "ours_patient_bootstrap", "all", "mass_share"),
                   ("Pointing, 4x4", "ours_patient_bootstrap", "all", "pointing_4x4"),
                   ("mIoU, setting B (secondary)", "B_iou", "all", None),
                   ("mIoU, setting A, frontal only (sensitivity)", "A_iou", "frontal", None))
NO_OVERALL = "--"


def cxr_chexlocalize(led: Ledger) -> Table | None:
    """Integrator 214619Z (PI FINAL 2344 decision 2): all five attribution methods of the primary cell on the
    CheXlocalize test split; rows by method and pathology plus the producer's overall value; the primary column first
    (setting A, view rule all), setting B and the frontal-only view beside it. The human benchmark is cited by the
    text, never computed here (PIN-9). Pointers: additions.py CheXlocalize comment (s18b_chexlocalize.py at 21cf0433).

    Gate (review 221823Z LOW-1, ruled (a) in integrator 221900Z): written only with a CheXlocalize release, i.e. its
    producer receipt (values) or its NOT_RUN declaration (every value cell prints "not run", as additions.slots()
    does); with neither, no table (None)."""
    src = AD._src(AD.CXR, "chexlocalize", AD.CHEXLOC_RESULTS)
    receipt = AD._src(AD.CXR, "chexlocalize", AD.RECEIPTS[(AD.CXR, "chexlocalize")])
    decl = AD._src(AD.CXR, "chexlocalize", AD.DECLARATION)
    declared = decl in led.docs
    if not declared and receipt not in led.docs:
        return None
    # review NIT-1: the printed points are bootstrap means (mIoU, hit) or patient-weighted (mass, pointing); setting
    # B's rule (chexlocalize_eval.py calculate_iou l.493-502 with true_pos_only=True; s18b l.745, l.840)
    t = Table("supp_cxr_chexlocalize", CXR_LABEL + " " + POST_HOC_LABEL + " CheXlocalize test split, primary cell "
              + tex_escape(PRIMARY_CELL) + ", all five attribution methods; the protocol of Saporta et al. Primary: "
              "the bootstrap mean IoU of setting A over every image of the view rule all (an IoU that is undefined "
              "because the segmentation and the ground truth are both empty is left out of the mean); setting B "
              "(secondary: tuned heatmap threshold, images with a ground truth; an IoU is undefined, and left out, "
              "when the segmentation or the ground truth is empty) and the frontal-only view are shown beside it and "
              "never replace it. Hit rate: the maximum of the map lies in the ground truth (bootstrap mean). Mass "
              "share and 4x4 pointing: patient-weighted, with patient-cluster bootstrap intervals, per pathology only "
              "(" + NO_OVERALL + " in the overall rows). Overall: the producer's mean over the two pathologies. 95\\% "
              "bootstrap intervals in square brackets. The human benchmark is cited, not computed.",
              ["Method", "Pathology", *(h for h, *_ in CHEXLOC_COLUMNS)], post_hoc=True)
    if declared:
        reason = led.docs[decl].get("reason", "") if isinstance(led.docs[decl], dict) else ""
        for meth in AD.ATTR_METHODS:
            for task in (*AD.CHEXLOC_TASK.values(), None):
                row = [CHEXLOC_METHOD_NAMES[meth], task or "Overall"]
                for _head, block, view, leaf in CHEXLOC_COLUMNS:
                    if leaf is not None and task is None:
                        row.append(NO_OVERALL)
                        continue
                    place = f"{meth}/{task or 'overall'}/{block}/{view}" + (f"/{leaf}" if leaf else "")
                    led.record_text(t.name, place, decl, "/reason", reason, led.fmt["not_run"], status=NOT_RUN)
                    row.append(led.fmt["not_run"])
                t.rows.append(row)
        return t
    for meth in AD.ATTR_METHODS:
        for task in (*AD.CHEXLOC_TASK.values(), None):
            row = [CHEXLOC_METHOD_NAMES[meth], task or "Overall"]
            for _head, block, view, leaf in CHEXLOC_COLUMNS:
                base = f"/cells/{PRIMARY_CELL}/methods/{meth}/{block}/{view}"
                if leaf is not None and task is None:
                    row.append(NO_OVERALL)
                    continue
                ptr = (f"{base}/{task}/{leaf}" if leaf is not None else
                       f"{base}/tasks/{task}" if task is not None else f"{base}/overall")
                place = f"{meth}/{task or 'overall'}/{block}/{view}" + (f"/{leaf}" if leaf else "")
                row.append(_cell(led, t.name, place, Slot(f"{t.name}:{place}", "est", (Ref(src, ptr),),
                                                          kind="share", ne_at=(Ref(src, base),))))
            t.rows.append(row)
    return t


# ------------------------------------------------------------------------------------------------ attribution
# Plan 150434Z section 2.1; variant V2 (Claude main 141343Z: no random-order rows); Manuscript_2 135854Z. Every value
# cell is an existing reviewed addition slot (additions.value_slot); the one new pointer pair is the CXR IG completeness
# sentence (s18_attrib_benchmark.py at fca2bc5 l.345-346: /cells/<cell>/ig_completeness/{n_images, n_over_tolerance}).
ATTR_METRIC_HEADS = (("mass", "Mass share"), ("point", "Pointing"), ("del", "Deletion AUC"),
                     ("ins", "Insertion AUC"))
ATTR_NO_ADJUSTMENT = "Paired bootstrap intervals; no adjustment for multiple comparisons, and none is claimed."
ATTR_DATA = {
    ISIC: ("ISIC 2017, out of fold on the training split, melanoma head, seed 1: lesion mass share, lesion pointing, "
           "and deletion and insertion AUC at 4x4 blocks; means weighting each near-duplicate group equally, with "
           "95\\% group bootstrap intervals in square brackets."),
    AD.CXR: ("Chest radiographs, out of fold on the development set, core head: box mass share, 4x4 cell pointing, "
             "and deletion and insertion AUC at 4x4 blocks; patient-weighted means with 95\\% patient-cluster "
             "bootstrap intervals in square brackets."),
}
ATTR_EXACT_NOTE = " Exact: the exact grid decomposition in the grid cells, exact CAM in the GAP cells."
_ADD_BY_KEY = {s.key: s for s in AD.SLOTS}


def _attr_tag(study: str) -> str:
    return "isic" if study == ISIC else "cxr"


def _attr_method_name(meth: str, cell: str) -> str:
    if meth == "exact":
        return "Exact grid" if cell in GRID_CELLS else "Exact CAM"
    return CHEXLOC_METHOD_NAMES[meth]


def _attr_value(led: Ledger, t: Table, place: str, key: str) -> str:
    vs = AD.value_slot(_ADD_BY_KEY[key])
    if vs is None:                                  # every name of the grammar has a reviewed pointer (c315a09, 72b8e95)
        raise RefuseError(f"{t.name}: {key} has no reviewed pointer")
    return _cell(led, t.name, place, vs)


def _attr_caption(study: str, what: str) -> str:
    lead = POST_HOC_LABEL + (" " + CXR_LABEL if study == AD.CXR else "")
    return f"{lead} Attribution benchmark, {what}. {ATTR_DATA[study]}{ATTR_EXACT_NOTE}"


def _attr_released(led: Ledger, study: str) -> bool:
    return AD._src(study, "attribution", AD.RECEIPTS[(study, "attribution")]) in led.docs


def _ig_sentence(led: Ledger, t: Table) -> str:
    """The CXR IG completeness counts per cell (Manuscript_2 135854Z section 5; CM 140001Z): images over the producer's
    relative tolerance, out of the images checked."""
    src = AD._src(AD.CXR, "attribution", AD.ATTR_BENCHMARK)
    parts = []
    for c in CELLS:
        ig, ne = f"/cells/{c}/ig_completeness", (Ref(src, f"/cells/{c}"),)
        over, n = (_cell(led, t.name, f"{c}/ig_completeness/{leaf}",
                         Slot(f"{t.name}:{c}:ig_{leaf}", "est", (Ref(src, f"{ig}/{leaf}"),), kind="count", ne_at=ne))
                   for leaf in ("n_over_tolerance", "n_images"))
        parts.append(f"{tex_escape(c)}, {over} of {n}")
    return " Integrated gradients exceeded the completeness tolerance on: " + "; ".join(parts) + " images."


def attr_benchmark(led: Ledger, study: str) -> Table | None:
    """supp_<s>_attr_benchmark: cell x method (4 x 5) rows, the four metrics with their intervals; written only with
    the study's attribution release (as the CheXlocalize gate), else None."""
    if not _attr_released(led, study):
        return None
    s = _attr_tag(study)
    t = Table(f"supp_{s}_attr_benchmark", _attr_caption(study, "per cell and method"),
              ["Cell", "Method", *(h for _m, h in ATTR_METRIC_HEADS)], long=True, post_hoc=True)
    for c in CELLS:
        for meth in AD.ATTR_METHODS:
            t.rows.append([tex_escape(c), _attr_method_name(meth, c),
                           *(_attr_value(led, t, f"{c}/{meth}/{m}", f"{s}-attr-{m}-{meth}-{c}")
                             for m, _h in ATTR_METRIC_HEADS)])
    if study == AD.CXR:
        t.caption += _ig_sentence(led, t)
    return t


def attr_paired(led: Ledger, study: str) -> Table | None:
    """supp_<s>_attr_paired: cell x method (4 x 4) rows, each method minus the exact attribution (item 30: 95%
    paired bootstrap intervals, no adjustment); written only with the study's attribution release, else None."""
    if not _attr_released(led, study):
        return None
    s = _attr_tag(study)
    t = Table(f"supp_{s}_attr_paired", _attr_caption(study, "paired differences, method minus exact, per cell") +
              " " + ATTR_NO_ADJUSTMENT,
              ["Cell", "Method minus exact", *(h for _m, h in ATTR_METRIC_HEADS)], long=True, post_hoc=True)
    for c in CELLS:
        for meth in AD.ATTR_METHODS[1:]:
            t.rows.append([tex_escape(c), _attr_method_name(meth, c),
                           *(_attr_value(led, t, f"{c}/{meth}/diff/{m}", f"{s}-attr-diff-{m}-{meth}-{c}")
                             for m, _h in ATTR_METRIC_HEADS)])
    return t


def attr_tables(led: Ledger, study: str) -> list[Table]:
    return [t for t in (attr_benchmark(led, study), attr_paired(led, study)) if t is not None]


# ------------------------------------------------------------------------------------------------ ISIC new fits
# PI FINAL 2011 decision 1; plan 182504Z section 3 with addenda 182611Z and 182832Z; Manuscript_2 182722Z (L2 long
# form, L3 the 4x4 rows, "official training split"); Claude main 182143Z (the exact grid) and 184131Z (Q-D, R4: the
# page rule). Seed 1 is the primary fit; the seeds 1-3 range is seeds_isic.seed_range (sensitivity only).
NF_VARIANT = "full"            # "full" or "compact" (Claude main 184131Z section 3)
NF_DELETION_TABLE = True       # D1: the deletion endpoints of the record as their own table (plan 150815Z section 4)
# NIT-1 (review 192508Z), the wording fixed by Claude main 194432Z section 4 (main.tex l.395 at 7b8d4c5)
NF_DATA = ("Out of fold on the official training split (cross-fitted); point estimates with 95\\% percentile "
           "cluster-bootstrap intervals over near-duplicate groups in square brackets. Seed 1 is the primary fit; the "
           "seeds 1--3 range is a sensitivity analysis (no mean, no pooling, no selection).")
NF_RANGE_HEAD = ("Seed 1 (95\\% CI)", "Seeds 1--3 (range)")
_RHO = r"$\rho_{\mathrm{ISIC}}$"
_DRHO = r"$\Delta\rho_{\mathrm{ISIC}}$"


def _nf_released(led: Ledger) -> bool:
    return AD._src(ISIC, "new_fits", AD.RECEIPTS[(ISIC, "new_fits")]) in led.docs


def _nf_pair(led: Ledger, t: Table, place: str, name: str, ptr: str, kind: str) -> list[str]:
    """[seed 1, seeds 1-3 range] of one new_fits pointer, each through the ledger."""
    per = [(s, led.resolve(Slot(f"{t.name}:{place}/seed{s}", "est", (Ref(AD.nf_src(s, name), ptr),), kind=kind),
                           t.name, f"{place}/seed{s}")) for s in AD.NEW_FITS_SEEDS]
    rng = SI.seed_range(led, per, kind, f"{t.name}:{place}", t.name)
    return [per[0][1].text if per[0][1].text is not None else "MISSING",
            rng.text if rng.text is not None else "MISSING"]


def _contrast(cell: str, main: str) -> str:
    return f"/contrasts/{cell} - {main}/mae/delta"


def isic_cbm(led: Ledger) -> Table | None:
    """supp_isic_cbm: backbone x quantity rows (V-full 2 x 9, V-compact 2 x 5); written only with the new_fits
    release (else None)."""
    if not _nf_released(led):
        return None
    full = NF_VARIANT == "full"
    t = Table("supp_isic_cbm", POST_HOC_LABEL + " Concept-bottleneck model, both backbones: melanoma and seborrheic "
              "keratosis AUROC" + (", the AUROC of each pattern concept against its presence label" if full else "")
              + ", " + _RHO + " and its difference to the main study's 4x4 grid and GAP cells of the same backbone "
              "and seed (" + _DRHO + ", MAE). " + NF_DATA + " " + ATTR_NO_ADJUSTMENT,
              ["Cell", "Quantity", *NF_RANGE_HEAD], long=True, post_hoc=True)
    for bb in AD.BB:
        cell, (grid4, gap) = f"{bb}_cbm", K.NEW_FITS_MAIN[bb]
        rows = [("AUROC, melanoma", f"{cell}.json", "/classification/Y_melanoma/auroc", "prob"),
                ("AUROC, seborrheic keratosis", f"{cell}.json", "/classification/Y_seborrheic_keratosis/auroc", "prob")]
        if full:
            rows += [(f"Concept AUROC, {tex_escape(p.replace('_', ' '))}", f"{cell}.json",
                      f"/concepts/{p}_present/auroc", "prob") for p in ISIC_PATTERNS]
        rows += [(f"{_RHO}, out of fold", f"{cell}.json", "/rho_mae/aggregate/rho", "rho"),
                 (f"{_DRHO}, minus {tex_escape(grid4)}", "contrasts.json", _contrast(cell, grid4), "delta"),
                 (f"{_DRHO}, minus {tex_escape(gap)}", "contrasts.json", _contrast(cell, gap), "delta")]
        for label, name, ptr, kind in rows:
            t.rows.append([tex_escape(cell), label, *_nf_pair(led, t, f"{cell}/{ptr}", name, ptr, kind)])
    return t


def isic_grid_ablation(led: Ledger) -> Table | None:
    """supp_isic_grid_ablation: backbone x grid (2x2, the main study's 4x4, 8x8) x quantity rows (V-full 2 x (2 x 6 +
    5), V-compact 2 x (2 x 5 + 4)); the 4x4 rows are the main study's seed-1 cells, with "--" in the range column
    (Manuscript_2 182722Z L3); written only with the new_fits release (else None)."""
    if not _nf_released(led):
        return None
    full = NF_VARIANT == "full"
    t = Table("supp_isic_grid_ablation", POST_HOC_LABEL + " Grid-size ablation, both backbones: the 2x2 and 8x8 grid "
              "cells of the new fits beside the main study's 4x4 grid cell; melanoma AUROC, " + _RHO + ", the lesion "
              "mass share of the exact grid at g x g, the rule fidelity" + (" and qualified coverage" if full else "")
              + " of the held-out routes, and " + _DRHO + " (MAE) against the 4x4 cell of the same backbone and seed. "
              + NF_DATA + " The 4x4 rows are the main study's seed-1 cells; their seed range is in "
              "Table~\\ref{tab:supp_isic_seeds} (" + NO_OVERALL + " here). " + ATTR_NO_ADJUSTMENT,
              ["Cell", "Grid", "Quantity", *NF_RANGE_HEAD], long=True, post_hoc=True)
    qs = [("AUROC, melanoma", "/classification/Y_melanoma/auroc", "prob"),
          (f"{_RHO}, out of fold", "/rho_mae/aggregate/rho", "rho"),
          ("Lesion mass share, exact grid", "/localisation/grid/lesion/mass_share", "share"),
          ("Rule fidelity", "/rules/routes_heldout/fidelity", "share")]
    if full:
        qs.append(("Qualified coverage", "/rules/routes_heldout/qualified_coverage", "share"))
    for bb in AD.BB:
        grid4 = K.NEW_FITS_MAIN[bb][0]
        for g in (2, 4, 8):
            if g == 4:
                for label, ptr, kind in qs:
                    one = _cell(led, t.name, f"{grid4}/{ptr}/seed1",
                                Slot(f"{t.name}:{grid4}/{ptr}", "est", (Ref(itrain(1, grid4), ptr),), kind=kind))
                    t.rows.append([tex_escape(grid4), "4x4 (main study)", label, one, NO_OVERALL])
                continue
            cell = f"{bb}_grid{g}"
            for label, ptr, kind in qs:
                t.rows.append([tex_escape(cell), f"{g}x{g}", label,
                               *_nf_pair(led, t, f"{cell}/{ptr}", f"{cell}.json", ptr, kind)])
            t.rows.append([tex_escape(cell), f"{g}x{g}", f"{_DRHO}, minus {tex_escape(grid4)}",
                           *_nf_pair(led, t, f"{cell}/contrast/{grid4}", "contrasts.json", _contrast(cell, grid4),
                                     "delta")])
    return t


NF_DELETION_ROWS = (*((f"{o_label}, {c}", f"/deletion/orders/{o}/{c}", "prob")
                      for o, o_label in (("exact_grid", "Exact grid"), ("gradcam", "Grad-CAM"),
                                         ("random", "Random order"))
                      for c in ("deletion", "insertion")),
                    *((f"Exact grid minus Grad-CAM, {c}", f"/deletion/paired_exact_grid_minus_gradcam/{c}", "delta")
                      for c in ("deletion", "insertion")))


def isic_grid_deletion(led: Ledger) -> Table | None:
    """supp_isic_grid_deletion (D1): the record's deletion endpoints of the 2x2 and 8x8 grid cells (plan 150815Z
    section 4; analysis_g.py deletion_summary l.222-238): deletion and insertion AUC per order and the paired
    exact-grid minus Grad-CAM difference, on all images and on melanoma positives; 2 x 2 x 8 rows. Written only with
    the new_fits release and NF_DELETION_TABLE (else None)."""
    if not NF_DELETION_TABLE or not _nf_released(led):
        return None
    t = Table("supp_isic_grid_deletion", POST_HOC_LABEL + " Grid-size ablation, deletion and insertion AUC of the 2x2 "
              "and 8x8 grid cells per removal order (exact grid, Grad-CAM, and the random order as a descriptive "
              "comparator with no paired test), and the paired exact-grid minus Grad-CAM difference, on all images "
              "and on melanoma-positive images. " + NF_DATA + " The main study's 4x4 cells have no deletion AUC in "
              "these fits. " + ATTR_NO_ADJUSTMENT,
              ["Cell", "Order and curve", *(f"{s}: {h}" for s in ("All images", "Melanoma positives")
                                            for h in NF_RANGE_HEAD)], long=True, post_hoc=True)
    for bb in AD.BB:
        for g in (2, 8):
            cell = f"{bb}_grid{g}"
            for label, base, kind in NF_DELETION_ROWS:
                t.rows.append([tex_escape(cell), label,
                               *(v for sub in ("all", "melanoma_positive")
                                 for v in _nf_pair(led, t, f"{cell}{base}/{sub}", f"{cell}.json", f"{base}/{sub}",
                                                   kind))])
    return t


# ------------------------------------------------------------------------------------------------ ISIC HAM10000
# Claude main 200032Z section 2 and 200540Z (Package P plan 200458Z section 1, conditions 1-3): long form, the
# non-linked images as the primary column and the full set as the sensitivity column; a count block, then the four
# frozen seed-1 cells (`full` variant) with the primary cell first and marked. HAM_SPLIT_ROWS: V-full (True, 17 rows)
# keeps the linked-by-split rows, V-compact (False, 14 rows) drops them (a narrowing is the PI's, FINAL 2102).
HAM_SPLIT_ROWS = True
HAM_HEAD = ("Quantity", "Non-linked (primary)", "Full set (sensitivity)")
# Every factual phrase is sourced (Claude main 200540Z condition 1): the licence and citation PI FINAL 2010; the model
# PI FINAL 2038 (a); the sets 2038 (b) and ham10000.py l.20; links count images, an image linked to two splits once in
# the total (ham10000.py l.400-401); the percentile interval (analysis.py interval l.217-218) of the lesion_id-clustered
# bootstrap (ham10000.py l.440-451 groups, l.485-488); each group's images share weight 1 in the mass share
# (analysis.py _gw l.779-781, A8 l.85); no exact grid map in a GAP cell (ham10000.py l.78); the seborrheic keratosis
# reason ruling (ii) 151557Z (ham10000.py l.80-81) and the pattern reason (l.82); aggregates only (FINAL 2010, 2038
# decision 5).
HAM_CAPTION = (POST_HOC_LABEL + " HAM10000 (CC BY-NC 4.0; Tschandl et al. 2018) inference of the frozen ISIC 2017 "
               "models, seed 1, full-train model with the identity view. Non-linked (primary): the images whose dHash "
               "(D4) distance to every ISIC 2017 image is above 10; full set (sensitivity): all images. Linked images "
               "are counted as images, and an image linked to two ISIC 2017 splits counts once in the total. Point "
               "estimates with 95\\% percentile cluster-bootstrap intervals over lesion\\_id groups in square brackets; "
               "in the lesion mass share, the images of one lesion\\_id share weight 1. A GAP cell has no exact grid "
               "map. Not evaluated: the seborrheic keratosis head, because the HAM10000 class of benign keratoses "
               "mixes seborrheic keratosis with solar lentigo and lichen planus-like keratosis; and the pattern "
               "endpoints, because HAM10000 has no pattern annotation. Aggregates only; no HAM10000 image is shown.")


def isic_ham10000(led: Ledger) -> Table | None:
    """supp_isic_ham10000: written only with the isic2017 ham10000 release (its receipt; values) or its NOT_RUN
    declaration (every value cell prints "not run"), else None, as cxr_chexlocalize. A 0 count prints as a number
    (condition 3); "--" marks only the by-design empty cells (a link row's non-linked column)."""
    res = AD._src(ISIC, "ham10000", AD.HAM_RESULTS)
    aud = AD._src(ISIC, "ham10000", AD.HAM_AUDIT)
    decl = AD._src(ISIC, "ham10000", AD.DECLARATION)
    declared = decl in led.docs
    if not declared and AD._src(ISIC, "ham10000", AD.RECEIPTS[(ISIC, "ham10000")]) not in led.docs:
        return None
    t = Table("supp_isic_ham10000", HAM_CAPTION, ["Cell", *HAM_HEAD], long=True, post_hoc=True)
    reason = (led.docs[decl].get("reason", "") if declared and isinstance(led.docs[decl], dict) else "")

    def val(place: str, src: str, ptr: str, kind: str, ne: str | None = None) -> str:
        if declared:
            led.record_text(t.name, place, decl, "/reason", reason, led.fmt["not_run"], status=NOT_RUN)
            return led.fmt["not_run"]
        return _cell(led, t.name, place, Slot(f"{t.name}:{place}", "est", (Ref(src, ptr),), kind=kind,
                                              ne_at=(Ref(src, ne),) if ne else ()))

    pre = "/cells/" + PRIMARY_CELL + "/subsets"
    t.rows.append(["", "Images", *(val(f"n_images/{s}", res, f"/subset_n_images/{s}", "count")
                                   for s in K.HAM_SUBSETS)])
    for label, key in (("Melanoma images", "n_mel"), ("Lesions (lesion\\_id)", "n_lesions")):
        t.rows.append(["", label, *(val(f"{key}/{s}", res, f"{pre}/{s}/{key}", "count") for s in K.HAM_SUBSETS)])
    t.rows.append(["", "Images linked to ISIC 2017 (dHash, distance at most 10)", NO_OVERALL,
                   val("links_total", aud, "/links_total", "count")])
    if HAM_SPLIT_ROWS:
        for sp in K.HAM_SPLITS:
            t.rows.append(["", f"Linked to the ISIC 2017 {sp} split", NO_OVERALL,
                           val(f"links_by_split/{sp}", aud, f"/links_by_split/{sp}", "count")])
    for c in CELLS:                                     # common.CELLS: the primary cell (cnxt_grid) first
        name = tex_escape(c) + (" (primary)" if c == PRIMARY_CELL else "")
        qs = [("AUROC, melanoma", f"classification/full/{K.HAM_HEAD}/auroc", "prob", None)]
        if c.endswith("_grid"):
            qs.append(("Lesion mass share, exact grid", "localisation/exact_grid/lesion/mass_share", "share",
                       "localisation/exact_grid"))
        qs.append(("Lesion mass share, Grad-CAM", "localisation/gradcam/lesion/mass_share", "share",
                   "localisation/gradcam"))
        for label, leaf, kind, ne in qs:
            t.rows.append([name, label, *(val(f"{c}/{s}/{leaf}", res, f"/cells/{c}/subsets/{s}/{leaf}", kind,
                                              f"/cells/{c}/subsets/{s}/{ne}" if ne else None)
                                          for s in K.HAM_SUBSETS)])
    return t


def new_fits_tables(led: Ledger) -> list[Table]:
    return [t for t in (isic_cbm(led), isic_grid_ablation(led), isic_grid_deletion(led)) if t is not None]


# ------------------------------------------------------------------------------------------------ ISIC
# R-ALL8B-1 (Claude main 145310Z, bounded): as a float, Table S11 was deferred past the longtables S12 and S13; a
# longtable does not float, so it prints in source (= number) order. Kept only at 0 added supplement pages.
LOCALIZATION_LONG = True


def isic_localization(led: Ledger, seed: int) -> Table:
    tr = isrc(seed, "results/test_opening/TEST_RESULTS.json")
    t = Table("supp_isic_localization", ISIC_LABEL + " Share of positive attribution mass and pointing per region, "
              "out of fold on the training split and on the test split (full split; clean subset without "
              "detected duplicates of training images), with 95\\% group-cluster bootstrap intervals; the exact "
              "grid exists only in the grid cells; pattern regions on the images where the pattern is present.",
              ["Cell", "Split", "Map", "Lesion mass share", "Lesion pointing",
               *(f"Mass share, {tex_escape(q)}" for q in ISIC_PATTERNS), "Uniform baseline, lesion"],
              long=LOCALIZATION_LONG)
    for c in CELLS:
        for split, s_id, base, nes0 in (
                ("out of fold", itrain(seed, c), "/localisation", ()),
                ("test, full split", tr, f"/results/full_split/cells/{c}/localisation",
                 (Ref(tr, "/results/full_split"), Ref(tr, f"/results/full_split/cells/{c}"))),
                ("test, clean subset", tr, f"/results/clean_subset/cells/{c}/localisation",
                 (Ref(tr, "/results/clean_subset"), Ref(tr, f"/results/clean_subset/cells/{c}")))):
            for mp in (("grid", "gradcam") if c in GRID_CELLS else ("gradcam",)):
                nes = (*nes0, Ref(s_id, f"{base}/{mp}"))
                place = f"{c}/{split}/{mp}"

                def v(col: str, ptr: str, kind: str = "share", nes: tuple = nes, place: str = place,
                      s_id: str = s_id) -> str:
                    return _cell(led, t.name, f"{place}/{col}",
                                 Slot(f"{t.name}:{place}:{col}", "est", (Ref(s_id, ptr),), kind=kind, ne_at=nes))

                t.rows.append([tex_escape(c), split, "exact grid" if mp == "grid" else "Grad-CAM",
                               v("lesion_mass", f"{base}/{mp}/lesion/mass_share"),
                               v("lesion_pointing", f"{base}/{mp}/lesion/pointing"),
                               *(v(f"{q}_mass", f"{base}/{mp}/{q}/mass_share") for q in ISIC_PATTERNS),
                               v("uniform", f"{base}/{mp}/lesion/uniform_baseline/mass_share")])
    return t


# family-major inside each block (integrator 002000Z): area, centroid (x, y per pattern), peripheral share, then the
# lesion and the presence targets
_RHO_BY_FAMILY = tuple(f"{p}_{s}" for fam in ISIC_RHO_FAMILIES.values() for p in ISIC_PATTERNS for s in fam)
assert sorted(_RHO_BY_FAMILY) == sorted(ISIC_RHO_TARGETS)
_TARGET_ORDER = {n: i for i, n in enumerate((*_RHO_BY_FAMILY, *ISIC_LESION_TARGETS, *ISIC_PRESENCE_TARGETS))}


# D11 (lane 153818Z Q3; Manuscript_2 155500Z): the producer's NE reasons (isic2017/analysis.py:340-344) as codes; a
# reason without a code is refused, never silently coded. M = no released source for the entry.
NE_CODES = {"not_fitted_in_every_fit": "F", "observed_groups_below_20": "G", "baseline_error_not_positive": "B"}
TARGET_SPLITS = (("out of fold", "OOF"), ("test, full split", "test"))


def isic_targets(led: Ledger, seed: int) -> Table:
    """D11: ALL 23 targets of B as rows (family-major), the 4 cells x 2 splits as columns (primary cell first, out of
    fold before the full test split); an entry is "yes" or the codes of the producer's ``ne_reasons`` joined by ","
    (F, G, B), and M when the entry has no released source. The producer's per-target ``n_groups`` is not printed: it
    stays in the Markdown companion and in number_provenance (Manuscript_2 155500Z). Only the 16 pattern-geometry
    targets form rho_ISIC; the lesion and presence targets are marked as separate."""
    order = (PRIMARY_CELL, *(c for c in CELLS if c != PRIMARY_CELL))
    t = Table("supp_isic_targets", ISIC_LABEL + " Estimability of every target of the transition for the "
              "reconstruction skill, per cell and split (OOF: out of fold on the training split; test: full test "
              "split). Family: the 16 pattern-geometry targets (area, centroid, peripheral share) form "
              "$\\rho_{\\mathrm{ISIC}}$; the lesion and presence targets are separate and never part of it. A target "
              "enters $\\rho_{\\mathrm{ISIC}}$ only if it is fitted in all fits, observed in at least 20 held-out "
              "groups, and its training-mean baseline has a positive error. Entries: yes = estimable; "
              "F = not fitted in every fit; G = observed in fewer than 20 held-out groups; B = the training-mean "
              "baseline error is not positive; M = missing (no released source).",
              ["Family", "Target", *(f"{tex_escape(c)} {short}" for c in order for _, short in TARGET_SPLITS)],
              long=True)
    tr = isrc(seed, "results/test_opening/TEST_RESULTS.json")
    columns: list[tuple[str, str, str, dict | None]] = []     # (place prefix, source id, pointer, targets or None)
    for c in order:
        for split, _ in TARGET_SPLITS:
            s_id, base = ((itrain(seed, c), "/rho_mae/targets") if split == "out of fold"
                          else (tr, f"/results/full_split/cells/{c}/rho_mae/targets"))
            found, targets = resolve(led.docs.get(s_id, {}), base)
            if not found or not isinstance(targets, dict):
                led.record_text(t.name, f"{c}/{split}", s_id, base, None, "M", status="MISSING")
                columns.append((f"{c}/{split}", s_id, base, None))
                continue
            unknown = sorted(n for n in targets if isic_target_family(n) is None)
            if unknown:
                raise RefuseError(f"{s_id}{base}: targets outside the 23 of B {unknown}")
            columns.append((f"{c}/{split}", s_id, base, targets))
    for name in _TARGET_ORDER:
        fam = str(isic_target_family(name))
        tex_row, md_row = [tex_escape(fam), tex_escape(name)], [md_escape(fam), md_escape(name)]
        for prefix, s_id, base, targets in columns:
            d = None if targets is None else targets.get(name)
            if not isinstance(d, dict):
                if targets is not None:
                    led.record_text(t.name, f"{prefix}/{name}", s_id, f"{base}/{name}", None, "M", status="MISSING")
                tex_row.append("M")
                md_row.append("M")
                continue
            est, reasons, groups = d.get("estimable"), d.get("ne_reasons"), d.get("n_groups")
            if type(est) is not bool or not isinstance(reasons, list) or bool(reasons) == est:
                raise RefuseError(f"{s_id}{base}/{name}: estimable {est!r} disagrees with ne_reasons {reasons!r}")
            bad = [r for r in reasons if r not in NE_CODES]
            if bad:
                raise RefuseError(f"{s_id}{base}/{name}: NE reason(s) without a code {bad!r}")
            entry = "yes" if est else ",".join(NE_CODES[r] for r in reasons)
            n = str(groups) if type(groups) is int and groups >= 0 else "MISSING"
            led.record_text(t.name, f"{prefix}/{name}", s_id, f"{base}/{name}",
                            {"estimable": est, "ne_reasons": reasons, "n_groups": groups}, entry)
            tex_row.append(entry)
            md_row.append(f"{entry} ({n} groups)")
        t.md_rows[len(t.rows)] = md_row
        t.rows.append(tex_row)
    return t


def isic_variants(led: Ledger, seed: int) -> Table:
    tr = isrc(seed, "results/test_opening/TEST_RESULTS.json")
    t = Table("supp_isic_variants", ISIC_LABEL + " Classification on the test split (full split) for every "
              "prediction variant, with 95\\% group-cluster bootstrap intervals; each variant has its own "
              "validation temperature and threshold.",
              ["Cell", "Variant", "AUROC, melanoma", "AUROC, SK", "Brier, melanoma", "ECE, melanoma"])
    for c in CELLS:
        for var in ISIC_VARIANTS:
            base = f"/results/full_split/cells/{c}/classification/{var}"
            nes = (Ref(tr, "/results/full_split"), Ref(tr, f"/results/full_split/cells/{c}"), Ref(tr, base))

            def v(col: str, ptr: str, kind: str = "prob", nes: tuple = nes, c: str = c, var: str = var) -> str:
                return _cell(led, t.name, f"{c}/{var}/{col}",
                             Slot(f"{t.name}:{c}:{var}:{col}", "est", (Ref(tr, ptr),), kind=kind, ne_at=nes))

            t.rows.append([tex_escape(c), tex_escape(var),
                           v("auroc_mel", f"{base}/{ISIC_HEADS[0]}/auroc"),
                           v("auroc_sk", f"{base}/{ISIC_HEADS[1]}/auroc"),
                           v("brier_mel", f"{base}/{ISIC_HEADS[0]}/brier", "calib"),
                           v("ece_mel", f"{base}/{ISIC_HEADS[0]}/ece_equal_mass", "calib")])
    return t


CASE_RECORD = AD._src(ISIC, "case_figure", AD.RECEIPTS[(ISIC, "case_figure")])
CASE_CAPTION_HIDDEN = "[case caption line: printed only in the built caption file]"
CASE_CREDIT_KEYS = ("isic_id", "licence", "attribution", "retrieved_utc")
CASE_CAPTION = "fig_isic_cases_caption.tex"
# integrator 165552Z (F1), Claude main 165707Z: neutral provenance places; number_provenance.json sorts its rows by
# (asset, place, source, pointer), so the case rows come out ordered by isic_id, never in figure order
CASE_CREDIT_PLACE = "case_figure/credit"
CASE_CAPTION_PLACE = "case_figure/caption"


def case_pointer(isic_id: str) -> str:
    """The provenance pointer of a case panel: the record's panel looked up by its isic_id (no index, no position)."""
    return f"/panels[isic_id={isic_id}]"


def _caption_value(v: object) -> str:
    return f"{v:.3f}" if type(v) is float else tex_escape(str(v))


def case_caption(led: Ledger) -> list[str] | None:
    """Claude main 161504Z (MEDIUM-4): the per-panel caption lines of the case figure, built from
    CASE_FIGURE_RECORD.json in figure order (TP, FN, FP, TN); an empty stratum prints its ruled disposition (never
    the walked count). Manuscript_2 writes only the fixed lead text and an \\input of this file. None without a
    case_figure results release."""
    rec = led.docs.get(CASE_RECORD)
    panels, empty = AD.case_panels(rec), AD.case_empty(rec)
    if not panels:
        return None
    lines: dict[str, str] = {}
    for pn in panels:
        lines[pn["outcome"]] = (f"{pn['outcome']}: {tex_escape(pn['isic_id'])}, held-out fold "
                                f"{pn['heldout_fold']}; label {_caption_value(pn['label'])}; prediction "
                                f"{_caption_value(pn['prediction'])}.")
        # integrator 162718Z and 165552Z (F1) / Claude main 162754Z and 165707Z: the id and credit keys under a
        # neutral place and a pointer by isic_id; never outcome, label, prediction, a panel index or the position
        led.record_text(CASE_CAPTION, CASE_CAPTION_PLACE, CASE_RECORD, case_pointer(pn["isic_id"]),
                        {k: pn[k] for k in CASE_CREDIT_KEYS}, CASE_CAPTION_HIDDEN)
    for es in empty:
        lines[es["outcome"]] = f"{es['outcome']}: {tex_escape(es['disposition'])}."
    return [lines[o] for o in AD.CASE_OUTCOMES if o in lines]


CASE_CREDIT_CAPTION = (" Rows placed in the case figure: " + POST_HOC_LABEL + " One CC0 or CC BY training image per "
                       "outcome stratum; a stratum with no eligible image has no row.")


def isic_figsources(led: Ledger, seed: int) -> Table:
    s_id = isrc(seed, "artifacts/frozen/FIGURE_SELECTION_RECORD.json")
    t = Table("supp_isic_figsources", ISIC_LABEL + " Sources of the dermoscopy images in the figures (fixed, "
              "outcome-independent selection record; CC0 or CC BY only; CC BY items credited with a modification "
              "notice).", ["ISIC ID", "Stratum", "Placement", "Licence", "Attribution", "Retrieved (UTC)"],
              wrap_tokens=True)   # integrator 213545Z section 2 item 2: long copied tokens wrap in their column
    found, strata = resolve(led.docs.get(s_id, {}), "/strata")
    if not found or not isinstance(strata, dict):
        t.rows.append(["MISSING"] * 6)
        led.record_text(t.name, "strata", s_id, "/strata", None, "MISSING")
    else:
        _selection_rows(led, t, s_id, strata)
    _case_rows(led, t)
    return t


def _case_rows(led: Ledger, t: Table) -> None:
    """Integrator 160400Z item 5 (Claude main 160151Z): one credit row per rendered case-figure panel, placement
    "case figure", stratum = its outcome; an empty attribution (CC0) prints "none required"; an empty stratum prints
    no row and no count. The rows carry POST_HOC_LABEL in the caption (LOW-1)."""
    panels = AD.case_panels(led.docs.get(CASE_RECORD))
    if not panels:
        return
    t.caption += CASE_CREDIT_CAPTION
    t.post_hoc = True
    for pn in panels:
        att = pn["attribution"] if pn["attribution"].strip() else "none required"
        row = [pn["isic_id"], pn["outcome"], "case figure", pn["licence"], att, pn["retrieved_utc"]]
        cells = [tex_escape(x) for x in row]
        # Claude main 161504Z condition 1, integrator 162718Z and 165552Z (F1), Claude main 162754Z and 165707Z: the
        # id-to-outcome link lives only in the release record, the figure and the built table and caption; the
        # provenance keeps the id and the credit keys under a neutral place and a pointer by isic_id (never a panel
        # index or the figure position), and drops the outcome (stratum) cell
        led.record_text(t.name, CASE_CREDIT_PLACE, CASE_RECORD, case_pointer(pn["isic_id"]),
                        {k: pn[k] for k in CASE_CREDIT_KEYS}, " | ".join(c for i, c in enumerate(cells) if i != 1))
        t.md_rows[len(t.rows)] = [md_escape(x) for x in row]
        t.rows.append(cells)


def _selection_rows(led: Ledger, t: Table, s_id: str, strata: dict) -> None:
    for stratum in sorted(strata):
        for placement in ("main", "supplement"):
            for j, img in enumerate(strata[stratum].get(placement, []) or []):
                row = [str(img.get(k, "")) for k in ("isic_id", "copyright_license", "attribution", "retrieved_utc")]
                cells = [tex_escape(row[0]), tex_escape(stratum), placement, tex_escape(row[1]),
                         tex_escape(row[2]), tex_escape(row[3])]
                # review M1: the raw text stays in the provenance (raw, ASCII-escaped JSON); printed is the TeX form
                led.record_text(t.name, f"{stratum}/{placement}/{j}", s_id, f"/strata/{stratum}/{placement}/{j}",
                                {k: img.get(k) for k in ("isic_id", "copyright_license", "attribution",
                                                         "retrieved_utc")}, " | ".join(cells))
                t.md_rows[len(t.rows)] = [md_escape(x) for x in (row[0], stratum, placement, row[1], row[2], row[3])]
                t.rows.append(cells)


def isic_rulebooks(led: Ledger, seed: int) -> Table:
    """Manuscript_2 160500Z / 161800Z (lane source map 155847Z): per cell, the five fold rulebooks (ranges only, no
    means), their held-out fidelity, certified coverage and baselines, and the full-train rulebook (validation and
    test). Transposed (quantities as rows, cells as columns): 16 quantities do not fit as columns."""
    tr = isrc(seed, "results/test_opening/TEST_RESULTS.json")
    vp = isrc(seed, "results/validation_pass/VALIDATION_PASS_RESULTS.json")
    full = "/results/full_split"
    t = Table("supp_isic_rulebooks", ISIC_LABEL + " Rulebooks per cell. Fold rulebooks: the five cross-fitted fold "
              "rulebooks, rule counts as minimum to maximum over the folds; fidelity to the model decision and "
              "certified coverage (gate-certified, first fired rule) on the pooled held-out rows, with 95\\% "
              "group-cluster bootstrap intervals; the classification-tree (CART), one-rule (1R) and majority "
              "baselines: fidelity on the held-out rows where the baseline decides. Full-train rulebook: descriptive; "
              "validation reused; not certification. Criteria 1 and 2: met / not met (an NE lower bound is not met); "
              "criterion 3 has no threshold.",
              ["Quantity", *map(tex_escape, CELLS)])

    def row(label: str, make) -> None:
        t.rows.append([label, *(_cell(led, t.name, f"{c}/{label}", make(c)) for c in CELLS)])

    def ne_test(c: str) -> tuple[Ref, ...]:
        return (Ref(tr, full), Ref(tr, f"{full}/cells/{c}"))

    def k(c: str, col: str) -> str:
        return f"{t.name}:{c}:{col}"

    row("Fold rulebooks: rules per fold (range)",
        lambda c: Slot(k(c, "nrules"), "len_range", (Ref(itrain(seed, c), "/folds/*/rulebook/rules"),), kind="count"))
    row("Fold rulebooks: certified rules on the gate roles (range)",
        lambda c: Slot(k(c, "certified"), "range", (Ref(itrain(seed, c), "/folds/*/gate_tier_counts/CERTIFIED"),),
                       kind="count"))
    row("Fold rulebooks: held-out fidelity",
        lambda c: Slot(k(c, "fidelity"), "est", (Ref(itrain(seed, c), "/rules/routes_heldout/fidelity"),),
                       kind="share"))
    row("Fold rulebooks: held-out certified coverage",
        lambda c: Slot(k(c, "certcov"), "est", (Ref(itrain(seed, c), "/rules/routes_heldout/qualified_coverage"),),
                       kind="share"))
    for b, name in (("cart", "CART"), ("one_r", "1R"), ("majority", "majority")):
        row(f"Baseline fidelity, {name}",
            lambda c, b=b: Slot(k(c, f"base_{b}"), "est", (Ref(itrain(seed, c), f"/rules/baselines_heldout/{b}/fidelity"),),
                                kind="share", ne_at=(Ref(itrain(seed, c), f"/rules/baselines_heldout/{b}"),)))
    row("Full-train rulebook: rules",
        lambda c: Slot(k(c, "ft_nrules"), "len", (Ref(vp, f"/cells/{c}/rulebook/rules"),), kind="count"))
    row("qualified non-default rules (validation)",
        lambda c: Slot(k(c, "ft_qualified"), "qualified_nondefault",
                       (Ref(vp, f"/cells/{c}/validation_agreement/full_split"),), kind="count"))
    row("default rule qualified: yes/no",
        lambda c: Slot(k(c, "ft_default_qualified"), "default_qualified",
                       (Ref(vp, f"/cells/{c}/validation_agreement/full_split"),)))
    for col, ptr, label in (("ft_test_fidelity", "fidelity", "Full-train rulebook, test: fidelity"),
                            ("ft_test_coverage", "coverage_by_rules", "Full-train rulebook, test: rule coverage"),
                            ("ft_test_qualcov", "qualified_coverage", "Full-train rulebook, test: qualified coverage")):
        row(label, lambda c, col=col, ptr=ptr: Slot(
            k(c, col), "est", (Ref(tr, f"{full}/cells/{c}/rules/routes/{ptr}"),), kind="share",
            ne_at=(*ne_test(c), Ref(tr, f"{full}/cells/{c}/rules/routes"))))
    for col, key, label in (("crit1", "1_qualified_rules_for_both_classes", "criterion 1: met / not met"),
                            ("crit2", "2_balanced_fidelity_lower_bound_ge_0.70", "criterion 2: met / not met")):
        row(label, lambda c, col=col, key=key: Slot(
            k(c, col), "criterion_met", (Ref(tr, f"{full}/cells/{c}/rules/criteria/{key}"),), ne_at=ne_test(c)))
    row("criterion 3: reported qualified coverage (no threshold)",
        lambda c: Slot(k(c, "crit3"), "est", (Ref(tr, f"{full}/cells/{c}/rules/criteria/3_qualified_coverage/reported"),),
                       kind="share", ne_at=ne_test(c)))
    return t


CXR_RULEBOOK_LABEL = "Preliminary, single seed, development-stage; selection half only; tiers from the selection half."


def cxr_rulebooks(led: Ledger) -> Table:
    """Manuscript_2 161800Z (lane source map 155847Z): per cell, the frozen full-train rulebook against each fold
    model's decisions on the selection half (fidelity range only; prelim_certify.py:301-312) and the E26 ensemble
    sensitivity (prelim_certify.py:291-298). No mean over fold models; no permutation column. A cell whose ENSEMBLE
    receipt says NOT_RUN prints "not run"; an absent file prints MISSING."""
    t = Table("supp_cxr_rulebooks", CXR_RULEBOOK_LABEL + " Fold models: the frozen full-train rulebook against each "
              "fold model's decisions, fidelity as minimum to maximum over the five fold models. Ensemble: the "
              "frozen rulebook on the E26 ensemble decisions, selection half; rule counts, and fidelity and coverage "
              "of the overall and the certified route with 95\\% patient-cluster bootstrap intervals.",
              ["Cell", "Fold models: fidelity range", "Ensemble: rules", "Ensemble: certified rules",
               "Ensemble: fidelity, overall", "Ensemble: coverage, overall", "Ensemble: fidelity, certified",
               "Ensemble: coverage, certified"])
    for c in CELLS:
        e, gate = ens(c), Ref(ENS_RECEIPT, f"/cells/{c}/status")
        es = "/ensemble_sensitivity"

        def s(col: str, how: str, refs: tuple[Ref, ...], ci: Ref | None = None, kind: str = "share",
              c: str = c, gate: Ref = gate) -> str:
            return _cell(led, t.name, f"{c}/{col}", Slot(f"{t.name}:{c}:{col}", how, refs, ci, kind=kind, gate=gate))

        t.rows.append([
            tex_escape(c),
            s("folds_fidelity", "range", (Ref(e, "/per_fold_diagnostic/fidelity_min"),
                                          Ref(e, "/per_fold_diagnostic/fidelity_max"))),
            s("ens_nrules", "est", (Ref(e, f"{es}/n_rules"),), kind="count"),
            s("ens_certified", "est", (Ref(e, f"{es}/tier_counts_nondefault/CERTIFIED"),), kind="count"),
            *(s(f"ens_{m}_{r}", "est", (Ref(e, f"{es}/routes/{r}/{m}"),), Ref(e, f"{es}/routes/{r}/{m}_ci95"))
              for r in ("overall", "certified") for m in ("fidelity", "coverage")),
        ])
    return t


def isic_seeds(led: Ledger, test_variant: str | None) -> Table:
    """PI FINAL 1642 B (integrator 233940Z): per-seed estimates of seeds 1-3 and their range for the training-side,
    validation-side and test-side endpoints; sensitivity only (seeds_isic). A seed without a value shows its marked
    producer status, never a number."""
    t = Table("supp_isic_seeds", ISIC_LABEL + " Sensitivity to the training seed (sensitivity class, not primary): "
              "per-seed estimates of seeds 1-3 and their range over the seeds with a value; seed 1 is the declared "
              "primary run; no pooling, selection or test across seeds. Out of fold: cross-fitted on the training "
              "split; validation: the single validation opening (descriptive); test: the single test opening, full "
              "split, classification variant " + tex_escape(str(test_variant)) + ".",
              ["Quantity", "Cell", *(f"Seed {s}" for s in SI.SEEDS), "Range"],
              long=True)   # integrator 213545Z section 2 item 1 (Float too large as one float): breaks across pages
    for q in SI.QUANTITIES:
        for unit in q.units:
            per, rng = SI.resolve_quantity(led, q, unit, test_variant, t.name, f"{q.qid}/{unit}")
            cells = [r.text if r.text is not None else "MISSING" for _, r in per]
            t.rows.append([q.label.replace("rho_ISIC", r"$\rho_{\mathrm{ISIC}}$"), tex_escape(unit), *cells,
                           rng.text if rng.text is not None else "MISSING"])
    return t


def all_tables(led: Ledger, have_cxr: bool, have_isic: bool, test_variant: str | None) -> list[Table]:
    out: list[Table] = []
    if have_cxr:
        out += [cxr_pointing(led), cxr_aux_auroc(led), cxr_eligible_only(led), cxr_rulebooks(led)]
        chex = cxr_chexlocalize(led)                      # gated on the CheXlocalize release (LOW-1, ruling (a))
        if chex is not None:
            out.append(chex)
        out += attr_tables(led, AD.CXR)                   # gated on the cxr_prelim attribution release
    if have_isic:
        out += [isic_localization(led, 1), isic_targets(led, 1), isic_variants(led, 1), isic_figsources(led, 1),
                isic_seeds(led, test_variant), isic_rulebooks(led, 1)]
        out += attr_tables(led, ISIC)                     # gated on the isic2017 attribution release
        out += new_fits_tables(led)                       # gated on the isic2017 new_fits release
        ham = isic_ham10000(led)                          # gated on the isic2017 ham10000 release (Package P)
        if ham is not None:
            out.append(ham)
    return out
