"""Fill the keyed location markers of the response letters from the TSV files of read_loc_labels.py.

Usage:
  python -I -B fill_locations.py --tsv-main MAIN.tsv --tsv-supply SUPPLY.tsv --pages N_MAIN N_SUPPLY
                                 RESPONSE.tex [RESPONSE.tex ...] [--write-dir DIR] [--lines]
  python -I -B fill_locations.py --list [--doc main|supply] [--tag R.C|X] [--tsv-main ...] [--tsv-supply ...]
                                 [--lines]

Markers (definitions: README.md, section "Location export"):
  \\lockey{<doc>}{<tag>}{<anchor>}   doc is main or supply; tag is r.c (as in \\revtag{r}{c}) or X;
                                    anchor is the first words of the changed text, or a label name
                                    (tab:..., fig:..., sec:...), optionally followed by first words.
  \\pagecount{<doc>}                 the page count of the compiled marked document, from --pages.
Each key is resolved against the marked sources (main.tex and supply.tex, comments removed by the
comment stripper of strip_markup.py; the change markup is what locates a change): the tag occurrence
whose changed text starts with the anchor words, or the one inside the labelled float, environment or
section. The k-th occurrence of a tag in the source is the k-th TSV row of that tag (TSV rows are in the
order TeX typeset them). The TSVs come from the marked builds (README.md), so the pages are pages of the
marked PDFs. The tool prints the text to place for each marker and fails (exit 1) on any key it cannot
resolve or that is ambiguous. Default mode, pages only: "page 12", or "pages 12 to 13" across a page
break; never a line number. Old mode, --lines (kept for the tool's tests): page and line numbers, as in
"page 12, lines 345 to 352", "page 12" when no line numbers exist, "pages 12 to 13, lines 398 to 412".
With --write-dir it also writes filled copies of the response files into DIR, which must not be the
folder of a response file. --list prints every tag occurrence with its first words (source text only),
to help write anchors. Standard library only.
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from strip_markup import Unsupported, group_end, strip_comments  # noqa: E402

ARTICLE = HERE.parent.parent.parent / "article"
WRAPPER_RE = re.compile(r"\\(?:Rone|Rtwo|Rthree|RX)(?![A-Za-z@])")
REVTAG_RE = re.compile(r"\\revtag(?![A-Za-z@])\s*\{\s*(\d+)\s*\}\s*\{\s*(\d+)\s*\}")
REVTAGX_RE = re.compile(r"\\revtagX(?![A-Za-z@])")
ANY_TAG_RE = re.compile(r"\\revtag(?:X(?![A-Za-z@])|(?![A-Za-z@])\s*\{\s*\d+\s*\}\s*\{\s*\d+\s*\})")
KEY_RE = re.compile(r"\\lockey\{([^{}]*)\}\{([^{}]*)\}\{([^{}]*)\}")
PAGES_RE = re.compile(r"\\pagecount\{([^{}]*)\}")
LEGACY_RE = re.compile(r"\\loc\{[^{}]*\}")
LABEL_RE = re.compile(r"\\label\{([^{}]+)\}")
SECTION_RE = re.compile(r"\\(section|subsection|subsubsection|paragraph)\*?(?![A-Za-z@])")
LEVEL = {"section": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4}
SCOPE_ENVS = ("table", "table*", "figure", "figure*", "longtable", "algorithm", "equation", "equation*",
              "align", "align*", "itemize", "enumerate")
# Commands dropped with their argument when anchors are compared (they print no words of the text).
DROP_ARG = ("cite", "citep", "citet", "ref", "eqref", "autoref", "cref", "Cref", "pageref", "label",
            "resultslot", "tabslot", "recordslot", "tabrows", "slotname", "url", "includegraphics",
            "hspace", "vspace", "revcolor", "footnote", "figslot", "rOneTable", "rOneRows")


def words(tex):
    """The words of a piece of LaTeX, as compared with an anchor: commands removed (their text arguments
    kept), braces, math shifts and edge punctuation removed, lower case."""
    s = tex.replace("\\-", "")
    s = ANY_TAG_RE.sub(" ", s)
    drop = re.compile(r"\\(?:" + "|".join(DROP_ARG) + r")\*?(?![A-Za-z@])\s*(?:\[[^\]]*\]\s*)*\{[^{}]*\}")
    prev = None
    while prev != s:
        prev, s = s, drop.sub(" ", s)
    s = re.sub(r"\\href\s*\{[^{}]*\}", " ", s)
    s = re.sub(r"\\([%&#_$])", r"\1", s)
    s = re.sub(r"\\[A-Za-z@]+\*?(?:\s*\[[^\]]*\])?", " ", s)
    s = re.sub(r"\\.", " ", s)
    s = re.sub(r"[{}$^~]", " ", s).replace("``", " ").replace("''", " ")
    out = []
    for w in s.split():
        w = w.strip(".,;:!?()[]\"'`*").lower()
        if w:
            out.append(w)
    return out


class Doc:
    """Tag occurrences of one marked source, in source order."""

    def __init__(self, name, path):
        self.name = name
        text = path.read_text(encoding="utf-8")
        self.s = strip_comments(text, Counter())
        # Source line numbers: the stripper drops only lines that hold nothing but a comment.
        kept = [n for n, l in enumerate(text.split("\n"), 1) if not re.match(r"[ \t]*%", l)]
        self.linemap = kept if len(kept) == self.s.count("\n") + 1 else None
        self.wrappers = self._wrapper_groups()
        self.occ = self._occurrences()

    def line(self, i):
        n = self.s.count("\n", 0, i) + 1
        return self.linemap[n - 1] if self.linemap else n

    def _wrapper_groups(self):
        groups = []
        for m in WRAPPER_RE.finditer(self.s):
            j = m.end()
            while j < len(self.s) and self.s[j] in " \t\n":
                j += 1
            if j < len(self.s) and self.s[j] == "{":
                groups.append((m.start(), j + 1, group_end(self.s, j) - 1))  # call, content start, end
        return groups

    def _occurrences(self):
        found = []
        for m in REVTAG_RE.finditer(self.s):
            found.append((m.start(), m.end(), "%s.%s" % (m.group(1), m.group(2))))
        for m in REVTAGX_RE.finditer(self.s):
            nxt = self.s[m.end():m.end() + 2]
            if nxt[:1] == "}" or nxt == "\\@" or self.s[max(0, m.start() - 4):m.start()] == "\\let":
                continue  # a definition of the markup, not a use
            found.append((m.start(), m.end(), "X"))
        found.sort()
        starts = {g[0]: g for g in self.wrappers}
        occ = []
        for start, end, tag in found:
            j = end
            # Skip spaces (no blank line) and further tags, as the TeX look-ahead does.
            while True:
                k = j
                while k < len(self.s) and self.s[k] in " \t":
                    k += 1
                if k < len(self.s) and self.s[k] == "\n":
                    n = k + 1
                    while n < len(self.s) and self.s[n] in " \t":
                        n += 1
                    if n < len(self.s) and self.s[n] != "\n":
                        k = n  # one line end is a space; a blank line ends the paragraph
                t = ANY_TAG_RE.match(self.s, k)
                if t:
                    j = t.end()
                    continue
                break
            if k in starts:
                g = starts[k]
                kind, text, scope = "wrapped", self.s[g[1]:g[2]], (g[1], g[2])
            else:
                inner = [g for g in self.wrappers if g[1] <= start < g[2]]
                if inner:
                    g = max(inner, key=lambda g: g[1])
                    kind, text, scope = "inside", self.s[end:g[2]], (end, g[2])
                else:
                    stop = self.s.find("\n\n", end)
                    stop = len(self.s) if stop < 0 else stop
                    kind, text, scope = "point", self.s[end:min(stop, end + 600)], (end, end)
            occ.append({"pos": start, "tag": tag, "kind": kind, "words": words(text), "scope": scope})
        per_tag = defaultdict(int)
        for o in occ:
            per_tag[o["tag"]] += 1
            o["ordinal"] = per_tag[o["tag"]]
        return occ

    def label_scope(self, label):
        hits = [m for m in LABEL_RE.finditer(self.s) if m.group(1) == label]
        if len(hits) != 1:
            return None, "label %s is defined %d times in %s" % (label, len(hits), self.name)
        p = hits[0].start()
        best = None
        for env in SCOPE_ENVS:
            b = "\\begin{%s}" % env
            e = "\\end{%s}" % env
            i = self.s.rfind(b, 0, p)
            while i >= 0:
                close = self.s.find(e, i)
                if close > p and (best is None or i > best[0]):
                    best = (i, close + len(e))
                    break
                i = self.s.rfind(b, 0, i)
        if best:
            return best, None
        secs = [m for m in SECTION_RE.finditer(self.s) if m.start() < p]
        if secs:
            m = secs[-1]
            j = m.end()
            while j < len(self.s) and self.s[j] in " \t\n":
                j += 1
            if j < len(self.s) and self.s[j] == "[":
                j = self.s.find("]", j) + 1
            if j < len(self.s) and self.s[j] == "{":
                title_end = group_end(self.s, j)
                if self.s[title_end:p].strip() == "":
                    level = LEVEL[m.group(1)]
                    stop = len(self.s)
                    for n in SECTION_RE.finditer(self.s, title_end):
                        if LEVEL[n.group(1)] <= level:
                            stop = n.start()
                            break
                    return (m.start(), stop), None
        return None, "label %s is neither in a float or environment nor right after a heading" % label


def read_tsv(path, doc):
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["document"] == doc:
                rows.append(r)
    rows.sort(key=lambda r: int(r["index"]))
    return rows


def link(doc, rows):
    """Map each source occurrence to its TSV row; return (problems, notes)."""
    problems, notes = [], []
    src = [o["tag"] for o in doc.occ]
    tsv = [r["tag"] for r in rows]
    if src == tsv:
        notes.append("%s: %d occurrences, source order and TSV order identical" % (doc.name, len(src)))
    else:
        k = next((i for i, (a, b) in enumerate(zip(src, tsv)) if a != b), min(len(src), len(tsv)))
        notes.append("%s: WARNING source order and TSV order differ from position %d (source %d, TSV %d); "
                     "occurrences are matched within each tag" % (doc.name, k + 1, len(src), len(tsv)))
    by_tag = defaultdict(list)
    for r in rows:
        by_tag[r["tag"]].append(r)
    src_count = Counter(src)
    for tag in sorted(set(src_count) | set(by_tag)):
        if src_count[tag] != len(by_tag[tag]):
            problems.append("%s: tag %s occurs %d times in the source but %d times in the TSV"
                            % (doc.name, tag, src_count[tag], len(by_tag[tag])))
    for o in doc.occ:
        lst = by_tag.get(o["tag"], [])
        o["row"] = lst[o["ordinal"] - 1] if src_count[o["tag"]] == len(lst) else None
    return problems, notes


def place(row, lines=False):
    """The text for one location: pages only by default; with lines=True (--lines) also line numbers."""
    sp, sl, ep, el = row["start_page"], row["start_line"], row["end_page"], row["end_line"]
    pages = "page %s" % sp if sp == ep else "pages %s to %s" % (sp, ep)
    if not lines:
        return pages
    if sl and el:
        if sp == ep and sl == el:
            return "page %s, line %s" % (sp, sl)
        return "%s, lines %s to %s" % (pages, sl, el)
    if sl:
        return "%s, from line %s" % (pages, sl)
    if el:
        return "%s, to line %s" % (pages, el)
    return pages


def resolve(docs, docname, tag, anchor):
    if docname not in docs:
        return None, "unknown document '%s' (main or supply)" % docname
    doc = docs[docname]
    tag = tag.strip()
    if not re.fullmatch(r"\d+\.\d+|X", tag):
        return None, "tag '%s' is not r.c or X" % tag
    cands = [o for o in doc.occ if o["tag"] == tag]
    anchor = anchor.strip()
    if not anchor:
        return None, "empty anchor"
    first = anchor.split()[0]
    if re.fullmatch(r"[A-Za-z]+:\S+", first) and any(m.group(1) == first for m in LABEL_RE.finditer(doc.s)):
        scope, err = doc.label_scope(first)
        if err:
            return None, err
        cands = [o for o in cands if scope[0] <= o["pos"] < scope[1]]
        want = words(anchor[len(first):])
    else:
        want = words(anchor)
        if not want:
            return None, "the anchor has no words"
    if want:
        cands = [o for o in cands if o["words"][:len(want)] == want]
    if not cands:
        return None, "no occurrence of tag %s in %s matches the anchor" % (tag, docname)
    if len(cands) > 1:
        return None, "ambiguous: %d occurrences of tag %s in %s match (source lines %s)" % (
            len(cands), tag, docname, ", ".join(str(doc.line(o["pos"])) for o in cands))
    o = cands[0]
    if o["row"] is None:
        return None, "tag %s of %s cannot be matched to the TSV (counts differ)" % (tag, docname)
    return o, None


def code_part(line):
    m = re.search(r"(?<!\\)%", line)
    return line if m is None else line[:m.start()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("responses", nargs="*")
    ap.add_argument("--main", default=str(ARTICLE / "main.tex"))
    ap.add_argument("--supply", default=str(ARTICLE / "supply.tex"))
    ap.add_argument("--tsv-main")
    ap.add_argument("--tsv-supply")
    ap.add_argument("--pages", nargs=2, type=int, metavar=("N_MAIN", "N_SUPPLY"))
    ap.add_argument("--write-dir")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--doc")
    ap.add_argument("--tag")
    ap.add_argument("--lines", action="store_true",
                    help="old mode: page and line numbers (default: pages only, as the letters cite them)")
    a = ap.parse_args()
    try:
        docs = {"main": Doc("main", Path(a.main)), "supply": Doc("supply", Path(a.supply))}
    except Unsupported as e:
        print("ERROR: source not handled:", e)
        return 2
    problems = []
    for name, tsv in (("main", a.tsv_main), ("supply", a.tsv_supply)):
        if tsv:
            p, notes = link(docs[name], read_tsv(tsv, name))
            problems += p
            for n in notes:
                print(n)
        else:
            for o in docs[name].occ:
                o["row"] = None
    if a.list:
        for name, doc in docs.items():
            if a.doc and a.doc != name:
                continue
            for o in doc.occ:
                if a.tag and a.tag != o["tag"]:
                    continue
                where = place(o["row"], a.lines) if o["row"] else "-"
                print("%s\t%s\t#%d\t%s\tsource line %d\t%s\t%s" % (name, o["tag"], o["ordinal"], o["kind"],
                      doc.line(o["pos"]), where, " ".join(o["words"][:10])))
        for p in problems:
            print("PROBLEM:", p)
        return 1 if problems else 0
    if not a.responses:
        ap.error("give one or more response files, or --list")
    if not (a.tsv_main and a.tsv_supply):
        ap.error("--tsv-main and --tsv-supply are required to fill")
    for p in problems:
        print("PROBLEM:", p)
    failures, filled, legacy = 0, 0, 0
    pagecount = dict(zip(("main", "supply"), a.pages)) if a.pages else {}
    outputs = {}
    for rf in a.responses:
        rpath = Path(rf)
        lines = rpath.read_text(encoding="utf-8").split("\n")
        new = []
        for n, line in enumerate(lines, 1):
            code = code_part(line)
            legacy += len(LEGACY_RE.findall(code))

            def key_sub(m, n=n):
                nonlocal failures, filled
                o, err = resolve(docs, m.group(1).strip(), m.group(2), m.group(3))
                if err:
                    failures += 1
                    print("FAIL %s:%d\t%s %s {%s}\t%s" % (rpath.name, n, m.group(1), m.group(2), m.group(3), err))
                    return m.group(0)
                text = place(o["row"], a.lines)
                filled += 1
                print("%s:%d\t%s %s {%s}\t%s" % (rpath.name, n, m.group(1), m.group(2), m.group(3), text))
                return text

            def pages_sub(m, n=n):
                nonlocal failures, filled
                d = m.group(1).strip()
                if d not in pagecount:
                    failures += 1
                    print("FAIL %s:%d\t\\pagecount{%s}\tno page count given (--pages N_MAIN N_SUPPLY)"
                          % (rpath.name, n, d))
                    return m.group(0)
                filled += 1
                print("%s:%d\t\\pagecount{%s}\t%d" % (rpath.name, n, d, pagecount[d]))
                return str(pagecount[d])

            done = PAGES_RE.sub(pages_sub, KEY_RE.sub(key_sub, code))
            new.append(done + line[len(code):])
        outputs[rpath] = "\n".join(new)
    print("filled %d marker(s); failed %d; legacy \\loc markers left %d" % (filled, failures, legacy))
    if a.write_dir:
        out = Path(a.write_dir).resolve()
        if any(out == Path(r).resolve().parent for r in a.responses):
            print("ERROR: --write-dir must not be the folder of a response file")
            return 1
        out.mkdir(parents=True, exist_ok=True)
        for rpath, text in outputs.items():
            (out / rpath.name).write_text(text, encoding="utf-8", newline="")
        print("wrote %d filled cop%s to %s" % (len(outputs), "y" if len(outputs) == 1 else "ies", out))
    return 1 if failures or problems else 0


if __name__ == "__main__":
    sys.exit(main())
