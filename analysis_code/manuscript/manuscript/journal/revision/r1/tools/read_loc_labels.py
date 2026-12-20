"""Read the location labels of loc_export_prefix.tex from a LaTeX .aux file and write them as a TSV.

Usage: python -I -B read_loc_labels.py <file.aux> <out.tsv>

This is the label-number-only reader. It keeps ONLY lines of the exact form
    \\newlabel{rloc:<doc>:<tag>:<index>:<s|e>}{{<position>}{<page>}}   (a change start or end)
    \\newlabel{rloc:<doc>:line:<n>}{{<position>}{<page>}}               (baseline of printed line <n>)
and never prints or stores any other .aux content; it prints counts only. A change gets the line number
whose baseline has the same position on the same page; a change outside numbered lines gets a page only.
The TSV has one row per tag occurrence, sorted by document and index:
    document  tag  index  start_page  start_line  end_page  end_line
(an empty line field means page only; a tag without a wrapper is a point, so its end equals its start).
Standard library only. Exit codes: 0 written; 1 a malformed or duplicate rloc label (nothing written).
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

PREFIX = "\\newlabel{rloc:"
LABEL = re.compile(r"\\newlabel\{rloc:([A-Za-z0-9_\-]+):([^:{}]+):(\d+)(?::([se]))?\}\{\{(-?\d+)\}\{(\d+)\}\}\s*")
TAG = re.compile(r"(\d+\.\d+|X)")


def fail(msg):
    print("ERROR:", msg)
    sys.exit(1)


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    aux, out = Path(sys.argv[1]), Path(sys.argv[2])
    if aux.suffix.lower() != ".aux":
        fail("the first argument must be an .aux file")
    lines_at = {}                      # (doc, page, position) -> printed line number
    marks = {}                         # (doc, tag, index, s|e) -> (page, position)
    with aux.open(encoding="latin-1") as f:
        for number, raw in enumerate(f, 1):
            if not raw.startswith(PREFIX):
                continue               # any other .aux content is skipped unread
            m = LABEL.fullmatch(raw.rstrip("\r\n"))
            if not m:
                fail("malformed rloc label on .aux line %d" % number)
            doc, mid, idx, end, pos, page = m.groups()
            pos, page, idx = int(pos), int(page), int(idx)
            if mid == "line":
                if end is not None:
                    fail("malformed line record on .aux line %d" % number)
                key = (doc, page, pos)
                if key in lines_at and lines_at[key] != idx:
                    fail("two line numbers share one baseline (.aux line %d)" % number)
                lines_at[key] = idx
            else:
                if end is None or not TAG.fullmatch(mid):
                    fail("malformed tag label on .aux line %d" % number)
                key = (doc, mid, idx, end)
                if key in marks:
                    fail("duplicate tag label on .aux line %d" % number)
                marks[key] = (page, pos)
    occurrences = defaultdict(dict)
    for (doc, tag, idx, end), value in marks.items():
        occurrences[(doc, tag, idx)][end] = value
    rows, counts = [], defaultdict(int)
    for (doc, tag, idx), ends in sorted(occurrences.items(), key=lambda kv: (kv[0][0], kv[0][2])):
        if "s" not in ends:
            fail("tag %s index %d of %s has an end but no start" % (tag, idx, doc))
        start = ends["s"]
        stop = ends.get("e", start)
        sline = lines_at.get((doc, start[0], start[1]))
        eline = lines_at.get((doc, stop[0], stop[1]))
        counts["points" if "e" not in ends else "ranges"] += 1
        counts["both lines" if sline and eline else "page only" if not sline and not eline else "one line"] += 1
        rows.append((doc, tag, str(idx), str(start[0]), "" if sline is None else str(sline),
                     str(stop[0]), "" if eline is None else str(eline)))
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write("document\ttag\tindex\tstart_page\tstart_line\tend_page\tend_line\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    docs = sorted({r[0] for r in rows})
    print("documents %s; tag occurrences %d (ranges %d, points %d); with start and end lines %d, "
          "with one line %d, page only %d; line records %d; written %s"
          % (",".join(docs) or "-", len(rows), counts["ranges"], counts["points"], counts["both lines"],
             counts["one line"], counts["page only"], len(lines_at), out.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
