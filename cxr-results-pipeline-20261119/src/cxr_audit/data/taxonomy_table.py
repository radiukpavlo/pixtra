"""Decode captured public-paper table structure, never authenticate a release.

Row spans carry category membership; neither co-occurrence nor medical knowledge
may supply a missing cell. Counts are publication metadata, not study results.
"""
from __future__ import annotations

from html.parser import HTMLParser

FORMAT = "arxiv_2411.05085v2_table_A1_html"


class TaxonomyTableError(ValueError):
    """The captured table cannot be decoded without guessing membership."""


def _require(ok, message):
    if not ok:
        raise TaxonomyTableError(message)


class _Table(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.rows = []
        self.row = None
        self.cell = None
        self.text = []
        self.tables = 0

    def handle_starttag(self, tag, attrs):
        _require(tag in {"figure", "figcaption", "table", "thead", "tbody", "tr", "td", "th", "span"},
                 "Unsupported taxonomy markup")
        _require(len(dict(attrs)) == len(attrs), "Repeated taxonomy markup attribute")
        attrs = dict(attrs)
        if tag == "table":
            _require(self.tables == 0 and attrs.get("id") == "A1.T1.4", "Wrong or repeated taxonomy table")
            self.tables += 1
        if tag == "tr":
            _require(self.row is None and "table" in self.stack and self.stack[-1] in {"thead", "tbody"},
                     "Malformed taxonomy row")
            self.row = []
        if tag in {"td", "th"}:
            _require(self.row is not None and self.cell is None and self.stack[-1] == "tr",
                     "Malformed taxonomy cell")
            span = attrs.get("rowspan", "1")
            _require(span.isascii() and span.isdigit() and 1 <= int(span) <= 1000
                     and attrs.get("colspan", "1") == "1", "Unsupported taxonomy span")
            self.cell = (tag, int(span))
            self.text = []
        self.stack.append(tag)

    def handle_endtag(self, tag):
        _require(self.stack and self.stack.pop() == tag, "Unbalanced taxonomy markup")
        if tag in {"td", "th"}:
            value = "".join(self.text).strip()
            _require(value and not any(c in value for c in "\r\n\t"), "Empty or multiline taxonomy cell")
            self.row.append((*self.cell, value))
            self.cell = None
        if tag == "tr":
            self.rows.append(self.row)
            self.row = None

    def handle_data(self, data):
        if self.cell is not None:
            self.text.append(data)
        elif self.tables and data.strip():
            raise TaxonomyTableError("Text outside taxonomy cells")

    def handle_decl(self, decl):
        raise TaxonomyTableError("Taxonomy declarations are unsupported")


def parse_category_table(raw: bytes) -> dict[str, list[str]]:
    """Return every exact table membership, retaining overlaps across categories.

    This parses only the named HTML table fragment. A matching declared mapping
    proves consistency with these captured bytes, never original-release truth,
    scientific interpretation, annotation authenticity or final-head acceptance.
    Negative/N/A is retained literally; it is never converted to Normal/absence.
    """
    _require(isinstance(raw, bytes), "Taxonomy needs captured bytes")
    parser = _Table()
    try:
        parser.feed(raw.decode("utf-8"))
        parser.close()
    except (UnicodeError, ValueError, TypeError) as exc:
        raise TaxonomyTableError("Taxonomy fragment is undecodable") from exc
    _require(not parser.stack and parser.tables == 1 and len(parser.rows) > 1, "Incomplete taxonomy table")
    header, *rows = parser.rows
    _require(header == [("th", 1, x) for x in ("Group label", "Finding label", "Image count", "Boxes count")],
             "Unknown taxonomy columns")
    mapping = {}
    group, remaining = None, 0
    for row in rows:
        _require(all(cell[0] == "td" for cell in row), "Unexpected taxonomy header")
        if remaining:
            _require(len(row) == 3, "Taxonomy group span overlaps another category")
            remaining -= 1
        else:
            _require(len(row) == 4, "Taxonomy category is missing")
            _, span, group = row[0]
            _require(group not in mapping, "Taxonomy category repeats")
            mapping[group] = []
            remaining = span - 1
            row = row[1:]
        _require(all(cell[1] == 1 for cell in row), "Taxonomy span appears outside category column")
        finding, images, boxes = [cell[2] for cell in row]
        _require(all(x.isascii() and x.isdigit() for x in (images, boxes)), "Malformed taxonomy counts")
        _require(finding not in mapping[group], "Taxonomy finding repeats within its category")
        mapping[group].append(finding)
    _require(remaining == 0, "Taxonomy group span is truncated")
    return mapping
