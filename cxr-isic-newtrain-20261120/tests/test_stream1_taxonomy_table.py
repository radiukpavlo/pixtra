"""Exact table structure and whole-mapping checks; never source authentication."""
import json

import pytest

from cxr_audit.data.head_candidates import HeadCandidateError, _relationship
from cxr_audit.data.taxonomy_table import (
    FORMAT,
    TaxonomyTableError,
    parse_category_table,
)
from cxr_audit.provenance.hashing import sha256_bytes


def fragment():
    return (b'<figure id="A1.T1"><table id="A1.T1.4"><thead><tr>'
            b'<th>Group label</th><th>Finding label</th><th>Image count</th><th>Boxes count</th>'
            b'</tr></thead><tbody><tr><td rowspan="2">Consolidation</td><td>consolidation</td>'
            b'<td>2</td><td>1</td></tr><tr><td>Synthetic retained label</td><td>1</td><td>0</td></tr>'
            b'<tr><td>Other</td><td>consolidation</td><td>1</td><td>1</td></tr>'
            b'<tr><td>Negative</td><td>N/A</td><td>3</td><td>0</td></tr></tbody></table></figure>')


def relationship(raw, source_sha):
    return {"schema": "cxr_audit.s01_category_finding_relationship/2",
            "source_s01_manifest_sha256": source_sha, "taxonomy_source_sha256": sha256_bytes(raw),
            "taxonomy_release": "synthetic table only", "taxonomy_version": "synthetic",
            "taxonomy_format": FORMAT, "category_finding_labels": parse_category_table(raw)}


def test_spans_preserve_every_exact_membership_and_negative_literal():
    assert parse_category_table(fragment()) == {
        "Consolidation": ["consolidation", "Synthetic retained label"],
        "Other": ["consolidation"], "Negative": ["N/A"]}


@pytest.mark.parametrize("before,after", [
    (b'rowspan="2"', b'rowspan="3"'), (b'rowspan="2"', b'rowspan="1"'),
    (b'rowspan="2"', b'rowspan="0"'), (b'rowspan="2"', b'colspan="2"'),
    (b'Synthetic retained label', b'consolidation'), (b'Boxes count', b'Other count'),
    (b'<td>Other</td>', b'<td>Consolidation</td>'), (b'<td>3</td>', b'<td>-3</td>'),
    (b'</table>', b''), (b'A1.T1.4', b'wrong-table'),
    (b'<td>Other</td>', b'<td><script>Other</script></td>'),
])
def test_ambiguous_or_incomplete_table_refuses(before, after):
    with pytest.raises(TaxonomyTableError):
        parse_category_table(fragment().replace(before, after))


@pytest.mark.parametrize("mutation", ["drop_category", "drop_label", "case", "negative_alias", "format"])
def test_v2_declared_mapping_must_equal_every_captured_table_membership(mutation):
    raw = fragment()
    doc = relationship(raw, "a" * 64)
    assert _relationship(json.dumps(doc).encode(), "a" * 64, raw) == doc
    if mutation == "drop_category": del doc["category_finding_labels"]["Other"]
    elif mutation == "drop_label": doc["category_finding_labels"]["Consolidation"].pop()
    elif mutation == "case": doc["category_finding_labels"]["Other"] = ["Consolidation"]
    elif mutation == "negative_alias": doc["category_finding_labels"]["Normal"] = doc["category_finding_labels"].pop("Negative")
    else: doc["taxonomy_format"] = "guessed"
    with pytest.raises(HeadCandidateError):
        _relationship(json.dumps(doc).encode(), "a" * 64, raw)
