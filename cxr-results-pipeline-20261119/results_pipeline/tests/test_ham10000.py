"""Package P (Claude main 200032Z section 2 and 200540Z; plan 200458Z): the ISIC ham10000 reader, its 18 isic-ham-*
slots, the table supp_isic_ham10000 (V-full and V-compact) and the release_rule roles. Synthetic inputs only
(fixtures.ham_release_files, in the producer's form at 1ff3e7a)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from results_pipeline import additions as AD
from results_pipeline import supp_tables as ST
from results_pipeline.build import build
from results_pipeline.common import (
    CELLS,
    ISIC,
    POST_HOC_LABEL,
    PRIMARY_CELL,
    RefuseError,
)
from results_pipeline.fmt import load_format
from results_pipeline.ledger import NE, OK, Ledger
from results_pipeline.manuscript_slots import TABLE_SLOTS
from results_pipeline.release import load_release
from results_pipeline.tests import fixtures as FX
from results_pipeline.tests import test_additions as TA

D = "results/external_ham10000/"
RES, AUD, REC = (
    D + "HAM_RESULTS.json",
    D + "DHASH_AUDIT_SUMMARY.json",
    D + "HAM_RECEIPT.json",
)
# The C4 key sets of the ISIC lane's isic/scripts/ham_results_check.py at 1ff3e7a (EXPECTED_RESULTS_KEYS and
# EXPECTED_AUDIT_KEYS): the count and the sha256 of the sorted, LF-joined paths, computed once from that script in a
# scratch copy of `git archive 1ff3e7a isic` (Package P compile return). The fixture must have exactly these keys.
PRODUCER_KEYS = {
    RES: (3193, "43c459814ef0dadfb730a63ac23756051ee860aacaee9f193ec39065d3b444ec"),
    AUD: (46, "52a8bbb7d9fee106ba5b693591c90d2236ad836daadd8e2499d2563371c648a8"),
}
_DIGITS = re.compile(r"\d+")


def key_paths(obj: Any, prefix: str = "") -> set[str]:
    """ham10000.key_paths (l.507-518 at 1ff3e7a): '/'-joined keys, list items '[]', digit runs '#'."""
    out: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}/{_DIGITS.sub('#', str(k))}"
            out.add(p)
            out |= key_paths(v, p)
    elif isinstance(obj, list):
        for v in obj:
            out |= key_paths(v, prefix + "[]")
    return out


def edited(
    audit: Callable[[dict], None] | None = None,
    results: Callable[[dict], None] | None = None,
    receipt: Callable[[dict], None] | None = None,
    bind_audit: bool = True,
) -> dict[str, Any]:
    """The release files with an edit applied and every binding renewed (the audit sha in the results unless
    ``bind_audit`` is False, both output shas in the receipt)."""
    files = FX.ham_release_files()
    a, r = json.loads(files[AUD]), json.loads(files[RES])
    if audit:
        audit(a)
    files[AUD] = FX.dumps(a)
    if bind_audit:
        r["audit_summary_sha256"] = FX.sha(files[AUD])
    if results:
        results(r)
    files[RES] = FX.dumps(r)
    files[REC]["outputs"] = {
        "DHASH_AUDIT_SUMMARY.json": FX.sha(files[AUD]),
        "HAM_RESULTS.json": FX.sha(files[RES]),
    }
    if receipt:
        receipt(files[REC])
    return files


def ham(
    tmp: Path, files: dict[str, Any] | None = None, rule: str | None = None
) -> Path:
    return FX.ham_release(tmp / "ham", files, release_rule=rule)


# ---------------------------------------------------------------------------------------------- fixture and reader
def test_fixture_key_sets_equal_the_producer_c4_sets() -> None:
    files = FX.ham_release_files()
    for name, (n, digest) in PRODUCER_KEYS.items():
        keys = key_paths(json.loads(files[name]))
        assert len(keys) == n
        assert (
            hashlib.sha256("\n".join(sorted(keys)).encode("ascii")).hexdigest()
            == digest
        )


def test_release_is_accepted(tmp_path: Path) -> None:
    rel = load_release(ham(tmp_path), allow_synthetic=True)
    assert rel.point == "ham10000" and sorted(rel.files) == sorted((AUD, RES, REC))


@pytest.fixture(scope="module")
def ham_build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("ham_build")
    cfg = tmp / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    out = tmp / "out"
    assert (
        ST.HAM_SPLIT_ROWS is True
    )  # the committed variant is V-full (Claude main 200540Z)
    build(
        [FX.isic_release(tmp / "s1"), FX.ham_release(tmp / "ham")],
        out,
        allow_synthetic=True,
        isic_config=cfg,
    )
    return out


def _status(out: Path) -> dict[str, list[str]]:
    rows = (out / "slot_status.tsv").read_text(encoding="ascii").splitlines()[1:]
    return {r.split("\t")[0]: r.split("\t") for r in rows}


def test_the_18_slots_fill_and_gap_exact_is_ne(ham_build: Path) -> None:
    st = {k: v for k, v in _status(ham_build).items() if k.startswith("isic-ham-")}
    assert len(st) == 18
    ne = {f"isic-ham-mass-lesion-exact-{c}" for c in CELLS if c.endswith("_gap")}
    assert {k for k, v in st.items() if v[1] == NE} == ne
    assert all(v[1] == OK for k, v in st.items() if k not in ne)
    assert st["isic-ham-links"][2] == "8" and st["isic-ham-n-nonlinked"][2] == "40"


def test_slot_pointers_are_the_reviewed_ones() -> None:
    res, aud = (
        AD._src(ISIC, "ham10000", "HAM_RESULTS.json"),
        AD._src(ISIC, "ham10000", "DHASH_AUDIT_SUMMARY.json"),
    )
    assert AD.ham_value("isic-ham-links").refs[0].src == aud
    assert (
        AD.ham_value("isic-ham-n-nonlinked").refs[0].ptr
        == "/subset_n_images/non_linked"
    )
    assert (
        AD.ham_value("isic-ham-auroc-mel-full-rn50_gap").refs[0].ptr
        == "/cells/rn50_gap/subsets/full/classification/full/Y_melanoma/auroc"
    )
    s = AD.ham_value("isic-ham-mass-lesion-exact-cnxt_grid")
    assert (
        s.refs[0].src == res
        and s.refs[0].ptr
        == "/cells/cnxt_grid/subsets/non_linked/localisation/exact_grid/"
        "lesion/mass_share"
        and s.ne_at[0].ptr
        == "/cells/cnxt_grid/subsets/non_linked/localisation/exact_grid"
    )
    assert AD.ham_value("isic-ham-auroc-mel-cnxt_grid4") is None


# ---------------------------------------------------------------------------------------------- the table
def _body(path: Path) -> list[str]:
    return [
        ln
        for ln in FX.table_tex(path).splitlines()
        if ln.endswith(r" \\")
        and not ln.startswith(r"\textbf")
        and not ln.startswith(r"\label")
        and not ln.startswith("Cell &")
    ]


def test_table_v_full(ham_build: Path) -> None:
    path = ham_build / "tables" / "supp_isic_ham10000.tex"
    tex = FX.table_tex(path)
    assert r"\begin{longtable}" in tex and tex.count(r"}p{\dimexpr") == 4
    assert (
        re.search(r"\\caption\{" + re.escape(POST_HOC_LABEL), tex)
        and "CC BY-NC 4.0" in tex
    )
    assert r"\label{tab:supp_isic_ham10000}" in tex
    body = _body(path)
    assert len(body) == 17 and all(ln.count(" & ") == 3 for ln in body)
    assert not any("MISSING" in ln for ln in body)
    cells = [ln.split(" & ")[0] for ln in body[7:]]
    assert (
        cells[0].startswith(r"cnxt\_grid (primary)")
        and sum("(primary)" in c for c in cells) == 3
    )
    assert [c.split(" ")[0] for c in cells] == [r"cnxt\_grid"] * 3 + [
        r"cnxt\_gap"
    ] * 2 + [r"rn50\_grid"] * 3 + [r"rn50\_gap"] * 2  # no exact-grid row in a GAP cell
    links = [ln.split(" & ") for ln in body[3:7]]
    assert all(
        r[2] == ST.NO_OVERALL for r in links
    )  # the by-design "--": the links' non-linked column only
    assert sum(ln.count(f" & {ST.NO_OVERALL}") for ln in body) == 4
    val = next(r for r in links if "validation" in r[1])
    assert (
        val[-1].removesuffix(r" \\").strip() == "0"
    )  # condition 3: a 0 count prints as a number


def test_table_v_compact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ST, "HAM_SPLIT_ROWS", False)
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    build(
        [FX.isic_release(tmp_path / "s1"), ham(tmp_path)],
        tmp_path / "out",
        allow_synthetic=True,
        isic_config=cfg,
    )
    body = _body(tmp_path / "out" / "tables" / "supp_isic_ham10000.tex")
    assert len(body) == 14 and sum(ln.count(f" & {ST.NO_OVERALL}") for ln in body) == 1


def test_table_is_gated_and_registered(tmp_path: Path) -> None:
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    build(
        [FX.isic_release(tmp_path / "s1")],
        tmp_path / "out",
        allow_synthetic=True,
        isic_config=cfg,
    )
    assert not (tmp_path / "out" / "tables" / "supp_isic_ham10000.tex").exists()
    assert ST.isic_ham10000(Ledger({}, {}, load_format(None))) is None
    assert TABLE_SLOTS["supp_isic_ham10000"].startswith("gated:")


def test_table_declared_not_run(tmp_path: Path) -> None:
    rel = TA.release(
        tmp_path / "hd",
        "isic2017",
        "ham10000",
        {D + AD.DECLARATION: TA.declaration("ham10000")},
    )
    cfg = tmp_path / "isic2017.yaml"
    cfg.write_bytes(FX.CONFIG_BYTES)
    build(
        [FX.isic_release(tmp_path / "s1"), rel],
        tmp_path / "out",
        allow_synthetic=True,
        isic_config=cfg,
    )
    body = _body(tmp_path / "out" / "tables" / "supp_isic_ham10000.tex")
    word = load_format(None)["not_run"]
    assert len(body) == 17 and all(word in ln for ln in body)
    st = _status(tmp_path / "out")
    assert all(v[1] == "NOT_RUN" for k, v in st.items() if k.startswith("isic-ham-"))


# ---------------------------------------------------------------------------------------------- refusals by name
def _set(*path: str, value: Any) -> Callable[[dict], None]:
    def f(doc: dict) -> None:
        d = doc
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = value

    return f


def _drop(*path: str) -> Callable[[dict], None]:
    def f(doc: dict) -> None:
        d = doc
        for k in path[:-1]:
            d = d[k]
        del d[path[-1]]

    return f


def _set_cells(s: str, key: str, value: Any) -> Callable[[dict], None]:
    """The same value in all four cells (they agree), so a later check is reached."""

    def f(doc: dict) -> None:
        for c in CELLS:
            doc["cells"][c]["subsets"][s][key] = value

    return f


def _without_results() -> dict[str, Any]:
    files = FX.ham_release_files()
    del files[RES]
    files[REC]["outputs"].pop("HAM_RESULTS.json")
    return files


def _results_not_object() -> dict[str, Any]:
    files = FX.ham_release_files()
    files[RES] = FX.dumps([1])
    files[REC]["outputs"]["HAM_RESULTS.json"] = FX.sha(files[RES])
    return files


REFUSALS: dict[str, tuple[Callable[[], dict[str, Any]], str]] = {
    "receipt_schema": (
        lambda: edited(receipt=_set("schema", value="x")),
        "schema must be 'isic2017.ham10000_receipt/1'",
    ),
    "receipt_point": (
        lambda: edited(receipt=_set("point", value="attribution")),
        "point must be 'ham10000'",
    ),
    "results_required": (_without_results, "HAM_RESULTS.json is required"),
    "results_not_object": (
        _results_not_object,
        "HAM_RESULTS.json: top level is not a JSON object",
    ),
    "results_schema": (
        lambda: edited(results=_set("schema", value="x")),
        "schema must be 'isic2017.ham10000_results/1'",
    ),
    "results_seed": (
        lambda: edited(results=_set("seed", value=2)),
        "seed must be the integer 1",
    ),
    "results_seed_bool": (
        lambda: edited(results=_set("seed", value=True)),
        "seed must be the integer 1",
    ),
    "variant": (
        lambda: edited(results=_set("variant", value="ensemble")),
        "variant must be 'full'",
    ),
    "primary_subset": (
        lambda: edited(results=_set("primary_subset", value="full")),
        "primary_subset must be 'non_linked'",
    ),
    "sensitivity_subset": (
        lambda: edited(results=_set("sensitivity_subset", value="non_linked")),
        "sensitivity_subset must be 'full'",
    ),
    "bootstrap_unit": (
        lambda: edited(results=_set("bootstrap", "unit", value="images")),
        "bootstrap/unit must be 'lesion_id'",
    ),
    "audit_binding": (
        lambda: edited(results=_set("audit_summary_sha256", value="0" * 64)),
        "audit_summary_sha256 does not bind",
    ),
    "audit_schema": (
        lambda: edited(audit=_set("schema", value="x")),
        "schema must be 'isic2017.ham10000_dhash_audit/1'",
    ),
    "links_count": (
        lambda: edited(audit=_set("links_count", value="pairs")),
        "links_count must be 'images'",
    ),
    "n_nonlinked": (
        lambda: edited(audit=_set("n_nonlinked", value=41)),
        "differs from the audit's n_nonlinked",
    ),
    "cells_disagree": (
        lambda: edited(
            results=_set("cells", "rn50_gap", "subsets", "full", "n_mel", value=11)
        ),
        "the four cells disagree on subsets/full/n_mel",
    ),
    "results_pointer": (
        lambda: edited(
            results=_drop(
                "cells",
                "rn50_gap",
                "subsets",
                "full",
                "localisation",
                "exact_grid",
                "status",
            )
        ),
        "missing /cells/rn50_gap/subsets/full/localisation/exact_grid/status",
    ),
    "audit_pointer": (
        lambda: edited(audit=_drop("links_by_split", "test")),
        "missing /links_by_split/test",
    ),
    # NIT-D (review 203945Z): the results point, the audit point, n_images against subset_n_images
    "results_point": (
        lambda: edited(results=_set("point", value="attribution")),
        "HAM_RESULTS.json: point must be 'ham10000'",
    ),
    "audit_point": (
        lambda: edited(audit=_set("point", value="attribution")),
        "DHASH_AUDIT_SUMMARY.json: point must be 'ham10000'",
    ),
    "cells_n_images_vs_subset": (
        lambda: edited(results=_set_cells("full", "n_images", 47)),
        "the four cells disagree on subsets/full/n_images or differ from subset_n_images",
    ),
    # NIT-B: a count that is not an integer is refused by name (no TypeError)
    "count_list": (
        lambda: edited(
            results=_set("cells", "rn50_gap", "subsets", "full", "n_mel", value=[10])
        ),
        "/cells/rn50_gap/subsets/full/n_mel must be an integer count",
    ),
    "count_float": (
        lambda: edited(audit=_set("n_nonlinked", value=40.0)),
        "/n_nonlinked must be an integer count",
    ),
    "count_bool": (
        lambda: edited(results=_set_cells("non_linked", "n_lesions", True)),
        "/cells/cnxt_grid/subsets/non_linked/n_lesions must be an integer count",
    ),
    # NIT-E: the receipt's plan names the reviewed plan; the full-set count equals the audit's n_images
    "receipt_plan": (
        lambda: edited(
            receipt=_set("plan", value="requests/20261121-181816Z (SYNTHETIC)")
        ),
        "HAM_RECEIPT.json: plan must name the reviewed plan",
    ),
    "full_vs_audit_n_images": (
        lambda: edited(audit=_set("n_images", value=49)),
        "subset_n_images/full differs from the audit's n_images",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_release_refusals(tmp_path: Path, case: str) -> None:
    make, match = REFUSALS[case]
    with pytest.raises(RefuseError, match=re.escape(match)):
        load_release(ham(tmp_path, make()), allow_synthetic=True)


# ---------------------------------------------------------------------------------------------- release_rule roles
@pytest.mark.parametrize(
    ("drop", "role"),
    [
        (AD.HAM_PLAN[1], "the plan sha256"),
        (AD.HAM_ADDENDUM[1], "the addendum sha256"),
        (FX.HAM_ROW, "the receipt's amendment_row"),
    ],
)
def test_release_rule_roles(tmp_path: Path, drop: str, role: str) -> None:
    rule = FX.ham_rule().replace(drop, "<omitted>")
    with pytest.raises(RefuseError, match=re.escape(f"missing {role}")) as e:
        load_release(ham(tmp_path, rule=rule), allow_synthetic=True)
    assert rule not in str(e.value)  # the refusal names the role, never the rule


def test_release_rule_roles_only_for_ham10000_and_not_a_declaration(
    tmp_path: Path,
) -> None:
    rel = TA.release(
        tmp_path / "hd",
        "isic2017",
        "ham10000",
        {D + AD.DECLARATION: TA.declaration("ham10000")},
    )
    man = json.loads((rel / "RELEASE.json").read_text(encoding="ascii"))
    man["release_rule"] = (
        "SYNTHETIC declaration release"  # NIT-C: neither sha, so only the exemption lets it load
    )
    (rel / "RELEASE.json").write_bytes(FX.dumps(man))
    assert (
        AD.release_rule_problem(ISIC, "ham10000", man["release_rule"], set())
        is not None
    )
    load_release(rel, allow_synthetic=True)  # a declaration is exempt
    assert AD.release_rule_problem(ISIC, "attribution", "", set()) is None
    assert AD.release_rule_problem(ISIC, "ham10000", "", {D + AD.DECLARATION}) is None
    assert PRIMARY_CELL == "cnxt_grid"
