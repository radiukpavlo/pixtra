"""The bundle freeze of make_submission_bundle.py (bundle_freeze.py): supplement numbers frozen by label (F-5 option
(b) widened by F-3) and the results pipeline's files copied by hash (B-2, B-3). Synthetic fixture only: no LaTeX run,
no real build folder, no real .aux."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "manuscript/journal/scripts"
sys.path.insert(0, str(SCRIPTS))
import bundle_freeze as BF
import make_submission_bundle as MSB

ABS = "__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/SYNTHETIC/rp_out/20000101T000000Z_SYNTH"
MAIN = (
    "\\documentclass{article}\n"
    "% Supplement table numbers by label\n"
    "\\usepackage{xr-hyper}\n"
    "\\externaldocument[S-]{supply}\n"
    "\\graphicspath{{figures/}}\n"
    "\\newcommand{\\rpout}{" + ABS + "}\n"
    "\\InputIfFileExists{\\rpout/results_values.tex}{}{}\n"
    "\\begin{document}\n"
    "See Table~\\ref{S-tab:a} and Figure~\\ref{S-fig:b}; Table~\\ref{S-tab:a} again.\n"
    "\\includegraphics[width=\\linewidth]{\\rpout/figures/f1.pdf}\n"
    "\\end{document}\n"
)
SUPPLY = (
    "\\documentclass{article}\n"
    "\\newcommand{\\rpout}{" + ABS + "}\n"
    "\\InputIfFileExists{\\rpout/results_values.tex}{}{}\n"
    "\\begin{document}\n"
    "\\input{\\rpout/tables/t1.tex}\n"
    "\\end{document}\n"
)
AUX = (
    "\\relax\n"
    "\\newlabel{tab:a}{{S1}{3}{SYNTHETIC caption}{table.caption.1}{}}\n"
    "\\newlabel{tab:a@cref}{{[table][1][]S1}{[1][3][]3}}\n"
    "\\newlabel{fig:b}{{S2}{4}{}{figure.caption.2}{}}\n"
    "\\newlabel{tab:other}{{S3}{5}{}{table.caption.3}{}}\n"
)
RP = {"results_values.tex": b"% SYNTHETIC values\n", "tables/t1.tex": b"% SYNTHETIC table\n",
      "figures/f1.pdf": b"%PDF-SYNTHETIC\n"}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make(tmp: Path, main: str = MAIN, supply: str = SUPPLY, labels: dict | None = None,
         files: dict[str, str] | None = None) -> tuple[Path, Path, str]:
    """(article dir, rp folder, assets.json sha256) of a synthetic bundle input."""
    art, rp = tmp / "article", tmp / "rp_build"
    (art / "Definitions").mkdir(parents=True)
    (art / "Definitions" / "SYNTHETIC.cls").write_bytes(b"% SYNTHETIC\n")
    (art / "references.bib").write_bytes(b"% SYNTHETIC\n")
    (art / "main.tex").write_bytes(main.encode("utf-8"))
    (art / "supply.tex").write_bytes(supply.encode("utf-8"))
    frozen = {"schema": BF.FROZEN_SCHEMA, "supply_tex_sha256": sha(supply.encode("utf-8")),
              "labels": {"tab:a": "S1", "fig:b": "S2"} if labels is None else labels}
    (art / BF.FROZEN_FILE).write_text(json.dumps(frozen), encoding="ascii")
    for name, data in RP.items():
        (rp / name).parent.mkdir(parents=True, exist_ok=True)
        (rp / name).write_bytes(data)
    assets = {"schema": "results_pipeline.assets/1", "format": {"SYNTHETIC": True},
              "files": {n: sha(d) for n, d in RP.items()} if files is None else files}
    raw = json.dumps(assets).encode("ascii")
    (rp / "assets.json").write_bytes(raw)
    return art, rp, sha(raw)


# ------------------------------------------------------------------------------------------------ the filter
def test_aux_numbers_keeps_the_label_and_the_number_only() -> None:
    got = BF.aux_numbers(AUX)
    assert got == {"tab:a": "S1", "tab:a@cref": "[table][1][]S1", "fig:b": "S2", "tab:other": "S3"}
    assert all("caption" not in v for v in got.values())


def test_s_labels_come_from_main() -> None:
    assert BF.s_labels(MAIN) == ["fig:b", "tab:a"]
    assert BF.rp_files(MAIN, SUPPLY) == ["figures/f1.pdf", "results_values.tex", "tables/t1.tex"]


def test_freeze_and_numbers_check() -> None:
    doc = BF.frozen_doc(BF.s_labels(MAIN), BF.aux_numbers(AUX), SUPPLY.encode("utf-8"))
    assert doc["labels"] == {"fig:b": "S2", "tab:a": "S1"}           # only main's labels
    assert BF.check_numbers(AUX, doc) == []
    assert BF.check_numbers(AUX.replace("{{S2}", "{{S4}"), doc) == [
        "frozen_s_labels: label fig:b has another number in the bundle's supply build"]
    without_b = "".join(ln for ln in AUX.splitlines(keepends=True) if not ln.startswith("\\newlabel{fig:b}"))
    assert BF.check_numbers(without_b, doc) == [                     # R2 NIT-3: a missing label is named MISSING
        "frozen_s_labels: label fig:b is MISSING from the bundle's supply build"]
    with pytest.raises(BF.FreezeError, match="no number for 1 referenced label"):
        BF.frozen_doc(["tab:a", "tab:absent"], BF.aux_numbers(AUX), b"")


# ------------------------------------------------------------------------------------------------ assemble
def test_assemble_copies_by_hash_and_freezes_the_numbers(tmp_path: Path) -> None:
    art, rp, asha = make(tmp_path)
    dest, copied = MSB.assemble(art, "B", rp, asha, out=tmp_path / "out")
    assert [n for n, _ in copied] == sorted(RP) and all(s == sha(RP[n]) for n, s in copied)
    for name, data in RP.items():
        assert (dest / BF.RP_DIR / name).read_bytes() == data
    main = (dest / "main.tex").read_text(encoding="utf-8")
    assert "Table~S1 and Figure~S2; Table~S1 again." in main
    assert "xr-hyper" not in main and "externaldocument" not in main and "{S-" not in main
    for doc in ("main", "supply"):
        text = (dest / f"{doc}.tex").read_text(encoding="utf-8")
        assert text.count("\\newcommand{\\rpout}{rp}") == 1 and ABS not in text
    assert not (dest / BF.FROZEN_FILE).exists()                       # a build input, not in the bundle
    assert (art / "main.tex").read_text(encoding="utf-8") == MAIN     # the source is never changed


def test_assemble_without_freeze_keeps_the_references(tmp_path: Path) -> None:
    art, rp, asha = make(tmp_path)
    dest, _ = MSB.assemble(art, "B", rp, asha, freeze=False, out=tmp_path / "out")
    assert "\\ref{S-tab:a}" in (dest / "main.tex").read_text(encoding="utf-8")


def test_included_figures_skips_the_rp_figures(tmp_path: Path) -> None:
    assert MSB.included_figures(MAIN, tmp_path) == []


REFUSALS = {
    "assets_sha": (lambda t: make(t)[:2] + ("0" * 64,), "assets.json differs from the named SHA-256"),
    "not_in_assets": (lambda t: make(t, files={"results_values.tex": sha(RP["results_values.tex"])}),
                      "rp file figures/f1.pdf is not in the rp folder's assets.json"),
    "copy_hash": (lambda t: make(t, files={n: "1" * 64 for n in RP}), "the copy's SHA-256 differs from assets.json"),
    "label_missing": (lambda t: make(t, labels={"tab:a": "S1"}), "label fig:b is referenced by main.tex but not frozen"),
    "label_extra": (lambda t: make(t, labels={"tab:a": "S1", "fig:b": "S2", "tab:x": "S9"}),
                    "label tab:x is frozen but not referenced by main.tex"),
    "pageref": (lambda t: make(t, main=MAIN.replace("again.", "again, p.~\\pageref{S-tab:a}.")),
                "1 S- argument(s) remain"),
    "ref_star": (lambda t: make(t, main=MAIN.replace("again.", "again, \\ref*{S-tab:a}.")), "1 S- argument(s) remain"),
    "hyperref": (lambda t: make(t, main=MAIN.replace("again.", "again, \\hyperref[S-tab:a]{this table}.")),
                 "1 S- argument(s) remain"),
    "no_xr": (lambda t: make(t, main=MAIN.replace("\\usepackage{xr-hyper}\n", "")), "exactly one xr-hyper line"),
    "two_rpout": (lambda t: make(t, supply=SUPPLY.replace("\\begin{document}",
                                                          "\\newcommand{\\rpout}{x}\n\\begin{document}")),
                  "supply.tex: expected exactly one \\rpout definition, found 2"),
    "zero_rpout": (lambda t: make(t, supply=SUPPLY.replace("\\newcommand{\\rpout}{" + ABS + "}\n", "")),   # NIT-3
                   "supply.tex: expected exactly one \\rpout definition, found 0"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_refusals(tmp_path: Path, case: str) -> None:
    build, match = REFUSALS[case]
    art, rp, asha = build(tmp_path)
    with pytest.raises(BF.FreezeError) as e:
        MSB.assemble(art, "B", rp, asha, out=tmp_path / "out")
    assert match in str(e.value)
    assert "SYNTHETIC" not in str(e.value)                            # names and checks only, never file content


def test_supply_changed_after_the_freeze(tmp_path: Path) -> None:
    art, rp, asha = make(tmp_path)
    (art / "supply.tex").write_bytes((SUPPLY + "% edited\n").encode("utf-8"))
    with pytest.raises(BF.FreezeError, match="supply.tex differs from the one the labels were frozen from"):
        MSB.assemble(art, "B", rp, asha, out=tmp_path / "out")


# R2 NIT-1 (Claude main 220919Z): copy_rp refuses, by name and before any path is built, one name of each kind
RP_NAMES = {"absolute": ("/tables/t1.tex", "is absolute"), "drive": ("__PIXTRA_DRIVE_ROOT_82179DA17054__/tables/t1.tex", "holds a drive letter"),
            "drive_relative": ("C:tables/t1.tex", "holds a drive letter"),
            "backslash": ("tables\\t1.tex", "holds a backslash"), "dotdot": ("tables/../t1.tex", "has a '..' part"),
            "dotdot_first": ("../t1.tex", "has a '..' part")}


@pytest.mark.parametrize("case", sorted(RP_NAMES))
def test_copy_rp_refuses_unsafe_names(tmp_path: Path, case: str) -> None:
    _, rp, asha = make(tmp_path)
    name, why = RP_NAMES[case]
    dest = tmp_path / "dest"
    with pytest.raises(BF.FreezeError) as e:
        BF.copy_rp(rp, asha, ["results_values.tex", name], dest)
    assert str(e.value) == f"rp name {name} {why}"
    assert not dest.exists()                                          # refused before anything is copied
    assert BF.rp_name_problem("tables/t1.tex") is None


def test_freeze_labels_refuses_to_replace_a_frozen_store(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    art, rp, asha = make(tmp_path)                                   # R2 NIT-3: the store make() writes is frozen
    before = (art / BF.FROZEN_FILE).read_bytes()
    with pytest.raises(SystemExit) as e:
        MSB.freeze_labels(art, "B", rp, asha)
    assert e.value.code == 1
    assert "is already frozen; it is never replaced" in capsys.readouterr().out
    assert (art / BF.FROZEN_FILE).read_bytes() == before
    assert not (MSB.OUT / "B_freeze").exists()                       # refused before any bundle copy


@pytest.mark.parametrize(("doc", "match"), [(None, "is missing"), ({"schema": "x"}, "not a cxr.frozen_s_labels/1"),
                                            ("unfrozen", "is not frozen yet")])
def test_frozen_store_refusals(tmp_path: Path, doc: object, match: str) -> None:
    art, rp, asha = make(tmp_path)
    path = art / BF.FROZEN_FILE
    if doc is None:
        path.unlink()
    elif doc == "unfrozen":                                          # the committed placeholder before the freeze
        path.write_text(json.dumps({"schema": BF.FROZEN_SCHEMA, "supply_tex_sha256": "0" * 64, "labels": None}),
                        encoding="ascii")
    else:
        path.write_text(json.dumps(doc), encoding="ascii")
    with pytest.raises(BF.FreezeError, match=match):
        MSB.assemble(art, "B", rp, asha, out=tmp_path / "out")
