"""One build: verified release folders -> manuscript values, supplementary tables, draft figures and provenance.

Outputs (all ASCII, LF; deterministic: identical releases and parameters give byte-identical files):

* ``results_values.tex``: one ``\\resultvalue{<key>}{<text>}`` per slot with a printable status (OK, NE, not run,
  SOURCE NEEDED). MISSING slots are left out, so the manuscript keeps ``[RESULT: <key>]`` (proposal D2 in README).
* ``slot_status.tsv``: every slot with its status, printed text and reason.
* ``missing.txt``: the MISSING and SOURCE_NEEDED slots with their reasons.
* ``not_run.txt``: NOT_RUN cells and the seed 2-3 units without a value (receipts, ops summaries, the ISIC
  sensitivity files), for the
  deviations-table row of the 24 Nov 06:00Z cut-off.
* ``direction_suggestions.txt``: for each contrast slot, higher / lower / not distinguishable from its interval
  (a suggestion for human check only; ``[DIRECTION]`` is written by Manuscript_2).
* ``tables/<name>.tex`` and ``.md``; ``figures/<name>.svg`` and ``.pdf``.
* ``number_provenance.json`` and ``.csv``: every printed cell with its source file, pointer, raw value, file SHA-256.
* ``assets.json``: every written file with its SHA-256, the releases (manifest hashes), the format table and the
  parameters.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import (
    __version__,
    additions,
    eligible_cxr,
    rulebook_card,
    seeds_isic,
    slots_cxr,
    slots_isic,
    supp_tables,
)
from . import figures as FG
from .common import (
    CELLS,
    CXR,
    ISIC,
    ISIC_VARIANTS,
    SYNTHETIC_BANNER,
    RefuseError,
    resolve,
    sha256_bytes,
    write_text,
)
from .fmt import load_format
from .ledger import MISSING, NE, NOT_RUN, OK, SOURCE_NEEDED, Ledger, Resolved
from .release import Release, _is_link, check_bindings, load_release

# D5 (integrator 140900Z): the primary reported ISIC classifier per cell is ``full`` (plan section 11 l.507 and
# config isic/configs/isic2017.yaml l.115 ``primary_classifier: full``, both at 2ed2d89); the other three variants
# appear only in the supplementary variants table.
ISIC_PRIMARY_VARIANT = "full"
ISIC_RECEIPT = "results/train_analysis/ANALYZE_TRAIN_RECEIPT.json"

CONTRAST_PREFIXES = ("diffgeom-", "diffAUROC-", "isic-diffrho-", "isic-mass-lesion-diff-", "isic-rand-mass-")


def combine(releases: list[Release]) -> tuple[dict[str, Any], dict[str, str], list[int]]:
    """The union of the releases, refused on mixed synthetic status, a repeated point, a shared path with other bytes,
    or a hash binding broken across releases (build and, review M4, ``verify``)."""
    if len({r.synthetic for r in releases}) > 1:
        raise RefuseError("synthetic and real releases cannot be combined")
    docs: dict[str, Any] = {}
    shas: dict[str, str] = {}
    by_study: dict[str, dict] = {}
    seen_points: set[tuple] = set()
    for r in releases:
        key = (r.study, r.point, r.seed)
        if key in seen_points:
            raise RefuseError(f"two releases for {r.study} {r.point} seed {r.seed}")
        seen_points.add(key)
        prefix = "cxr" if r.study == CXR else f"isic{r.seed}"
        group = by_study.setdefault(prefix, {})
        for rp, f in r.files.items():
            if rp in group and group[rp].sha256 != f.sha256:
                raise RefuseError(f"{prefix}:{rp} differs between two releases")
            group[rp] = f
            docs[f"{prefix}:{rp}"] = f.data
            shas[f"{prefix}:{rp}"] = f.sha256
    for prefix, files in by_study.items():
        check_bindings(CXR if prefix == "cxr" else ISIC, files)
    seeds = sorted(r.seed for r in releases if r.study == ISIC and r.seed is not None)
    return docs, shas, seeds


def _isic_seed_not_run(docs: dict[str, Any]) -> set[str]:
    """The seed 2-3 units the producer reports without a value (PI FINAL 1642 B): train side from the seed receipt,
    validation and test side (full split) from the sensitivity files of the single openings."""
    out: set[str] = set()
    sides = ((seeds_isic.SEED_RECEIPT, "/seeds", "estimated", "train side"),
             (seeds_isic.VAL_S, "/seeds", "evaluated", "validation"),
             (seeds_isic.TEST_S, f"/results/{seeds_isic.SPLIT}/seeds", "evaluated", "test, full split"))
    for src, ptr, ok, side in sides:
        found, seeds = resolve(docs.get(src, {}), ptr)
        if not found or not isinstance(seeds, dict):
            continue
        for sk, block in sorted(seeds.items()):
            cells = block.get("cells", {}) if isinstance(block, dict) else {}
            for c, e in sorted(cells.items()):
                status = e.get("status") if isinstance(e, dict) else None
                if status != ok:
                    out.add(f"ISIC {sk} {c} ({side}): {seeds_isic.status_word(status)} (producer status)")
    return out


def _direction(r: Resolved) -> str:
    if r.status != OK or r.lo is None or r.hi is None:
        return f"no suggestion ({r.status if r.status != OK else 'no interval'})"
    if r.lo > 0:
        return "higher"
    if r.hi < 0:
        return "lower"
    return "not distinguishable"


def _tsv(text: Any) -> str:
    return "" if text is None else str(text).replace("\t", " ").replace("\n", " ")


def isic_config_check(config_path: str | os.PathLike, docs: dict[str, Any],
                      variant: str | None) -> tuple[str, str]:
    """Bind the ISIC study config (a tracked code file, not a result) to the seed-1 release and check D5.

    Its bytes must hash to ``config_sha256`` of the seed-1 ``ANALYZE_TRAIN_RECEIPT.json`` (the producer hashes the
    YAML file bytes: isic/isic2017/common.py:32), and its single ``primary_classifier:`` line must name ``variant``.
    A linked, missing or unreadable file is a refusal (fix-check LOW-1). The file is read once. Returns the
    configured primary classifier and the SHA-256 of the bytes checked."""
    p = Path(config_path)
    if _is_link(p):
        raise RefuseError(f"--isic-config {p.name}: a link is refused")
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise RefuseError(f"--isic-config {p.name}: cannot be read ({exc.strerror or exc})") from None
    rec = docs.get(f"isic1:{ISIC_RECEIPT}")
    if rec is None:
        raise RefuseError("--isic-config needs the ISIC seed-1 release (its train-analysis receipt binds the config)")
    if sha256_bytes(data) != rec.get("config_sha256"):
        raise RefuseError("--isic-config is not the config the ISIC seed-1 release names (config_sha256 differs)")
    hits = re.findall(rb"(?m)^\s*primary_classifier:\s*([A-Za-z_]+)\s*(?:#.*)?$", data)
    if len(hits) != 1:
        raise RefuseError(f"--isic-config: expected one primary_classifier line, found {len(hits)}")
    primary = hits[0].decode("ascii")
    if primary != variant:
        raise RefuseError(f"--isic-test-variant {variant!r} differs from the config's primary_classifier {primary!r}")
    return primary, sha256_bytes(data)


def build(release_dirs: list[str | os.PathLike], out_dir: str | os.PathLike, *, allow_synthetic: bool = False,
          isic_test_variant: str | None = ISIC_PRIMARY_VARIANT,
          format_path: str | os.PathLike | None = None,
          perm_fidelity_book: str | None = slots_cxr.PERM_FIDELITY_BOOK,
          isic_config: str | os.PathLike | None = None) -> dict[str, Any]:
    out = Path(out_dir)
    if isic_test_variant is not None and isic_test_variant not in ISIC_VARIANTS:
        raise RefuseError(f"--isic-test-variant must be one of {ISIC_VARIANTS}")
    if _is_link(out):                                       # review M5: also a dangling link
        raise RefuseError(f"output folder {out} is a link or junction")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise RefuseError(f"output folder {out} exists and is not empty")
    releases = [load_release(d, allow_synthetic=allow_synthetic) for d in release_dirs]
    if not releases:
        raise RefuseError("no release folder given")
    roots = [r.root.resolve() for r in releases]
    if any(out.resolve() == rt or rt in out.resolve().parents for rt in roots):
        raise RefuseError("the output folder may not lie inside a release folder")
    docs, shas, _ = combine(releases)
    synthetic = releases[0].synthetic
    # integrator 141520Z: the config binding is mandatory for any build that includes an ISIC release
    if any(r.study == ISIC for r in releases) and isic_config is None:
        raise RefuseError("a build with an ISIC release needs --isic-config (the study config bound by the seed-1 "
                          "receipt; integrator 20261119-141520Z)")
    config_sha = None if isic_config is None else isic_config_check(isic_config, docs, isic_test_variant)[1]
    fmt = load_format(format_path)
    led = Ledger(docs, shas, fmt)
    have_cxr = any(r.study == CXR for r in releases)
    return _staged(out, lambda stage: _emit(
        stage, led=led, releases=releases, synthetic=synthetic, docs=docs, have_cxr=have_cxr,
        have_isic=any(r.study == ISIC for r in releases), isic_test_variant=isic_test_variant,
        perm_fidelity_book=perm_fidelity_book,
        isic_config_sha256=config_sha, fmt=fmt))


def _staged(out: Path, emit: Callable[[Path], dict[str, Any]]) -> dict[str, Any]:
    """Review M1: every output goes to a staging folder beside ``out``; only a complete build is renamed to ``out``.
    On any error the staging folder is removed and ``out`` is left as it was (absent or empty)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}.partial-", dir=out.parent))
    try:
        summary = emit(stage)
        if out.exists():
            out.rmdir()                                     # checked empty above
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return summary


def _emit(out: Path, *, led: Ledger, releases: list[Release], synthetic: bool, docs: dict[str, Any], have_cxr: bool,
          have_isic: bool, isic_test_variant: str | None, perm_fidelity_book: str | None,
          isic_config_sha256: str | None, fmt: dict[str, Any]) -> dict[str, Any]:
    # ---- primary slots (CXR always resolved so that unreleased slots show as MISSING); primary ISIC = seed 1 only
    card_counts: dict[str, int] | None = None
    slot_list = slots_cxr.slots(perm_fidelity_book) + slots_isic.slots(1, isic_test_variant)
    resolved = {s.key: led.resolve(s, "results_values.tex") for s in slot_list}
    # ---- PI FINAL 1642 B: the adopted seeds 1-3 range slots (sensitivity class; never a primary slot)
    resolved.update(seeds_isic.seed_slots(led, isic_test_variant))
    # ---- PI FINAL 0736 decision 4: the CXR s09 eligible-only rho per cell (proposed slots)
    resolved.update(eligible_cxr.slots(led))
    # ---- PI FINAL 1655 additions: proposed names; NOT RUN by declaration, else MISSING until a layout commit
    resolved.update(additions.slots(led))
    written: dict[str, str] = {}

    head = [f"% results_values.tex -- generated by results_pipeline {__version__}; do not edit"]
    if synthetic:
        head.append(f"% {SYNTHETIC_BANNER}")
    for r in sorted(releases, key=lambda r: (r.study, r.point, r.seed or 0)):
        head.append(f"% release {r.study} {r.point} seed={r.seed} manifest_sha256={r.manifest_sha256}")
    head.append(r"\providecommand{\resultvalue}[2]{\expandafter\def\csname rv@#1\endcsname{#2}}")
    body = [rf"\resultvalue{{{k}}}{{{r.text}}}" for k, r in sorted(resolved.items())
            if r.status != MISSING and r.text is not None]
    written["results_values.tex"] = write_text(out / "results_values.tex", "\n".join(head + body) + "\n")
    # ---- the case-figure caption lines (Claude main 161504Z): built like results_values.tex, input by Manuscript_2
    cap = supp_tables.case_caption(led)
    if cap is not None:
        # no version number either (revision lane 203018Z Part B: "line N" counted in "results_pipeline 0.1.0")
        chead = [f"% {supp_tables.CASE_CAPTION} -- generated by results_pipeline; do not edit"]
        if synthetic:
            chead.append(f"% {SYNTHETIC_BANNER}")
        # Claude main 203215Z section 2: no record name or hash in the fragment; the record's sha256 stays in the
        # caption rows of number_provenance.json (ledger.py:212)
        written[supp_tables.CASE_CAPTION] = write_text(out / supp_tables.CASE_CAPTION, "\n".join(chead + cap) + "\n")

    status_lines = ["key\tstatus\tprinted\treason"] + [
        f"{k}\t{r.status}\t{_tsv(r.text)}\t{_tsv(r.reason if r.status != OK else '')}"
        for k, r in sorted(resolved.items())]
    written["slot_status.tsv"] = write_text(out / "slot_status.tsv", "\n".join(status_lines) + "\n")
    miss = [f"{k}\t{r.status}\t{_tsv(r.reason)}" for k, r in sorted(resolved.items())
            if r.status in (MISSING, SOURCE_NEEDED)]
    written["missing.txt"] = write_text(out / "missing.txt", "\n".join(miss) + ("\n" if miss else ""))

    # ---- not run (receipts, ops summaries, declared seeds, NOT_RUN slots)
    nr: set[str] = set()
    for mode in ("INFERENCE", "ENSEMBLE"):
        cells = docs.get(f"cxr:vsel/inference/{mode}_RECEIPT.json", {}).get("cells", {})
        for c, e in cells.items():
            if isinstance(e, dict) and e.get("status") == "NOT_RUN":
                nr.add(f"CXR C5 {mode.lower()} {c}: NOT_RUN (receipt)")
    for key, doc in docs.items():
        if key.endswith(":OPS_SUMMARY.json"):
            for item in doc.get("fits", {}).get("not_run", []) or []:
                nr.add(f"{key.split(':')[0]} fit {item}: not run (ops summary)")
    nr |= _isic_seed_not_run(docs)
    for k, r in resolved.items():
        if r.status == NOT_RUN:
            nr.add(f"slot {k}: not run")
    written["not_run.txt"] = write_text(out / "not_run.txt", "".join(f"{x}\n" for x in sorted(nr)))

    dirs = [f"{k}\t{_direction(r)}\t{_tsv(r.text)}" for k, r in sorted(resolved.items())
            if k.startswith(CONTRAST_PREFIXES)]
    written["direction_suggestions.txt"] = write_text(
        out / "direction_suggestions.txt",
        "# suggestion only, from each interval; [DIRECTION] is written by Manuscript_2\n" + "\n".join(dirs) + "\n")

    # ---- supplementary tables
    for t in supp_tables.all_tables(led, have_cxr, have_isic, isic_test_variant):
        written[f"tables/{t.name}.tex"] = write_text(out / "tables" / f"{t.name}.tex",
                                                     supp_tables.render_latex(t, synthetic))
        written[f"tables/{t.name}.md"] = write_text(out / "tables" / f"{t.name}.md",
                                                    supp_tables.render_markdown(t, synthetic))

    # ---- draft figures
    fig_rows = [("CXR", f"rho, {b}", resolved[f"diffgeom-{b}"]) for b in ("cnxt", "rn50")]
    fig_rows += [("CXR", f"core AUROC, {b}", resolved[f"diffAUROC-{b}"]) for b in ("cnxt", "rn50")]
    fig_rows += [("ISIC", f"rho, {b}, out of fold", resolved[f"isic-diffrho-oof-{b}"]) for b in ("cnxt", "rn50")]
    for p in FG.fig_grid_minus_gap(fig_rows, out / "figures" / "fig_grid_minus_gap", synthetic):
        written[f"figures/{p.name}"] = _sha_file(p)
    # Figure 3 (Manuscript_2 155500Z): (a) ISIC rho, out of fold and the full test split; (b) CXR geometry rho
    if have_cxr:
        cx = {c: [("out of fold", resolved[f"geom-{c}"])] for c in CELLS}
        for p in FG.fig_cxr_rho(cx, out / "figures" / "fig_cxr_rho", synthetic):
            written[f"figures/{p.name}"] = _sha_file(p)
        # the primary cell's rulebook card (Manuscript_2 175428Z section 3): only with its c5_primary sources
        card = rulebook_card.card(led, fmt)
        if card is not None:
            card_counts = FG.card_length_counts(card)        # NIT-3: counts only, in the printed summary
            for p in FG.fig_cxr_rulebook_card(card, out / "figures" / rulebook_card.ASSET, synthetic):
                written[f"figures/{p.name}"] = _sha_file(p)
    if have_isic:
        ix = {c: [("out of fold", resolved[f"isic-rho-oof-{c}"]), ("test, full split", resolved[f"isic-rho-test-{c}"])]
              for c in CELLS}
        for p in FG.fig_isic_rho(ix, out / "figures" / "fig_isic_rho", synthetic):
            written[f"figures/{p.name}"] = _sha_file(p)
    # Figure 4 (plan 150434Z section 2.1; Manuscript_2 135854Z section 2): written with either attribution release
    attr_rows = []
    for label, tag, study in (("(a) ISIC 2017", "isic", additions.ISIC), ("(b) Chest radiographs", "cxr", additions.CXR)):
        rec = additions._src(study, "attribution", additions.RECEIPTS[(study, "attribution")])
        attr_rows.append((label, {head: [(c, meth, resolved[f"{tag}-attr-{m}-{meth}-{c}"]) for c in CELLS
                                         for meth in additions.ATTR_METHODS]
                                  for m, head in supp_tables.ATTR_METRIC_HEADS} if rec in led.docs else None))
    if any(p is not None for _lab, p in attr_rows):
        for p in FG.fig_attr_benchmark(attr_rows, out / "figures" / "fig_attr_benchmark", synthetic):
            written[f"figures/{p.name}"] = _sha_file(p)
    # Figure 6a (plan 150434Z section 2.2; item 16; D47): AGGREGATE_GRIDS.json of the cxr_prelim attribution point ONLY
    grids_src = additions._src(additions.CXR, "attribution", additions.ATTR_GRIDS)
    if grids_src in led.docs:
        mats = FG.grids_matrices(led.docs[grids_src])
        for key, mat in mats.items():                 # provenance: the drawn map, or NE
            led.record_text("fig_cxr_grids", f"{FG.GRIDS_CELL}/{key}", grids_src,
                            f"/cells/{FG.GRIDS_CELL}/{key}/{FG.GRIDS_FIELD}", mat,
                            "drawn 4x4" if mat is not None else "NE", how="figure", status=OK if mat is not None else NE)
        n = {key: resolved[f"cxr-attr-grids-n-{'exact' if key == 'exact_grid' else 'gradcam'}-{FG.GRIDS_CELL}"]
             for key, _label in FG.GRIDS_PANELS}
        for p in FG.fig_cxr_grids(mats, n, out / "figures" / "fig_cxr_grids", synthetic):
            written[f"figures/{p.name}"] = _sha_file(p)
    if have_isic:
        rho = seeds_isic.BY_ID["rho_oof"]
        series = {c: [(s, seeds_isic.per_seed(led, rho, s, c, isic_test_variant, "fig_isic_seeds", f"{c}/seed{s}"))
                      for s in seeds_isic.SEEDS] for c in CELLS}
        for p in FG.fig_isic_seeds(series, out / "figures" / "fig_isic_seeds", synthetic):
            written[f"figures/{p.name}"] = _sha_file(p)

    # ---- provenance and assets
    rows = sorted(led.rows, key=lambda r: (r["asset"], str(r["place"]), str(r["source"]), str(r["pointer"])))
    prov = {"schema": "results_pipeline.provenance/1", "synthetic": synthetic, "rows": rows}
    written["number_provenance.json"] = write_text(out / "number_provenance.json",
                                                   json.dumps(prov, indent=1, sort_keys=True, ensure_ascii=True) + "\n")
    cols = ["asset", "place", "slot", "how", "status", "printed", "source", "pointer", "raw", "sha256"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n", extrasaction="raise")
    w.writeheader()
    for r in rows:
        w.writerow({k: "" if r.get(k) is None else r.get(k) for k in cols})
    written["number_provenance.csv"] = write_text(out / "number_provenance.csv", buf.getvalue())
    assets = {"schema": "results_pipeline.assets/1", "version": __version__, "synthetic": synthetic,
              "params": {"isic_test_variant": isic_test_variant,
                         "perm_fidelity_book": perm_fidelity_book,
                         "isic_config_sha256": isic_config_sha256},     # the digest checked (fix-check LOW-1)
              "format": fmt,
              "releases": [{"folder": r.root.name, "study": r.study, "point": r.point, "seed": r.seed,
                            "manifest_sha256": r.manifest_sha256, "n_files": len(r.files)}
                           for r in sorted(releases, key=lambda r: (r.study, r.point, r.seed or 0))],
              "files": dict(sorted(written.items()))}
    write_text(out / "assets.json", json.dumps(assets, indent=1, sort_keys=True, ensure_ascii=True) + "\n")
    counts: dict[str, int] = {}
    for r in resolved.values():
        counts[r.status] = counts.get(r.status, 0) + 1
    summary = {"synthetic": synthetic, "slots": len(resolved), "status_counts": dict(sorted(counts.items())),
               "files": len(written) + 1}
    if card_counts is not None:
        summary["card_length_check"] = card_counts
    return summary


def _sha_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())
