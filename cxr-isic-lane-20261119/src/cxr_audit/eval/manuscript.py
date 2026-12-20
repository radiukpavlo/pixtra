"""S20 ``manuscript-bundle`` (SPECIFICATION.md §16 "Expected tables, figures, rulebook cards, supplementary artifacts,
and matrix files"; §15 S20; SOP-07 §3, §5, §6, §10 and §11): tables and figures generated from the S19 results freeze
record, never typed by hand.

Every printed number is fetched from ``<run_root>/results/RESULTS_RECORD.json`` (draft schema
``cxr_audit.results_record/1``, :mod:`cxr_audit.eval.results_record`) through an RFC 6901 pointer and printed by
``display`` or ``display_p``; nothing is recomputed (no mean, SD, difference or other derived number).

* A pointer that does not resolve prints ``[MISSING: <pointer>]`` and is listed once in ``missing.txt``.
* A ``null`` value prints its status (``NE``, ``BLOCKED_DATA_ACCESS``, ...). Only a rule statistic that the record
  leaves undefined (precision, Wilson bounds) and an interval the record does not define print a dash.
* Each printed value is logged in the number-provenance map (asset, row, column, pointer, printed text, how it was
  printed and ``record_sha256``), written as ``number_provenance.json`` and ``.csv``; ``assets.json`` lists every
  written file with its SHA-256 and the record hash.

Displays: Tables 4, 5, 7, 8, 9 and 11 as LaTeX (``booktabs`` only) and Markdown; Figures 6, 7 and 10 as pixel-free SVG
charts (ADR-0004 decision 29), where a missing or ``null`` point is labelled ``MISSING`` or with its status instead of
being drawn. Output is deterministic: an identical record gives byte-identical files (fixed ``svg.hashsalt``, no SVG
date, sorted iteration, LF line endings). The public rulebook files (``rulebooks/*/public_file``) are copied after
their SHA-256 is checked against the record; an artifact of class ``restricted`` is never copied (SOP-07 §10;
SPECIFICATION §11.10). Wording follows SOP-07 §6: the tiers are CERTIFIED, PROVISIONAL and UNCERTIFIED, the default
route carries "no certified rule evidence", and H1 and H2 are the only confirmatory tests.

Estimate ids that the draft schema does not name yet are proposals of this module (:data:`PROPOSED_IDS`): the
five-seed summaries of Table 5 and the random-subspace null of Figure 10. Until S17/S19 write them, they print
``[MISSING: ...]``. A record marked ``"synthetic": true`` is refused unless ``allow_synthetic=True`` (tests only), and
every asset built from it carries a synthetic banner (mode ``synthetic_draft``).

Production entry (Codex review of 8eb71c6, finding 5): a record that is not synthetic renders only when S19's
``RESULTS_FREEZE.json`` (:func:`require_results_freeze`) binds it: schema ``cxr_audit.results_freeze/1`` (an
implementation reading; S19 does not exist yet), the canonical record hash, the four freeze markers (each parsed with
its predecessor chain and equal to the hashes the record and the freeze carry), the S19 expected scope
(``eval.expected_scope``: ``results/EXPECTED_SCOPE.json``, bound by its SHA-256 in the record and the freeze, listed in
the inventory, checked against the record's families and derived under the current ``PROTOCOL_TAG.json`` that the
record and the freeze bind), the artifact inventory (every file present, inside the run root and unchanged) and the
HG-13 approval entry (gate, approver, ISO date and an evidence file inside the run root whose hash the freeze records;
S20 never writes or interprets approval text). Anything missing or changed refuses the whole bundle.

Containment (finding 7): every path read from the record (and ``RESULTS_FREEZE.json``) is lexically clean (relative
POSIX, no drive, UNC, stream, empty or parent part), has no symbolic link or junction on the way and resolves inside
the resolved run root before the file itself is opened or hashed (:func:`contained`). A public rulebook file must also
sit under ``rules/`` with a ``.json``, ``.md`` or ``.tex`` suffix and outside the restricted source folders
(:data:`RESTRICTED_PARTS`); every output name stays inside the bundle folder.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from cxr_audit.eval.results_record import (
    CELLS,
    MARKERS,
    MISSING,
    PENDING_EXPECTED_SCOPE,
    PRIMARY_TARGETS,
    ROUTES,
    RecordError,
    artifact_path_ok,
    contained,
    display,
    display_p,
    load,
    pointer,
    record_sha256,
    resolve,
)
from cxr_audit.provenance.hashing import is_sha256, sha256_bytes, sha256_file

RECORD_PATH = PurePosixPath("results/RESULTS_RECORD.json")
FREEZE_PATH = "RESULTS_FREEZE.json"
FREEZE_SCHEMA = "cxr_audit.results_freeze/1"
APPROVAL_GATE = "HG-13"
PUBLIC_ROOT = "rules"
PUBLIC_SUFFIXES = (".json", ".md", ".tex")
RESTRICTED_PARTS = ("contracts", "canvases", "checkpoints", "latents", "reconstructed", "crossfit", "audits", "data")
DEFAULT_OUT = "manuscript_bundle"
PROVENANCE_SCHEMA = "cxr_audit.number_provenance/1"
ASSETS_SCHEMA = "cxr_audit.manuscript_assets/1"
ASSETS = "assets.json"                          # the bundle inventory, published only after every payload it declares
SEED = 17                                     # the primary seed (SPECIFICATION §16 Tables 4, 5, 7)
PRIMARY_CELL = "cnxt_grid"
CORE_HEAD = "Y_pcgr_core"
PRIMARY_RULEBOOK = f"{PRIMARY_CELL}.{CORE_HEAD}.s{SEED}.d_model"   # pointer shown when no rulebook has role primary
RHO_FAMILIES = ("union", "centroid", "band")
SEED_STATS = ("mean", "sd", "range")
ROUTE_METRICS = ("coverage", "fidelity", "balanced_fidelity")
BASELINES = ("cart", "one_r", "majority")
BASELINE_METRICS = ("fidelity", "balanced_fidelity", "coverage")
ADEQUACY = (("criterion_1", ("met",)), ("criterion_1_minority", ("met", "status")),
            ("criterion_2", ("met", "estimate")), ("criterion_3", ("estimate",)))
FAILURE_KEYS = ("ineligible_features", "ineligible_classes", "default_only_rulebooks", "class_coverage_unattainable",
                "unmet_adequacy", "thresholds_within_error")
FMT = "{:.3f}"
DASH = "—"
SYNTHETIC_BANNER = "SYNTHETIC TEST FIXTURE: not a result"
PROPOSED_IDS = {
    "five_seed_summary": "<rho|rho_family>_seed_<mean|sd|range>.<cell>.sall.all.test[.<family>]",
    "decision_span_null": "null_quantile.<cell>.s17.Y_pcgr_core.test.decision_span_r2",
}
_RC = {"svg.hashsalt": "cxr_audit.S20", "svg.fonttype": "none", "font.family": "DejaVu Sans", "font.size": 8.0,
       "axes.unicode_minus": False, "figure.dpi": 100.0, "savefig.dpi": 100.0, "path.simplify": True}
_INK, _ACCENT, _ALERT = "#1f2937", "#b45309", "#b91c1c"
_TIER_STYLE = {"certified": ("o", "#1d4ed8"), "provisional": ("s", "#0f766e"), "uncertified": ("^", "#7c3aed"),
               "default": ("D", "#6b7280"), "overall": ("P", "#111827")}


# --- estimate ids --------------------------------------------------------------------------------------------------

def _rho_id(cell: str, partition: str = "test") -> str:
    return f"rho.{cell}.s{SEED}.all.{partition}"


def _family_id(cell: str, family: str) -> str:
    return f"rho_family.{cell}.s{SEED}.all.test.{family}"


def _mae_id(target: str) -> str:
    return f"per_feature.mae.{PRIMARY_CELL}.s{SEED}.all.test.{target}"


def _presence_id(cell: str, family: str | None = None) -> str:
    """The descriptive presence reference beside rho (PI FINAL 1426; ``eval.presence_reference``)."""

    tail = f"{cell}.s{SEED}.all.test"
    return f"presence_reference.rho.{tail}" if family is None else f"presence_reference.rho_family.{tail}.{family}"


def _presence_mae_id(component: str, target: str) -> str:
    return f"presence_reference.{component}.{PRIMARY_CELL}.s{SEED}.all.test.{target}"


def _span_id(cell: str) -> str:
    return f"decision_span_r2.{cell}.s{SEED}.{CORE_HEAD}.test"


def _seed_summary_id(quantity: str, stat: str, cell: str, family: str | None = None) -> str:
    base = f"{quantity}_seed_{stat}.{cell}.sall.all.test"           # proposed (PROPOSED_IDS)
    return base if family is None else f"{base}.{family}"


def _span_null_id(cell: str) -> str:
    return f"null_quantile.{cell}.s{SEED}.{CORE_HEAD}.test.decision_span_r2"    # proposed (PROPOSED_IDS)


# --- printing with provenance --------------------------------------------------------------------------------------

def _plottable(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _join(value: str, interval: str) -> str:
    return value if interval in (DASH, value) else f"{value} {interval}"


class _Ledger:
    """Prints values fetched from the record by pointer and logs each one in the number-provenance map."""

    def __init__(self, record: Mapping[str, Any]) -> None:
        self.record = record
        self.sha = record_sha256(record)
        self.synthetic = resolve(record, "/synthetic") is True
        self.entries: list[dict[str, Any]] = []
        self.placements: list[dict[str, Any]] = []
        self.missing: set[str] = set()

    def _log(self, asset: str, row: str, column: str, ptr: str, printed: str, via: str, fmt: str | None) -> None:
        self.entries.append({"asset": asset, "row": row, "column": column, "pointer": ptr, "printed": printed,
                             "via": via, "format": fmt, "record_sha256": self.sha})

    def miss(self, asset: str, row: str, column: str, ptr: str) -> str:
        printed = f"[MISSING: {ptr}]"
        self.missing.add(ptr)
        self.placements.append({"asset": asset, "row": row, "column": column, "pointer": ptr, "printed": printed})
        return printed

    def num(self, asset: str, row: str, column: str, ptr: str, fmt: str = FMT, *, dash_if_null: bool = False) -> str:
        """A number (or a Boolean, decision or status) printed by ``display``."""

        value = resolve(self.record, ptr)
        if value is MISSING:
            return self.miss(asset, row, column, ptr)
        if value is None and dash_if_null:
            self._log(asset, row, column, ptr, DASH, "dash_if_null", fmt)
            return DASH
        printed = display(self.record, ptr, fmt)
        self._log(asset, row, column, ptr, printed, "display", fmt)
        return printed

    def text(self, asset: str, row: str, column: str, ptr: str) -> str:
        """A text field (sentence, label, tier, reason, id); ``null`` prints a dash."""

        value = resolve(self.record, ptr)
        if value is MISSING:
            return self.miss(asset, row, column, ptr)
        printed = DASH if value is None else str(value)
        self._log(asset, row, column, ptr, printed, "text", None)
        return printed

    def p(self, asset: str, row: str, column: str, eid: str) -> str:
        """The bootstrap p-value of an estimate, printed by ``display_p``."""

        ptr = pointer("estimates", eid, "p_value")
        if resolve(self.record, pointer("estimates", eid)) is MISSING:
            return self.miss(asset, row, column, ptr)
        printed = display_p(self.record, eid)
        logged = ptr if resolve(self.record, ptr) is not MISSING else pointer("estimates", eid)
        self._log(asset, row, column, logged, printed, "display_p", None)
        return printed

    def ref(self, asset: str, row: str, column: str, ptr: str) -> str | None:
        """The estimate id stored at ``ptr`` (a test, rule, route, adequacy or baseline reference)."""

        value = resolve(self.record, ptr)
        if not isinstance(value, str):
            self.miss(asset, row, column, ptr)
            return None
        self._log(asset, row, column, ptr, value, "text", None)
        return value

    def interval(self, asset: str, row: str, column: str, eid: str, fmt: str = FMT) -> str:
        ptr = pointer("estimates", eid, "ci")
        ci = resolve(self.record, ptr)
        if ci is MISSING:
            return self.miss(asset, row, f"{column} CI", ptr)
        if ci is None:                                    # no interval is defined for this estimate
            self._log(asset, row, f"{column} CI", ptr, DASH, "dash_if_null", None)
            return DASH
        ok = resolve(self.record, pointer("estimates", eid, "status")) == "OK"
        lo_ptr, hi_ptr = f"{ptr}/lower", f"{ptr}/upper"
        lo = self.num(asset, row, f"{column} CI lower", lo_ptr, fmt, dash_if_null=ok)
        hi = self.num(asset, row, f"{column} CI upper", hi_ptr, fmt, dash_if_null=ok)
        if resolve(self.record, lo_ptr) is None and resolve(self.record, hi_ptr) is None:
            return lo                                     # the status (or a dash), printed once
        return f"[{lo}, {hi}]"

    def estimate(self, asset: str, row: str, column: str, eid: str, fmt: str = FMT) -> tuple[str, str]:
        value = self.num(asset, row, column, pointer("estimates", eid, "value"), fmt)
        return value, self.interval(asset, row, column, eid, fmt)

    def referenced(self, asset: str, row: str, column: str, ptr: str, fmt: str = FMT) -> str:
        """``value [lower, upper]`` of the estimate whose id is stored at ``ptr``."""

        eid = self.ref(asset, row, f"{column} id", ptr)
        if eid is None:
            return f"[MISSING: {ptr}]"
        return _join(*self.estimate(asset, row, column, eid, fmt))

    def point(self, asset: str, row: str, column: str, eid: str | None) -> tuple[Any, Any, Any, str]:
        """Raw value and bounds for plotting (never transformed) and the printed label."""

        if eid is None:
            return MISSING, None, None, "MISSING"
        vptr = pointer("estimates", eid, "value")
        label = _join(self.num(asset, row, column, vptr), self.interval(asset, row, column, eid))
        ci = resolve(self.record, pointer("estimates", eid, "ci"))
        lo, hi = (ci.get("lower"), ci.get("upper")) if isinstance(ci, Mapping) else (None, None)
        value = resolve(self.record, vptr)
        return value, lo, hi, ("MISSING" if value is MISSING else label)


# --- table model and renderers -------------------------------------------------------------------------------------

@dataclass
class _Panel:
    title: str
    header: tuple[str, ...]
    rows: list[list[str]] = field(default_factory=list)
    wide: tuple[int, ...] = ()                    # columns typeset as paragraphs in LaTeX

    def add(self, *cells: str) -> None:
        self.rows.append(list(cells))


@dataclass
class _Table:
    key: str
    number: str
    caption: str
    panels: list[_Panel]
    notes: list[str] = field(default_factory=list)


_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
        "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}", ">": r"\textgreater{}",
        "|": r"\textbar{}", "—": "---", "–": "--", "ρ": r"$\rho$", "Δ": r"$\Delta$", "²": r"$^{2}$", "≤": r"$\leq$",
        "≥": r"$\geq$", "×": r"$\times$", "\n": " "}


def _tex(text: str) -> str:
    out = "".join(_TEX.get(c, c) for c in text)
    return "{}" + out if out.startswith("[") else out          # a leading [ would be read as \\[...]


def _md(text: str) -> str:
    return text.replace("|", r"\|").replace("\n", " ")


def _caption(table: _Table, synthetic: bool) -> str:
    return f"[{SYNTHETIC_BANNER}] {table.caption}" if synthetic else table.caption


def _latex(table: _Table, sha: str, synthetic: bool) -> str:
    lines = [f"% Generated by cxr_audit.eval.manuscript (S20) from RESULTS_RECORD.json, record_sha256 {sha}.",
             "% Do not edit by hand: regenerate from the results freeze record.",
             r"\begin{table}[htbp]", r"\centering", r"\small",
             rf"\caption{{{_tex(_caption(table, synthetic))}}}", rf"\label{{tab:{table.key}}}"]
    for panel in table.panels:
        if panel.title:
            lines.append(rf"\par\smallskip\textit{{{_tex(panel.title)}}}\par\smallskip")
        spec = "".join("p{5cm}" if k in panel.wide else "l" for k in range(len(panel.header)))
        lines += [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(_tex(h) for h in panel.header) + r" \\",
                  r"\midrule"]
        rows = panel.rows or [["none"] + [""] * (len(panel.header) - 1)]
        lines += [" & ".join(_tex(c) for c in row) + r" \\" for row in rows]
        lines += [r"\bottomrule", r"\end{tabular}"]
    if table.notes:
        lines += [r"\par\smallskip", r"\begin{minipage}{\linewidth}\footnotesize"]
        lines += [_tex(note) + r"\par" for note in table.notes]
        lines.append(r"\end{minipage}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def _markdown(table: _Table, sha: str, synthetic: bool) -> str:
    lines = [f"<!-- Generated by cxr_audit.eval.manuscript (S20) from RESULTS_RECORD.json, record_sha256 {sha}. -->",
             "", f"**Table {table.number}.** {_md(_caption(table, synthetic))}", ""]
    for panel in table.panels:
        if panel.title:
            lines += [f"*{_md(panel.title)}*", ""]
        lines.append("| " + " | ".join(_md(h) for h in panel.header) + " |")
        lines.append("|" + "|".join("---" for _ in panel.header) + "|")
        rows = panel.rows or [["none"] + [""] * (len(panel.header) - 1)]
        lines += ["| " + " | ".join(_md(c) for c in row) + " |" for row in rows]
        lines.append("")
    lines += [f"Note. {_md(note)}" for note in table.notes]
    return "\n".join(lines).rstrip("\n") + "\n"


# --- tables --------------------------------------------------------------------------------------------------------

def _primary_rulebook(record: Mapping[str, Any]) -> str | None:
    ids = sorted(rid for rid, book in record["rulebooks"].items() if book.get("role") == "primary")
    if len(ids) > 1:
        raise RecordError(f"more than one rulebook has role primary: {ids}")
    return ids[0] if ids else None


def _baseline_names(record: Mapping[str, Any], rid: str) -> list[str]:
    recorded = resolve(record, pointer("rulebooks", rid, "baselines"))
    extra = sorted(set(recorded) - set(BASELINES)) if isinstance(recorded, Mapping) else []
    return [*BASELINES, *extra]


def _caption_numbers(led: _Ledger, asset: str) -> tuple[str, str]:
    seed = led.num(asset, "caption", "seed", pointer("estimates", _rho_id(PRIMARY_CELL), "seed"))
    level = led.num(asset, "caption", "interval level", "/run/bootstrap/confidence", "{:.0%}")
    return seed, level


def _table4(led: _Ledger) -> _Table:
    a = "table4"
    seed, level = _caption_numbers(led, a)
    mae = _Panel("Panel A. Per-feature reconstruction error of the primary targets",
                 ("Primary target", "Units", "MAE", "CI"))
    for target in PRIMARY_TARGETS:
        eid = _mae_id(target)
        units = led.text(a, target, "units", pointer("estimates", eid, "units"))
        mae.add(target, units, *led.estimate(a, target, "MAE", eid))
    rho = _Panel("Panel B. Family and aggregate ρ", ("Quantity", "ρ", "CI", "p", "p status"))
    rows = [(f"ρ {fam} family", _family_id(PRIMARY_CELL, fam)) for fam in RHO_FAMILIES]
    for label, eid in [*rows, ("ρ aggregate", _rho_id(PRIMARY_CELL))]:
        rho.add(label, *led.estimate(a, label, "ρ", eid), led.p(a, label, "p", eid),
                led.text(a, label, "p status", pointer("estimates", eid, "p_value_status")))
    pres = _Panel("Panel D. Descriptive reduction against the decision-conditioned presence reference (not a test)",
                  ("Quantity", "Reduction", "CI", "Status", "Reason"))
    for label, eid in [*((f"{fam} family", _presence_id(PRIMARY_CELL, fam)) for fam in RHO_FAMILIES),
                       ("aggregate", _presence_id(PRIMARY_CELL))]:
        pres.add(label, *led.estimate(a, label, "reduction", eid),
                 led.num(a, label, "status", pointer("estimates", eid, "status")),
                 led.text(a, label, "reason", pointer("estimates", eid, "reason")))
    loss = _Panel("Panel E. Loss components of the presence reference (MAE divided by the training SD)",
                  ("Primary target", "MAE ridge", "CI", "MAE reference", "CI"))
    for target in PRIMARY_TARGETS:
        loss.add(target, *led.estimate(a, target, "MAE ridge", _presence_mae_id("mae_ridge", target)),
                 *led.estimate(a, target, "MAE reference", _presence_mae_id("mae_reference", target)))
    tests = _Panel("Panel C. Confirmatory tests (fixed sequence)",
                   ("Test", "Estimate", "Value", "CI", "Threshold", "Decision"))
    for name in ("H1", "H2"):
        ptr = pointer("tests", name, "estimate")
        eid = led.ref(a, name, "estimate id", ptr)
        value, ci = led.estimate(a, name, "estimate", eid) if eid else (f"[MISSING: {ptr}]",) * 2
        tests.add(name, eid or f"[MISSING: {ptr}]", value, ci,
                  led.num(a, name, "threshold", pointer("tests", name, "threshold"), "{:.2f}"),
                  led.num(a, name, "decision", pointer("tests", name, "decision")))
    return _Table(a, "4", f"Primary reconstruction of {PRIMARY_CELL} (seed {seed}, test partition): per-feature mean "
                  f"absolute error with {level} patient-cluster bootstrap intervals, the family and aggregate ρ, and "
                  "the H1 and H2 decisions, with the descriptive presence reference beside ρ.",
                  [mae, rho, tests, pres, loss],
                  [("H1 and H2 are the only confirmatory tests; H2 is tested only if H1 is accepted (fixed "
                    "sequence). Decisions are read from the results record, not recomputed."),
                   ("p: the recorded bootstrap p-value with its status (PROPOSED or PRESPEC); a recorded p of zero "
                    "prints as p < 1/B, B being the valid replicates. A dash means the record defines no value."),
                   ("Panels D and E are descriptive (PI decision of 28 October 2026): the reference predicts each "
                    "target by its observed training mean among training rows with the same frozen core decision "
                    "(out-of-fold for training rows, full-train for test rows); the reduction is 1 - MAE ridge / MAE "
                    "reference on ρ's rows, families and bootstrap draws. It has no p-value, test or family, and "
                    "ρ, H1 and H2 are unchanged. Values are read from the results record, not recomputed."),
                   ("Outperforming this reference measures incremental reconstruction beyond it; it does not isolate "
                    "position, prove causality or remove annotation coupling, and a binary frozen decision is an "
                    "imperfect proxy for presence.")])


def _table5(led: _Ledger) -> _Table:
    a = "table5"
    seed, level = _caption_numbers(led, a)
    cells = _Panel(f"Panel A. Seed-{seed} estimates per cell", ("Cell", "Quantity", "Estimate", "CI", "p", "Exposure"))
    for cell in CELLS:
        quantities = [("ρ", _rho_id(cell)), *((f"ρ {fam} family", _family_id(cell, fam)) for fam in RHO_FAMILIES),
                      ("Decision-span R²", _span_id(cell))]
        for label, eid in quantities:
            row = f"{cell} {label}"
            cells.add(cell, label, *led.estimate(a, row, "estimate", eid), led.p(a, row, "p", eid),
                      led.text(a, row, "exposure", pointer("estimates", eid, "exposure")))
    contrasts = _Panel("Panel B. Contrasts", ("Contrast", "Estimate id", "Δρ", "CI", "Exposure"))
    ids = {eid for eid, est in led.record["estimates"].items()
           if est.get("estimand") == "delta_rho" and est.get("partition") == "test" and est.get("seed") == SEED}
    h2 = led.ref(a, "H2", "estimate id", "/tests/H2/estimate")
    for eid in sorted(ids | ({h2} if h2 else set())):
        contrasts.add(led.text(a, eid, "contrast", pointer("estimates", eid, "cell")), eid,
                      *led.estimate(a, eid, "Δρ", eid),
                      led.text(a, eid, "exposure", pointer("estimates", eid, "exposure")))
    seeds = _Panel("Panel C. Five-seed summaries", ("Cell", "Quantity", "Mean", "SD", "Range"))
    for cell in CELLS:
        for quantity, family in [("rho", None), *(("rho_family", fam) for fam in RHO_FAMILIES)]:
            label = "ρ" if family is None else f"ρ {family} family"
            seeds.add(cell, label, *(led.num(a, f"{cell} {label}", stat,
                                             pointer("estimates", _seed_summary_id(quantity, stat, cell, family),
                                                     "value")) for stat in SEED_STATS))
    return _Table(a, "5", f"The factorial on the test partition: ρ, family ρ and decision-span R² per cell with "
                  f"{level} patient-cluster bootstrap intervals, the Δρ contrasts, and the five-seed summaries where "
                  "the record holds them.", [cells, contrasts, seeds],
                  [("Exposure labels follow the results record; only H1 (ρ of cnxt_grid) and H2 (Δρ of cnxt_grid "
                    "against cnxt_gap) are confirmatory."),
                   "Five-seed summaries are printed only from recorded estimates; none is computed here."])


def _table7(led: _Ledger) -> _Table:
    a = "table7"
    rid = _primary_rulebook(led.record)
    notes = [("Tiers: CERTIFIED (certified on the pooled validation split), PROVISIONAL and UNCERTIFIED; only a "
              "CERTIFIED rule is called certified."),
             ("The default rule (last) applies when no earlier rule matches; its decisions carry no certified rule "
              "evidence. A route is a computational audit route, never a diagnosis."),
             ("CERTIFIED-minority (E34) is shown with its recorded status. Matched, correct, precision and the Wilson "
              "interval are the validation counts behind certification; a dash means the record holds no value. "
              "Coverage and fidelity are on the test partition with their bootstrap intervals."),
             "Adequacy criteria are reported as met or not met; they are not hypothesis tests."]
    if rid is None:
        panel = _Panel("Panel A. Rules", ("Rulebook",))
        panel.add(led.miss(a, "rulebook", "role primary", pointer("rulebooks", PRIMARY_RULEBOOK)))
        return _Table(a, "7", "The primary production rulebook.", [panel], notes)
    rules = _Panel("Panel A. Rules in order", ("#", "Rule", "Boolean form", "Consequent", "Tier", "Ladder level",
                                                "CERTIFIED-minority"), wide=(1, 2))
    stats = _Panel("Panel B. Rule statistics", ("#", "Matched", "Correct", "Precision", "Wilson interval",
                                                 "Test coverage", "Test fidelity"))
    support = _Panel("Panel E. Semantic support (diagnostic)", SUPPORT_COLUMNS, wide=(2,))
    book = resolve(led.record, pointer("rulebooks", rid, "rules"))
    for k in range(len(book) if isinstance(book, list) else 0):
        base, row = ("rulebooks", rid, "rules", k), f"rule {k + 1}"
        pos = led.num(a, row, "position", pointer(*base, "position"))
        if resolve(led.record, pointer(*base, "is_default")) is True:
            pos = f"{pos} (default)"
        minority = led.num(a, row, "CERTIFIED-minority", pointer(*base, "certified_minority"))
        if resolve(led.record, pointer(*base, "certified_minority")) is True:
            status = led.text(a, row, "CERTIFIED-minority status", pointer(*base, "certified_minority_status"))
            minority = f"{minority} ({status})"
        rules.add(pos, *(led.text(a, row, col, pointer(*base, col))
                         for col in ("sentence", "boolean_form", "consequent_label", "tier", "ladder_level")), minority)
        val = (*base, "validation")
        lo = led.num(a, row, "Wilson lower", pointer(*val, "wilson_lb"), dash_if_null=True)
        hi = led.num(a, row, "Wilson upper", pointer(*val, "wilson_ub"), dash_if_null=True)
        stats.add(pos, led.num(a, row, "validation matched", pointer(*val, "matched")),
                  led.num(a, row, "validation correct", pointer(*val, "correct")),
                  led.num(a, row, "validation precision", pointer(*val, "precision"), dash_if_null=True),
                  DASH if lo == hi == DASH else f"[{lo}, {hi}]",
                  led.referenced(a, row, "test coverage", pointer(*base, "test", "coverage")),
                  led.referenced(a, row, "test fidelity", pointer(*base, "test", "fidelity")))
        _support_rows(led, a, support, base, row, pos)
    adequacy = _Panel("Panel C. Adequacy criteria", ("Criterion", "Met", "Status", "Estimate"))
    entries = resolve(led.record, pointer("rulebooks", rid, "adequacy"))
    known = dict(ADEQUACY)
    extra = sorted(k for k in entries if k not in known) if isinstance(entries, Mapping) else []
    for crit in [*known, *extra]:
        base = ("rulebooks", rid, "adequacy", crit)
        entry = resolve(led.record, pointer(*base))
        need = set(known.get(crit, ())) | (set(entry) if isinstance(entry, Mapping) else set())
        adequacy.add(crit, led.num(a, crit, "met", pointer(*base, "met")) if "met" in need else DASH,
                     led.text(a, crit, "status", pointer(*base, "status")) if "status" in need else DASH,
                     led.referenced(a, crit, "estimate", pointer(*base, "estimate")) if "estimate" in need else DASH)
    baselines = _Panel("Panel D. Baselines on the test partition", ("Baseline", "Fidelity", "Balanced fidelity",
                                                                     "Coverage"))
    for name in _baseline_names(led.record, rid):
        baselines.add(name, *(led.referenced(a, name, m, pointer("rulebooks", rid, "baselines", name, m))
                              for m in BASELINE_METRICS))
    head = led.text(a, "caption", "head", pointer("rulebooks", rid, "head"))
    seed = led.num(a, "caption", "seed", pointer("rulebooks", rid, "seed"))
    notes.append(SUPPORT_NOTE)
    return _Table(a, "7", f"The primary production rulebook {rid} (head {head}, seed {seed}): every rule in order with "
                  "its tier and ladder level, validation support, precision and Wilson interval, and test coverage "
                  "and fidelity; the default rule, the adequacy criteria, the baselines and the semantic-support "
                  "diagnostic of each antecedent.",
                  [rules, stats, adequacy, baselines, support], notes)


SUPPORT_COLUMNS = ("#", "Feature", "Antecedent", "Decided", "Reference observed", "Availability", "Comparable",
                   "Agreeing", "Agreement", "Wilson interval", "Agreement below 0.70", "Wilson lower below 0.50",
                   "Status")
SUPPORT_NOTE = ("Panel E (SPEC §11.8) is a descriptive diagnostic of the primary rulebook only, on the "
                "certification rows each rule decides: whether the measured reference is available and agrees with "
                "each antecedent's frozen symbol. It is never a gate, a tier or a route. NE is printed with its "
                "reason; NOT_APPLICABLE marks an antecedent that is itself the reference; the flags are strict, so an "
                "agreement of exactly 0.70 or a lower bound of exactly 0.50 is not flagged. Companion and oracle "
                "rulebooks carry the diagnostic in their own records.")


def _support_rows(led: _Ledger, a: str, panel: _Panel, base: tuple[Any, ...], row: str, pos: str) -> None:
    """Panel E rows of one rule from its recorded plain ``semantic_support`` (results record, C23 P7): one row per
    antecedent with the feature's reference counts, the antecedent's comparable and agreeing counts, agreement, Wilson
    interval and strict flags, each printed from its pointer (``null`` prints the antecedent's typed status); a
    ``NOT_APPLICABLE`` feature prints its status and reason; the default rule prints that it has no antecedents. No
    statistic is recomputed here and nothing changes the other panels."""

    sbase = (*base, "semantic_support")
    entry = resolve(led.record, pointer(*sbase))
    blanks = (DASH,) * (len(SUPPORT_COLUMNS) - 3)
    if not isinstance(entry, Mapping):
        panel.add(pos, DASH, led.miss(a, row, "semantic support", pointer(*sbase)), *blanks)
        return
    if not entry:
        panel.add(pos, DASH, "no antecedents (default rule)", *blanks)
        return
    for feature in sorted(entry):
        fb = (*sbase, feature)
        frow = f"{row} {feature}"
        decided = led.num(a, frow, "decided", pointer(*fb, "n_decided"))
        observed = led.num(a, frow, "reference observed", pointer(*fb, "n_observed_reference"))
        if resolve(led.record, pointer(*fb, "status")) == "NOT_APPLICABLE":
            status = led.text(a, frow, "status", pointer(*fb, "status"))
            reason = led.text(a, frow, "reason", pointer(*fb, "reason"))
            panel.add(pos, feature, DASH, decided, observed, DASH, DASH, DASH, DASH, DASH, DASH, DASH,
                      f"{status} ({reason})")
            continue
        availability = led.num(a, frow, "availability", pointer(*fb, "reference_availability"))
        antecedents = resolve(led.record, pointer(*fb, "antecedents"))
        for name in sorted(antecedents) if isinstance(antecedents, Mapping) else ():
            ab, arow = (*fb, "antecedents", name), f"{frow} {name}"
            lo = led.num(a, arow, "Wilson lower", pointer(*ab, "wilson_lb"))
            hi = led.num(a, arow, "Wilson upper", pointer(*ab, "wilson_ub"))
            status = led.text(a, arow, "status", pointer(*ab, "status"))
            reason = led.text(a, arow, "reason", pointer(*ab, "reason"))
            panel.add(pos, feature, name, decided, observed, availability,
                      led.num(a, arow, "comparable", pointer(*ab, "n_comparable")),
                      led.num(a, arow, "agreeing", pointer(*ab, "k_agree")),
                      led.num(a, arow, "agreement", pointer(*ab, "agreement")),
                      lo if resolve(led.record, pointer(*ab, "wilson_lb")) is None else f"[{lo}, {hi}]",
                      led.num(a, arow, "agreement below 0.70", pointer(*ab, "flag_agreement_below_0_70")),
                      led.num(a, arow, "Wilson lower below 0.50", pointer(*ab, "flag_wilson_lb_below_0_50")),
                      status if reason in ("", DASH) else f"{status} ({reason})")


def _table8(led: _Ledger) -> _Table:
    a = "table8"
    summary = _Panel("Panel A. Rulebooks", ("Rulebook", "Role", "Rules", "Max conditions", "CERTIFIED", "PROVISIONAL",
                                            "UNCERTIFIED", "Ladder levels", "Criterion 1 met",
                                            "Criterion 1-minority met", "Criterion 2 met"))
    routes = _Panel("Panel B. Routes on the test partition", ("Rulebook", "Route", "Coverage", "Fidelity",
                                                              "Balanced fidelity"))
    baselines = _Panel("Panel C. Baselines on the test partition", ("Rulebook", "Baseline", "Fidelity",
                                                                    "Balanced fidelity", "Coverage"))
    for rid in sorted(led.record["rulebooks"]):
        rb = ("rulebooks", rid)
        levels = resolve(led.record, pointer(*rb, "counts", "levels"))
        if isinstance(levels, Mapping):
            ladder = "; ".join(f"{lvl}: {led.num(a, rid, f'level {lvl}', pointer(*rb, 'counts', 'levels', lvl))}"
                               for lvl in sorted(levels)) or "none"
        else:
            ladder = led.miss(a, rid, "ladder levels", pointer(*rb, "counts", "levels"))
        minority_ptr = pointer(*rb, "adequacy", "criterion_1_minority")
        minority = led.num(a, rid, "criterion_1_minority met", f"{minority_ptr}/met")
        if resolve(led.record, f"{minority_ptr}/status") is not MISSING:
            minority = f"{minority} ({led.text(a, rid, 'criterion_1_minority status', f'{minority_ptr}/status')})"
        summary.add(rid, led.text(a, rid, "role", pointer(*rb, "role")),
                    led.num(a, rid, "rules", pointer(*rb, "counts", "n_rules")),
                    led.num(a, rid, "max conditions", pointer(*rb, "counts", "n_conditions_max")),
                    *(led.num(a, rid, tier, pointer(*rb, "counts", "tiers", tier))
                      for tier in ("CERTIFIED", "PROVISIONAL", "UNCERTIFIED")),
                    ladder, led.num(a, rid, "criterion_1 met", pointer(*rb, "adequacy", "criterion_1", "met")),
                    minority, led.num(a, rid, "criterion_2 met", pointer(*rb, "adequacy", "criterion_2", "met")))
        for tier in ROUTES:
            routes.add(rid, tier, *(led.referenced(a, f"{rid} {tier}", m, pointer(*rb, "routes", "test", tier, m))
                                    for m in ROUTE_METRICS))
        for name in _baseline_names(led.record, rid):
            baselines.add(rid, name, *(led.referenced(a, f"{rid} {name}", m, pointer(*rb, "baselines", name, m))
                                       for m in BASELINE_METRICS))
    return _Table(a, "8", "Production-rulebook metrics for every rulebook in the results record: rule counts, tier and "
                  "ladder composition, adequacy criteria, per-route coverage, fidelity and balanced fidelity on the "
                  "test partition, and the baselines.", [summary, routes, baselines],
                  [("Tiers: CERTIFIED, PROVISIONAL and UNCERTIFIED. The default route carries no certified rule "
                    "evidence. Adequacy criteria are reported as met or not met; they are not hypothesis tests.")])


def _estimate_rows(led: _Ledger, asset: str, panel: _Panel, ids: Sequence[str]) -> None:
    for eid in ids:
        est = ("estimates", eid)
        panel.add(eid, led.text(asset, eid, "estimand", pointer(*est, "estimand")),
                  led.text(asset, eid, "cell", pointer(*est, "cell")), *led.estimate(asset, eid, "value", eid),
                  led.num(asset, eid, "status", pointer(*est, "status")),
                  led.text(asset, eid, "reason", pointer(*est, "reason")))


def _table9(led: _Ledger) -> _Table:
    a = "table9"
    estimates = led.record["estimates"]
    header = ("Estimate", "Estimand", "Cell", "Value", "CI", "Status", "Reason")
    rsna = _Panel("Panel A. RSNA (external_rsna)", header, wide=(6,))
    _estimate_rows(led, a, rsna, sorted({e for e, est in estimates.items() if est.get("partition") == "external_rsna"}
                                        | {_rho_id(PRIMARY_CELL, "external_rsna")}))
    component = _Panel("Panel B. MIMIC component", ("Component", "Status", "Reason"), wide=(2,))
    component.add("mimic", led.num(a, "mimic", "status", "/components/mimic/status"),
                  led.text(a, "mimic", "reason", "/components/mimic/reason"))
    listed = resolve(led.record, "/components/mimic/estimates")
    mimic = _Panel("Panel C. MIMIC (external_mimic)", header, wide=(6,))
    _estimate_rows(led, a, mimic, sorted({e for e, est in estimates.items() if est.get("partition") == "external_mimic"}
                                         | set(listed if isinstance(listed, list) else [])))
    return _Table(a, "9", "External panels: RSNA and MIMIC estimates in separate panels, with the MIMIC component "
                  "status and its reason.", [rsna, component, mimic],
                  [("The panels are never pooled; their label contracts differ. A non-OK status prints instead of "
                    "a value, with its recorded reason.")])


def _table11(led: _Ledger) -> _Table:
    a = "table11"
    failures = _Panel("Panel A. Failures", ("List", "Entries"), wide=(1,))
    for key in [*FAILURE_KEYS, *sorted(set(led.record["failures"]) - set(FAILURE_KEYS))]:
        entries = resolve(led.record, pointer("failures", key))
        if isinstance(entries, list):
            cell = "; ".join(led.text(a, key, f"entry {k + 1}", pointer("failures", key, k))
                             for k in range(len(entries))) or "none"
        else:
            cell = led.miss(a, key, "entries", pointer("failures", key))
        failures.add(key, cell)
    ne = _Panel("Panel B. Estimates that are not OK", ("Estimate", "Partition", "Status", "Reason"), wide=(3,))
    for eid in sorted(e for e, est in led.record["estimates"].items() if est.get("status") != "OK"):
        est = ("estimates", eid)
        ne.add(eid, led.text(a, eid, "partition", pointer(*est, "partition")),
               led.num(a, eid, "status", pointer(*est, "status")), led.text(a, eid, "reason", pointer(*est, "reason")))
    comps = _Panel("Panel C. Components that are not OK", ("Component", "Status", "Reason"), wide=(2,))
    for name in sorted(c for c, comp in led.record["components"].items() if comp.get("status") != "OK"):
        comps.add(name, led.num(a, name, "status", pointer("components", name, "status")),
                  led.text(a, name, "reason", pointer("components", name, "reason")))
    return _Table(a, "11", "Failures and non-estimable results: the recorded failure lists, every estimate whose "
                  "status is not OK and every component that is not OK, each with its reason.", [failures, ne, comps])


# --- figures -------------------------------------------------------------------------------------------------------

def _figure(led: _Ledger, title: str, size: tuple[float, float]) -> Any:
    from matplotlib.figure import Figure

    fig = Figure(figsize=size)
    fig.suptitle(title, fontsize=9)
    if led.synthetic:
        fig.text(0.01, 0.01, SYNTHETIC_BANNER, ha="left", va="bottom", fontsize=7, color=_ALERT)
    return fig


def _svg(fig: Any) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None})
    return buffer.getvalue()


def _forest(led: _Ledger, asset: str, title: str, xlabel: str, rows: Sequence[tuple[str, str]], *,
            ref_ptr: str | None = None, ref_label: str = "", null_ids: Sequence[str] | None = None) -> bytes:
    n = len(rows)
    fig = _figure(led, title, (7.0, 0.5 * n + 1.6))
    fig.subplots_adjust(left=0.14, right=0.58, top=0.84, bottom=0.26)
    ax = fig.add_subplot()
    for i, (label, eid) in enumerate(rows):
        y = n - 1 - i
        value, lo, hi, note = led.point(asset, label, "value", eid)
        if _plottable(value):
            ax.plot([value], [y], marker="o", color=_INK, linestyle="none")
            if _plottable(lo) and _plottable(hi):
                ax.hlines(y, lo, hi, color=_INK, linewidth=1.2)
        if null_ids is not None:
            nptr = pointer("estimates", null_ids[i], "value")
            null_text, null_value = led.num(asset, label, "null", nptr), resolve(led.record, nptr)
            if _plottable(null_value):
                ax.plot([null_value], [y], marker="x", color=_ACCENT, linestyle="none")
            note += "; null " + ("MISSING" if null_value is MISSING else null_text)
        ax.text(1.02, y, note, transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7)
    ax.set_yticks(list(range(n)))
    ax.set_yticklabels([label for label, _ in reversed(rows)])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel(xlabel)
    if ref_ptr is not None:
        ref_text, ref_value = led.num(asset, ref_label, "value", ref_ptr, "{:.2f}"), resolve(led.record, ref_ptr)
        if _plottable(ref_value):
            ax.axvline(ref_value, color=_ACCENT, linestyle="--", linewidth=1.0, label=f"{ref_label} {ref_text}")
            ax.legend(loc="upper left", fontsize=7, frameon=False, bbox_to_anchor=(0.0, -0.18))
        else:
            fig.text(0.14, 0.06, f"{ref_label}: {'MISSING' if ref_value is MISSING else ref_text}", fontsize=7)
    return _svg(fig)


def _figure6(led: _Ledger) -> bytes:
    a = "figure6"
    seed, level = _caption_numbers(led, a)
    return _forest(led, a, f"Figure 6 (panel). ρ per cell, seed {seed}, test, with {level} intervals", "ρ (test)",
                   [(cell, _rho_id(cell)) for cell in CELLS], ref_ptr="/tests/H1/threshold", ref_label="H1 threshold")


def _figure10(led: _Ledger) -> bytes:
    a = "figure10"
    seed, level = _caption_numbers(led, a)
    return _forest(led, a, f"Figure 10. Decision-span R² per cell, seed {seed}, test, with {level} intervals",
                   "Decision-span R² (x: random-subspace null)", [(cell, _span_id(cell)) for cell in CELLS],
                   null_ids=[_span_null_id(cell) for cell in CELLS])


def _figure7(led: _Ledger) -> bytes:
    a = "figure7"
    rid = _primary_rulebook(led.record)
    fig = _figure(led, "Figure 7. Coverage against fidelity per route tier, primary rulebook, test", (7.6, 4.2))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.36, wspace=0.28)
    axes = fig.subplots(1, 2)
    if rid is None:
        led.miss(a, "rulebook", "role primary", pointer("rulebooks", PRIMARY_RULEBOOK))
        for ax in axes:
            ax.text(0.5, 0.5, "MISSING: primary rulebook", ha="center", va="center", transform=ax.transAxes)
        return _svg(fig)
    for ax, metric, ylabel in zip(axes, ("fidelity", "balanced_fidelity"), ("Fidelity", "Balanced fidelity")):
        skipped = []
        for tier in ROUTES:
            base = ("rulebooks", rid, "routes", "test", tier)
            xid = led.ref(a, tier, "coverage id", pointer(*base, "coverage"))
            yid = led.ref(a, tier, f"{metric} id", pointer(*base, metric))
            x, xlo, xhi, xnote = led.point(a, tier, "coverage", xid)
            y, ylo, yhi, ynote = led.point(a, tier, metric, yid)
            if _plottable(x) and _plottable(y):
                marker, colour = _TIER_STYLE.get(tier, ("o", _INK))
                ax.plot([x], [y], marker=marker, color=colour, linestyle="none", label=tier)
                if _plottable(xlo) and _plottable(xhi):
                    ax.hlines(y, xlo, xhi, color=colour, linewidth=0.9)
                if _plottable(ylo) and _plottable(yhi):
                    ax.vlines(x, ylo, yhi, color=colour, linewidth=0.9)
            else:
                skipped.append(f"{tier}: coverage {xnote}, {ylabel.lower()} {ynote}")
        for name in _baseline_names(led.record, rid):
            row = f"baseline {name}"
            bid = led.ref(a, row, f"{metric} id", pointer("rulebooks", rid, "baselines", name, metric))
            value, _, _, note = led.point(a, row, metric, bid)
            if _plottable(value):
                ax.axhline(value, color=_ACCENT, linestyle=":", linewidth=1.0, label=f"{name} {note}")
            else:
                skipped.append(f"{name}: {note}")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Coverage (test)")
        ax.set_ylabel(f"{ylabel} (test)")
        ax.legend(loc="lower left", fontsize=6, frameon=False)
        if skipped:
            ax.text(0.0, -0.16, "Not plotted:\n" + "\n".join(skipped), transform=ax.transAxes, va="top", ha="left",
                    fontsize=6)
    return _svg(fig)


def _figures(led: _Ledger) -> dict[str, bytes]:
    import matplotlib

    matplotlib.use("Agg")
    with matplotlib.rc_context(_RC):
        return {"figure6.svg": _figure6(led), "figure7.svg": _figure7(led), "figure10.svg": _figure10(led)}


# --- the results freeze (containment: results_record.contained) ----------------------------------------------------

def _iso_date(value: Any) -> bool:
    import datetime

    try:
        datetime.date.fromisoformat(str(value))
    except ValueError:
        return False
    return True


def require_results_freeze(root: Path, record: Mapping[str, Any]) -> dict[str, Any]:
    """The production S20 entry check: S19's ``RESULTS_FREEZE.json`` binds this record, the marker chain, every
    artifact and the HG-13 approval evidence (see the module docstring). Raises :class:`RecordError` otherwise."""

    from cxr_audit.eval.expected_scope import (
        PROTOCOL_TAG,
        SCOPE_PATH,
        read_expected_scope,
        scope_sha256,
    )
    from cxr_audit.provenance import gating

    path = contained(root, FREEZE_PATH)
    if not path.is_file():
        raise RecordError(f"{FREEZE_PATH} is missing: S19 has not frozen this record (HG-13 pending); only a "
                          "synthetic draft renders without it")
    freeze = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(freeze, Mapping) or freeze.get("schema") != FREEZE_SCHEMA:
        raise RecordError(f"{FREEZE_PATH}: schema is not {FREEZE_SCHEMA}")
    problems: list[str] = []
    if freeze.get("record_path") != str(RECORD_PATH) or freeze.get("record_sha256") != record_sha256(record):
        problems.append("the record differs from the one the results freeze bound")
    bound = record["run"].get("expected_scope_sha256")
    if not is_sha256(bound) or freeze.get("expected_scope") != {"path": SCOPE_PATH, "sha256": bound}:
        problems.append(f"the record and the results freeze must both bind the S19 expected scope {SCOPE_PATH} by its "
                        f"SHA-256 ({PENDING_EXPECTED_SCOPE} until they do)")
    approval = freeze.get("approval") if isinstance(freeze.get("approval"), Mapping) else {}
    evidence = approval.get("evidence") if isinstance(approval.get("evidence"), Mapping) else {}
    if approval.get("gate") != APPROVAL_GATE or not str(approval.get("approved_by") or "").strip() \
            or not _iso_date(approval.get("date")):
        problems.append(f"the approval must record gate {APPROVAL_GATE}, the approver and an ISO date")
    try:
        source = contained(root, evidence.get("path"))
        if evidence.get("path") in (str(RECORD_PATH), FREEZE_PATH) or not source.is_file() \
                or sha256_file(source) != evidence.get("sha256"):
            problems.append(f"the {APPROVAL_GATE} approval evidence is missing, changed or not a separate file")
    except RecordError as exc:
        problems.append(f"approval evidence: {exc}")
    markers = freeze.get("markers") if isinstance(freeze.get("markers"), Mapping) else {}
    for name in MARKERS:
        try:
            gating.read_marker(root, name)                       # parses it and verifies its predecessor chain
            sha = sha256_file(contained(root, name))
        except (PermissionError, ValueError, OSError) as exc:
            problems.append(f"{name}: {exc}")
            continue
        if sha != record["run"]["markers"].get(name) or sha != markers.get(name):
            problems.append(f"{name} differs from the hash the record and the results freeze bound")
    try:                                        # Codex early review of e988c23, finding F4
        scope = read_expected_scope(contained(root, SCOPE_PATH))
        protocol, current = scope["inputs"]["protocol"]["sha256"], sha256_file(contained(root, PROTOCOL_TAG))
        if scope_sha256(scope) == bound and not protocol == current == markers.get(PROTOCOL_TAG) \
                == record["run"]["markers"].get(PROTOCOL_TAG):        # an unbound scope is refused above
            problems.append(f"the expected scope was derived under the protocol tag marker {protocol}, which must be "
                            f"the current {PROTOCOL_TAG} ({current}) that the record and the results freeze bind")
    except (RecordError, OSError) as exc:
        problems.append(f"expected scope: {exc}")
    if freeze.get("artifacts") != {aid: art.get("sha256") for aid, art in record["artifacts"].items()}:
        problems.append("the artifact inventory differs from the one the results freeze bound")
    for aid, art in sorted(record["artifacts"].items()):
        try:
            source = contained(root, art.get("path"))
            if not source.is_file() or sha256_file(source) != art.get("sha256"):
                problems.append(f"artifacts/{aid}: {art.get('path')} is missing or changed")
        except RecordError as exc:
            problems.append(f"artifacts/{aid}: {exc}")
    if problems:
        raise RecordError(f"S20 refused: {len(problems)} results-freeze problem(s): " + "; ".join(problems[:12]))
    return {"path": FREEZE_PATH, "sha256": sha256_file(path), "approval_date": str(approval["date"])}


# --- public rulebook files -----------------------------------------------------------------------------------------

def _public_rulebooks(record: Mapping[str, Any], run_root: Path) -> tuple[dict[str, bytes], list[dict[str, str]]]:
    """Public rulebook files to copy (contained, hash-checked, class ``aggregate`` under ``rules/`` only) and those
    not copied, with reasons."""

    copied: dict[str, bytes] = {}
    skipped: list[dict[str, str]] = []
    for rid in sorted(record["rulebooks"]):
        aid = record["rulebooks"][rid].get("public_file")
        art = record["artifacts"].get(aid) if isinstance(aid, str) else None
        reason = ""
        if not isinstance(art, Mapping):
            reason = "not listed in artifacts"
        elif art.get("class") != "aggregate":
            reason = f"class {art.get('class')}: never copied into the bundle"
        elif not _public_path(art.get("path")):
            reason = f"path {art.get('path')!r} is not a public rulebook file (rules/, .json, .md or .tex)"
        else:
            source = contained(run_root, art["path"])
            if not source.is_file():
                reason = "absent under the run root"
            elif sha256_file(source) != art["sha256"]:
                raise RecordError(f"artifacts/{aid}: {art['path']} does not match the SHA-256 in the record")
            else:
                name = f"rulebooks/{rid.replace(':', '_')}.public{PurePosixPath(str(art['path'])).suffix}"
                copied[name] = source.read_bytes()
        if reason:
            skipped.append({"rulebook": rid, "artifact": str(aid), "reason": reason})
    return copied, skipped


def _public_path(rel: Any) -> bool:
    if not artifact_path_ok(rel):
        return False
    path = PurePosixPath(rel)
    return path.parts[0] == PUBLIC_ROOT and path.suffix in PUBLIC_SUFFIXES and not set(path.parts) & set(RESTRICTED_PARTS)


# --- stage entry ---------------------------------------------------------------------------------------------------

def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _provenance_files(led: _Ledger) -> dict[str, bytes]:
    doc = {"schema": PROVENANCE_SCHEMA, "record_sha256": led.sha, "synthetic": led.synthetic, "entries": led.entries,
           "missing": led.placements}
    columns = ("asset", "row", "column", "pointer", "printed", "via", "format", "record_sha256")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows([["" if entry[c] is None else entry[c] for c in columns] for entry in led.entries])
    missing = "".join(f"{ptr}\n" for ptr in sorted(led.missing))
    return {"number_provenance.json": _json_bytes(doc), "number_provenance.csv": buffer.getvalue().encode("utf-8"),
            "missing.txt": missing.encode("utf-8")}


def _same_bundle(out: Path, files: Mapping[str, bytes]) -> bool:
    """``out`` holds exactly these files, byte for byte (by SHA-256), and nothing else."""

    if not out.is_dir() or not (out / ASSETS).is_file():
        return False
    present = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() or p.is_symlink()}
    if present != set(files):
        return False
    return all(not (out / PurePosixPath(n)).is_symlink() and sha256_file(out / PurePosixPath(n)) == sha256_bytes(data)
               for n, data in files.items())


def _publish(out: Path, files: Mapping[str, bytes]) -> str:
    """Publish the bundle so that a power cut never leaves an inventory without its payloads (Codex review of 435d1c6,
    finding 5; ADR-0004 decision 36). Every payload is written, ``fsync``-ed and re-read against its hash in a fresh
    ``.<name>.partial-*`` folder beside ``out``, ``assets.json`` last; only then is that folder renamed to ``out``. A
    bundle already at ``out`` is never rewritten in place: an identical complete one is verified and reused
    (``"reused"``), anything else is preserved and refused. A failed attempt stays behind as explicit evidence."""

    import tempfile

    from cxr_audit.provenance.status import fsync_dir

    for name in files:
        if not artifact_path_ok(name):
            raise RecordError(f"output {name!r} would leave the bundle folder")
    if out.is_symlink():
        raise RecordError(f"{out} is a symbolic link; refuse to publish through it")
    if out.exists():
        if _same_bundle(out, files):
            return "reused"
        raise RecordError(f"{out} already holds a different or incomplete bundle; it is preserved, never overwritten "
                          "(publish the new bundle to another out_dir)")
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=f".{out.name}.partial-", dir=out.parent))
    base = partial.resolve(strict=True)
    order = [n for n in sorted(files) if n != ASSETS] + [ASSETS]            # the inventory only after its payloads
    folders = {partial}
    for name in order:
        path = partial / PurePosixPath(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.parent.resolve(strict=True).is_relative_to(base):
            raise RecordError(f"output {name!r} would leave the bundle folder")
        with open(path, "xb") as handle:
            handle.write(files[name])
            handle.flush()
            os.fsync(handle.fileno())
        folders.add(path.parent)
    for name in order:
        if sha256_file(partial / PurePosixPath(name)) != sha256_bytes(files[name]):
            raise RecordError(f"output {name!r} differs from its declared hash after writing; the attempt in "
                              f"{partial.name} is kept as evidence")
    for folder in sorted(folders, key=lambda f: len(f.parts), reverse=True):
        fsync_dir(folder)
    if out.exists() or out.is_symlink():
        raise RecordError(f"{out} appeared during publication; the attempt in {partial.name} is kept as evidence")
    os.chmod(partial, 0o755)
    os.rename(partial, out)
    fsync_dir(out.parent)
    return "published"


def manuscript_bundle(run_root: str | os.PathLike[str] | None = None, out_dir: str | os.PathLike[str] | None = None,
                      *, allow_synthetic: bool = False, **options: Any) -> dict[str, Any]:
    """S20: write Tables 4, 5, 7, 8, 9, 11, Figures 6, 7, 10, the provenance map and ``assets.json``.

    Reads ``<run_root>/results/RESULTS_RECORD.json`` and writes to ``out_dir`` (default
    ``<run_root>/manuscript_bundle``). From the CLI, ``run_root`` defaults to ``artifacts/<run_id>``. A synthetic record
    is refused (:class:`RecordError`) unless ``allow_synthetic=True`` and renders as a synthetic draft; any other
    record needs the complete results freeze (:func:`require_results_freeze`).
    """

    unknown = set(options) - {"run_id"}
    if unknown:
        raise TypeError(f"manuscript_bundle: unknown options {sorted(unknown)}")
    if run_root is None:
        if not options.get("run_id"):
            raise ValueError("S20 needs run_root or --run-id")
        from cxr_audit.config import repo_root

        run_root = repo_root() / "artifacts" / str(options["run_id"])
    root = Path(run_root)
    record = load(contained(root, str(RECORD_PATH)), allow_synthetic=allow_synthetic, run_root=root)
    freeze = None if record["synthetic"] else require_results_freeze(root, record)
    mode = "synthetic_draft" if record["synthetic"] else "production"
    out = Path(out_dir) if out_dir is not None else root / DEFAULT_OUT
    led = _Ledger(record)
    files: dict[str, bytes] = {}
    for build in (_table4, _table5, _table7, _table8, _table9, _table11):
        table = build(led)
        files[f"{table.key}.tex"] = _latex(table, led.sha, led.synthetic).encode("utf-8")
        files[f"{table.key}.md"] = _markdown(table, led.sha, led.synthetic).encode("utf-8")
    files.update(_figures(led))
    rulebooks, not_copied = _public_rulebooks(record, root)
    files.update(rulebooks)
    files.update(_provenance_files(led))
    hashes = {name: sha256_bytes(data) for name, data in sorted(files.items())}
    files[ASSETS] = _json_bytes({"schema": ASSETS_SCHEMA, "record_sha256": led.sha, "synthetic": led.synthetic,
                                        "mode": mode, "results_freeze": freeze, "assets": hashes,
                                        "not_copied": not_copied, "missing": len(led.missing),
                                        "proposed_ids": PROPOSED_IDS})
    publication = _publish(out, files)
    return {"stage": "S20", "record_sha256": led.sha, "synthetic": led.synthetic, "mode": mode,
            "results_freeze": freeze, "out_dir": str(out), "publication": publication,
            "assets": {**hashes, ASSETS: sha256_bytes(files[ASSETS])},
            "missing": sorted(led.missing), "not_copied": not_copied}
