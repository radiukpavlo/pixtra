"""PI FINAL 20261120-1655 additions: release points, provisional output layout, NOT RUN declarations, cut-off and the
proposed slot names (integrator rulings 20261120-151100Z on the lane's plan 150434Z).

Every addition is exploratory and post hoc (FINAL 1655 item 3): a table that prints an addition result carries
:data:`common.POST_HOC_LABEL` in its caption (``supp_tables.require_post_hoc_label``, LOW-1), and the case
figure's record asserts it (``label``). Release points, one per addition, each tier A on the integrator's go:

* ISIC (``isic2017``, seed 1; seeds 2-3 travel inside, as in FINAL 1642 B): ``attribution``, ``ham10000``,
  ``case_figure``, ``new_fits``;
* CXR (``cxr_prelim``): ``attribution``, ``chexlocalize``.

A point carries EITHER its producer outputs plus the producer receipt (``outputs``: every copied output with its
SHA-256, and no other entry except a point's named-but-not-released files, :data:`UNRELEASED`; a key may carry the
point's own directory as a prefix, :func:`receipt_name`; ``amendment_row`` and ``plan``: the dated row and the
reviewed plan, item 3) OR one
``NOT_RUN_DECLARATION.json`` alone, whose ``record`` is a file by Claude main or the stand-in integrator (ruling Q1).
EVERY results release, of these points and of the four existing ones, must be created and pass-noted no later than
:data:`common.AGGREGATE_CUTOFF` (:func:`cutoff_problem`, applied in release.py; Claude main 151043Z section 2).
A declaration is exempt: it reports a miss, so it may come after the cut-off (Claude main 150744Z section 3).

Value pointers, one producer at a time (integrator 213010Z), each read from the producer's code through
``git show``, never from a released file (:func:`value_slot`): the ISIC attribution benchmark (attrib_benchmark.py at
533b653); the CXR attribution benchmark and aggregate grids (s18_attrib_benchmark.py at 7aee5cb); CheXlocalize
(s18b_chexlocalize.py and chexlocalize_eval.py at 21cf0433; integrator 214619Z under PI FINAL 2344). Every other addition
is still PROVISIONAL: its output names follow the lane's plan (150434Z section 2)
and its slots print ``not run`` (declaration) or stay MISSING until its producer's layout commit.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from . import contracts as K
from . import seeds_isic as SI
from .common import (
    AGGREGATE_CUTOFF,
    CELLS,
    CXR,
    ISIC,
    ISIC_PATTERNS,
    POST_HOC_LABEL,
    RefuseError,
)
from .ledger import MISSING, NOT_RUN, OK, Ledger, Ref, Resolved, Slot

# ---------------------------------------------------------------------------------------------- release points
DIRS = {(ISIC, "attribution"): "attribution", (ISIC, "ham10000"): "external_ham10000",
        (ISIC, "case_figure"): "case_figure", (ISIC, "new_fits"): "new_fits",
        (CXR, "attribution"): "attribution", (CXR, "chexlocalize"): "chexlocalize"}
POINTS = {ISIC: tuple(p for s, p in DIRS if s == ISIC), CXR: tuple(p for s, p in DIRS if s == CXR)}
# new_fits carries one receipt per seed (newtrain_analyze.py at 461e631 l.159, l.198: results/seed<s>/RECEIPT);
# RECEIPTS names the seed-1 receipt, whose presence marks the point as released (slots(), the table gate)
RECEIPTS = {(ISIC, "attribution"): "ATTRIBUTION_RECEIPT.json", (ISIC, "ham10000"): "HAM_RECEIPT.json",
            (ISIC, "case_figure"): "CASE_FIGURE_RECORD.json",
            (ISIC, "new_fits"): "seed1/NEWTRAIN_ANALYZE_RECEIPT.json",
            (CXR, "attribution"): "ATTRIBUTION_RECEIPT.json",
            (CXR, "chexlocalize"): "CHEXLOCALIZE_RELEASE_RECEIPT.json"}
NEW_FITS_RECEIPT = re.compile(r"seed(?P<seed>[123])/NEWTRAIN_ANALYZE_RECEIPT\.json")
NEW_FITS_SEEDS = (1, 2, 3)
NEW_FITS_CELLS = ("cnxt_grid2", "cnxt_grid8", "rn50_grid2", "rn50_grid8", "cnxt_cbm", "rn50_cbm")  # NEW_CELL_IDS
_BB = r"(?P<bb>cnxt|rn50)"
OUTPUTS = {  # output names relative to the point's directory (reviewed per producer; see the pointer comments)
    (ISIC, "attribution"): (r"ATTRIBUTION_BENCHMARK\.json",),
    (CXR, "attribution"): (r"ATTRIBUTION_BENCHMARK\.json", r"AGGREGATE_GRIDS\.json"),
    (ISIC, "ham10000"): (r"DHASH_AUDIT_SUMMARY\.json", r"HAM_RESULTS\.json"),
    # NEW LANE 2's blind release script (b51cb146; plan 181938Z section 3): the aggregates and a bare-name receipt
    (CXR, "chexlocalize"): (r"CHEXLOCALIZE_AGGREGATES\.json",),
    # newtrain_analyze.py at 461e631 l.177-190: seed<s>/<cell>.json for the six NEW_CELL_IDS, and seed<s>/contrasts.json
    (ISIC, "new_fits"): (r"seed(?P<seed>[123])/" + _BB + r"_(?P<model>grid2|grid8|cbm)\.json",
                         r"seed(?P<seed>[123])/contrasts\.json"),
    (ISIC, "case_figure"): (r"fig_isic_cases\.(?P<ext>pdf|svg)",),
}
# Integrator 182207Z (ruling on NEW LANE 1 181831Z step C item 3): the producer's receipts carry no amendment_row or
# plan, and cannot be edited. For new_fits only, FINAL 1655 item 3 is checked against these pinned citations, which
# RELEASE.json release_rule must contain in full (release.py load_release, :func:`release_rule_problem`).
NEW_FITS_PLAN = ("requests/20261120-150815Z_NEW_LANE_1_to_standin_integrator_ISIC_CBM_GRID_ABLATION_PI1655_PLAN.md",
                 "893d9951f61f070ef6125e9f16b8f7862ebebcc02e319c1789c25576bd9d63b2")
NEW_FITS_ROWS = ("0e4331fa17f369176df3d39e9d10c95f993c9b10", "a72aa2dce72acd1bb53d7403c470851e8fabb311")  # amendments l.150
# HAM10000 (PI FINAL 2038; Claude main 200540Z): the producer receipt carries amendment_row and plan (ham_external.py at
# 1ff3e7a l.181-187), so the generic receipt checks apply; release_rule must also cite the reviewed plan and its
# addendum in full (:func:`release_rule_problem`) and the receipt's own amendment_row (:func:`_check_ham10000`; the
# row commit is not known before the row is entered, so it is matched to the receipt, not pinned)
HAM_PLAN = ("requests/20261121-181816Z_ISIC_lane_to_Claude_main_CC_standin_integrator_PI_FINAL_2011_HAM10000_EVALUATION_PLAN_MELUXINA_J1_AUDIT_J2_SEED1_FOUR_CELLS_FOR_REVIEW.md",
            "dcf5d6bb23d379afa9dac18e684b580eaf1166b3aafa09cb5267e1cd226baf87")
HAM_ADDENDUM = ("requests/20261121-183055Z_ISIC_lane_to_Claude_main_CC_standin_integrator_HAM10000_PLAN_ADDENDUM_1_REVIEW_FINDINGS_M2_M3_M4_L1_L3_N1_N2_ROW_TEXT_WITH_M1_GAPS.md",
                "0327259d1d56c8ec43719d1463b9ad8c9103d60f2645b98a1b484224d98b65ca")
HAM_RESULTS = "HAM_RESULTS.json"
HAM_AUDIT = "DHASH_AUDIT_SUMMARY.json"
# Named but not released (205836Z section 2 (iii); integrator 205939Z): receipt entries for files that stay on the run
# root. Only the ISIC attribution per-cell files (attrib_benchmark.py at 533b653, l.444); the allowlist stays at the
# benchmark and the receipt (PI FINAL 2253; plan 150434Z section 2.1). Any other uncopied receipt entry is refused.
UNRELEASED = {(ISIC, "attribution"): (r"cells/[^/]+\.json",)}
DECLARATION = "NOT_RUN_DECLARATION.json"
FIGURE_FILES = frozenset({"results/case_figure/fig_isic_cases.pdf", "results/case_figure/fig_isic_cases.svg"})
DECLARATION_KEYS = {"addition", "reason", "decided_by", "record", "created_utc"}
# decided_by names the deciding authority, e.g. "Claude main 150744Z section 3 and PI FINAL 0938" (integrator 151700Z)
DECIDED_BY_PREFIXES = ("Claude main", "stand-in integrator", "PI FINAL")
_RECORD = re.compile(r"requests/\d{8}-\d{6}Z_(?P<author>Claude_main|standin_integrator)_to_[A-Za-z0-9_.-]+\.md "
                     r"\(sha256 [0-9a-f]{64}\)")
_PASS_NOTE = re.compile(r"requests/(?P<stamp>\d{8}-\d{6}Z)_[A-Za-z0-9_.-]+\.md \(sha256 [0-9a-f]{64}\)")
_UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
_SHA = re.compile(r"[0-9a-f]{64}")
CASE_LICENCES = frozenset({"CC0-1.0", "CC-BY-4.0"})     # CC0 / CC BY only (FINAL 1655 item 15); never CC BY-NC
CASE_OUTCOMES = ("TP", "FN", "FP", "TN")                 # the figure's panel order
# Claude main 155532Z (case figure Q1, option A): a stratum without an eligible image is recorded, never substituted.
# Integrator 161536Z (MEDIUM-3): the producer's code word and its ruled disposition sentence (case_figure_render.py:206)
EMPTY_DISPOSITION = "no eligible CC0/CC BY image"
UNREACHABLE_DISPOSITION = "no usable licence answer before an eligible image"
EMPTY_CODES = {"empty": EMPTY_DISPOSITION, "no_candidates": EMPTY_DISPOSITION, "unreachable": UNREACHABLE_DISPOSITION}
EMPTY_KEYS = ("outcome", "disposition", "code", "n_walked")
# Claude main 160151Z: every panel carries these keys (the walked count of an empty stratum is never read here)
PANEL_KEYS = ("source", "split", "licence", "outcome", "isic_id", "attribution", "retrieved_utc", "label",
              "prediction", "heldout_fold")   # + label, prediction, heldout_fold: Claude main 161504Z
REASON_MAX = 300                                         # N6 (Claude main 160025Z section 1): printable ASCII


def valid_utc(text: Any) -> bool:
    """N1 (review 155901Z): YYYY-MM-DDTHH:MM:SSZ that is also a real calendar time (a strptime round trip)."""
    if not isinstance(text, str) or not _UTC.fullmatch(text):
        return False
    try:
        parsed = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
        return parsed.strftime("%Y-%m-%dT%H:%M:%SZ") == text
    except ValueError:
        return False


def is_addition(study: str, point: str) -> bool:
    return (study, point) in DIRS


def directory(study: str, point: str) -> str:
    return f"results/{DIRS[(study, point)]}/"


def addition_of_path(study: str, relpath: str) -> str | None:
    """The addition point whose directory holds ``relpath`` (None for a path of the four existing points)."""
    for (s, p), d in DIRS.items():
        if s == study and relpath.startswith(f"results/{d}/"):
            return p
    return None


def path_allowed(study: str, point: str, relpath: str) -> bool:
    """Is ``relpath`` an allowed file of this addition point (declaration, receipt or a provisional output)?"""
    d = directory(study, point)
    if not relpath.startswith(d):
        return False
    name = relpath[len(d):]
    if name in (DECLARATION, RECEIPTS[(study, point)]):
        return True
    if (study, point) == (ISIC, "new_fits") and NEW_FITS_RECEIPT.fullmatch(name):
        return True
    return any(re.fullmatch(pat, name) for pat in OUTPUTS[(study, point)])


def receipt_name(study: str, point: str, key: Any) -> str:
    """A receipt ``outputs`` key as a name relative to the point's directory (205836Z section 2 (i)). Producers write
    the bare name (CheXlocalize), ``<dir>/<name>`` (ISIC attribution) or ``results/<dir>/<name>`` (CXR attribution);
    only the point's own directory is stripped, so any other prefix stays and is refused as an unknown entry."""
    if not isinstance(key, str):
        raise RefuseError(f"{point}: a receipt outputs key must be a string")
    d = DIRS[(study, point)]
    for prefix in (f"results/{d}/", f"{d}/"):
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def is_figure_file(study: str, point: str, relpath: str) -> bool:
    """The ONE non-JSON exception (ruling Q3): the two case-figure files, for the ISIC case_figure point only."""
    return study == ISIC and point == "case_figure" and relpath in FIGURE_FILES


# ---------------------------------------------------------------------------------------------- checks
def cutoff_problem(created_utc: Any, pass_note: Any) -> str | None:
    """The cut-off of EVERY results release (PI FINAL 0938; Claude main 150744Z section 3, 151043Z section 2):
    created_utc and the leading UTC stamp of the pass-note file name both no later than AGGREGATE_CUTOFF.
    RELEASE.json's pass_note names the PRODUCER pass note, which exists before the folder; Claude main's later
    check of the folder itself governs (its header time; the integrator checks it against the cut-off before each
    tier A go, 154800Z section 2). This test is therefore a necessary condition, not the whole rule."""
    if not valid_utc(created_utc):
        return "created_utc must be a real calendar time YYYY-MM-DDTHH:MM:SSZ"
    if created_utc > AGGREGATE_CUTOFF:
        return f"created_utc {created_utc} is after the cut-off {AGGREGATE_CUTOFF}"
    m = _PASS_NOTE.fullmatch(pass_note) if isinstance(pass_note, str) else None
    if m is None:
        return "pass_note must read 'requests/<YYYYMMDD-HHMMSSZ>_<name>.md (sha256 <64 hex>)'"
    s = m.group("stamp")
    stamp = f"{s[0:4]}-{s[4:6]}-{s[6:8]}T{s[9:11]}:{s[11:13]}:{s[13:15]}Z"
    if not valid_utc(stamp):
        return f"the pass-note stamp {s} is not a real calendar time"
    if stamp > AGGREGATE_CUTOFF:
        return f"the pass note {s} is after the cut-off {AGGREGATE_CUTOFF}"
    return None


def release_rule_problem(study: str, point: str, rule: Any, paths: set[str]) -> str | None:
    """Integrator 182207Z: a new_fits results release must cite in release_rule the plan's full sha256 and both full
    row commits (:data:`NEW_FITS_PLAN`, :data:`NEW_FITS_ROWS`). Claude main 200540Z: a ham10000 results release must
    cite the plan's and the addendum's full sha256 (:data:`HAM_PLAN`, :data:`HAM_ADDENDUM`); its third role, the
    receipt's amendment_row, is checked with the receipt in :func:`_check_ham10000`. The problem names the missing
    item by role, never the rule's text. Other points, and a NOT_RUN declaration, are not concerned."""
    if is_declaration_release(study, point, paths):
        return None
    text = rule if isinstance(rule, str) else ""
    if (study, point) == (ISIC, "new_fits"):
        roles, why = ((("the plan sha256", NEW_FITS_PLAN[1]), ("row commit 1", NEW_FITS_ROWS[0]),
                       ("row commit 2", NEW_FITS_ROWS[1])), "FINAL 1655 item 3 for new_fits (integrator 182207Z)")
    elif (study, point) == (ISIC, "ham10000"):
        roles, why = ((("the plan sha256", HAM_PLAN[1]), ("the addendum sha256", HAM_ADDENDUM[1])),
                      "the reviewed plan for ham10000 (Claude main 200540Z)")
    else:
        return None
    missing = [role for role, value in roles if value not in text]
    if missing:
        return f"release_rule must cite {why}: missing {', '.join(missing)}"
    return None


def is_declaration_release(study: str, point: str, paths: set[str]) -> bool:
    return is_addition(study, point) and paths == {directory(study, point) + DECLARATION}


def check_release(study: str, point: str, files: dict[str, Any], *, release_rule: Any = None) -> None:
    """``files``: relpath -> (sha256, parsed JSON or None for a figure file). RefuseError on any problem. The
    cut-off is checked in release.py for every results release; ``release_rule`` (the manifest's) is used by the
    ham10000 check only."""
    d = directory(study, point)
    decl = d + DECLARATION
    if decl in files:
        if len(files) != 1:
            raise RefuseError(f"{point}: a NOT_RUN declaration is the only file of its release")
        _check_declaration(point, files[decl][1])
        return
    if (study, point) == (ISIC, "new_fits"):
        _check_new_fits(files)
        return
    rp = d + RECEIPTS[(study, point)]
    if rp not in files:
        raise RefuseError(f"{point}: the producer receipt {rp} is required")
    receipt = files[rp][1]
    outputs = receipt.get("outputs") if isinstance(receipt, dict) else None
    if not isinstance(outputs, dict) or not outputs:
        raise RefuseError(f"{rp}: outputs must name every output file with its sha256")
    for key in ("amendment_row", "plan"):                # FINAL 1655 item 3: the dated row and the reviewed plan
        if not isinstance(receipt.get(key), str) or not receipt[key].strip():
            raise RefuseError(f"{rp}: {key} must name the dated row / reviewed plan")
    copied = {p[len(d):]: sha for p, (sha, _) in files.items() if p != rp}
    named: dict[str, Any] = {}
    for key, sha in outputs.items():
        name = receipt_name(study, point, key)
        if name in named:
            raise RefuseError(f"{rp}: outputs name {name!r} twice")
        named[name] = sha
    if not set(copied) <= set(named):
        raise RefuseError(f"{rp}: outputs {sorted(named)} are not exactly the copied files {sorted(copied)}")
    unreleased = UNRELEASED.get((study, point), ())
    for name in sorted(set(named) - set(copied)):
        if not any(re.fullmatch(pat, name) for pat in unreleased):
            raise RefuseError(f"{rp}: outputs {sorted(named)} are not exactly the copied files {sorted(copied)} "
                              f"({name!r} is neither copied nor a named-but-not-released file of {point})")
    for name, sha in copied.items():
        if named[name] != sha:
            raise RefuseError(f"{rp}: outputs/{name} does not bind the copied file")
    if point == "case_figure":
        _check_case_figure(rp, receipt, copied)
    if (study, point) == (ISIC, "ham10000"):
        _check_ham10000(files, release_rule)


def _check_ham10000(files: dict[str, Any], release_rule: Any) -> None:
    """Claude main 200540Z (Package P plan 200458Z section 2), after the generic receipt checks: the producer's
    schemas, point, seed 1, the ``full`` variant (PI FINAL 2038 (a)), the non-linked primary and full sensitivity
    subsets (b), the lesion_id bootstrap unit (c), the audit counted in images; HAM_RESULTS binds the copied audit by
    its sha256; the non-linked count equals the audit's, and the four cells' subset counts agree; the required
    pointers of contracts.HAM_REQUIRED; release_rule contains the receipt's amendment_row. Claude main 204242Z
    section 2 (review 203945Z NIT-B and NIT-E): every count compared here is an integer (a refusal by name, not a
    TypeError); the receipt's plan names the reviewed plan (:data:`HAM_PLAN`); the full-set image count equals the
    audit's n_images. A refusal names keys and roles only, never a value."""
    d = directory(ISIC, "ham10000")
    rp = d + RECEIPTS[(ISIC, "ham10000")]
    receipt = files[rp][1]
    for name in (HAM_AUDIT, HAM_RESULTS):
        if d + name not in files:
            raise RefuseError(f"ham10000: {name} is required")
        if not isinstance(files[d + name][1], dict):
            raise RefuseError(f"{d}{name}: top level is not a JSON object")
    audit_sha, audit = files[d + HAM_AUDIT]
    res = files[d + HAM_RESULTS][1]
    for doc, kind, where in ((receipt, "receipt", rp), (audit, "audit", d + HAM_AUDIT), (res, "results", d + HAM_RESULTS)):
        miss = K.missing_pointers(doc, kind, K.HAM_REQUIRED)
        if miss:
            raise RefuseError(f"{where}: missing {', '.join(miss)}")
    expect = ((receipt, rp, "schema", K.HAM_RECEIPT_SCHEMA), (receipt, rp, "point", "ham10000"),
              (audit, d + HAM_AUDIT, "schema", K.HAM_AUDIT_SCHEMA), (audit, d + HAM_AUDIT, "point", "ham10000"),
              (audit, d + HAM_AUDIT, "links_count", "images"),
              (res, d + HAM_RESULTS, "schema", K.HAM_RESULTS_SCHEMA), (res, d + HAM_RESULTS, "point", "ham10000"),
              (res, d + HAM_RESULTS, "variant", "full"), (res, d + HAM_RESULTS, "primary_subset", "non_linked"),
              (res, d + HAM_RESULTS, "sensitivity_subset", "full"))
    for doc, where, key, want in expect:
        if doc[key] != want:
            raise RefuseError(f"{where}: {key} must be {want!r}")
    if not isinstance(receipt["plan"], str) or HAM_PLAN[0] not in receipt["plan"]:
        raise RefuseError(f"{rp}: plan must name the reviewed plan (additions.HAM_PLAN)")
    if type(res["seed"]) is not int or res["seed"] != 1:
        raise RefuseError(f"{d}{HAM_RESULTS}: seed must be the integer 1")
    if res["bootstrap"]["unit"] != "lesion_id":
        raise RefuseError(f"{d}{HAM_RESULTS}: bootstrap/unit must be 'lesion_id'")
    if res["audit_summary_sha256"] != audit_sha:
        raise RefuseError(f"{d}{HAM_RESULTS}: audit_summary_sha256 does not bind the copied {HAM_AUDIT}")
    n = res["subset_n_images"]
    counts = [(d + HAM_AUDIT, f"/{k}", audit[k]) for k in ("n_images", "n_nonlinked")]
    counts += [(d + HAM_RESULTS, f"/subset_n_images/{s}", n[s]) for s in K.HAM_SUBSETS]
    counts += [(d + HAM_RESULTS, f"/cells/{c}/subsets/{s}/{key}", res["cells"][c]["subsets"][s][key])
               for c in CELLS for s in K.HAM_SUBSETS for key in ("n_images", "n_mel", "n_lesions")]
    for where, pointer, value in counts:
        if type(value) is not int:
            raise RefuseError(f"{where}: {pointer} must be an integer count")
    if n["non_linked"] != audit["n_nonlinked"]:
        raise RefuseError(f"{d}{HAM_RESULTS}: subset_n_images/non_linked differs from the audit's n_nonlinked")
    if n["full"] != audit["n_images"]:
        raise RefuseError(f"{d}{HAM_RESULTS}: subset_n_images/full differs from the audit's n_images")
    for s in K.HAM_SUBSETS:
        for key in ("n_images", "n_mel", "n_lesions"):
            got = {res["cells"][c]["subsets"][s][key] for c in CELLS}
            if len(got) != 1 or (key == "n_images" and got != {n[s]}):
                raise RefuseError(f"{d}{HAM_RESULTS}: the four cells disagree on subsets/{s}/{key}"
                                  + (" or differ from subset_n_images" if key == "n_images" else ""))
    row = receipt["amendment_row"]
    if not isinstance(row, str) or not row.strip() or not isinstance(release_rule, str) or row not in release_rule:
        raise RefuseError("release_rule must cite the reviewed plan for ham10000 (Claude main 200540Z): missing "
                          "the receipt's amendment_row")


def _check_new_fits(files: dict[str, Any]) -> None:
    """NEW LANE 1 181831Z step C with the integrator's 182207Z (results release of new_fits): exactly three per-seed
    receipts (seeds 1-3); each binds exactly its own seed's seven files (the six cells and contrasts.json) by sha256;
    together they bind every copied output. Each receipt carries the producer's schema and its own seed; each cell file
    names its cell and seed, contrasts.json its seed; every file carries the required pointers of
    contracts.NEW_FITS_REQUIRED (a refusal names the pointer, never a value). The receipts' code_sha256 is never compared
    across seeds (seeds 2-3 ran at 461e631, seed 1 at 3ba7cf3). FINAL 1655 item 3 is checked on release_rule
    (:func:`release_rule_problem`), not on the receipts."""
    d = directory(ISIC, "new_fits")
    receipts: dict[int, tuple[str, Any]] = {}
    for p, (_sha, doc) in files.items():
        m = NEW_FITS_RECEIPT.fullmatch(p[len(d):])
        if m:
            receipts[int(m["seed"])] = (p, doc)
    if sorted(receipts) != list(NEW_FITS_SEEDS):
        raise RefuseError(f"new_fits: one producer receipt per seed is required, seed<s>/NEWTRAIN_ANALYZE_RECEIPT.json "
                          f"for seeds {list(NEW_FITS_SEEDS)} (found seeds {sorted(receipts)})")
    copied = {p[len(d):]: (sha, doc) for p, (sha, doc) in files.items()
              if not NEW_FITS_RECEIPT.fullmatch(p[len(d):])}
    bound: set[str] = set()
    for s, (rp, receipt) in sorted(receipts.items()):
        if not isinstance(receipt, dict):
            raise RefuseError(f"{rp}: the receipt is not a JSON object")
        if receipt.get("schema") != K.NEW_FITS_SCHEMA:
            raise RefuseError(f"{rp}: schema must be {K.NEW_FITS_SCHEMA!r}")
        if type(receipt.get("seed")) is not int or receipt["seed"] != s:
            raise RefuseError(f"{rp}: seed must be the integer {s} of its path")
        miss = K.missing_pointers(receipt, "receipt")
        if miss:
            raise RefuseError(f"{rp}: missing {', '.join(miss)}")
        outputs = receipt["outputs"]
        if not isinstance(outputs, dict):
            raise RefuseError(f"{rp}: outputs must name every output file with its sha256")
        own = {f"seed{s}/{c}.json" for c in NEW_FITS_CELLS} | {f"seed{s}/contrasts.json"}
        named: dict[str, Any] = {}
        for key, sha in outputs.items():
            name = receipt_name(ISIC, "new_fits", key)
            if name in named:
                raise RefuseError(f"{rp}: outputs name {name!r} twice")
            named[name] = sha
        if set(named) != own:
            raise RefuseError(f"{rp}: outputs must bind exactly the seven files of seed {s} ({sorted(own)}); "
                              f"they name {sorted(named)}")
        for name in sorted(own):
            if name not in copied:
                raise RefuseError(f"{rp}: outputs/{name} is not copied")
            if copied[name][0] != named[name]:
                raise RefuseError(f"{rp}: outputs/{name} does not bind the copied file")
        bound |= own
    if set(copied) != bound:
        raise RefuseError(f"new_fits: the copied outputs are not exactly the files the three receipts bind "
                          f"(unbound: {sorted(set(copied) - bound)})")
    for name, (_sha, doc) in sorted(copied.items()):
        seed_dir, fname = name.split("/", 1)
        s = int(seed_dir[len("seed"):])
        if not isinstance(doc, dict):
            raise RefuseError(f"{d}{name}: top level is not a JSON object")
        stem = fname[:-len(".json")]
        kind = "contrasts" if stem == "contrasts" else ("cbm" if stem.endswith("_cbm") else "grid")
        miss = K.missing_pointers(doc, kind)
        if miss:
            raise RefuseError(f"{d}{name}: missing {', '.join(miss)}")
        if type(doc.get("seed")) is not int or doc["seed"] != s:
            raise RefuseError(f"{d}{name}: /seed must be the integer {s} of its path")
        if kind != "contrasts" and doc.get("cell") != stem:
            raise RefuseError(f"{d}{name}: /cell must be {stem!r}, the file's name")


def _check_declaration(point: str, doc: Any) -> None:
    if not isinstance(doc, dict) or set(doc) != DECLARATION_KEYS:
        raise RefuseError(f"{DECLARATION}: keys must be exactly {sorted(DECLARATION_KEYS)}")
    if doc["addition"] != point:
        raise RefuseError(f"{DECLARATION}: addition {doc['addition']!r} is not this release's point {point!r}")
    reason = doc["reason"]
    # N6 (Claude main 160025Z section 1): the reason is printed into slot_status.tsv and not_run.txt, so it is bounded
    # to at most 300 printable ASCII characters (no digit ban: dates and commit ids may appear)
    if (not isinstance(reason, str) or not reason.strip() or len(reason) > REASON_MAX
            or not all(" " <= ch <= "~" for ch in reason)):
        raise RefuseError(f"{DECLARATION}: reason must be a non-empty string of at most {REASON_MAX} printable ASCII "
                          "characters")
    if not valid_utc(doc["created_utc"]):                  # N3 (review 155901Z)
        raise RefuseError(f"{DECLARATION}: created_utc must be a real calendar time YYYY-MM-DDTHH:MM:SSZ")
    m = _RECORD.fullmatch(doc["record"]) if isinstance(doc["record"], str) else None
    if m is None:          # ruling Q1: never a record by a producer lane alone
        raise RefuseError(f"{DECLARATION}: record must be a requests/ file by Claude main or the stand-in integrator, "
                          "'requests/<stamp>_<Claude_main|standin_integrator>_to_<...>.md (sha256 <64 hex>)'")
    dec = doc["decided_by"]
    if not isinstance(dec, str) or not dec.strip() or not dec.startswith(DECIDED_BY_PREFIXES):
        raise RefuseError(f"{DECLARATION}: decided_by must name Claude main, the stand-in integrator or a PI FINAL "
                          f"(it starts with one of {list(DECIDED_BY_PREFIXES)})")


def _check_case_figure(rp: str, record: dict, copied: dict[str, str]) -> None:
    """Ruling Q3 (provisional) with Claude main 151043Z section 3: exactly the two figure files, each bound by
    sha256 in the record; the record binds the selection record (selection_record_sha256, CASE_FIGURE_SELECTION.json)
    and the rule record (rule_record_sha256, CASE_FIGURE_RULE.json; integrator 161430Z) and, PI FINAL 1741
    decision 2, every fold record and map array it read; the panels are ISIC 2017 TRAINING images under CC0 / CC BY
    only (never HAM10000, a test-split image or an NC licence), each with the credit keys of Claude main 160151Z;
    a stratum without a panel is listed in ``empty_strata`` (155532Z option A; names adopted by the integrator) with
    its code and ruled disposition (161536Z); the record carries the label (LOW-1)."""
    if set(copied) != {"fig_isic_cases.pdf", "fig_isic_cases.svg"}:
        raise RefuseError(f"{rp}: the case_figure point carries exactly fig_isic_cases.pdf and .svg")
    fig = record.get("figure_sha256")
    if fig != {"pdf": copied["fig_isic_cases.pdf"], "svg": copied["fig_isic_cases.svg"]}:
        raise RefuseError(f"{rp}: figure_sha256 does not bind the two copied figure files")
    # integrator 161430Z (MEDIUM-1 of the case-figure review): selection_record_sha256 binds
    # CASE_FIGURE_SELECTION.json; the separate rule_record_sha256 binds the rule record CASE_FIGURE_RULE.json
    for key, what in (("selection_record_sha256", "the selection record"), ("rule_record_sha256", "the rule record")):
        val = record.get(key)
        if not isinstance(val, str) or _SHA.fullmatch(val) is None:
            raise RefuseError(f"{rp}: {key} must bind {what} (64 lowercase hex)")
    # PI FINAL 1741 decision 2 (stored held-out maps): the record also binds every fold record and map array the
    # producer read (gradcam_heldout.npy, grid_contrib_heldout.npy via fit.fold_records); key names PROVISIONAL
    for key in ("fold_record_sha256", "map_array_sha256"):
        val = record.get(key)
        if (not isinstance(val, dict) or not val
                or not all(isinstance(h, str) and _SHA.fullmatch(h) for h in val.values())):
            raise RefuseError(f"{rp}: {key} must map every {key[:-7].replace('_', ' ')} read to its sha256 "
                              "(64 lowercase hex)")
    # LOW-1 (review 155901Z): the producer asserts the label it drew
    if record.get("label") != POST_HOC_LABEL:
        raise RefuseError(f"{rp}: label must be exactly {POST_HOC_LABEL!r}")
    panels, empty = record.get("panels"), record.get("empty_strata", [])
    if not isinstance(panels, list) or not panels or not isinstance(empty, list):
        raise RefuseError(f"{rp}: panels must list at least one rendered outcome panel; empty_strata must be a list")
    for i, pn in enumerate(panels):
        if (not isinstance(pn, dict) or pn.get("source") != "isic2017" or pn.get("split") != "train"
                or pn.get("licence") not in CASE_LICENCES):
            raise RefuseError(f"{rp}: panel {i} must be an ISIC 2017 training image under {sorted(CASE_LICENCES)} "
                              "(never HAM10000, a test-split image or an NC licence)")
        # Claude main 160151Z: the credit keys of supp_isic_figsources; an empty attribution only for CC0
        if not isinstance(pn.get("isic_id"), str) or not pn["isic_id"].strip():
            raise RefuseError(f"{rp}: panel {i} needs its isic_id")
        if not isinstance(pn.get("attribution"), str):
            raise RefuseError(f"{rp}: panel {i} needs an attribution string (empty only for CC0)")
        if pn["licence"] != "CC0-1.0" and not pn["attribution"].strip():
            raise RefuseError(f"{rp}: panel {i} is CC BY, so its attribution must credit the work")
        if not valid_utc(pn.get("retrieved_utc")):
            raise RefuseError(f"{rp}: panel {i} needs retrieved_utc as a real calendar time YYYY-MM-DDTHH:MM:SSZ")
        # Claude main 161504Z (MEDIUM-4): the caption keys; a refusal names the key, never its value
        if not _caption_word(pn.get("label")):
            raise RefuseError(f"{rp}: panel {i} needs label (a non-empty string or an integer)")
        if not _caption_word(pn.get("prediction"), allow_float=True):
            raise RefuseError(f"{rp}: panel {i} needs prediction (a non-empty string or a finite number)")
        if type(pn.get("heldout_fold")) is not int or pn["heldout_fold"] < 0:
            raise RefuseError(f"{rp}: panel {i} needs heldout_fold (an integer >= 0)")
    # Claude main 155532Z option A with the integrator's MEDIUM-3 ruling (161536Z): each empty stratum carries exactly
    # outcome, disposition, code and n_walked; the disposition is the ruled sentence of its code; n_walked is checked
    # by type only (an int >= 0) and its value is never read, printed or compared
    for j, es in enumerate(empty):
        if not isinstance(es, dict) or set(es) != set(EMPTY_KEYS) or es["outcome"] not in CASE_OUTCOMES:
            raise RefuseError(f"{rp}: empty_strata {j} must carry exactly {list(EMPTY_KEYS)} with an outcome of "
                              f"{list(CASE_OUTCOMES)}")
        if es["code"] not in EMPTY_CODES or es["disposition"] != EMPTY_CODES[es["code"]]:
            raise RefuseError(f"{rp}: empty_strata {j} needs a code of {sorted(EMPTY_CODES)} with its ruled "
                              f"disposition ({sorted(set(EMPTY_CODES.values()))})")
        if type(es["n_walked"]) is not int or es["n_walked"] < 0:
            raise RefuseError(f"{rp}: empty_strata {j} n_walked must be an integer >= 0")
    named = [pn.get("outcome") for pn in panels] + [es["outcome"] for es in empty]
    if sorted(map(str, named)) != sorted(CASE_OUTCOMES):
        raise RefuseError(f"{rp}: the rendered panels and the empty strata must name each of TP, FN, FP and TN "
                          "exactly once")


def _caption_word(v: Any, allow_float: bool = False) -> bool:
    if isinstance(v, str):
        return bool(v.strip())
    if type(v) is int:
        return True
    return allow_float and type(v) is float and math.isfinite(v)


def case_panels(record: Any) -> list[dict[str, Any]]:
    """The rendered panels of a checked CASE_FIGURE_RECORD.json in figure order (TP, FN, FP, TN); an empty stratum
    has no panel. The credit and caption keys are returned (never a count)."""
    if not isinstance(record, dict) or not isinstance(record.get("panels"), list):
        return []
    by = {pn.get("outcome"): (i, pn) for i, pn in enumerate(record["panels"]) if isinstance(pn, dict)}
    return [{"index": str(by[o][0]),
             **{k: str(by[o][1].get(k, "")) for k in ("outcome", "isic_id", "licence", "attribution", "retrieved_utc")},
             **{k: by[o][1].get(k) for k in ("label", "prediction", "heldout_fold")}}
            for o in CASE_OUTCOMES if o in by]


def case_empty(record: Any) -> list[dict[str, str]]:
    """The empty strata of a checked record in figure order: outcome and the ruled disposition only (never the
    walked count)."""
    if not isinstance(record, dict) or not isinstance(record.get("empty_strata"), list):
        return []
    by = {es.get("outcome"): es for es in record["empty_strata"] if isinstance(es, dict)}
    return [{"outcome": o, "disposition": str(by[o].get("disposition", ""))} for o in CASE_OUTCOMES if o in by]


# ---------------------------------------------------------------------------------------------- proposed slots
@dataclass(frozen=True)
class AddSlot:
    key: str
    study: str
    point: str
    what: str


BB = ("cnxt", "rn50")
ATTR_METHODS = ("exact", "gradcam", "gradcampp", "ig", "occlusion")     # exact = exact grid (grid) / exact CAM (GAP)
ATTR_METRICS = ("mass", "point", "del", "ins")
CHEXLOC_PATHS = ("airspace_opacity", "consolidation")
CHEXLOC_METRICS = ("miou", "hit", "mass", "point")
GRIDS = ("2x2", "8x8")


def _grammar() -> tuple[AddSlot, ...]:
    out: list[AddSlot] = []
    for s, study in (("isic", ISIC), ("cxr", CXR)):
        out += [AddSlot(f"{s}-attr-{m}-{meth}-{c}", study, "attribution", f"{m}, {meth}, {c}")
                for m in ATTR_METRICS for meth in ATTR_METHODS for c in CELLS]
        out += [AddSlot(f"{s}-attr-diff-{m}-{meth}-{c}", study, "attribution", f"paired {meth} minus exact, {m}, {c}")
                for m in ATTR_METRICS for meth in ATTR_METHODS[1:] for c in CELLS]
    out += [AddSlot("isic-ham-links", ISIC, "ham10000", "dHash link count"),
            AddSlot("isic-ham-n-nonlinked", ISIC, "ham10000", "non-linked images")]
    out += [AddSlot(f"isic-ham-auroc-mel-{c}", ISIC, "ham10000", f"AUROC melanoma, non-linked, {c}") for c in CELLS]
    out += [AddSlot(f"isic-ham-auroc-mel-full-{c}", ISIC, "ham10000", f"AUROC melanoma, full set, {c}") for c in CELLS]
    out += [AddSlot(f"isic-ham-mass-lesion-{a}-{c}", ISIC, "ham10000", f"lesion mass share, {a}, {c}")
            for a in ("gradcam", "exact") for c in CELLS]
    # PI FINAL 2344 (integrator 214619Z; Manuscript_2 214447Z): a method token, cxr-chexloc-<metric>-<path>-<method>-<cell>
    out += [AddSlot(f"cxr-chexloc-{m}-{p}-{meth}-{c}", CXR, "chexlocalize", f"{m}, {p}, {meth}, {c}")
            for m in CHEXLOC_METRICS for p in CHEXLOC_PATHS for meth in ATTR_METHODS for c in CELLS]
    fits = [(f"cbm-oof-auroc-{h}-{b}", f"CBM AUROC {h}, {b}") for h in ("mel", "sk") for b in BB]
    fits += [(f"cbm-oof-concept-auroc-{q}-{b}", f"CBM concept AUROC {q}, {b}") for q in ISIC_PATTERNS for b in BB]
    fits += [(f"abl-{m}-{g}-{b}", f"grid ablation {m}, {g}, {b}") for m in (
        "oof-auroc-mel", "rho-oof", "mass-lesion", "del", "rb-nrules", "rb-fidelity", "rb-qualcov")
        for g in GRIDS for b in BB]
    out += [AddSlot(f"isic-{k}", ISIC, "new_fits", f"seed 1: {w}") for k, w in fits]
    out += [AddSlot(f"isic-seeds-{k}", ISIC, "new_fits", f"sensitivity: seeds 1-3 range, {w}") for k, w in fits]
    return tuple(out)


SLOTS = _grammar()
SLOT_KEYS = tuple(s.key for s in SLOTS)
# Manuscript_2's r29 names, adopted (lane 155206Z section 4; integrator answer to 160555Z): not proposals
ATTR_GRIDS_N = AddSlot("cxr-attr-grids-n-cnxt_grid", CXR, "attribution",
                       "held-out core positives in the aggregate grids, cnxt_grid")
# Manuscript_2 221447Z, integrator 221451Z section 5 GO: the per-grid counts behind the S5 note (a grid's mean is over
# its own n, the maps with a finite normalised positive map; it can be lower than n_images)
ATTR_GRIDS_N_PER_GRID = (
    AddSlot("cxr-attr-grids-n-exact-cnxt_grid", CXR, "attribution",
            "maps in the exact-grid aggregate grid (finite normalised positive map), cnxt_grid"),
    AddSlot("cxr-attr-grids-n-gradcam-cnxt_grid", CXR, "attribution",
            "maps in the Grad-CAM aggregate grid (finite normalised positive map), cnxt_grid"))
CHEXLOC_STATUS = "cxr-chexloc-status"
ADOPTED_SLOT_KEYS = (ATTR_GRIDS_N.key, *(s.key for s in ATTR_GRIDS_N_PER_GRID), CHEXLOC_STATUS)


def _src(study: str, point: str, name: str) -> str:
    return f"{'cxr' if study == CXR else 'isic1'}:{directory(study, point)}{name}"


# ---------------------------------------------------------------------------------------------- value pointers
ATTR_BENCHMARK = "ATTRIBUTION_BENCHMARK.json"
_ATTR_KEY = re.compile(r"(?P<study>isic|cxr)-attr-(?P<diff>diff-)?(?P<metric>mass|point|del|ins)-"
                       r"(?P<method>[a-z]+)-(?P<cell>[a-z0-9_]+)")
ATTR_KIND = {"mass": "share", "point": "share", "del": "prob", "ins": "prob"}      # a paired difference: "delta"
# ISIC attribution (integrator 213010Z part 1), read at 533b653: attrib_benchmark.py aggregate() l.293-327 writes per
# cell (run_parent l.448-455: /cells/<cell>, cells = train.py l.20 CELL_IDS) "methods"/<method> and
# "paired_minus_exact"/<method> (no "exact"), each with "regions"/<region>/{"mass_share","pointing"} and
# "deletion_auc", "insertion_auc"; the methods are attrib_methods.py l.49 METHODS; the lesion region is analysis.py
# regions() l.803 ("lesion", all images); each value is analysis.py _gw_ne() l.789-793 over _gw() l.779-786 and
# interval() l.217-222 ({"value", "ci95", "interval_ne", ...}, or {"value": null, "ne": true} -> NE). Plan 150434Z
# section 2.1: mass = the lesion mass share, point = lesion pointing, del / ins = the deletion / insertion AUC.
ISIC_ATTR_FIELD = {"mass": "regions/lesion/mass_share", "point": "regions/lesion/pointing", "del": "deletion_auc",
                   "ins": "insertion_auc"}
# CXR attribution (integrator 213010Z part 2), read at 7aee5cb: s18_attrib_benchmark.py aggregate_cell() l.296-345
# writes per cell (main l.483, l.494: /cells/<cell>; only the requested cells, l.428) "methods"/<method> (l.318) and
# "paired_minus_exact"/<method> (l.323; no "exact") with "mass_share" (the s13 box mass share), "cell_hit" (s13 4x4
# cell pointing), "deletion_auc", "insertion_auc"; each value is s13_grid_vs_gradcam.py summarise() l.207-213
# ({"patient_weighted", "ci", "image_level", "n"}; a null point -> NE); a cell without an eligible image is
# {"status": "NE", "reason"} (l.300). AGGREGATE_GRIDS.json (l.496): /cells/<cell>/n_images (l.337), the held-out core
# positives of the grid figure.
CXR_ATTR_FIELD = {"mass": "mass_share", "point": "cell_hit", "del": "deletion_auc", "ins": "insertion_auc"}
ATTR_GRIDS = "AGGREGATE_GRIDS.json"
# the count slots of AGGREGATE_GRIDS.json /cells/cnxt_grid, read at 7aee5cb: "n_images" = len(rows) (l.337); per grid
# (l.338-343; key "exact_grid" or "gradcam", l.341) "n" = the maps with a finite normalised positive map (l.343)
GRIDS_N_FIELD = {"cxr-attr-grids-n-cnxt_grid": "n_images", "cxr-attr-grids-n-exact-cnxt_grid": "exact_grid/n",
                 "cxr-attr-grids-n-gradcam-cnxt_grid": "gradcam/n"}
# CheXlocalize (integrator 214619Z section 3 under PI FINAL 2344; rulings 214236Z), read at 21cf0433:
# s18b_chexlocalize.py writes /cells/<cell> (l.773, body l.850; only the requested cells) /methods/<method>, the five
# METHODS (l.79 = attrib_methods METHODS), each with "A_iou", "B_iou", "hit" (l.744-746) per view rule
# /<metric>/<view> (l.751; "all" = PIN-4 primary, "frontal" = declared sensitivity, l.835-836), an evaluation
# {"status": "estimated", "tasks": {<Task>: {"lower", "mean", "upper", ...}}, "overall": {...}} (_eval l.627-631,
# chexlocalize_eval.py evaluation() l.626-661) or {"status": "NE"} (l.629); and "ours_patient_bootstrap"/<view>/<Task>
# /{"mass_share", "pointing_4x4"} (l.762-771, the s13 summarise() shape) or <view> = {"status": "NE"} (l.757-760).
# Rulings: view "all"; miou = "A_iou" (setting A, PRIMARY, l.839); hit has no setting. Tasks: chexlocalize_eval.py l.54-57.
# PI FINAL 2011 decision 3 (the blind route): the release carries NEW LANE 2's aggregates file (release script
# b51cb146; plan 181938Z sections 3 and 6.1) with the same pointer paths for the primary cell; every leaf is
# {mean, lower, upper} (the patient-bootstrap leaves: mean = patient_weighted, [lower, upper] = ci), read by
# ledger.coerce; an NE block is {status: NE}; cells other than the primary one are absent (their slots stay MISSING).
CHEXLOC_RESULTS = "CHEXLOCALIZE_AGGREGATES.json"
CHEXLOC_VIEW = "all"
CHEXLOC_TASK = {"airspace_opacity": "Airspace Opacity", "consolidation": "Consolidation"}
CHEXLOC_FIELD = {"miou": "A_iou", "hit": "hit", "mass": "ours_patient_bootstrap", "point": "ours_patient_bootstrap"}
CHEXLOC_LEAF = {"mass": "mass_share", "point": "pointing_4x4"}
_CHEXLOC_KEY = re.compile(r"cxr-chexloc-(?P<metric>miou|hit|mass|point)-(?P<path>[a-z_]+?)-(?P<method>[a-z]+)-"
                          r"(?P<cell>[a-z0-9]+_(?:grid|gap))")


def chexloc_pointer(metric: str, path: str, method: str, cell: str) -> tuple[str, str]:
    """(value pointer, enclosing NE pointer) in CHEXLOCALIZE_AGGREGATES.json, view rule "all"."""
    base = f"/cells/{cell}/methods/{method}/{CHEXLOC_FIELD[metric]}/{CHEXLOC_VIEW}"
    if metric in CHEXLOC_LEAF:
        return f"{base}/{CHEXLOC_TASK[path]}/{CHEXLOC_LEAF[metric]}", base
    return f"{base}/tasks/{CHEXLOC_TASK[path]}", base


# ISIC new_fits (NEW LANE 1 181831Z sections 4-5; Claude main 182143Z; read at 461e631): per seed s the files
# seed<s>/<bb>_grid<g>.json and seed<s>/<bb>_cbm.json (analysis_g.py crossfit_cell_g l.146-155, the main study's leaf
# form {value, ci95, ...}) and seed<s>/contrasts.json. Seed 1 fills the primary slots; isic-seeds-* is the min-max
# range over seeds 1-3 (seeds_isic.seed_range; no mean, no pooling, no selection; integrator 160614Z). The lesion
# mass slots read the exact grid at g x g (Claude main 182143Z section 2: main.tex tab:additions "Lesion mass, exact").
NEW_FITS_UNFILLED = {"del": "not used in the text; not filled (Claude main 182143Z section 2)",
                     "rb-nrules": "a per-fold count with no single value; not used in the text; not filled "
                                  "(Claude main 182143Z section 2; integrator 160614Z)"}
_NF_KEY = re.compile(r"(?:cbm-oof-(?P<cq>auroc-mel|auroc-sk|concept-auroc-(?P<pat>[a-z_]+))"
                     r"|abl-(?P<aq>oof-auroc-mel|rho-oof|mass-lesion|rb-fidelity|rb-qualcov|del|rb-nrules)"
                     r"-(?P<g>2x2|8x8))-(?P<bb>cnxt|rn50)")
NF_QUANTITY = {"auroc-mel": ("/classification/Y_melanoma/auroc", "prob"),
               "auroc-sk": ("/classification/Y_seborrheic_keratosis/auroc", "prob"),
               "oof-auroc-mel": ("/classification/Y_melanoma/auroc", "prob"),
               "rho-oof": ("/rho_mae/aggregate/rho", "rho"),
               "mass-lesion": ("/localisation/grid/lesion/mass_share", "share"),
               "rb-fidelity": ("/rules/routes_heldout/fidelity", "share"),
               "rb-qualcov": ("/rules/routes_heldout/qualified_coverage", "share")}


def nf_src(seed: int, name: str) -> str:
    """The document id of a new_fits file of one seed (the release is keyed isic1, its RELEASE.json seed)."""
    return _src(ISIC, "new_fits", f"seed{seed}/{name}")


def new_fits_pointer(stem: str) -> tuple[str, str, str] | None:
    """(file name, pointer, kind) of a new_fits slot stem (the key without "isic-" or "isic-seeds-"), or None for an
    unfilled or unknown stem."""
    m = _NF_KEY.fullmatch(stem)
    if m is None:
        return None
    bb = m["bb"]
    if m["cq"]:
        if m["pat"] is not None:
            if m["pat"] not in ISIC_PATTERNS:
                return None
            return f"{bb}_cbm.json", f"/concepts/{m['pat']}_present/auroc", "prob"
        ptr, kind = NF_QUANTITY[m["cq"]]
        return f"{bb}_cbm.json", ptr, kind
    if m["aq"] in NEW_FITS_UNFILLED:
        return None
    ptr, kind = NF_QUANTITY[m["aq"]]
    return f"{bb}_grid{m['g'][0]}.json", ptr, kind


def new_fits_unfilled(key: str) -> str | None:
    """The reason a new_fits grammar slot is not filled (isic-abl-del-*, isic-abl-rb-nrules-*), else None."""
    m = re.fullmatch(r"isic-(?:seeds-)?abl-(del|rb-nrules)-(?:2x2|8x8)-(?:cnxt|rn50)", key)
    return NEW_FITS_UNFILLED[m[1]] if m else None


def new_fits_value(led: Ledger, stem: str, key: str, asset: str, place: str,
                   ranged: bool) -> Resolved | None:
    """Seed 1 (ranged False) or the seeds 1-3 range (ranged True) of a new_fits quantity; None for an unfilled stem."""
    nf = new_fits_pointer(stem)
    if nf is None:
        return None
    name, ptr, kind = nf

    def one(seed: int) -> Resolved:
        return led.resolve(Slot(f"{asset}:{place}/seed{seed}" if ranged else key, "est",
                                (Ref(nf_src(seed, name), ptr),), kind=kind), asset,
                           f"{place}/seed{seed}" if ranged else place)

    if not ranged:
        return one(1)
    return SI.seed_range(led, [(s, one(s)) for s in NEW_FITS_SEEDS], kind, key, asset)


def value_slot(s: AddSlot) -> Slot | None:
    """The ledger slot of an addition slot whose producer layout is reviewed, else None (it stays MISSING). The
    new_fits slots resolve through :func:`new_fits_value` (seed 1 or a range), not through one Slot."""
    if s.key in GRIDS_N_FIELD:
        src = _src(CXR, "attribution", ATTR_GRIDS)
        return Slot(s.key, "est", (Ref(src, f"/cells/cnxt_grid/{GRIDS_N_FIELD[s.key]}"),), kind="count",
                    ne_at=(Ref(src, "/cells/cnxt_grid"),))
    c = _CHEXLOC_KEY.fullmatch(s.key)
    if s.point == "chexlocalize" and c is not None:
        if c["path"] not in CHEXLOC_TASK or c["method"] not in ATTR_METHODS or c["cell"] not in CELLS:
            return None
        src = _src(CXR, "chexlocalize", CHEXLOC_RESULTS)
        ptr, ne = chexloc_pointer(c["metric"], c["path"], c["method"], c["cell"])
        return Slot(s.key, "est", (Ref(src, ptr),), kind="share", ne_at=(Ref(src, ne),))
    if s.point == "ham10000":
        return ham_value(s.key)
    m = _ATTR_KEY.fullmatch(s.key)
    if s.point != "attribution" or m is None or m["cell"] not in CELLS or m["method"] not in ATTR_METHODS:
        return None
    block = "paired_minus_exact" if m["diff"] else "methods"
    kind = "delta" if m["diff"] else ATTR_KIND[m["metric"]]
    if s.study == ISIC:
        ptr = f"/cells/{m['cell']}/{block}/{m['method']}/{ISIC_ATTR_FIELD[m['metric']]}"
        return Slot(s.key, "est", (Ref(_src(ISIC, "attribution", ATTR_BENCHMARK), ptr),), kind=kind)
    src = _src(CXR, "attribution", ATTR_BENCHMARK)
    ptr = f"/cells/{m['cell']}/{block}/{m['method']}/{CXR_ATTR_FIELD[m['metric']]}"
    return Slot(s.key, "est", (Ref(src, ptr),), kind=kind, ne_at=(Ref(src, f"/cells/{m['cell']}"),))


_HAM_KEY = re.compile(r"isic-ham-(?P<q>auroc-mel|auroc-mel-full|mass-lesion-gradcam|mass-lesion-exact)-"
                      r"(?P<cell>[a-z0-9]+_(?:grid|gap))")


def ham_value(key: str) -> Slot | None:
    """The ledger slot of an isic-ham-* key (Claude main 200540Z; plan 200458Z section 2): the link count from the
    audit (/links_total, images not pairs: ham10000.py l.400-401), the non-linked count, and per cell the melanoma
    AUROC (non-linked, or full) and the lesion mass share (non-linked) of Grad-CAM or the exact grid. A GAP cell's
    exact grid is the producer's {"status": "NE"} block (ham10000.py l.459-460, l.479), so its slot is NE."""
    res, aud = _src(ISIC, "ham10000", HAM_RESULTS), _src(ISIC, "ham10000", HAM_AUDIT)
    if key == "isic-ham-links":
        return Slot(key, "est", (Ref(aud, "/links_total"),), kind="count")
    if key == "isic-ham-n-nonlinked":
        return Slot(key, "est", (Ref(res, "/subset_n_images/non_linked"),), kind="count")
    m = _HAM_KEY.fullmatch(key)
    if m is None or m["cell"] not in CELLS:
        return None
    sub = "full" if m["q"] == "auroc-mel-full" else "non_linked"
    base = f"/cells/{m['cell']}/subsets/{sub}"
    if m["q"].startswith("auroc"):
        return Slot(key, "est", (Ref(res, f"{base}/classification/full/{K.HAM_HEAD}/auroc"),), kind="prob")
    amap = "gradcam" if m["q"].endswith("gradcam") else "exact_grid"
    return Slot(key, "est", (Ref(res, f"{base}/localisation/{amap}/lesion/mass_share"),), kind="share",
                ne_at=(Ref(res, f"{base}/localisation/{amap}"),))


def slots(led: Ledger) -> dict[str, Resolved]:
    """NOT RUN when the point's declaration is released; the value when the point is released and its producer
    layout is reviewed (:func:`value_slot`); otherwise MISSING."""
    f = led.fmt
    out: dict[str, Resolved] = {}
    for s in (*SLOTS, ATTR_GRIDS_N, *ATTR_GRIDS_N_PER_GRID):
        decl = _src(s.study, s.point, DECLARATION)
        if decl in led.docs:
            r = Resolved(s.key, NOT_RUN, f["not_run"], f"declared not run: {led.docs[decl].get('reason', '')}")
            led.rows.append({"asset": "results_values.tex", "place": s.key, "slot": s.key, "how": "text",
                             "status": NOT_RUN, "printed": r.text, "source": decl, "pointer": "/reason",
                             "raw": None, "sha256": led.shas.get(decl)})
        elif s.point == "new_fits" and _src(s.study, s.point, RECEIPTS[(s.study, s.point)]) in led.docs:
            ranged = s.key.startswith("isic-seeds-")
            stem = s.key[len("isic-seeds-"):] if ranged else s.key[len("isic-"):]
            nr = new_fits_value(led, stem, s.key, "results_values.tex", s.key, ranged)
            r = nr if nr is not None else Resolved(s.key, MISSING, None, new_fits_unfilled(s.key)
                                                   or "no reviewed new_fits pointer")
        elif _src(s.study, s.point, RECEIPTS[(s.study, s.point)]) in led.docs:
            vs = value_slot(s)
            r = (led.resolve(vs, "results_values.tex", s.key) if vs is not None else
                 Resolved(s.key, MISSING, None, "released; the producer's output layout is not yet reviewed"))
        else:
            r = Resolved(s.key, MISSING, None, f"no {s.point} release")
        out[s.key] = r
    out[CHEXLOC_STATUS] = _chexloc_status(led)
    return out


def _chexloc_status(led: Ledger) -> Resolved:
    """``cxr-chexloc-status`` (r29; lane 155206Z section 4): "not run" when the CheXlocalize declaration is
    released, "run" when a checked CheXlocalize results release (its receipt) is released, otherwise MISSING."""
    decl = _src(CXR, "chexlocalize", DECLARATION)
    rec = _src(CXR, "chexlocalize", RECEIPTS[(CXR, "chexlocalize")])
    for src, status, text, why in ((decl, NOT_RUN, led.fmt["not_run"], "declared not run"),
                                   (rec, OK, "run", "a checked CheXlocalize results release")):
        if src in led.docs:
            led.rows.append({"asset": "results_values.tex", "place": CHEXLOC_STATUS, "slot": CHEXLOC_STATUS,
                             "how": "text", "status": status, "printed": text, "source": src,
                             "pointer": "", "raw": None, "sha256": led.shas.get(src)})
            return Resolved(CHEXLOC_STATUS, status, text, "" if status == OK else why)
    return Resolved(CHEXLOC_STATUS, MISSING, None, "no chexlocalize release")
