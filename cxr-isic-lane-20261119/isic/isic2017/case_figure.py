"""The ISIC case-figure selection (PI FINAL 20261120-1655 item 15; the create-only rule record
``isic2017.case_figure_rule/1``, written before any map, image or decision was read). Exploratory, post hoc.

The rule: within the out-of-fold TP, FN, FP and TN melanoma decisions of cnxt_grid seed 1 (each train image decided by
its own outer-fold fit), take per stratum the FIRST train image, in ascending SHA-256(salt + ISIC id) (ties: the
smaller id), whose ISIC Archive licence is CC-0 or CC-BY with a non-empty attribution. One image per stratum.

Two steps, so that no per-image outcome leaves the cluster and the licence step cannot depend on the outcome:

* the LICENCE TABLE (``isic2017.case_licence_table/1``; :func:`build_table`, on the PC, outcome-blind): every train
  image, in the salted order, with its licence query evidence (the A.8 query code of :mod:`isic2017.figure_select`);
* the SELECTION (``isic2017.case_figure_selection/1``; :func:`select`, inside the cluster job): the strata come from
  the out-of-fold decisions; each stratum is walked in the salted order through the table. An unanswered licence
  query met before an eligible image makes the stratum ``unreachable`` (no image); none eligible makes it ``empty``.
  The licence condition is never relaxed and nothing is substituted.

This module reads no file of the study by itself; the callers pass verified inputs. Pure functions, so the validator
recomputes every step (:func:`validate_table`, :func:`validate_selection`).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .common import hash_ids

RULE_SCHEMA = "isic2017.case_figure_rule/1"
TABLE_SCHEMA = "isic2017.case_licence_table/1"
SELECTION_SCHEMA = "isic2017.case_figure_selection/1"
LABEL = "exploratory, post hoc (PI FINAL 1655 item 15); not pre-registered"
STRATA = ("TP", "FN", "FP", "TN")
STRATUM_OF = {(1, 1): "TP", (1, 0): "FN", (0, 1): "FP", (0, 0): "TN"}     # (truth, decision) -> stratum
ELIGIBLE = ("CC-0", "CC-BY")
CELL, SEED = "cnxt_grid", 1
PLACEHOLDER = "<ISIC_ID>"
URL_TEMPLATE = "https://api.isic-archive.com/api/v2/images/<ISIC_ID>/"
SALT = re.compile(r"^isic2017-case-figure\|[0-9a-f]{32}\|$")
HEX = re.compile(r"^[0-9a-f]{64}$")
ID = re.compile(r"^ISIC_[0-9]{7}$")
OUTCOMES = ("eligible", "skipped", "unreachable")
DISPOSITIONS = ("selected", "empty", "unreachable", "no_candidates")
ENTRY_KEYS = {"isic_id", "url", "http_status", "response_sha256", "retrieved_utc", "copyright_license",
              "attribution", "outcome", "reason"}
TABLE_KEYS = {"schema", "created_utc", "label", "rule_sha256", "url_template", "n_ids", "ordered_ids_sha256",
              "counts", "entries"}
SELECTED_KEYS = {"isic_id", "copyright_license", "attribution", "retrieved_utc", "http_status", "response_sha256"}
STRATUM_KEYS = {"disposition", "n_candidates", "candidates_sha256", "n_walked", "selected", "reason"}


class CaseFigureError(Exception):
    """A rule, table or selection that does not follow the declared rule; nothing is worked around."""


# ------------------------------------------------------------------------------------------------- the rule
def load_rule(path: str | Path, expect_sha256: str) -> tuple[dict, str]:
    """The rule record, after its SHA-256 equals the pin. Checks the parts the code relies on."""
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != expect_sha256:
        raise CaseFigureError(f"the rule record's sha256 {sha} differs from the pin {expect_sha256}")
    try:
        rule = json.loads(raw)
    except ValueError:
        raise CaseFigureError("the rule record is not JSON") from None
    check_rule(rule)
    return rule, sha


def check_rule(rule: Any) -> None:
    if not isinstance(rule, dict) or rule.get("schema") != RULE_SCHEMA:
        raise CaseFigureError(f"the rule record is not {RULE_SCHEMA}")
    cell = rule.get("cell") or {}
    if cell.get("cell") != CELL or cell.get("seed") != SEED:
        raise CaseFigureError(f"the rule's cell is not {CELL} seed {SEED}")
    dec = rule.get("decision") or {}
    if tuple(dec.get("stratum_order") or ()) != STRATA:
        raise CaseFigureError(f"the rule's stratum order is not {STRATA}")
    if not isinstance(salt_of(rule), str):
        raise CaseFigureError("the rule has no salt")
    if (rule.get("selection") or {}).get("per_stratum") != 1:
        raise CaseFigureError("the rule does not select exactly one image per stratum")


def salt_of(rule: Mapping[str, Any]) -> str:
    salt = (rule.get("order") or {}).get("salt")
    if not (isinstance(salt, str) and SALT.fullmatch(salt)):
        raise CaseFigureError("the rule's salt is missing or malformed")
    return salt


# ------------------------------------------------------------------------------------------------ the order
def order_key(salt: str, iid: str) -> tuple[str, str]:
    return hashlib.sha256((salt + iid).encode("utf-8")).hexdigest(), iid


def salted_order(ids: Sequence[str], salt: str) -> list[str]:
    """Ascending SHA-256(salt + id), ties to the smaller id. Refuses a duplicated or malformed id."""
    ids = [str(i) for i in ids]
    if len(set(ids)) != len(ids):
        raise CaseFigureError("duplicated image ids")
    bad = [i for i in ids if not ID.fullmatch(i)]
    if bad:
        raise CaseFigureError(f"{len(bad)} malformed image id(s)")
    return sorted(ids, key=lambda i: order_key(salt, i))


def stratify(ids: Sequence[str], truth: np.ndarray, decision: np.ndarray) -> dict[str, list[str]]:
    """TP/FN/FP/TN of the out-of-fold melanoma decisions. Every train image is held out exactly once, so every row
    must carry a 0/1 truth and a 0/1 decision; anything else refuses (no row is dropped silently)."""
    t, d = np.asarray(truth), np.asarray(decision)
    if t.shape != (len(ids),) or d.shape != (len(ids),):
        raise CaseFigureError("truth, decision and ids are not aligned")
    out: dict[str, list[str]] = {s: [] for s in STRATA}
    for iid, a, b in zip(ids, t.tolist(), d.tolist(), strict=True):
        key = (a, b)
        if key not in STRATUM_OF or isinstance(a, bool) or isinstance(b, bool):
            raise CaseFigureError("a row without a 0/1 truth and a 0/1 out-of-fold decision")
        out[STRATUM_OF[key]].append(str(iid))
    return out


# ------------------------------------------------------------------------------------- the licence table (PC)
def outcome_of(status: Any, lic: Any, att: Any) -> set[str]:
    """The outcomes an entry may carry: status 200 with an eligible licence and an attribution -> eligible;
    status 200 with a licence that is not eligible, or no attribution -> skipped; status 200 with no licence read
    (HTML, non-JSON or foreign body) -> unreachable; any other status -> unreachable."""
    if status != 200:
        return {"unreachable"}
    if lic is None and att is None:
        return {"unreachable", "skipped"}
    if isinstance(lic, str) and lic in ELIGIBLE and isinstance(att, str) and att.strip():
        return {"eligible"}
    return {"skipped"}


def build_table(ids: Sequence[str], rule: Mapping[str, Any], rule_sha256: str,
                query: Callable[[str], tuple[str, Any, str]],
                assess: Callable[[str, Any, list[str]], dict], now: Callable[[], str],
                log: Callable[[dict], None] | None = None) -> dict:
    """Queries the licence of EVERY id, in the salted order, one at a time (``query`` is the A.8 querier: it keeps
    the interval, the User-Agent and the no-retry rule). An unreachable answer is recorded and the table goes on (the
    SELECTION treats it as a stop for a stratum that meets it). Outcome-blind: no decision exists at this point."""
    salt = salt_of(rule)
    order = salted_order(ids, salt)
    entries = []
    for iid in order:
        url, res, when = query(iid)
        if url != URL_TEMPLATE.replace(PLACEHOLDER, iid):
            raise CaseFigureError("the query URL is not the rule's licence source")
        a = assess(iid, res, list(ELIGIBLE))
        sha = None if res.status is None else (res.body_sha256 or hashlib.sha256(res.body).hexdigest())
        e = {"isic_id": iid, "url": url, "http_status": res.status, "response_sha256": sha, "retrieved_utc": when,
             "copyright_license": a["copyright_license"], "attribution": a["attribution"], "outcome": a["outcome"],
             "reason": a["reason"]}
        entries.append(e)
        if log is not None:
            log(e)
    counts = {o: sum(1 for e in entries if e["outcome"] == o) for o in OUTCOMES}
    return {"schema": TABLE_SCHEMA, "created_utc": now(), "label": LABEL, "rule_sha256": rule_sha256,
            "url_template": URL_TEMPLATE, "n_ids": len(order), "ordered_ids_sha256": hash_ids(order),
            "counts": counts, "entries": entries}


def validate_table(table: Any, rule: Mapping[str, Any], rule_sha256: str,
                   ids: Sequence[str] | None = None) -> dict[str, dict]:
    """Every key, the rule binding, the salted order (of ``ids`` when given: the table must cover exactly them),
    each entry's evidence and outcome, the counts. Returns id -> entry."""
    if not isinstance(table, dict) or set(table) != TABLE_KEYS or table["schema"] != TABLE_SCHEMA:
        raise CaseFigureError(f"the licence table is not {TABLE_SCHEMA} with exactly its keys")
    if table["rule_sha256"] != rule_sha256 or table["url_template"] != URL_TEMPLATE:
        raise CaseFigureError("the licence table is not bound to this rule")
    entries = table["entries"]
    if not isinstance(entries, list):
        raise CaseFigureError("the licence table has no entry list")
    got = [e.get("isic_id") if isinstance(e, dict) else None for e in entries]
    want = salted_order(ids if ids is not None else [g for g in got if isinstance(g, str)], salt_of(rule))
    if got != want or table["n_ids"] != len(want) or table["ordered_ids_sha256"] != hash_ids(want):
        raise CaseFigureError("the licence table's ids are not the salted order of the train ids")
    for e in entries:
        if set(e) != ENTRY_KEYS:
            raise CaseFigureError(f"{e['isic_id']}: the entry keys differ")
        if e["url"] != URL_TEMPLATE.replace(PLACEHOLDER, e["isic_id"]):
            raise CaseFigureError(f"{e['isic_id']}: the url is not the licence source of this id")
        if e["outcome"] not in outcome_of(e["http_status"], e["copyright_license"], e["attribution"]):
            raise CaseFigureError(f"{e['isic_id']}: the outcome does not follow from the evidence")
        if e["http_status"] is not None and not (isinstance(e["response_sha256"], str)
                                                 and HEX.fullmatch(e["response_sha256"])):
            raise CaseFigureError(f"{e['isic_id']}: a response without its sha256")
        if not isinstance(e["retrieved_utc"], str):
            raise CaseFigureError(f"{e['isic_id']}: no retrieval time")
    counts = {o: sum(1 for e in entries if e["outcome"] == o) for o in OUTCOMES}
    if table["counts"] != counts:
        raise CaseFigureError("the licence table's counts differ from its entries")
    return {e["isic_id"]: e for e in entries}


# ---------------------------------------------------------------------------------- the selection (cluster)
def select(strata: Mapping[str, Sequence[str]], by_id: Mapping[str, Mapping[str, Any]], salt: str) -> dict:
    """Per stratum: walk the salted order through the table; the first eligible image is selected. An unreachable
    entry met first stops the stratum (no image). No image of another stratum, cell, seed or split is used."""
    if set(strata) != set(STRATA):
        raise CaseFigureError(f"the strata are not exactly {STRATA}")
    seen: set[str] = set()
    out = {}
    for s in STRATA:
        order = salted_order(strata[s], salt)
        if seen & set(order):
            raise CaseFigureError("an image is in two strata")
        seen |= set(order)
        missing = [i for i in order if i not in by_id]
        if missing:
            raise CaseFigureError(f"{len(missing)} id(s) of stratum {s} are not in the licence table")
        base = {"n_candidates": len(order), "candidates_sha256": hash_ids(order)}
        if not order:
            out[s] = {**base, "disposition": "no_candidates", "n_walked": 0, "selected": None,
                      "reason": "no out-of-fold decision falls in this stratum"}
            continue
        res = None
        for k, iid in enumerate(order, start=1):
            e = by_id[iid]
            if e["outcome"] == "unreachable":
                res = {**base, "disposition": "unreachable", "n_walked": k, "selected": None,
                       "reason": f"walk position {k}: the licence query got no usable answer before an eligible "
                                 "image; never worked around, no image of this stratum is used"}
                break
            if e["outcome"] == "eligible":
                res = {**base, "disposition": "selected", "n_walked": k, "reason": None,
                       "selected": {key: e[key] for key in sorted(SELECTED_KEYS)}}
                break
        out[s] = res or {**base, "disposition": "empty", "n_walked": len(order), "selected": None,
                         "reason": "no candidate has an eligible licence; the condition is never relaxed and nothing "
                                   "is substituted"}
    return out


def validate_selection(sel: Any, strata: Mapping[str, Sequence[str]], by_id: Mapping[str, Mapping[str, Any]],
                       salt: str) -> None:
    """The selection must equal the recomputation exactly."""
    if not isinstance(sel, dict) or set(sel) != set(STRATA):
        raise CaseFigureError("the selection does not have exactly the four strata")
    for s, v in sel.items():
        if not isinstance(v, dict) or set(v) != STRATUM_KEYS or v["disposition"] not in DISPOSITIONS:
            raise CaseFigureError(f"stratum {s}: malformed")
    if sel != select(strata, by_id, salt):
        raise CaseFigureError("the selection differs from the recomputation of the rule")


def record_bytes(rec: Mapping[str, Any]) -> bytes:
    return (json.dumps(rec, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


# ------------------------------------------------------- Figure S4: the frozen A.8 selection (PI FINALs 1931, 1130)
# Supplement Figure S4 reuses this module, step P2 and the P3 renderer with the FROZEN A.8 record
# (``isic2017.figure_selection/2``, admitted before any fit) as its selection input: no new selection is made. The
# maps are the stored held-out arrays of each image's own outer-fold fit for all four cells, seed 1 (the A.8 rule
# ``own_outer_fold_heldout_all_four_cells_no_substitution``; PI FINAL 20261122-1130 item 1); every image of the record
# is shown, per stratum main 1-2 then supplement 1-2 (PI FINAL 20261122-1130 item 2).
A8_RECORD_SCHEMA = "isic2017.figure_selection/2"
A8_STRATA = ("melanoma", "seborrheic_keratosis", "nevus")
A8_SLOTS = ("main", "supplement")
A8_PER_SLOT = 2
A8_MAX_ROWS = len(A8_STRATA) * len(A8_SLOTS) * A8_PER_SLOT
A8_CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
A8_POOL = "official_train_images"
A8_MAPS = "own_outer_fold_heldout_all_four_cells_no_substitution"
A8_SELECTION_SCHEMA = "isic2017.a8_figure_selection/1"
A8_LABEL = "pre-specified, outcome-independent (plan A.8; PI FINALs 20261120-1931 and 20261122-1130)"
A8_TRUTH = {"melanoma": (1, 0), "seborrheic_keratosis": (0, 1), "nevus": (0, 0)}   # (Y_melanoma, Y_sk) per stratum


def load_a8_record(path: str | Path, expect_sha256: str) -> tuple[dict, str]:
    """The frozen A.8 record, after its SHA-256 equals the pin; checks the rule parts this figure relies on and every
    image entry (:func:`a8_rows`)."""
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != expect_sha256:
        raise CaseFigureError(f"the A.8 record's sha256 {sha} differs from the pin {expect_sha256}")
    try:
        rec = json.loads(raw)
    except ValueError:
        raise CaseFigureError("the A.8 record is not JSON") from None
    if not isinstance(rec, dict) or rec.get("schema") != A8_RECORD_SCHEMA:
        raise CaseFigureError(f"the A.8 record is not {A8_RECORD_SCHEMA}")
    rule = rec.get("rule")
    if not isinstance(rule, dict) or rule.get("pool") != A8_POOL or rule.get("maps") != A8_MAPS:
        raise CaseFigureError("the A.8 record's pool or maps rule is not the declared one")
    if tuple(rule.get("strata") or ()) != A8_STRATA:
        raise CaseFigureError(f"the A.8 record's strata are not {A8_STRATA}")
    if rule.get("per_stratum") != {slot: A8_PER_SLOT for slot in A8_SLOTS}:
        raise CaseFigureError("the A.8 record does not take 2 main and 2 supplement images per stratum")
    if sorted(rule.get("eligible_licences") or ()) != sorted(ELIGIBLE):
        raise CaseFigureError("the A.8 record's eligible licences are not CC-0 and CC-BY")
    a8_rows(rec)
    return rec, sha


def a8_rows(rec: Mapping[str, Any]) -> list[dict]:
    """The rows of Figure S4 in the ruled order: per stratum (melanoma, seborrheic_keratosis, nevus), main 1-2, then
    supplement 1-2. Each row key (``<stratum>_<slot><rank>``) carries no image id. Every entry must hold exactly the
    licence evidence keys, HTTP 200 with its response SHA-256, a CC-0 or CC-BY licence (CC-BY with a non-empty
    attribution), and an id that occurs once. Refuses an over-full slot or a record without any image."""
    strata = rec.get("strata")
    if not isinstance(strata, dict) or set(strata) != set(A8_STRATA):
        raise CaseFigureError(f"the A.8 record does not have exactly the strata {A8_STRATA}")
    rows: list[dict] = []
    seen: set[str] = set()
    for s in A8_STRATA:
        v = strata[s]
        if not isinstance(v, dict):
            raise CaseFigureError(f"A.8 stratum {s}: malformed")
        for slot in A8_SLOTS:
            imgs = v.get(slot)
            if not isinstance(imgs, list) or len(imgs) > A8_PER_SLOT:
                raise CaseFigureError(f"A.8 stratum {s}: the {slot} list is missing or over-full")
            for rank, e in enumerate(imgs, start=1):
                key = f"{s}_{slot}{rank}"
                if not isinstance(e, dict) or set(e) != SELECTED_KEYS:
                    raise CaseFigureError(f"A.8 row {key}: the image keys differ")
                iid, lic, att = e["isic_id"], e["copyright_license"], e["attribution"]
                if not (isinstance(iid, str) and ID.fullmatch(iid)) or iid in seen:
                    raise CaseFigureError(f"A.8 row {key}: a malformed or repeated image id")
                if e["http_status"] != 200 or not (isinstance(e["response_sha256"], str)
                                                   and HEX.fullmatch(e["response_sha256"])):
                    raise CaseFigureError(f"A.8 row {key}: no HTTP 200 licence answer with its sha256")
                if lic not in ELIGIBLE or (lic == "CC-BY" and not (isinstance(att, str) and att.strip())):
                    raise CaseFigureError(f"A.8 row {key}: the licence is not CC-0 or CC-BY with an attribution")
                if not isinstance(e["retrieved_utc"], str):
                    raise CaseFigureError(f"A.8 row {key}: no retrieval time")
                seen.add(iid)
                rows.append({"key": key, "stratum": s, "slot": slot, "rank": rank,
                             "image": {k: e[k] for k in sorted(SELECTED_KEYS)}})
    if not rows:
        raise CaseFigureError("the A.8 record holds no image")
    return rows
