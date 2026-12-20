"""The A.8 figure-selection record PRODUCER (design plan A.8; config ``analysis.figures``; integrator instruction
20261119-111950Z section 6, option a). It writes the record that :mod:`isic2017.figures` validates (schema
``isic2017.figure_selection/2``). It runs once, on the PC, before the first fit (the smoke fit included); the record
is then admitted by :mod:`isic2017.fit_admission` before any fit step runs (review R-M1a).

What it reads, and nothing else:

* the TRAIN Part 2 ZIP and the TRAIN Part 3 CSV named in ``data.files.train`` of the study config, from the raw
  folder (``figures.load_train_sources``, shared with the validator). Both are checked against their pinned bytes and
  SHA-256 FIRST (a null pin refuses), read once into memory and parsed from those verified bytes; the ZIP's JSON
  members are read with :mod:`zipfile` in memory and never extracted, and no per-image file is written. No
  validation or test file is opened, listed or hashed, and the raw folder is never listed;
* per walked image, the ISIC Archive API v2 image record (``analysis.figures.licence_source``), fields
  ``copyright_license`` and ``attribution``: one GET at a time, the lane's own User-Agent (PI FINAL 1500), no
  credentials, no cookies, no proxy, no redirect, no retry, a polite interval between requests.

The rule (outcome independent): per stratum (the Part 3 diagnosis), the candidates are the train images with a Part 2
value 1 on at least one superpixel for at least one pattern, in ascending SHA-256(salt + ISIC id) (ties: the smaller
id; the validator's own ordering helper). The walk queries the candidates in that order and stops as soon as 4
eligible images are found (the first 2 are main, the next 2 supplement). Eligible: ``copyright_license`` exactly one
of the config's ``eligible_licences`` and a non-empty ``attribution``. Any refusal or error (status other than 200,
timeout, connection error, an HTML, non-JSON or foreign body) makes the stratum ``unreachable``: no image of it is
selected, its walk stops and the reason names the image and status. It is never worked around; other strata go on.

What it writes: the record (exclusively: an existing path refuses; temporary file + hard link, never an overwrite),
validated by :func:`isic2017.figures.validate` before the write, and optionally a JSONL log of the queries (also
exclusive). The record binds the train Part 2 / Part 3 identities (``sources``), per stratum the number and ordered
hash of the pattern-eligible candidates and how the walk ended (``walk_end``: ``four_eligible``, ``exhausted``,
``unreachable`` or ``no_candidates``), and EVERY query with its evidence (``queried``: url, retrieval time, HTTP
status, SHA-256 of the response body, licence, attribution, outcome, reason; review R-M1b). From each response only
those fields are kept; the body itself (with its clinical fields) is never stored.

Exploratory, not pre-registered.
"""
from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import figures as FG
from .common import hash_ids, now_utc

USER_AGENT = "cxr-isic-lane-figure-select/1 (research script; no browser)"
TIMEOUT_S = 30.0
MIN_INTERVAL_S = 1.0
MAX_BODY = 1 << 20                     # an image record is a few kB; a larger body is refused (not stored anyway)
API_PREFIX = "https://api.isic-archive.com/api/v2/images/"
PLACEHOLDER = "<ISIC_ID>"
FIXED_RULE = {                         # the rule values this producer implements; any other value refuses
    "pool": "official_train_images",
    "strata": list(FG.STRATA),
    "requires": "part2_value_1_on_at_least_one_superpixel_for_at_least_one_pattern",
    "order": "ascending_sha256_of_salt_plus_isic_id",
    "per_stratum": dict(FG.PER_STRATUM),
    "ties": "smaller_isic_id_first",
}
ELIGIBLE = {"CC-0", "CC-BY"}           # plan A.8: exactly these two; never CC-BY-NC
# the in-memory source readers live in the validator module (one implementation for producer and validator)
part3_from_bytes, features_from_bytes = FG.part3_from_bytes, FG.features_from_bytes
part2_requirement_from_zip, candidates = FG.part2_requirement_from_zip, FG.candidates


class FigureSelectStop(RuntimeError):
    """Fail-closed stop of the producer: nothing is written (except a log of queries already made)."""


@dataclass(frozen=True)
class FetchResult:
    """One HTTP exchange. ``status`` is None when no response arrived (timeout, connection error)."""
    status: int | None
    body: bytes
    content_type: str | None = None
    error: str | None = None
    body_sha256: str | None = None       # SHA-256 of the FULL body (review L1); None: the body is the full body


Fetch = Callable[..., FetchResult]       # fetch(url, *, user_agent, timeout) -> FetchResult


# ------------------------------------------------------------------------------------------------ HTTP layer
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is not followed (no other endpoint): urllib then raises HTTPError with the 3xx status."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _opener() -> urllib.request.OpenerDirector:
    # ProxyHandler({}) ignores any proxy settings of the environment; build_opener adds no cookie processor.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def _read_capped(fh) -> tuple[bytes, bool, str]:
    """Streams the whole body, hashing all of it (review L1), and keeps at most a MAX_BODY prefix."""
    h, kept = hashlib.sha256(), bytearray()
    while chunk := fh.read(1 << 16):
        h.update(chunk)
        if len(kept) <= MAX_BODY:
            kept += chunk[:MAX_BODY + 1 - len(kept)]
    return bytes(kept[:MAX_BODY]), len(kept) > MAX_BODY, h.hexdigest()


def urllib_fetch(url: str, *, user_agent: str = USER_AGENT, timeout: float = TIMEOUT_S) -> FetchResult:
    """One GET with the standard library, no retry. Never raises for network or HTTP failures."""
    if not url.startswith(API_PREFIX):
        raise FigureSelectStop(f"refusing a URL outside {API_PREFIX}")
    req = urllib.request.Request(url, method="GET", headers={"User-Agent": user_agent, "Accept": "application/json"})
    try:
        with _opener().open(req, timeout=timeout) as resp:
            body, over, digest = _read_capped(resp)
            ctype = resp.headers.get("Content-Type")
            return FetchResult(resp.status, body, ctype, f"body over {MAX_BODY} bytes" if over else None, digest)
    except urllib.error.HTTPError as exc:
        try:
            body, _, digest = _read_capped(exc)
        except (OSError, http.client.HTTPException, AttributeError):
            body, digest = b"", None
        ctype = exc.headers.get("Content-Type") if exc.headers is not None else None
        return FetchResult(exc.code, body, ctype, f"HTTP {exc.code} {exc.reason}"[:200], digest)
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        return FetchResult(None, b"", None, f"{type(exc).__name__}: {reason}"[:200])


# ---------------------------------------------------------------------------------------------- config checks
def check_rule(rule: Mapping[str, Any]) -> str:
    """Refuses a rule block this producer does not implement; returns the licence URL template."""
    for key, want in FIXED_RULE.items():
        if rule.get(key) != want:
            raise FigureSelectStop(f"analysis.figures.{key} is {rule.get(key)!r}; this producer implements {want!r}")
    lic = rule.get("eligible_licences")
    if not isinstance(lic, list) or set(lic) != ELIGIBLE or len(lic) != len(ELIGIBLE):
        raise FigureSelectStop(f"analysis.figures.eligible_licences must be exactly {sorted(ELIGIBLE)}")
    if not isinstance(rule.get("salt"), str) or not rule["salt"]:
        raise FigureSelectStop("analysis.figures.salt must be non-empty text")
    src = rule.get("licence_source")
    template = src.split()[0] if isinstance(src, str) and src.split() else ""
    if template != API_PREFIX + PLACEHOLDER + "/":
        raise FigureSelectStop(f"analysis.figures.licence_source must start with {API_PREFIX}{PLACEHOLDER}/")
    return template


# ------------------------------------------------------------------------------------------------- the walk
class _Querier:
    """One licence query at a time, at least ``interval`` seconds apart; each query is logged as it happens."""

    def __init__(self, template: str, fetch: Fetch, interval: float, sleep, clock, now, log_fh) -> None:
        self.template, self.fetch, self.interval = template, fetch, interval
        self.sleep, self.clock, self.now, self.log_fh = sleep, clock, now, log_fh
        self.last: float | None = None

    def query(self, iid: str) -> tuple[str, FetchResult, str]:
        url = self.template.replace(PLACEHOLDER, iid)
        if self.last is not None:
            wait = self.interval - (self.clock() - self.last)
            if wait > 0:
                self.sleep(wait)
        self.last = self.clock()
        res = self.fetch(url, user_agent=USER_AGENT, timeout=TIMEOUT_S)
        return url, res, self.now()

    def log(self, entry: dict) -> None:
        if self.log_fh is not None:
            self.log_fh.write(json.dumps(entry, sort_keys=True) + "\n")
            self.log_fh.flush()


def _text_or_none(v: Any) -> str | None:
    return v if isinstance(v, str) or v is None else repr(v)


def assess(iid: str, res: FetchResult, eligible: list[str]) -> dict:
    """The outcome of one response: ``unreachable`` (refusal or error), ``skipped`` (not eligible) or ``eligible``,
    with the licence and attribution when the body is the image's JSON record."""
    out: dict[str, Any] = {"copyright_license": None, "attribution": None}
    status = res.status
    if status != 200 or res.error:
        why = res.error or "the status is not 200"
        return {**out, "outcome": "unreachable", "reason": f"{iid}: HTTP status {status}: {why}"}
    head = res.body.lstrip()[:1]
    if "html" in (res.content_type or "").lower() or head == b"<":
        return {**out, "outcome": "unreachable",
                "reason": f"{iid}: HTTP status 200 with an HTML body (an error page or a bot challenge)"}
    try:
        obj = json.loads(res.body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {**out, "outcome": "unreachable", "reason": f"{iid}: HTTP status 200 with a non-JSON body"}
    if not isinstance(obj, dict) or obj.get("isic_id") != iid:
        return {**out, "outcome": "unreachable",
                "reason": f"{iid}: HTTP status 200 but the body is not the image record of {iid}"}
    lic, att = obj.get("copyright_license"), obj.get("attribution")
    out = {"copyright_license": _text_or_none(lic), "attribution": _text_or_none(att)}
    if not (isinstance(lic, str) and lic in eligible):
        return {**out, "outcome": "skipped", "reason": f"licence {lic!r} is not one of {eligible}"}
    if not (isinstance(att, str) and att.strip()):
        return {**out, "outcome": "skipped", "reason": "no attribution (a selected image needs one)"}
    return {**out, "outcome": "eligible", "reason": None}


def walk_stratum(name: str, order: list[str], eligible: list[str], q: _Querier) -> tuple[dict, list[dict]]:
    """A.8 walk of one stratum; returns (the stratum entry of the record, its queried entries in walk order). The
    entry binds the candidates (their number and ``common.hash_ids`` of the ordered list) and how the walk ended."""
    need = FG.NEED
    picked: list[dict] = []
    queried: list[dict] = []
    cands = {"n_candidates": len(order), "candidates_sha256": hash_ids(order)}
    if not order:
        return ({"main": [], "supplement": [], "disposition": "empty", "n_eligible": 0, **cands,
                 "walk_end": "no_candidates",
                 "reason": "no official train image of this stratum meets the Part 2 pattern requirement"}, queried)
    for iid in order:
        url, res, when = q.query(iid)
        a = assess(iid, res, eligible)
        sha = None if res.status is None else (res.body_sha256 or hashlib.sha256(res.body).hexdigest())  # full body
        outcome = a["outcome"]
        if outcome == "eligible":
            outcome = "main" if len(picked) < FG.PER_STRATUM["main"] else "supplement"
        entry = {"stratum": name, "isic_id": iid, "url": url, "http_status": res.status, "response_sha256": sha,
                 "retrieved_utc": when, "copyright_license": a["copyright_license"], "attribution": a["attribution"],
                 "outcome": outcome, "reason": a["reason"]}
        queried.append(entry)
        q.log(entry)
        if a["outcome"] == "unreachable":
            return ({"main": [], "supplement": [], "disposition": "unreachable", "n_eligible": len(picked),
                     **cands, "walk_end": "unreachable",
                     "reason": f"{a['reason']}; a refusal or error is UNREACHABLE and never worked around: the walk "
                               f"of this stratum stopped after {len(queried)} queries ({len(picked)} eligible found "
                               f"before it) and no image of this stratum is selected"}, queried)
        if a["outcome"] == "eligible":
            picked.append({"isic_id": iid, "copyright_license": a["copyright_license"],
                           "attribution": a["attribution"], "retrieved_utc": when, "http_status": res.status,
                           "response_sha256": sha})
            if len(picked) == need:
                break
    k = FG.PER_STRATUM["main"]
    s = {"main": picked[:k], "supplement": picked[k:], "n_eligible": len(picked), **cands,
         "walk_end": "four_eligible" if len(picked) == need else "exhausted"}
    if len(picked) == need:
        return {**s, "disposition": "complete"}, queried
    if picked:
        return ({**s, "disposition": "shortfall",
                 "reason": f"only {len(picked)} eligible image(s) among all {len(order)} candidates (all queried); "
                           "the licence condition is never relaxed and nothing is substituted"}, queried)
    return ({**s, "disposition": "empty",
             "reason": f"none of the {len(order)} candidates is eligible (all queried); the licence condition is "
                       "never relaxed and nothing is substituted"}, queried)


# ------------------------------------------------------------------------------------------------ the output
def _check_new(path: Path, what: str) -> None:
    if os.path.lexists(path):
        raise FigureSelectStop(f"{what} {path} exists; it is never overwritten")
    if not path.parent.is_dir():
        raise FigureSelectStop(f"the folder of {what} {path} does not exist")


def write_exclusive(path: Path, data: bytes) -> None:
    """Temporary file in the same folder, fsync, then a hard link to ``path`` (fails if ``path`` exists; on Windows
    a rename, which also refuses an existing target, when hard links are unsupported). Never overwrites."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise FigureSelectStop(f"the record {path} appeared meanwhile; it is never overwritten") from None
        except OSError:
            if os.name != "nt":
                raise
            try:
                os.rename(tmp, path)                     # Windows rename refuses an existing target
            except FileExistsError:
                raise FigureSelectStop(f"the record {path} appeared meanwhile; it is never overwritten") from None
    finally:
        if os.path.lexists(tmp):
            os.unlink(tmp)


def record_bytes(rec: dict) -> bytes:
    return (json.dumps(rec, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def select(cfg: Mapping[str, Any], raw_dir: str | os.PathLike, out: str | os.PathLike,
           log: str | os.PathLike | None = None, interval: float = MIN_INTERVAL_S, fetch: Fetch = urllib_fetch,
           sleep: Callable[[float], Any] = time.sleep, clock: Callable[[], float] = time.monotonic,
           now: Callable[[], str] = now_utc) -> tuple[bytes, dict, dict]:
    """Runs the A.8 selection and writes the record. Returns (record bytes, record, validator summary)."""
    rule = cfg["analysis"]["figures"]
    template = check_rule(rule)
    if not (isinstance(interval, (int, float)) and interval >= MIN_INTERVAL_S):
        raise FigureSelectStop(f"the request interval must be at least {MIN_INTERVAL_S} s")
    out_p = Path(out)
    log_p = Path(log) if log else None
    _check_new(out_p, "the record")
    if log_p is not None:
        _check_new(log_p, "the log")
        if os.path.abspath(log_p) == os.path.abspath(out_p):
            raise FigureSelectStop("the log and the record must be different files")
    try:
        sources = FG.load_train_sources(cfg, raw_dir)          # pins first; in memory; nothing else opened
    except FG.FigureRecordError as exc:
        raise FigureSelectStop(str(exc)) from None
    specs, diagnosis = {k: sources[k] for k in FG.SOURCE_KINDS}, sources["diagnosis"]
    order = candidates(diagnosis, sources["requirement"], rule["salt"])
    eligible = list(rule["eligible_licences"])
    print(f"FIGURE_SELECT verified {specs['part2']['name']} and {specs['part3']['name']}; {len(diagnosis)} train "
          f"images; {len(sources['ignored'])} other ZIP members ignored; candidates "
          + ", ".join(f"{s} {len(order[s])}" for s in FG.STRATA))
    strata: dict[str, dict] = {}
    queried: list[dict] = []
    with contextlib.ExitStack() as stack:
        log_fh = None
        if log_p is not None:
            log_fh = stack.enter_context(open(log_p, "x", encoding="ascii", newline="\n"))
        q =_Querier(template, fetch, float(interval), sleep, clock, now, log_fh)
        for s in FG.STRATA:
            strata[s], qs = walk_stratum(s, order[s], eligible, q)
            queried.extend(qs)
            print(f"FIGURE_SELECT {s}: {strata[s]['disposition']}, {len(qs)} queried, n_eligible "
                  f"{strata[s]['n_eligible']}" + (f"; {strata[s]['reason']}" if strata[s].get("reason") else ""))
    rec = {"schema": FG.SCHEMA, "created_utc": now(), "label": FG.LABEL, "rule": rule, "sources": specs,
           "strata": strata, "queried": queried}
    data = record_bytes(rec)
    parsed = json.loads(data)
    try:
        summary = FG.validate(parsed, rule, sources)
    except FG.FigureRecordError as exc:
        raise FigureSelectStop(f"the record fails the validator, not written: {exc}") from None
    write_exclusive(out_p, data)
    written, _, _ = FG.check_record(out_p, rule, sources)
    if written != data:
        raise FigureSelectStop(f"the written record {out_p} differs from the validated bytes")
    return data, parsed, summary
