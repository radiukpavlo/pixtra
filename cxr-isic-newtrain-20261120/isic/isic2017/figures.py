"""The A.8 figure-selection record (design plan A.8; config ``analysis.figures``; reviews M1, R-M1b): its schema
``isic2017.figure_selection/2``, the in-memory reading of the train Part 2 / Part 3 sources it is checked against, and
its validation. The producer is :mod:`isic2017.figure_select`; the pre-first-fit admission witness is
:mod:`isic2017.fit_admission` (R-M1a). The record is MANDATORY for the validation pass: a missing or invalid record
stops the pass BEFORE its STARTED record, and its SHA-256 is bound into the freeze receipt.

Schema (every key required; no other key is accepted):

* ``schema``: ``isic2017.figure_selection/2``; ``created_utc``: ``YYYY-MM-DDTHH:MM:SSZ``; ``label``: ``exploratory,
  not pre-registered``; ``rule``: exactly the config block ``analysis.figures`` the selection followed;
* ``sources``: ``part2`` and ``part3``, each ``{name, sha256, bytes}``: the pinned identities of the TRAIN Part 2 ZIP
  and the TRAIN Part 3 CSV the walk was computed from (they must equal the config pins and the verified bytes);
* ``strata``: exactly ``melanoma``, ``seborrheic_keratosis``, ``nevus``, each with ``main`` and ``supplement`` (the
  selected images), ``disposition`` (``complete``, ``shortfall``, ``empty``, ``unreachable``), ``n_eligible``,
  ``n_candidates`` and ``candidates_sha256`` (the stratum's Part 2 pattern-eligible train images in the A.8 order:
  their number and ``common.hash_ids`` of that ordered list), ``walk_end`` (``four_eligible``, ``exhausted``,
  ``unreachable``, ``no_candidates``) and ``reason`` (non-empty text; present exactly when the disposition is not
  ``complete``);
* each selected image: ``isic_id``, ``copyright_license``, ``attribution``, ``retrieved_utc``, ``http_status``,
  ``response_sha256`` (the plan's figure-source table: id, licence, attribution, retrieval time; plus the evidence),
  equal to its entry in ``queried``;
* ``queried``: EVERY licence query made, in walk order (strata in the order above), each with ``stratum``,
  ``isic_id``, ``url``, ``http_status``, ``response_sha256``, ``retrieved_utc``, ``copyright_license``,
  ``attribution``, ``outcome`` (``main``, ``supplement``, ``skipped``, ``unreachable``) and ``reason``.

What the validator recomputes and checks (any difference refuses):

* the candidate order of each stratum, from the verified train Part 3 (diagnoses) and Part 2 (the pattern
  requirement: a value 1 on at least one superpixel for at least one pattern) bytes it is given, read in memory, in
  ascending SHA-256(salt + ISIC id), ties to the smaller id; ``n_candidates`` and ``candidates_sha256`` must match;
* the walk: the stratum's queried ids are exactly the first k candidates in that order (an omitted earlier candidate,
  a reordering or a non-candidate - e.g. a pattern-absent image - refuses); every entry carries its retrieval
  evidence (the licence URL of that id, a UTC retrieval time, the HTTP status and the SHA-256 of the response body;
  status and digest may be null only for an ``unreachable`` query that got no response); each outcome follows from
  the entry (status 200 with an eligible licence and a non-empty attribution: ``main`` for the first 2, then
  ``supplement``; status 200 otherwise: ``skipped``; any other status: ``unreachable``); the walk ends exactly at the
  4th eligible image, at the first unreachable query, or after the last candidate (``exhausted``); any other stop is
  unsupported;
* the disposition follows from the walk: ``four_eligible`` -> ``complete``; ``exhausted`` with 1-3 eligible ->
  ``shortfall``; ``exhausted`` with none or ``no_candidates`` -> ``empty``; ``unreachable`` -> ``unreachable`` with no
  image selected (A.8: none is used until it is resolved); ``n_eligible`` is the number of eligible images walked;
* the selected images are the walk's eligible entries (main first) with the same evidence; ``created_utc`` is not
  earlier than any retrieval time; optionally the Part 3 diagnoses equal the verified train cache index.

Exploratory, not pre-registered.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import io
import json
import re
import zipfile
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from . import adapter as AD
from .common import hash_ids

SCHEMA = "isic2017.figure_selection/2"
LABEL = "exploratory, not pre-registered"
STRATA = ("melanoma", "seborrheic_keratosis", "nevus")
DISPOSITIONS = ("complete", "shortfall", "empty", "unreachable")
OUTCOMES = ("main", "supplement", "skipped", "unreachable")
WALK_ENDS = ("four_eligible", "exhausted", "unreachable", "no_candidates")
PER_STRATUM = {"main": 2, "supplement": 2}
NEED = PER_STRATUM["main"] + PER_STRATUM["supplement"]
TOP_KEYS = {"schema", "created_utc", "label", "rule", "sources", "strata", "queried"}
SOURCE_KINDS = ("part2", "part3")
SOURCE_KEYS = {"name", "sha256", "bytes"}
STRATUM_KEYS = {"main", "supplement", "disposition", "n_eligible", "n_candidates", "candidates_sha256", "walk_end",
                "reason"}
IMAGE_KEYS = {"isic_id", "copyright_license", "attribution", "retrieved_utc", "http_status", "response_sha256"}
QUERY_KEYS = {"stratum", "isic_id", "url", "http_status", "response_sha256", "retrieved_utc", "copyright_license",
              "attribution", "outcome", "reason"}
ISIC_ID = re.compile(r"ISIC_\d{7}")
SHA = re.compile(r"[0-9a-f]{64}")
PLACEHOLDER = "<ISIC_ID>"
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_FEATURES = AD._FILE_RULES["features"]


class FigureRecordError(RuntimeError):
    """The figure-selection record or its sources are missing or invalid (reviews M1, R-M1b)."""


def parse_utc(s: Any) -> _dt.datetime:
    if not isinstance(s, str):
        raise FigureRecordError("a UTC time must be a string YYYY-MM-DDTHH:MM:SSZ")
    try:
        return _dt.datetime.strptime(s, UTC_FORMAT).replace(tzinfo=_dt.UTC)
    except ValueError:
        raise FigureRecordError(f"not a UTC time YYYY-MM-DDTHH:MM:SSZ: {s!r}") from None


def _order_key(salt: str, iid: str) -> tuple[str, str]:
    return hashlib.sha256((salt + iid).encode("utf-8")).hexdigest(), iid


def licence_url(rule: Mapping[str, Any], iid: str) -> str:
    """The licence query URL of one image: the first token of ``analysis.figures.licence_source`` with the id."""
    src = rule.get("licence_source")
    template = src.split()[0] if isinstance(src, str) and src.split() else ""
    if PLACEHOLDER not in template:
        raise FigureRecordError(f"analysis.figures.licence_source has no {PLACEHOLDER} placeholder")
    return template.replace(PLACEHOLDER, iid)


# ------------------------------------------------------------------------------- the train sources (in memory)
def train_spec(cfg: Mapping[str, Any], kind: str, suffix: str) -> dict:
    """The pinned identity ``{name, sha256, bytes}`` of the TRAIN file ``kind`` (``data.files.train``)."""
    spec = cfg["data"]["files"]["train"][kind]
    name = spec.get("name")
    if not isinstance(name, str) or not name.endswith(suffix) or "/" in name or "\\" in name or ".." in name:
        raise FigureRecordError(f"data.files.train.{kind}.name must be a plain {suffix} file name")
    sha, nbytes = spec.get("sha256"), spec.get("bytes")
    if sha is None or nbytes is None:
        raise FigureRecordError(f"{name}: the pinned sha256/bytes are null in data.files.train.{kind}; the pins "
                                "must be committed (reviewed) before the selection runs")
    if not (isinstance(sha, str) and SHA.fullmatch(sha)) or not isinstance(nbytes, int) or isinstance(nbytes, bool):
        raise FigureRecordError(f"{name}: the pinned sha256/bytes are malformed")
    return {"name": name, "sha256": sha, "bytes": nbytes}


def read_verified(raw_dir: str | Path, spec: Mapping[str, Any]) -> bytes:
    """The file's bytes, read once, after its size and SHA-256 match the pins (else FigureRecordError)."""
    p = Path(raw_dir) / spec["name"]
    if not p.is_file():
        raise FigureRecordError(f"{spec['name']}: missing in the raw folder")
    if p.stat().st_size != spec["bytes"]:
        raise FigureRecordError(f"{spec['name']}: {p.stat().st_size} bytes, pinned {spec['bytes']}")
    data = p.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if len(data) != spec["bytes"] or sha != spec["sha256"]:
        raise FigureRecordError(f"{spec['name']}: sha256 {sha} / {len(data)} bytes differ from the pins")
    return data


def part3_from_bytes(data: bytes, name: str) -> dict[str, str]:
    """``adapter.read_part3`` on in-memory bytes: image id -> diagnosis (same checks, same messages)."""
    try:
        raw = pd.read_csv(io.BytesIO(data), header=None, dtype=str, keep_default_na=False)
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise AD.AdapterError(f"{name}: unreadable CSV") from exc
    if raw.shape[1] != 3:
        raise AD.AdapterError(f"{name}: {raw.shape[1]} columns, expected 3")
    if len(raw) and raw.iloc[0, 0].strip().lower() == "image_id":
        header = [str(c).strip() for c in raw.iloc[0]]
        if header != ["image_id", "melanoma", "seborrheic_keratosis"]:
            raise AD.AdapterError(f"{name}: unexpected header {header}")
        raw = raw.iloc[1:]
    if raw.empty:
        raise AD.AdapterError(f"{name}: no rows")
    out: dict[str, str] = {}
    for k, (iid, mel, sk) in enumerate(raw.itertuples(index=False, name=None), start=1):
        iid = iid.strip()
        if not AD.IMAGE_ID.fullmatch(iid):
            raise AD.AdapterError(f"{name} row {k}: bad image id {iid!r}")
        m, s = AD._binary(mel.strip(), f"row {k} melanoma"), AD._binary(sk.strip(), f"row {k} seborrheic_keratosis")
        if m and s:
            raise AD.AdapterError(f"{name} row {k}: both melanoma and seborrheic keratosis")
        if iid in out:
            raise AD.AdapterError(f"{name}: duplicated image ids")
        out[iid] = "melanoma" if m else "seborrheic_keratosis" if s else "nevus"
    return out


def features_from_bytes(data: bytes, name: str) -> dict[str, list[bool]]:
    """``adapter.read_features`` on in-memory bytes: {pattern slug: per-superpixel booleans} (same checks)."""
    try:
        obj = json.loads(data.decode("utf-8"), object_pairs_hook=AD.no_duplicate_keys)
    except (UnicodeDecodeError, ValueError) as exc:
        raise AD.AdapterError(f"{name}: unreadable JSON ({exc})") from exc
    if not isinstance(obj, dict) or set(obj) != set(AD.PATTERN_KEYS):
        keys = sorted(obj) if isinstance(obj, dict) else type(obj).__name__
        raise AD.AdapterError(f"{name}: keys {keys}, expected {sorted(AD.PATTERN_KEYS)}")
    out: dict[str, list[bool]] = {}
    n = None
    for key, slug in AD.PATTERN_KEYS.items():
        v = obj[key]
        if not isinstance(v, list) or not v:
            raise AD.AdapterError(f"{name}: {key!r} is not a non-empty list")
        if not all(type(x) is int and x in (0, 1) for x in v):       # integers 0/1 only (review M1, as adapter)
            raise AD.AdapterError(f"{name}: {key!r} has entries other than the integers 0 and 1")
        if n is not None and len(v) != n:
            raise AD.AdapterError(f"{name}: the four arrays differ in length")
        n = len(v)
        out[slug] = [x == 1 for x in v]
    return out


def part2_requirement_from_zip(data: bytes, name: str) -> tuple[dict[str, bool], list[str]]:
    """Reads every feature JSON member of the Part 2 ZIP in memory (never extracted): image id -> whether at least
    one pattern has a value 1 on at least one superpixel. Returns (that map, the ignored member names)."""
    found: dict[str, bool] = {}
    ignored: list[str] = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for info in z.infolist():
                base = info.filename.rsplit("/", 1)[-1]
                m = None if info.is_dir() else _FEATURES.fullmatch(base)
                if m is None:
                    ignored.append(info.filename)
                    continue
                iid = m.group(1)
                if iid in found:
                    raise AD.AdapterError(f"{name}: two features files for {iid}")
                try:                          # a corrupt deflate stream (zlib.error), an encrypted or
                    raw = z.read(info)        # unsupported member (RuntimeError): review 20261119-133543Z L2;
                except (zlib.error, RuntimeError, NotImplementedError, EOFError) as exc:   # an unsupported
                    # compression method or a truncated stream: review 20261119-143820Z L1
                    raise AD.AdapterError(f"{name}: unreadable ZIP member {info.filename}") from exc
                feats = features_from_bytes(raw, base)
                found[iid] = any(any(v) for v in feats.values())
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError) as exc:
        raise AD.AdapterError(f"{name}: unreadable ZIP") from exc
    if not found:
        raise AD.AdapterError(f"{name}: no feature JSON member")
    return found, ignored


def candidates(diagnosis: Mapping[str, str], requirement: Mapping[str, bool], salt: str) -> dict[str, list[str]]:
    """Per stratum, the images meeting the Part 2 requirement in the A.8 order (salted SHA-256, ties: smaller id)."""
    out = {}
    for s in STRATA:
        ids = [i for i, d in diagnosis.items() if d == s and requirement[i]]
        out[s] = sorted(ids, key=lambda i: _order_key(salt, i))
    return out


def load_train_sources(cfg: Mapping[str, Any], raw_dir: str | Path) -> dict:
    """The verified TRAIN Part 2 ZIP and Part 3 CSV of ``raw_dir`` (pins checked first; read once, in memory, never
    extracted; nothing else in the folder is opened or listed): their pinned identities, the diagnoses, the Part 2
    pattern requirement and the ignored ZIP members. Raises FigureRecordError."""
    specs = {"part2": train_spec(cfg, "part2", ".zip"), "part3": train_spec(cfg, "part3", ".csv")}
    part3 = read_verified(raw_dir, specs["part3"])
    part2 = read_verified(raw_dir, specs["part2"])
    try:
        diagnosis = part3_from_bytes(part3, specs["part3"]["name"])
        requirement, ignored = part2_requirement_from_zip(part2, specs["part2"]["name"])
    except AD.AdapterError as exc:
        raise FigureRecordError(str(exc)) from None
    if set(diagnosis) != set(requirement):
        raise FigureRecordError(f"the Part 2 and Part 3 image ids differ ({len(set(diagnosis) - set(requirement))} "
                                f"only in Part 3, {len(set(requirement) - set(diagnosis))} only in Part 2)")
    return {"part2": specs["part2"], "part3": specs["part3"], "diagnosis": diagnosis, "requirement": requirement,
            "ignored": ignored}


# ------------------------------------------------------------------------------------------------ validation
def _is_text(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def eligible_entry(q: Mapping[str, Any], eligible: list[str]) -> bool:
    """A status-200 entry with an eligible licence and a non-empty attribution."""
    return (q["http_status"] == 200 and isinstance(q["copyright_license"], str) and q["copyright_license"] in eligible
            and _is_text(q["attribution"]))


def _check_query(k: int, q: Any, rule: Mapping[str, Any], eligible: list[str], created: _dt.datetime) -> None:
    if not isinstance(q, dict) or set(q) != QUERY_KEYS:
        got = sorted(q) if isinstance(q, dict) else type(q).__name__
        raise FigureRecordError(f"queried[{k}]: missing retrieval evidence or other keys ({got}); every query needs "
                                f"{sorted(QUERY_KEYS)}")
    iid, where = q["isic_id"], f"queried[{k}]"
    if q["stratum"] not in STRATA or not (isinstance(iid, str) and ISIC_ID.fullmatch(iid)):
        raise FigureRecordError(f"{where}: unknown stratum or not an ISIC id")
    where = f"queried[{k}] {iid}"
    if q["url"] != licence_url(rule, iid):
        raise FigureRecordError(f"{where}: missing retrieval evidence: the url is not the licence query of this id")
    if q["retrieved_utc"] is None:
        raise FigureRecordError(f"{where}: missing retrieval evidence: no retrieved_utc")
    if parse_utc(q["retrieved_utc"]) > created:
        raise FigureRecordError(f"{where}: retrieved after the record's created_utc")
    status, digest, outcome = q["http_status"], q["response_sha256"], q["outcome"]
    if outcome not in OUTCOMES:
        raise FigureRecordError(f"{where}: outcome {outcome!r} is not one of {list(OUTCOMES)}")
    if status is None or digest is None:
        if not (outcome == "unreachable" and status is None and digest is None):
            raise FigureRecordError(f"{where}: missing retrieval evidence: http_status and response_sha256 may be null "
                                    "only together, for an unreachable query that got no response")
    elif not (isinstance(status, int) and not isinstance(status, bool) and isinstance(digest, str)
              and SHA.fullmatch(digest)):
        raise FigureRecordError(f"{where}: missing retrieval evidence: malformed http_status or response_sha256")
    reason = q["reason"]
    if outcome in ("main", "supplement"):
        if not eligible_entry(q, eligible) or reason is not None:
            raise FigureRecordError(f"{where}: outcome {outcome} needs status 200, a licence in {eligible} and an "
                                    "attribution (and no reason)")
    elif outcome == "skipped":
        if status != 200 or eligible_entry(q, eligible) or not _is_text(reason):
            raise FigureRecordError(f"{where}: a skipped query needs status 200, an ineligible licence or attribution "
                                    "and a reason")
    else:
        if not _is_text(reason) or q["copyright_license"] is not None or q["attribution"] is not None:
            raise FigureRecordError(f"{where}: an unreachable query needs a reason and no licence or attribution")


def validate(rec: Any, rule: Mapping[str, Any], sources: Mapping[str, Any],
             train_diagnosis: Mapping[str, str] | None = None) -> dict:
    """Checks a parsed record against the schema, the config rule block ``rule`` (``analysis.figures``) and the
    verified train sources (``load_train_sources``), recomputing the candidates and the walk (module docstring).
    ``train_diagnosis``: optionally the verified train cache index (id -> diagnosis), which must equal Part 3.
    Returns a summary per stratum; raises FigureRecordError."""
    if not isinstance(rec, dict):
        raise FigureRecordError("the figure-selection record is not a JSON object")
    if set(rec) != TOP_KEYS:
        raise FigureRecordError(f"the record's keys differ from the schema: {sorted(set(rec) ^ TOP_KEYS)}")
    if rec["schema"] != SCHEMA or rec["label"] != LABEL:
        raise FigureRecordError(f"the record has another schema or label (needs {SCHEMA})")
    created = parse_utc(rec["created_utc"])
    if json.dumps(rec["rule"], sort_keys=True) != json.dumps(rule, sort_keys=True):
        raise FigureRecordError("the record's rule differs from the config block analysis.figures")
    srcs = rec["sources"]
    if not isinstance(srcs, dict) or set(srcs) != set(SOURCE_KINDS):
        raise FigureRecordError(f"the record's sources must be exactly {list(SOURCE_KINDS)}")
    for kind in SOURCE_KINDS:
        if not isinstance(srcs[kind], dict) or set(srcs[kind]) != SOURCE_KEYS or srcs[kind] != dict(sources[kind]):
            raise FigureRecordError(f"the record's {kind} source identity differs from the verified train {kind} "
                                    f"({sources[kind]['name']}, sha256 {sources[kind]['sha256']})")
    if train_diagnosis is not None and dict(train_diagnosis) != dict(sources["diagnosis"]):
        raise FigureRecordError("the train Part 3 diagnoses differ from the verified train cache index")
    order = candidates(sources["diagnosis"], sources["requirement"], str(rule["salt"]))
    eligible = list(rule["eligible_licences"])
    strata, queried = rec["strata"], rec["queried"]
    if not isinstance(strata, dict) or set(strata) != set(STRATA):
        raise FigureRecordError(f"the record needs exactly the strata {list(STRATA)}")
    if not isinstance(queried, list):
        raise FigureRecordError("queried must be the list of every licence query")
    for k, q in enumerate(queried):
        _check_query(k, q, rule, eligible, created)
    rank = [STRATA.index(q["stratum"]) for q in queried]
    if rank != sorted(rank):
        raise FigureRecordError("queried is not in walk order (strata melanoma, seborrheic_keratosis, nevus)")
    ids = [q["isic_id"] for q in queried]
    if len(set(ids)) != len(ids):
        raise FigureRecordError("an image is queried twice (no retry, no second walk)")
    summary = {}
    for name in STRATA:
        summary[name] = _stratum(name, strata[name], [q for q in queried if q["stratum"] == name], order[name],
                                 eligible, sources["requirement"], sources["diagnosis"])
    return summary


def _stratum(name: str, s: Any, walk: list[dict], order: list[str], eligible: list[str],
             requirement: Mapping[str, bool], diagnosis: Mapping[str, str]) -> dict:
    if not isinstance(s, dict) or set(s) - STRATUM_KEYS or not (STRATUM_KEYS - {"reason"}) <= set(s):
        raise FigureRecordError(f"{name}: the stratum's keys differ from the schema")
    if s["n_candidates"] != len(order) or s["candidates_sha256"] != hash_ids(order):
        raise FigureRecordError(f"{name}: the candidates (n_candidates {s['n_candidates']!r}) differ from the "
                                f"{len(order)} Part 2 pattern-eligible train images recomputed from the sources")
    cand = set(order)
    for q in walk:
        if q["isic_id"] not in cand:
            why = ("has no Part 2 value 1 on any superpixel (pattern-absent)"
                   if diagnosis.get(q["isic_id"]) == name and not requirement.get(q["isic_id"], True)
                   else "is not an official train image of this stratum")
            raise FigureRecordError(f"{name}: {q['isic_id']} was queried or selected but {why}: not an A.8 candidate")
    got = [q["isic_id"] for q in walk]
    if got != order[:len(got)]:
        k = next(i for i, (a, b) in enumerate(zip(got, order, strict=False)) if a != b)
        raise FigureRecordError(f"{name}: the walk does not follow the A.8 order: candidate {order[k]} (position "
                                f"{k + 1}) is omitted or out of order")
    picked: list[dict] = []
    for k, q in enumerate(walk):
        if q["outcome"] == "unreachable" and k != len(walk) - 1:
            raise FigureRecordError(f"{name}: the walk went on after the unreachable query {q['isic_id']}")
        if q["outcome"] in ("main", "supplement"):
            want = "main" if len(picked) < PER_STRATUM["main"] else "supplement"
            if q["outcome"] != want:
                raise FigureRecordError(f"{name}: {q['isic_id']} is eligible image {len(picked) + 1}: {want}")
            picked.append(q)
            if len(picked) == NEED and k != len(walk) - 1:
                raise FigureRecordError(f"{name}: the walk went on after the fourth eligible image")
    if not order:
        end = "no_candidates"
    elif walk and walk[-1]["outcome"] == "unreachable":
        end = "unreachable"
    elif len(picked) == NEED:
        end = "four_eligible"
    elif len(walk) == len(order):
        end = "exhausted"
    else:
        raise FigureRecordError(f"{name}: unsupported stop: the walk ended after {len(walk)} of {len(order)} "
                                f"candidates with {len(picked)} eligible images, no refusal and no exhaustion")
    if s["walk_end"] != end:
        raise FigureRecordError(f"{name}: walk_end {s['walk_end']!r} is not what the walk shows ({end})")
    disp = {"four_eligible": "complete", "unreachable": "unreachable", "no_candidates": "empty",
            "exhausted": "shortfall" if picked else "empty"}[end]
    if s["disposition"] not in DISPOSITIONS or s["disposition"] != disp:
        raise FigureRecordError(f"{name}: unsupported disposition {s['disposition']!r}: the walk ({end}, "
                                f"{len(picked)} eligible) supports {disp!r} only")
    n_el = s["n_eligible"]
    if not isinstance(n_el, int) or isinstance(n_el, bool) or n_el != len(picked):
        raise FigureRecordError(f"{name}: n_eligible must be the {len(picked)} eligible images walked")
    if (disp == "complete") == ("reason" in s) or (disp != "complete" and not _is_text(s["reason"])):
        raise FigureRecordError(f"{name}: a {disp} stratum needs a reason" if disp != "complete" else
                                f"{name}: a complete stratum has no reason")
    sel = [] if disp == "unreachable" else picked
    want = {"main": sel[:PER_STRATUM["main"]], "supplement": sel[PER_STRATUM["main"]:]}
    for part, qs in want.items():
        imgs = s[part]
        if not isinstance(imgs, list) or len(imgs) != len(qs):
            raise FigureRecordError(f"{name}: {part} must be the walk's {len(qs)} eligible image(s) "
                                    f"{[q['isic_id'] for q in qs]}")
        for im, q in zip(imgs, qs, strict=True):
            if not isinstance(im, dict) or set(im) != IMAGE_KEYS or any(im[k] != q[k] for k in IMAGE_KEYS):
                raise FigureRecordError(f"{name}: the {part} image {q['isic_id']} differs from its queried entry "
                                        "(id, licence, attribution, retrieval time, status, digest)")
    return {"disposition": disp, "n_main": len(want["main"]), "n_supplement": len(want["supplement"]),
            "n_eligible": len(picked), "n_candidates": len(order), "n_queried": len(walk), "walk_end": end}


def check_record(path: str | Path | None, rule: Mapping[str, Any], sources: Mapping[str, Any],
                 train_diagnosis: Mapping[str, str] | None = None) -> tuple[bytes, dict, dict]:
    """Reads and validates the record file. Returns (raw bytes, parsed record, summary)."""
    if not path:
        raise FigureRecordError("the A.8 figure-selection record is mandatory (--figure-record)")
    p = Path(path)
    if not p.is_file():
        raise FigureRecordError(f"the figure-selection record is missing: {p.name}")
    raw = p.read_bytes()
    try:
        rec = json.loads(raw)
    except ValueError:
        raise FigureRecordError("the figure-selection record is not valid JSON") from None
    return raw, rec, validate(rec, rule, sources, train_diagnosis)


# ------------------------------------------------------------------------- secondary provenance consistency
def _earliest(train_done_files: list[Path]) -> tuple[_dt.datetime, Any, Any]:
    if not train_done_files:
        raise FigureRecordError("no study fit to compare the record with")
    best = None
    for f in train_done_files:
        td = json.loads(Path(f).read_text(encoding="utf-8"))
        secs = sum(float(h["seconds"]) for h in td.get("history", []))
        start = parse_utc(td["finished_utc"]) - _dt.timedelta(seconds=secs)
        if best is None or start < best[0]:
            best = (start, td.get("cell"), td.get("fit"))
    return best


def earliest_fit_start(train_done_files: list[Path]) -> dict:
    """A LENIENT upper bound of the earliest study-fit training start (per fit, ``finished_utc`` of
    ``train_done.json`` minus the summed epoch ``seconds``). Only a secondary consistency check: the ordering proof is
    the admission witness of :mod:`isic2017.fit_admission` (review R-M1a)."""
    start, cell, fit = _earliest(train_done_files)
    return {"utc": start.isoformat().replace("+00:00", "Z"), "cell": cell, "fit": fit,
            "derived_as": "min over the 24 study fits of train_done.finished_utc - sum(history[].seconds)"}
