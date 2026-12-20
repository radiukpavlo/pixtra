"""Two-fit rehearsal journal: the event records and the conditional graph, observed only.

Contract: REV3 sections 5.3 to 5.5 and REV4 sections 5.4 to 5.7, under rulings B1 and B3 of
``reviews/20261024_two_fit_rehearsal_REV4_integrator_disposition.md`` and the successor rulings R1, N-1 to N-3 of
``reviews/20261024-1653_Codex_integrator_to_Stream2_rehearsal_e0e22c1_SOURCE_AND_D1_D9_RULINGS.md``,
``requests/20261024-1714_Codex_integrator_to_Stream2_C1_C2_N1_N4_and_NO_REPLAY_RULINGS.md`` and
``requests/20261024-1729_Codex_integrator_to_Stream2_successor_AUTHORITY_SCHEMA_LOCK_RULINGS.md``.

* **Observation, never authority (R1).** :func:`scan` lists every entry, places it by the conditional graph and checks
  the self-contained records it can read (J1, J3, J3v, J5 and J6). What it returns grants nothing. App identity,
  publication, an outcome, a stop, accounting, retention, cost and closure are decided only by
  :mod:`cxr_audit.cloud.rehearsal_authority`, which validates each record's content and bindings against independently
  checked inputs; the writers that need such a decision live there too.
* **An invalid receipt is a gap, not a dead end (F-B and N-3 of the 2121 ruling).** Every binding of a live-path record
  that the journal's own bytes can show is checked here, so a record the authority would refuse on those grounds is a
  preserved survivor: a malformed J1 or one bound to another J0; a J3 bound to another J2 or whose disposition does
  not match J0's F_cap; a J3v that is not what J3's saved frame re-derives under J0's F_cap and exact weight length.
  The gap withholds publication, an outcome and closure, and leaves the bounded safety stop and accounting to an
  independently valid identity. J0's values are read here only to re-derive J3v; whether J0 is the checked intent is
  the authority's decision.
* **Bounded reads (F-H of ``reviews/20261024-2250_Codex_integrator_to_Stream2_59344cd_FULL_CHAIN_SOURCE_AND_AUTHOR_
  DISPOSITION.md`` and ``requests/20261024-2252_Codex_integrator_to_Stream2_59344cd_F_H_F_I_BOUNDED_SUCCESSOR_
  ALLOCATION.md``).** A saved frame's bytes are kept only through :func:`matches_identity` with an explicit finite limit,
  checked against the held descriptor's size before the first read; retention stops at that length. The scan keeps a
  frame only after J3's placement, its disposition and its length against J0's F_cap are decided, and only within its
  bound: the checked context's exact F_cap when the authority supplies it, otherwise the reviewed per-fit transport
  ceiling ``PER_FIT_BYTES``, which every F_cap lies below. That ceiling only bounds memory; it admits nothing. A frame
  over its cap, a frame in the wrong folder for its disposition, and any J3 without a usable J0 value within the bound
  are streamed and hashed against their identity, or not read at all, and never kept or parsed.
* **B1, J3 then J3v.** J3 records only what was observed before any parsing: the received object's disposition, its
  raw length, the locally computed whole-frame SHA-256, the immutable identity of the saved file (``received/frame.bin``,
  or ``refused/frame.bin`` for a frame over F_cap) and the digest of the J2 it follows. The parsed header, kind, payload
  digest and the validation outcome go into the separate, later J3v. J3 is never rewritten, and a refused frame is
  preserved, never published. J5 binds J3v, the whole-frame digest and the exact output bytes.
* **B3, a conditional graph, not a gap-free filename list.** Each event names its allowed predecessors, and J6's
  outcome names the states it may follow: the no-result branch goes from J2 to J6 and legitimately omits J3 to J5. A
  file whose prerequisite is missing or invalid, or any unknown file, is an out-of-order survivor and makes the state a
  typed ``journal_gap``. An existing J6 is kept but waives no missing prerequisite. Recovery never back-fills an
  original event and never reads absence as proof of no call.
* **Final names (N-1).** A final record must be a regular file with one link. A final name whose only other link is
  its own recognized staging name (an interrupted publication, proved by the same device and inode) is ``incomplete``;
  any other symlink, non-regular entry or link count is a survivor. Either is a gap; nothing is repaired or deleted.
* **Staging names (N-2).** Only ``.<final>.<pid>.<16 lowercase hex>.part`` whose final name belongs to the directory it
  lies in is a partial. It is listed and kept, and a verified closure requires that none exists. Every other dot-file
  is a survivor.
* **Strict or limited (R6-4 of ``reviews/20261026_REV6_limited_closure_Codex_integrator_CONTRACT_RULINGS.md``).** A
  J0 /2 journal is strict: J12L and a post-closure record are survivors there. A J0 /3 journal is limited_b: it places
  only J12L and its numbered post-closure records after J8, and J9 to J12 are survivors. Which J0 is the checked
  intent stays the authority's decision.
* **The ``client_lost_during_publication`` label (N-3)** covers every J3 or J3v state without J5: a received weight
  frame, an object over F_cap or not bytes, a refused frame and a valid refusal frame. It says only where the client
  was lost; whether a weight publication was underway is read from the validated J3 and J3v, never from the label.
"""
from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cxr_audit.cloud.rehearsal_frame import (
    FrameRefusal,
    VerifiedFrame,
    output_names,
    sidecar,
    verify_frame,
)
from cxr_audit.cloud.rehearsal_store import domain_ok, partial_target, read_record
from cxr_audit.cloud.rehearsal_terms import (
    PER_FIT_BYTES,
    RehearsalRefusal,
    canonical_bytes,
    check_run_fit,
    refuse_unless,
    sha256_hex,
)

FILES = {"J0": "00_submit_intent.json", "J1": "01_process.json", "J2": "02_app.json",
         "J3": "03_result_intent.json", "J3V": "03v_frame_validation.json", "J5": "05_published.json",
         "J6": "06_outcome.json", "J8": "08_stopped.json", "J8U": "08_stop_unproved.json",
         "J9": "09_inventory.json", "J10": "10_retention.json", "J11C": "11_cost_raw.json",
         "J11L": "11_run_ledger_raw.json", "J11": "11_cost.json", "J12R": "12_reconciled_row_raw.json",
         "J12": "12_closure.json", "J12L": "12l_limited_closure.json"}
_N = "([1-9][0-9]{0,3})"
STEMS = {"J7I": "07_stop_intent", "J7R": "07_stop_raw", "J9R": "09_inventory_raw", "APPR": "02r_app_list_raw",
         "LIST": "06r_journal_listing", "OBS": "06o_recovery_observation", "STREAM": "06s_stream_raw",
         "J10R": "10_retention_raw", "PCC": "13l_post_closure"}
NUMBERED = {key: re.compile(rf"{stem}_{_N}\.json") for key, stem in STEMS.items()}
APP_LOOKUP = {"recovered": "02r_app_recovered.json", "absent": "02r_app_absent.json",
              "ambiguous": "02r_app_ambiguous.json"}
PUBLICATION_STATE = "06r_publication_state.json"
RECEIVED, REFUSED, OUTPUTS = "received", "refused", "outputs"
FRAME_FILE = "frame.bin"
_ORDER = ("J0", "J1", "J2", "J3", "J3V", "J5")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_CHUNK = 1 << 20

# J6's outcome -> the gap-free pre-outcome states it may follow (B3). The no-result outcomes follow J2 (or, for the
# client's own deadline, any state before a result); nothing after them is required.
LIVE_OUTCOMES = {"completed": ("J5",), "refused_in_container": ("J3V",), "payload_refused": ("J3", "J3V"),
                 "startup_timeout": ("J2",), "execution_timeout": ("J2",), "deadline_exit": ("J0", "J1", "J2"),
                 "provider_terms_contradicted": ("J2", "J3", "J3V", "J5")}
RECOVERY_OUTCOMES = {"client_lost_before_app_id": ("J0", "J1"), "client_lost_after_app_id": ("J2",),
                     "client_lost_during_publication": ("J3", "J3V"), "client_lost_after_publication": ("J5",)}
OUTCOMES = {**LIVE_OUTCOMES, **RECOVERY_OUTCOMES}
NO_CLOSURE_OUTCOMES = ("provider_terms_contradicted",)      # REV3 section 4.7: terminal, J12 is never written
J3_DISPOSITIONS = ("received", "over_cap", "not_bytes")
J3V_OUTCOMES = ("weights_valid", "refusal_valid", "refused")
# J3 and J6 bind the digest of the record they follow, so both carry a new version; no /1 record is read as /2. J0
# /2 adds the terms basis and the US$2.50 cap per fit (REV5 R-a, R-b); no J0 /1 is read as /2. J0 /3 is the limited_b
# acceptance of PI D6-Q-OBS B only (R6-4): a /2 journal is strict and never limited, a /3 journal never strict.
SCHEMAS = {"J0": "cxr_audit.rehearsal_submit_intent/2", "J0L": "cxr_audit.rehearsal_submit_intent/3",
           "J1": "cxr_audit.rehearsal_process/1",
           "J3": "cxr_audit.rehearsal_result_intent/2", "J3V": "cxr_audit.rehearsal_frame_validation/1",
           "J5": "cxr_audit.rehearsal_published/1", "J6": "cxr_audit.rehearsal_outcome/2"}


def hex64(value: Any) -> bool:
    return type(value) is str and _HEX64.fullmatch(value) is not None


def _open_held(path: Path) -> int:
    return os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))


def matches_identity(path: Path, identity: Mapping[str, Any], *,
                     limit: int | None = None) -> tuple[bool, bytes | None]:
    """Whether ``path`` is the file ``identity`` recorded (a regular file with the same device and inode, read through
    that descriptor, with the recorded integer length and SHA-256), streamed and hashed in chunks. With ``limit`` the
    bytes are also returned, but only for a recorded length within that finite limit: it is checked before the file is
    opened, the held descriptor's size must equal it before the first read, and the read stops past it (F-H). Without a
    limit nothing is kept. The kept bytes never exceed the limit; a kept frame is briefly held twice while its chunks
    are joined, and one chunk past the recorded length may be read into scratch before the read stops."""
    size = identity["bytes"]
    if type(size) is not int or size < 0 or (limit is not None and (type(limit) is not int or size > limit)):
        return False, None
    try:
        fd = _open_held(path)
    except OSError:
        return False, None
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or (info.st_dev, info.st_ino) != (identity["device"], identity["inode"])
                or info.st_size != size):
            return False, None
        digest, parts, total = hashlib.sha256(), [], 0
        while chunk := os.read(fd, _CHUNK):
            total += len(chunk)
            if total > size:
                return False, None
            digest.update(chunk)
            if limit is not None:
                parts.append(chunk)
    except OSError:
        return False, None
    finally:
        os.close(fd)
    ok = total == size and digest.hexdigest() == identity["sha256"]
    return ok, (b"".join(parts) if ok and limit is not None else None)


def _stream_sha256(path: Path) -> str | None:
    try:
        fd = _open_held(path)
    except OSError:
        return None
    digest = hashlib.sha256()
    try:
        while chunk := os.read(fd, _CHUNK):
            digest.update(chunk)
    except OSError:
        return None
    finally:
        os.close(fd)
    return digest.hexdigest()


def _check(doc: Any, key: str, fields: set[str], run_id: str, fit: str) -> dict:
    refuse_unless(type(doc) is dict and set(doc) == fields and doc.get("schema") == SCHEMAS[key]
                  and doc.get("run_id") == run_id and doc.get("fit") == fit, "journal_record_invalid",
                  f"{FILES[key]} is not this fit's exact record")
    return doc


# ---- the records the scan can check on their own ----

J1_FIELDS = frozenset({"schema", "run_id", "fit", "j0_sha256", "pid", "process_start", "boot_id", "boot_scope",
                       "pid_namespace", "argv"})


def check_j1(doc: Any, *, run_id: str, fit: str) -> dict:
    """J1, the optional process record (1729 line 34): its exact fields and types. Its J0 binding is checked against
    J0's bytes by :func:`scan`. Its PID, domain and argv are never used to signal a process."""
    _check(doc, "J1", J1_FIELDS, run_id, fit)
    argv = doc["argv"]
    refuse_unless(hex64(doc["j0_sha256"]) and type(doc["pid"]) is int and doc["pid"] > 0
                  and (doc["process_start"] is None or type(doc["process_start"]) is str) and domain_ok(doc)
                  and type(argv) is list and 1 <= len(argv) <= 64
                  and all(type(arg) is str and 0 < len(arg) <= 4096 for arg in argv), "journal_record_invalid",
                  "J1 is not an exact process record")
    return doc


J3_FIELDS = frozenset({"schema", "run_id", "fit", "j2_sha256", "disposition", "frame_length", "frame_sha256", "file"})
FILE_FIELDS = frozenset({"relative", "bytes", "sha256", "device", "inode", "dir_sync"})


def check_j3(doc: Any, *, run_id: str, fit: str) -> dict:
    _check(doc, "J3", J3_FIELDS, run_id, fit)
    disposition, saved = doc["disposition"], doc["file"]
    if disposition == "not_bytes":
        ok = doc["frame_length"] is None and doc["frame_sha256"] is None and saved is None
    else:
        relative = f"{RECEIVED if disposition == 'received' else REFUSED}/{FRAME_FILE}"
        ok = (disposition in J3_DISPOSITIONS and type(doc["frame_length"]) is int and doc["frame_length"] >= 0
              and hex64(doc["frame_sha256"]) and type(saved) is dict and set(saved) == FILE_FIELDS
              and saved["relative"] == relative and type(saved["bytes"]) is int and saved["bytes"] >= 0
              and saved["bytes"] == doc["frame_length"]
              and saved["sha256"] == doc["frame_sha256"] and type(saved["device"]) is int
              and type(saved["inode"]) is int and saved["inode"] > 0 and saved["dir_sync"] in ("done", "unsupported"))
    refuse_unless(ok and hex64(doc["j2_sha256"]), "journal_record_invalid",
                  "J3 does not record one observed disposition exactly")
    return doc


J3V_FIELDS = frozenset({"schema", "run_id", "fit", "j3_sha256", "outcome", "step", "reason", "frame"})


def check_j3v(doc: Any, *, run_id: str, fit: str) -> dict:
    _check(doc, "J3V", J3V_FIELDS, run_id, fit)
    outcome, parsed = doc["outcome"], doc["frame"]
    if outcome == "refused":
        ok = type(doc["step"]) is int and type(doc["reason"]) is str and parsed is None
    else:
        kind = {"weights_valid": "weights", "refusal_valid": "refusal"}.get(outcome)
        ok = (kind is not None and doc["step"] is None and doc["reason"] is None and type(parsed) is dict
              and parsed.get("kind") == kind and hex64(parsed.get("header_sha256"))
              and (kind == "refusal" or hex64(parsed.get("weights_sha256"))))
    refuse_unless(ok and hex64(doc["j3_sha256"]), "journal_record_invalid",
                  "J3v does not record one validation outcome exactly")
    return doc


J5_FIELDS = frozenset({"schema", "run_id", "fit", "j3v_sha256", "frame_sha256", "outputs"})
OUTPUT_FIELDS = ("bytes", "device", "inode", "sha256")


def check_j5(doc: Any, *, run_id: str, fit: str) -> dict:
    _check(doc, "J5", J5_FIELDS, run_id, fit)
    outputs = doc["outputs"]
    ok = (hex64(doc["j3v_sha256"]) and hex64(doc["frame_sha256"]) and type(outputs) is dict
          and set(outputs) == set(output_names(fit))
          and all(type(entry) is dict and set(entry) == set(OUTPUT_FIELDS) and type(entry["bytes"]) is int
                  and entry["bytes"] > 0 and hex64(entry["sha256"]) and type(entry["device"]) is int
                  and type(entry["inode"]) is int and entry["inode"] > 0 for entry in outputs.values()))
    refuse_unless(ok, "journal_record_invalid", "J5 does not bind exactly the three outputs")
    return doc


def frame_validation(frame: bytes, *, f_cap: int, weights_length: int, run_id: str,
                     fit: str) -> tuple[VerifiedFrame | None, dict]:
    """Steps 3 to 7 on a saved frame's bytes, then F-D of the 2121 ruling: a weights frame must carry the admitted exact
    weight length, or it is refused at step 7 (``frame_weights_length``) and takes the payload-refused branch. Returns
    the verified frame (or ``None``) and J3v's outcome, step, reason and parsed fields; a refusal records only its step
    and reason."""
    try:
        verified = verify_frame(frame, f_cap=f_cap, run_id=run_id, fit=fit)
        if verified.kind == "weights" and verified.header["weights_length"] != weights_length:
            raise FrameRefusal(7, "frame_weights_length", "the weight length is not the admitted exact length")
    except FrameRefusal as exc:
        return None, {"outcome": "refused", "step": exc.step, "reason": exc.reason, "frame": None}
    outcome = "weights_valid" if verified.kind == "weights" else "refusal_valid"
    return verified, {"outcome": outcome, "step": None, "reason": None, "frame": verified.validation_record()}


def expected_outputs(validation: Mapping[str, Any], fit: str) -> dict[str, str]:
    """Each output's SHA-256 from a weights validation record (J3v's ``frame``, or a fresh re-derivation)."""
    weights_name, header_name, sidecar_name = output_names(fit)
    return {weights_name: validation["weights_sha256"], header_name: validation["header_sha256"],
            sidecar_name: sha256_hex(sidecar(validation["weights_sha256"], fit))}


J6_FIELDS = frozenset({"schema", "run_id", "fit", "outcome", "by", "follows", "follows_sha256"})


def check_j6(doc: Any, *, run_id: str, fit: str) -> dict:
    _check(doc, "J6", J6_FIELDS, run_id, fit)
    outcome, by = doc["outcome"], doc["by"]
    refuse_unless(outcome in OUTCOMES and by in ("client", "recovery")
                  and (by == "recovery") == (outcome in RECOVERY_OUTCOMES) and doc["follows"] in OUTCOMES[outcome]
                  and hex64(doc["follows_sha256"]),
                  "journal_record_invalid", "J6 is not one exact outcome after an allowed state")
    return doc


def content_ok(outcome: str, last: str | None, docs: Mapping[str, dict]) -> bool:
    """The outcomes that depend on what J3 or J3v recorded, not only on which file is last."""
    j3, j3v = docs.get("J3"), docs.get("J3V")
    if outcome == "payload_refused":
        return ((last == "J3" and j3 is not None and j3["disposition"] in ("over_cap", "not_bytes"))
                or (last == "J3V" and j3v is not None and j3v["outcome"] == "refused"))
    if outcome == "refused_in_container":
        return j3v is not None and j3v["outcome"] == "refusal_valid"
    return True


# ---- the state of a journal (B3), observed ----

@dataclass(frozen=True)
class JournalState:
    """What one scan observed. Nothing here is authority (R1): use :mod:`cxr_audit.cloud.rehearsal_authority`."""
    files: tuple[str, ...]                # every entry present, directories with a trailing slash
    partials: tuple[str, ...]             # staging names of interrupted exclusive writes (N-2), never removed
    incomplete: tuple[str, ...]           # final names still linked to their own staging name (N-1)
    events: frozenset[str]                # every recognized single event file present, legal or not
    last: str | None                      # the furthest pre-outcome event placed by the graph
    outcome: str | None                   # J6's outcome, when J6 is placed
    app_lookup: str | None                # recovered, absent or ambiguous, when placed
    stop_rounds: int
    j8_placed: bool                       # a J8 file placed by the graph; never a proof that the App stopped
    inventory_reads: int
    numbered: Mapping[str, tuple[int, ...]]   # the placed numbers of each numbered family
    survivors: tuple[str, ...]            # out-of-order, unknown or invalid entries
    docs: Mapping[str, dict] = field(default_factory=dict)
    raws: Mapping[str, bytes] = field(default_factory=dict)

    @property
    def gap(self) -> bool:
        return bool(self.survivors or self.incomplete)


def _family(folder: str | None, name: str, fit: str) -> bool:
    """Whether ``name`` is a final name of ``folder`` (``None``: the journal directory itself)."""
    if folder is None:
        return (name in FILES.values() or name in APP_LOOKUP.values() or name == PUBLICATION_STATE
                or any(pattern.fullmatch(name) for pattern in NUMBERED.values()))
    if folder in (RECEIVED, REFUSED):
        return name == FRAME_FILE
    return folder == OUTPUTS and name in output_names(fit)


def _entries(journal: Path, fit: str) -> tuple[list[str], list[str]]:
    names, partials = [], []
    for entry in sorted(os.listdir(journal)):
        target = partial_target(entry)
        if target is not None and _family(None, target, fit):
            partials.append(entry)
            continue
        is_dir = stat.S_ISDIR(os.lstat(journal / entry).st_mode)
        if is_dir and entry in (RECEIVED, REFUSED, OUTPUTS):
            names.append(f"{entry}/")
            for inner in sorted(os.listdir(journal / entry)):
                target = partial_target(inner)
                full = f"{entry}/{inner}"
                (partials if target is not None and _family(entry, target, fit) else names).append(full)
        else:
            names.append(f"{entry}/" if is_dir else entry)
    return names, partials


def _final(journal: Path, name: str, partials: list[str]) -> str:
    """``"ok"`` for a regular file with one link; ``"incomplete"`` when its only other link is its own recognized
    staging name (same device and inode); ``"invalid"`` for anything else."""
    try:
        info = os.lstat(journal / name)
    except OSError:
        return "invalid"
    if not stat.S_ISREG(info.st_mode):
        return "invalid"
    if info.st_nlink == 1:
        return "ok"
    folder, _, base = name.rpartition("/")
    own = 0
    for partial in partials:
        where, _, staged = partial.rpartition("/")
        if where != folder or partial_target(staged) != base:
            continue
        try:
            other = os.lstat(journal / partial)
        except OSError:
            continue
        own += stat.S_ISREG(other.st_mode) and (other.st_dev, other.st_ino) == (info.st_dev, info.st_ino)
    return "incomplete" if info.st_nlink == 2 and own == 1 else "invalid"


def _load(journal: Path, key: str, checker, run_id: str, fit: str) -> tuple[bytes | None, dict | None]:
    try:
        raw, doc = read_record(journal / FILES[key])
        return raw, checker(doc, run_id=run_id, fit=fit)
    except (RehearsalRefusal, OSError):
        return None, None


def _admitted(j0: Any, bound: int) -> tuple[int, int] | None:
    """F_cap and the exact weight length that J0 states, read only to re-derive J3v; never an authority. A value beyond
    the scan's independent bound is no usable value (F-H): J0 never widens how much of a frame is kept."""
    try:
        cap, length = j0["envelope"]["f_cap"], j0["weights_length"]
    except (KeyError, TypeError):
        return None
    return (cap, length) if (type(cap) is int and 0 < cap <= bound and type(length) is int
                             and 0 < length <= bound) else None


def _contiguous(numbers: set[int]) -> bool:
    return numbers == set(range(1, len(numbers) + 1))


def scan(journal: str | os.PathLike[str], *, run_id: str, fit: str, f_cap: int | None = None) -> JournalState:
    """Classify a journal by its conditional graph. Every entry is listed and placed; nothing is inferred from
    absence, and a record that does not parse, check or bind is a survivor, never a refusal of the scan itself.

    ``f_cap`` is the checked context's exact F_cap, supplied by :mod:`cxr_audit.cloud.rehearsal_authority`; it bounds
    every kept frame and is never widened. A scan without a context is bounded by ``PER_FIT_BYTES`` instead (F-H)."""
    check_run_fit(run_id, fit)
    refuse_unless(f_cap is None or (type(f_cap) is int and 0 < f_cap < PER_FIT_BYTES), "term_invalid",
                  "the scan bound is not a checked F_cap")
    bound = PER_FIT_BYTES if f_cap is None else f_cap
    journal = Path(journal)
    names, partials = _entries(journal, fit)
    by_name = {name: key for key, name in FILES.items()}
    outputs = {f"{OUTPUTS}/{name}" for name in output_names(fit)}
    places = ({f"{RECEIVED}/", f"{REFUSED}/", f"{OUTPUTS}/", f"{RECEIVED}/{FRAME_FILE}", f"{REFUSED}/{FRAME_FILE}",
               PUBLICATION_STATE} | set(APP_LOOKUP.values()) | outputs)
    events, numbered, extras, survivors, incomplete = set(), {key: set() for key in NUMBERED}, set(), [], []
    for name in names:
        if not name.endswith("/") and (name in by_name or name in places or any(
                pattern.fullmatch(name) for pattern in NUMBERED.values())):
            kind = _final(journal, name, partials)
            if kind != "ok":
                (incomplete if kind == "incomplete" else survivors).append(name)
                continue
        if name in by_name:
            events.add(by_name[name])
            continue
        match = next(((key, m) for key, pattern in NUMBERED.items() if (m := pattern.fullmatch(name))), None)
        if match is not None:
            numbered[match[0]].add(int(match[1].group(1)))
        elif name in places:
            extras.add(name)
        else:
            survivors.append(name)
    raws, docs, admitted, limited = {}, {}, None, False
    for key in ("J0", "J2"):                                       # their exact bytes, for the bindings below
        if key in events:
            try:
                raws[key], parsed = read_record(journal / FILES[key])
            except (RehearsalRefusal, OSError):
                continue
            if key == "J0" and type(parsed) is dict and parsed.get("schema") in (SCHEMAS["J0"], SCHEMAS["J0L"]):
                admitted, limited = _admitted(parsed, bound), parsed["schema"] == SCHEMAS["J0L"]
    for key, checker in (("J1", check_j1), ("J3", check_j3), ("J3V", check_j3v), ("J5", check_j5), ("J6", check_j6)):
        if key in events:
            raw, doc = _load(journal, key, checker, run_id, fit)
            if doc is not None:
                raws[key], docs[key] = raw, doc

    def keep(present: bool, ok: bool, label: str) -> bool:
        if present and not ok:
            survivors.append(label)
        return present and ok

    def keep_numbered(key: str, ok: bool) -> bool:
        numbers = numbered[key]
        allowed = ok and _contiguous(numbers)
        for n in sorted(numbers):
            keep(True, allowed, f"{STEMS[key]}_{n}.json")
        if not allowed:
            numbers.clear()
        return allowed

    has = events.__contains__
    j0 = keep(has("J0"), True, FILES["J0"])
    j1_doc = docs.get("J1")
    j1 = keep(has("J1"), j0 and j1_doc is not None and "J0" in raws and j1_doc["j0_sha256"] == sha256_hex(raws["J0"]),
         FILES["J1"])                                              # a malformed or unbound J1 is a gap, never a veto
    j2 = keep(has("J2"), j0, FILES["J2"])
    both_frames = {f"{RECEIVED}/{FRAME_FILE}", f"{REFUSED}/{FRAME_FILE}"} <= extras
    frame_at = {}
    for folder in (RECEIVED, REFUSED):
        directory = keep(f"{folder}/" in extras, j2, f"{folder}/")
        frame_at[folder] = keep(f"{folder}/{FRAME_FILE}" in extras, directory and not both_frames,
                                f"{folder}/{FRAME_FILE}")
    j3_doc, saved = docs.get("J3"), None
    j3_ok = j2 and j3_doc is not None and "J2" in raws and j3_doc["j2_sha256"] == sha256_hex(raws["J2"])
    if j3_ok and j3_doc["disposition"] == "not_bytes":
        j3_ok = not frame_at[RECEIVED] and not frame_at[REFUSED]
    elif j3_ok:                                                    # F-H: placement and length first, then one read
        received = j3_doc["disposition"] == "received"
        folder, other = (RECEIVED, REFUSED) if received else (REFUSED, RECEIVED)
        j3_ok = (frame_at[folder] and not frame_at[other] and admitted is not None
                 and received == (j3_doc["frame_length"] <= admitted[0]))
        if j3_ok:                                                  # only a received frame within the bound is kept
            j3_ok, saved = matches_identity(journal / j3_doc["file"]["relative"], j3_doc["file"],
                                            limit=bound if received else None)
    j3 = keep(has("J3"), j3_ok, FILES["J3"])
    j3v_doc = docs.get("J3V")
    j3v_ok = (j3 and j3_doc["disposition"] == "received" and j3v_doc is not None
              and j3v_doc["j3_sha256"] == sha256_hex(raws["J3"]))
    if j3v_ok:                                                     # N-4 at the scan: J3v must be what the frame is
        _, derived = frame_validation(saved, f_cap=admitted[0], weights_length=admitted[1], run_id=run_id, fit=fit)
        j3v_ok = canonical_bytes({key: j3v_doc[key] for key in derived}, newline=False) == canonical_bytes(
            derived, newline=False)
    j3v = keep(has("J3V"), j3v_ok, FILES["J3V"])
    weights_valid = j3v and j3v_doc["outcome"] == "weights_valid"
    keep(f"{OUTPUTS}/" in extras, weights_valid, f"{OUTPUTS}/")
    for name in sorted(outputs & extras):
        keep(True, weights_valid, name)
    j5_doc = docs.get("J5")
    j5_ok = weights_valid and outputs <= extras and j5_doc is not None
    if j5_ok:
        expected = expected_outputs(j3v_doc["frame"], fit)
        j5_ok = (j5_doc["j3v_sha256"] == sha256_hex(raws["J3V"]) and j5_doc["frame_sha256"] == j3_doc["frame_sha256"]
                 and all(j5_doc["outputs"][name]["sha256"] == digest
                         and matches_identity(journal / OUTPUTS / name, j5_doc["outputs"][name])[0]
                         for name, digest in expected.items()))
    j5 = keep(has("J5"), j5_ok, FILES["J5"])
    last = None
    for key, reached in zip(_ORDER, (j0, j1, j2, j3, j3v, j5)):
        if reached:
            last = key
    keep_numbered("STREAM", j2)                                    # the live client's captured output stream
    j6_doc, outcome = docs.get("J6"), None
    if keep(has("J6"), j0 and j6_doc is not None and j6_doc["follows"] == last
            and content_ok(j6_doc["outcome"], last, docs), FILES["J6"]):
        outcome = j6_doc["outcome"]
    app_reads_ok = keep_numbered("APPR", j0 and not j2)
    lookups = [kind for kind, name in APP_LOOKUP.items() if name in extras]
    app_lookup = None
    for kind in lookups:
        if keep(True, app_reads_ok and len(numbered["APPR"]) >= 2 and len(lookups) == 1, APP_LOOKUP[kind]):
            app_lookup = kind
    keep(PUBLICATION_STATE in extras, j3 and not j5 and outcome == "client_lost_during_publication",
         PUBLICATION_STATE)
    keep_numbered("LIST", j0)
    keep_numbered("OBS", j0)
    # A stop needs a placed App identity. Without a gap it follows J6; under a gap it is the bounded safety stop of B3.
    identity = last in ("J2", "J3", "J3V", "J5") or app_lookup == "recovered"
    may_stop = identity and (outcome is not None or bool(survivors) or bool(incomplete))
    rounds_ok = keep_numbered("J7I", may_stop)
    intents = numbered["J7I"]
    for n in sorted(numbered["J7R"]):
        keep(True, rounds_ok and n in intents, f"{STEMS['J7R']}_{n}.json")
    numbered["J7R"] &= intents
    stop_rounds = len(intents)
    j8 = keep(has("J8"), stop_rounds >= 1 and stop_rounds in numbered["J7R"] and not has("J8U"), FILES["J8"])
    keep(has("J8U"), stop_rounds >= 1 and not has("J8"), FILES["J8U"])
    strict = j8 and not limited                                    # R6-4: limited records never satisfy strict ones
    keep_numbered("J9R", strict)
    j9 = keep(has("J9"), strict and len(numbered["J9R"]) >= 2, FILES["J9"])
    keep_numbered("J10R", j9)
    j10 = keep(has("J10"), j9 and len(numbered["J10R"]) >= 1, FILES["J10"])
    j11c = keep(has("J11C"), j10, FILES["J11C"])
    j11l = keep(has("J11L"), j10, FILES["J11L"])
    j11 = keep(has("J11"), j10 and j11c and j11l, FILES["J11"])
    j12r = keep(has("J12R"), j11, FILES["J12R"])
    keep(has("J12"), j11 and j12r and outcome is not None and outcome not in NO_CLOSURE_OUTCOMES and identity
         and not survivors and not incomplete and not partials, FILES["J12"])
    j12l = keep(has("J12L"), j8 and limited and outcome is not None and outcome not in NO_CLOSURE_OUTCOMES
                and identity and not survivors and not incomplete and not partials, FILES["J12L"])
    keep_numbered("PCC", j12l)                                     # appended after J12L, never rewriting it
    return JournalState(tuple(names), tuple(partials), tuple(incomplete), frozenset(events), last, outcome, app_lookup,
                        stop_rounds, j8, len(numbered["J9R"]),
                        {key: tuple(sorted(numbers)) for key, numbers in numbered.items()}, tuple(survivors), docs,
                        raws)


def numbered_name(key: str, n: int) -> str:
    return f"{STEMS[key]}_{n}.json"


def recovery_outcome(state: JournalState) -> str | None:
    """The ``client_lost_*`` value the gap-free graph implies when J6 is missing; ``None`` over a gap, with an
    existing J6 (kept and resumed after, never replaced), or with no J0 (the orphan case of section 5.7)."""
    if state.gap or "J6" in state.events or state.last is None:
        return None
    return next((outcome for outcome, follows in RECOVERY_OUTCOMES.items() if state.last in follows), None)


def publication_state(journal: str | os.PathLike[str], state: JournalState, *, validation: Mapping[str, Any] | None,
                      fit: str) -> dict:
    """For ``client_lost_during_publication``: each expected output as absent, present and digest-equal, or present
    and different (always different without a validated weights record), plus every partial file. It never
    completes, deletes or counts a partial publication."""
    expected = expected_outputs(validation, fit) if validation is not None else {}
    folder = Path(journal) / OUTPUTS
    outputs = {}
    for name in output_names(fit):
        path = folder / name
        if not os.path.lexists(path):
            outputs[name] = "absent"
        else:
            equal = name in expected and _stream_sha256(path) == expected[name]
            outputs[name] = "present_digest_equal" if equal else "present_different"
    return {"outputs": outputs, "partials": list(state.partials)}


__all__ = [
    "APP_LOOKUP",
    "FILES",
    "LIVE_OUTCOMES",
    "NO_CLOSURE_OUTCOMES",
    "NUMBERED",
    "OUTCOMES",
    "PUBLICATION_STATE",
    "RECOVERY_OUTCOMES",
    "STEMS",
    "JournalState",
    "check_j1",
    "check_j3",
    "check_j3v",
    "check_j5",
    "check_j6",
    "content_ok",
    "expected_outputs",
    "frame_validation",
    "matches_identity",
    "numbered_name",
    "publication_state",
    "recovery_outcome",
    "scan",
]
