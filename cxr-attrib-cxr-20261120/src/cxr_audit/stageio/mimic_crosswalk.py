"""The MIMIC/RSNA crosswalk snapshot and its freeze closure (kit K46; amendment row A7-SCI-20261023-K46; integrator
decision Q-XW-14 of 23 October 2026; corrections R3 and R4 and the K46 closure ruling of the integrator's review of
3213f74), built and tested on synthetic run roots only.

* **Authority.** ``configs/v4/mimic_crosswalk.yaml`` (:data:`CONFIG`, schema :data:`CONFIG_SCHEMA`), read strictly from
  the repository root (``expected_scope.strict_yaml``: UTF-8, no repeated key, JSON types only): exactly its top-level
  fields, the authority this module pins (:data:`AMENDMENT`, which must name exactly one dated row of
  ``protocol/amendments.md``, and :data:`PI_RECORD`), the two reserved locations, one status of :data:`ROW_STATUSES`
  per row and distinct row ids. It is a direct overlay: ``config.py`` (and so ``V4_CONFIG_NAMES``) is covered by
  ``protocol/S05_RECIPE_LOCK.json`` and stays unchanged.
* **Snapshot** (:func:`snapshot`, :func:`encode`; schema :data:`SNAPSHOT_SCHEMA`). Exactly :data:`SNAPSHOT_FIELDS`: the
  mode, the binding (``FROZEN.json`` map and run-root path), the source configuration's path and the SHA-256 of its
  exact bytes, the PI record's path and SHA-256, the amendment id and the whole parsed configuration (``crosswalk``:
  every mapping, state map, arithmetic rule, sensitivity and row with its status). The bytes are canonical JSON (sorted
  keys, compact separators, one final LF), so every rebuild from the same configuration writes the same bytes.
* **Locations** (Q-XW-14). Real: ``FROZEN.json`` map ``other``, ``mimic/MIMIC_CROSSWALK.json`` (:data:`REAL_BINDING`),
  reserved. Activation is the reviewed table ``stageio.mimic.CROSSWALK_BINDING`` (production ``None``:
  ``PENDING_MIMIC_CROSSWALK``), which must then be exactly the reserved tuple (:func:`activated`); any other value, a
  malformed one included, refuses the producer, every freeze and S18. Synthetic:
  ``mimic/SYNTHETIC_CROSSWALK.json`` (:data:`SYNTHETIC_BINDING`), ``synthetic: true``; it never satisfies real
  membership, because a real check refuses a synthetic snapshot and the synthetic path in a real run root.
* **Approval of the content** (:func:`approved`). The reviewed table ``stageio.mimic.APPROVED_CROSSWALK_CONFIGS`` maps
  the SHA-256 of each approved configuration's exact bytes to its amendment id (production: empty). A real snapshot
  needs the current configuration's SHA-256 there, mapped to :data:`AMENDMENT`, and no PROVISIONAL row; an edited
  configuration hashes differently and is refused, whatever binding or activation is set. Approval is not activation.
  Every reader validates the whole table first (:func:`approvals`), so a malformed one (not a mapping, a key that is
  not a SHA-256, an entry naming another amendment) refuses, typed, wherever it is read.
* **Roots** (review R3). Every entry point that reads the run root or the repository root (:func:`write_snapshot`,
  :func:`check_snapshot`, :func:`verify_bound`, :func:`bundle_items` and :func:`read_config`, so also
  :func:`snapshot_bytes` and :func:`check_snapshot_bytes`) first checks the whole chain of each with the reviewed
  shared helper ``selection.run_root_chain`` (:func:`_chain`): an existing local directory, no ``..`` alias, no UNC or
  device path, neither it nor any ancestor of its absolute path a symbolic link, junction or other reparse point, and
  resolving to itself. A path below a root is then walked at its exact spelling, each existing component read without
  following (``selection._reparse``; :func:`_inside`). Nothing is resolved into acceptance: the default repository
  root is ``$CXR_AUDIT_REPO`` or the checkout this module was imported from at its unresolved absolute path
  (``config.repo_root`` resolves it, which would erase a linked ancestor), and this module's own path must then
  resolve to itself, so a link or alias below that root (``src/``, ``src/cxr_audit``) refuses too.
  ``expected_scope.Capture`` (``SYNTHETIC_RUN.json``, the access record) still resolves the run root, but only after
  its chain is checked, so that resolution can no longer accept a link. Each check is an observation at its moment; a
  link created afterwards is not seen.
* **Order** (binding is decoupled from activation; real runs):

  1. **Producer** (:func:`write_snapshot`; the explicit step ``S16 --crosswalk-snapshot``, run before
     ``S16 --freeze``, SOP-06 S16), before ``FROZEN.json`` only: it writes the real snapshot of an approved
     configuration (approval above; read through :func:`read_config`, so the amendment row is present), activated or
     not. The mode is the run root's own (``SYNTHETIC_RUN.json``, read as ``expected_scope._run_truth`` reads it),
     never a caller flag. Any snapshot is refused once anything stands at ``FROZEN.json``'s path: the marker, or a
     link there, dangling or not (``exists`` follows a link and calls a dangling one absent); the marker is left
     unchanged. Publication: below.
  2. **Freeze closure** (:func:`bundle_items`, called by ``stageio.freeze.bundle_items``; group ``other``):
     ``FROZEN.json`` binds a real snapshot whenever the run root holds one, and that snapshot must pass every check,
     approval included (an invalid snapshot refuses the freeze). The snapshot is mandatory, so a missing one refuses
     the freeze (``PENDING_MIMIC_CROSSWALK``), once the reviewed table activates the crosswalk, whatever any record
     says, and also (the K46 closure ruling) once the reviewed approval table holds an entry for :data:`AMENDMENT`
     (:func:`approvals`) while MIMIC is in this audit bundle's expected scope, activated or not. The item is then
     never omitted: when the current configuration is not the approved one (an edit after approval, even of one
     byte), the refusal names ``PENDING_MIMIC_CROSSWALK`` and both SHA-256s. MIMIC is in scope unless the run root's
     own scope record defers it and that record is admitted. The record: ``results/MIMIC_ACCESS_STATUS.json``
     (``eval.expected_scope``'s MIMIC access status, read by its strict reader) with status ``BLOCKED_DATA_ACCESS``
     under exactly the reviewed decision ``results_record.BLOCKED_DECISION`` (A7-SCI-20261020-1521), under which the
     S19 expected scope plans every MIMIC comparison of F3 as blocked. No record, or status ``AVAILABLE``, is in scope
     (fail-closed); a malformed record, or a blocked one under any other decision, refuses. The admission (review R6
     of dd444bb): that decision specifies the blocked-MIMIC arithmetic, but the record's strings can be written by
     anyone, its four fields name no bundle (so its bytes cannot key an admission: every bundle writing the same JSON
     would share them), and hashing or freezing it proves only byte identity, not that this bundle meets the SPEC
     4.6/D46 access, date and S18 conditions. So the record defers MIMIC only once :func:`deferral_admitted` admits it
     for this bundle, through an independently reviewed deferral record and producer/evidence contract that establish
     that decision and define what binds it to the bundle. No such contract is accepted, so nothing is admitted: the
     dedicated hold :data:`DEFERRAL_HOLD` stands, a valid deferring record leaves the snapshot mandatory, and the
     refusal names the hold and the record's SHA-256. An admitted, deferred bundle may omit the snapshot, and its
     ``FROZEN.json`` then binds that record, rechecked unchanged and still admitted (the tests model such a contract).
     Nothing here redraws a sample, writes an access result or deletes a cohort member, and every planned F3 member
     keeps its identity and its blocked/null/BH treatment (S19). Before
     any approval entry a missing snapshot is allowed: that ``FROZEN.json`` binds none, and since markers are
     immutable that run's S18 stays held at ``PENDING_MIMIC_CROSSWALK``. A missing technical crosswalk is never read as
     BLOCKED_DATA_ACCESS; only an explicit, admitted access record defers MIMIC.
  3. **S18** (:func:`verify_bound`, called by ``stageio.mimic.check_crosswalk`` after ``frozen`` has verified every
     ``FROZEN.json`` entry and before any later input is read): a real snapshot is used only once the crosswalk is
     activated and the completed marker binds it at the mode's exact path; the SHA-256 of the bytes read must equal
     the marker's entry, and those same bytes pass the check. No consumer writes or copies a snapshot, looks up a
     latest file or falls back to another clone.

  A synthetic ``FROZEN.json`` binds the synthetic snapshot when the run root holds one (a synthetic run without an S18
  fixture has none); a snapshot at the other mode's location refuses the freeze in either mode.
* **Publication** (:func:`write_snapshot`; review R4). The bytes go to a private partial created exclusively beside
  the output (``tempfile.mkstemp``) through a descriptor held on it throughout: written, fsynced and read back
  through that descriptor (the staged bytes); then linked to the output without overwriting (``os.link``) and read
  back again through a descriptor opened on the output, whose device and inode must be the staged file's (the
  published bytes); a platform that reports no file identity (inode 0) refuses. The directory entry is then fsynced
  (POSIX only: ``provenance.status.fsync_dir`` is a no-op on Windows), and only then is the partial removed, and only
  while its name still names the staged file (one replaced meanwhile is left alone; one no longer found under its
  name refuses, saying that the output is already published and verified, and nothing is removed). The returned
  ``sha256`` is the digest of those observed published bytes, not of the buffer alone. An
  identical existing output is ``reused`` (read back the same way); a different one is preserved and refused. On any
  failure (the write, the fsync, either read-back, the link, an output another writer created, a mismatch) the partial
  is kept with whatever bytes it holds, the output is neither repaired nor replaced, and the error names the step, the
  partial and the original error, which it chains. This committed tree holds no reviewed held-descriptor publication
  helper, so the observation is implemented here. Concurrent writers: these are observations, not a lock. The link
  never replaces an existing output and a reader sees either no output or the complete staged file, but a process
  that writes through another name of the same file (the partial before its removal, or a hard link made later), or
  replaces the output after the read-back, is not seen afterwards; from the freeze on, ``FROZEN.json``'s recorded
  digest and every consumer's re-hash (:func:`verify_bound`) carry the integrity.
* **Check** (:func:`check_snapshot`): refuses unknown or missing fields, another schema, the other mode, another
  location, a non-canonical encoding, a PI record or amendment id other than the pinned ones, a source-configuration
  SHA-256 other than the current file's (stale), a ``crosswalk`` other than the current configuration (mismatched
  mapping), any byte that differs from the snapshot the current configuration yields, and, for a real snapshot, a
  PROVISIONAL row or a configuration SHA-256 that the approval table does not map to the amendment.
* **mimic_nofinding_negatives** (:func:`nofinding_negatives`; FINAL 4.3): the pure arithmetic of the named sensitivity
  on typed cells (:class:`Cell`, :func:`chexpert_cell`). Q6 assigns pure parsing and typed states to ``data/mimic.py``,
  which this stream may not change, so it lives here until the ``data/`` owner moves it.
"""

from __future__ import annotations

import os
import stat
import tempfile
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cxr_audit.eval.expected_scope import (
    ACCESS_PATH,
    SYNTHETIC_MARKER,
    Capture,
    ScopeError,
    _access,
    _run_truth,
    strict_json,
    strict_yaml,
)
from cxr_audit.eval.results_record import (
    BLOCKED,
    BLOCKED_DECISION,
    RecordError,
    artifact_path_ok,
)
from cxr_audit.provenance.hashing import canonical_json, is_sha256, sha256_bytes
from cxr_audit.stageio import selection
from cxr_audit.stageio.freeze import AMENDMENTS, FreezeError, Item

SNAPSHOT_SCHEMA = "cxr_audit.mimic_crosswalk_snapshot/1"
CONFIG_SCHEMA = "cxr_audit.mimic_crosswalk/1"
CONFIG = "configs/v4/mimic_crosswalk.yaml"
REAL_BINDING = ("other", "mimic/MIMIC_CROSSWALK.json")              # Q-XW-14: reserved, not activated
SYNTHETIC_BINDING = ("other", "mimic/SYNTHETIC_CROSSWALK.json")     # a synthetic run only; never real membership
AMENDMENT = "A7-SCI-20261023-K46"                                   # assigned by the integrator
PI_RECORD = ("requests/20261023-1243_PI_decisions_interview_nonlinear_K46_K49_R04_W2b_FINAL.md",
             "cc9f315d780377dd219e4522d5fae9066f50a8c7e1dac63e0f55bd6f567d6799")
SNAPSHOT_FIELDS = ("schema", "synthetic", "binding", "source_config", "pi_record", "amendment", "crosswalk")
CONFIG_FIELDS = ("schema", "status", "authority", "activation", "f3", "exclusions", "sources", "unavailable",
                 "state_maps", "arithmetic", "sensitivities", "rows", "conflicts", "questions")
ROW_STATUSES = ("MAPPED", "DECIDED", "PROVISIONAL", "NOT_A_MEMBER")
PROVISIONAL = "PROVISIONAL"
SENSITIVITY = "mimic_nofinding_negatives"
OBSERVED, UNCERTAIN, NOT_MENTIONED = "OBSERVED", "UNCERTAIN", "NOT_MENTIONED"
CHEXPERT_VALUES = (1.0, 0.0, -1.0)                                  # SM-E2C; blank is None
Y_OPACITY = "Y_mimic_report_opacity"
DEFERRAL_HOLD = "PENDING_MIMIC_DEFERRAL_ADMISSION"                  # review R6: no deferral contract is accepted


class CrosswalkError(FreezeError):
    """The crosswalk configuration or snapshot is missing, malformed, unauthorized, stale or mismatched."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise CrosswalkError(message)


def _repo(repo_root: str | os.PathLike[str] | None) -> Path:
    """The repository root, exact and checked before anything below it is read (module docstring, Roots):
    ``repo_root``, else ``$CXR_AUDIT_REPO``, else the checkout this module was imported from, at its unresolved
    absolute path (``config.repo_root`` takes the same checkout but resolves it). Its whole chain must be regular
    (:func:`_chain`); for the checkout, this module's own path must also resolve to itself, so a link or alias below
    the root (``src/``, ``src/cxr_audit``) refuses too."""

    from cxr_audit.config import REPO_ENV

    if repo_root is not None:
        return _chain(repo_root, "repository root")
    override = os.environ.get(REPO_ENV)
    if override:
        return _chain(override, "repository root")
    here = os.path.abspath(__file__)
    root = _chain(Path(here).parents[3], "repository root")
    real = str(Path(here).resolve())
    _require(os.path.normcase(real) == os.path.normcase(here),
             f"repository root chain: this module {here} resolves to {real}; a link or alias below the repository "
             "root is never followed")
    return root


def _chain(root: str | os.PathLike[str], what: str) -> Path:
    """The exact absolute path of ``root`` (``what``: the run root or the repository root) once its whole chain is
    regular (``selection.run_root_chain``; module docstring, Roots); refused otherwise, before anything is read. The
    shared helper names every root a "run root"; its text names ``what`` here."""

    try:
        return selection.run_root_chain(root)
    except selection.SelectionError as exc:
        text = str(exc)
        if text.startswith("run root"):
            text = what + text[len("run root"):]
        raise CrosswalkError(f"{what} chain: {text}") from None


def _inside(root: Path, rel: str, what: str) -> Path:
    """``rel`` below the checked root ``root``, at its exact spelling: a relative POSIX path
    (``results_record.artifact_path_ok``) none of whose existing components is a symbolic link, junction or other
    reparse point (``selection._reparse``, read without following). A component that does not exist yet passes; the
    producer creates it."""

    _require(artifact_path_ok(rel), f"{rel!r}: not a relative POSIX path inside the {what}")
    path = root
    for part in rel.split("/"):
        path = path / part
        _require(not selection._reparse(path),
                 f"{rel}: {path.relative_to(root).as_posix()} in the {what} is a symbolic link, junction or reparse "
                 "point; it is never followed")
    return path


def binding(synthetic: bool) -> tuple[str, str]:
    return SYNTHETIC_BINDING if synthetic else REAL_BINDING


def _mode(synthetic: bool) -> str:
    return "synthetic" if synthetic else "real"


def activated() -> bool:
    """Whether the reviewed table ``stageio.mimic.CROSSWALK_BINDING`` activates the real crosswalk; refuses, with a
    typed :class:`CrosswalkError`, any value but ``None`` and the reserved tuple (Q-XW-14): another location, or a
    malformed value such as a list, a string or a number."""

    from cxr_audit.stageio import mimic

    current = mimic.CROSSWALK_BINDING
    if current is None:
        return False
    _require(isinstance(current, tuple) and current == REAL_BINDING,
             f"stageio.mimic.CROSSWALK_BINDING is {current!r}, not the reserved location {REAL_BINDING} (Q-XW-14)")
    return True


# --- the configuration authority ------------------------------------------------------------------------------------

def _amendment_row(repo: Path) -> None:
    """The pinned amendment id names exactly one dated row of the repository's amendments (its Section cell's leading
    id, ``stageio.mimic.row_id``). Exactly one, fail-closed: with no row the configuration has no authority, and with
    two the id no longer names one decision, so which text authorizes the crosswalk would be ambiguous; a later change
    takes a new dated row with its own id, never a second row under this one."""

    from cxr_audit.stageio.mimic import row_id

    path = _inside(_chain(repo, "repository root"), AMENDMENTS, "repository root")   # the chain first (R3)
    _require(path.is_file(), f"{AMENDMENTS} is missing, so {AMENDMENT} names no row")
    rows = [line for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("| 20") and row_id(line) == AMENDMENT]
    _require(len(rows) == 1, f"{AMENDMENTS} holds {len(rows)} dated rows with the id {AMENDMENT}, not exactly one")


def check_config(data: Any) -> dict[str, Any]:
    """The structure of the configuration authority: exactly its fields, its schema, the pinned authority, the reserved
    locations, the named sensitivity, the condition-2 classes and one status per row with distinct ids."""

    _require(isinstance(data, Mapping) and sorted(data) == sorted(CONFIG_FIELDS),
             f"{CONFIG}: the fields {sorted(data) if isinstance(data, Mapping) else type(data).__name__} are not "
             f"exactly {sorted(CONFIG_FIELDS)}")
    _require(data["schema"] == CONFIG_SCHEMA, f"{CONFIG}: schema {data['schema']!r} is not {CONFIG_SCHEMA}")
    auth, act, f3 = data["authority"], data["activation"], data["f3"]
    pi = auth.get("pi_record") if isinstance(auth, Mapping) else None
    _require(isinstance(pi, Mapping) and auth.get("amendment") == AMENDMENT
             and (pi.get("path"), pi.get("sha256")) == PI_RECORD,
             f"{CONFIG}: authority must name the amendment {AMENDMENT} and the PI record {PI_RECORD[0]} "
             f"(SHA-256 {PI_RECORD[1]})")
    real, synthetic = (act.get(k) if isinstance(act, Mapping) else None for k in ("real", "synthetic"))
    _require(isinstance(real, Mapping) and isinstance(synthetic, Mapping)
             and (real.get("group"), real.get("path")) == REAL_BINDING
             and (synthetic.get("group"), synthetic.get("path")) == SYNTHETIC_BINDING
             and synthetic.get("satisfies_real_membership") is False,
             f"{CONFIG}: activation must reserve {REAL_BINDING} and {SYNTHETIC_BINDING}, and the synthetic location "
             "never satisfies real membership (Q-XW-14)")
    c2 = f3.get("condition_2") if isinstance(f3, Mapping) else None
    _require(isinstance(c2, Mapping) and all(isinstance(c2.get(k), list) and c2[k] for k in ("eligible", "excluded"))
             and not set(c2["eligible"]) & set(c2["excluded"]),
             f"{CONFIG}: f3.condition_2 needs disjoint eligible and excluded harmonization classes (FINAL 3.1)")
    _require(isinstance(data["sensitivities"], Mapping) and SENSITIVITY in data["sensitivities"],
             f"{CONFIG}: the named sensitivity {SENSITIVITY} is missing (FINAL 4.3)")
    rows = data["rows"]
    _require(isinstance(rows, list) and bool(rows) and all(isinstance(r, Mapping) for r in rows),
             f"{CONFIG}: rows must be a non-empty list of mappings")
    ids = [r.get("id") for r in rows]
    _require(all(isinstance(i, str) and i for i in ids) and len(set(ids)) == len(ids),
             f"{CONFIG}: every row needs a distinct id")
    bad = [r["id"] for r in rows if r.get("status") not in ROW_STATUSES
           or (r["status"] == PROVISIONAL and not r.get("why"))
           or (r["status"] == "DECIDED" and not r.get("decided_by"))]
    _require(not bad, f"{CONFIG}: rows {bad} need a status of {ROW_STATUSES} (a PROVISIONAL row its reason, a DECIDED "
                      "row its decision)")
    return dict(data)


def read_config(repo_root: str | os.PathLike[str] | None = None) -> tuple[dict[str, Any], str]:
    """The checked configuration authority of ``repo_root`` (default: this checkout) and the SHA-256 of its exact
    bytes; its amendment must name exactly one dated row of that repository's amendments. Both files are read only
    once the repository chain is checked (module docstring, Roots)."""

    repo = _repo(repo_root)                                  # the whole chain before the configuration is read (R3)
    path = _inside(repo, CONFIG, "repository root")
    _require(path.is_file(), f"{CONFIG} is missing: the crosswalk has no configuration authority")
    raw = path.read_bytes()
    try:
        data = strict_yaml(raw, CONFIG)
    except ScopeError as exc:
        raise CrosswalkError(str(exc)) from None
    data = check_config(data)
    _amendment_row(repo)
    return data, sha256_bytes(raw)


def provisional_rows(data: Mapping[str, Any]) -> list[str]:
    return [r["id"] for r in data["rows"] if r.get("status") == PROVISIONAL]


def approved(config_sha256: str) -> bool:
    """Whether the reviewed table ``stageio.mimic.APPROVED_CROSSWALK_CONFIGS`` approves the configuration whose exact
    bytes hash to ``config_sha256``. The whole table is validated first (:func:`approvals`), so every caller refuses a
    malformed one (not a mapping, a key that is not a SHA-256, an entry naming any amendment but :data:`AMENDMENT`),
    typed, never a raw ``AttributeError`` and never a partial acceptance."""

    return config_sha256 in approvals()


def approvals() -> tuple[str, ...]:
    """The configuration SHA-256s that the reviewed table ``stageio.mimic.APPROVED_CROSSWALK_CONFIGS`` approves
    (production: none); refuses a table that is not a mapping of SHA-256s to :data:`AMENDMENT`."""

    from cxr_audit.stageio import mimic

    table = mimic.APPROVED_CROSSWALK_CONFIGS
    _require(isinstance(table, Mapping) and all(is_sha256(k) and v == AMENDMENT for k, v in table.items()),
             f"stageio.mimic.APPROVED_CROSSWALK_CONFIGS is {table!r}, not a mapping of configuration SHA-256s to "
             f"{AMENDMENT}")
    return tuple(sorted(table))


def deferral_admitted(root: Path, record_sha256: str) -> bool:
    """Whether an independently reviewed deferral record and producer/evidence contract admit the deferring scope
    record of the checked run root ``root`` (SHA-256 ``record_sha256``) for this bundle (module docstring, Order step
    2; review R6 of dd444bb). No such contract is accepted, so nothing is admitted: the dedicated deferral-admission
    hold :data:`DEFERRAL_HOLD`. The contract, once reviewed, defines what binds an admission to the bundle (the
    record's bytes alone cannot) and replaces this body. Only ``True`` admits (any other value does not), and a
    failure should raise :class:`CrosswalkError`."""

    return False


def _require_real(data: Mapping[str, Any], config_sha256: str) -> None:
    """A real snapshot exists only for an approved configuration without a PROVISIONAL row (module docstring, Approval
    of the content); activation is not required to write or bind it, only to use it."""

    rows = provisional_rows(data)
    _require(not rows, f"PENDING_MIMIC_CROSSWALK: the configuration still holds the PROVISIONAL rows {rows}, so no "
                       "real crosswalk snapshot exists")
    _require(approved(config_sha256), f"PENDING_MIMIC_CROSSWALK: no reviewed amendment approves {CONFIG} SHA-256 "
                                      f"{config_sha256} (stageio.mimic.APPROVED_CROSSWALK_CONFIGS), so no real "
                                      "crosswalk snapshot exists")


# --- the snapshot ---------------------------------------------------------------------------------------------------

def snapshot(data: Mapping[str, Any], config_sha256: str, *, synthetic: bool) -> dict[str, Any]:
    group, rel = binding(synthetic)
    return {"schema": SNAPSHOT_SCHEMA, "synthetic": synthetic, "binding": {"group": group, "path": rel},
            "source_config": {"path": CONFIG, "sha256": config_sha256},
            "pi_record": {"path": PI_RECORD[0], "sha256": PI_RECORD[1]}, "amendment": AMENDMENT,
            "crosswalk": dict(data)}


def encode(doc: Mapping[str, Any]) -> bytes:
    """The canonical encoding (sorted keys, compact separators, one final LF), the only one the check accepts."""

    try:
        return (canonical_json(doc) + "\n").encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CrosswalkError(f"the crosswalk snapshot is not canonical JSON ({exc})") from None


def snapshot_bytes(*, synthetic: bool, repo_root: str | os.PathLike[str] | None = None) -> bytes:
    """The snapshot bytes the current configuration yields; a real one only under :func:`_require_real`."""

    data, digest = read_config(repo_root)
    if not synthetic:
        _require_real(data, digest)
    return encode(snapshot(data, digest, synthetic=synthetic))


def _same_file(a: os.stat_result, b: os.stat_result) -> bool:
    """Whether ``a`` and ``b`` are one file (device and inode); refuses when either has no identity (inode 0)."""

    _require(a.st_ino != 0 and b.st_ino != 0, "no file identity (inode 0) is available here, so the published file "
                                              "cannot be anchored to the staged one")
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def _read_fd(fd: int) -> bytes:
    """Every byte of the open file ``fd``, from its start, read through that descriptor."""

    os.lseek(fd, 0, os.SEEK_SET)
    chunks = []
    while chunk := os.read(fd, 1 << 20):
        chunks.append(chunk)
    return b"".join(chunks)


def _observe(path: Path, rel: str, staged: os.stat_result | None = None) -> bytes:
    """The bytes of the regular file at ``path``, read through a descriptor opened on it (``O_NOFOLLOW`` where the
    platform has it) whose device and inode must be the ones ``lstat`` saw at the path (no swap between the check and
    the read) and, with ``staged``, the staged file's (the output is a link to it, not another file with the same
    bytes)."""

    seen = os.lstat(path)
    _require(stat.S_ISREG(seen.st_mode) and not selection._reparse(path),
             f"{rel} is not a regular file; a link is never followed")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        held = os.fstat(fd)
        _require(_same_file(held, seen), f"{rel} was replaced between its check and its read")
        _require(staged is None or _same_file(held, staged), f"{rel} is not the staged file it was linked from")
        return _read_fd(fd)
    finally:
        os.close(fd)


def _publish(fd: int, partial: Path, out: Path, data: bytes, rel: str) -> tuple[bytes, str]:
    """(the observed published bytes, ``published`` or ``reused``) of one exclusive publication of ``data`` through
    the held descriptor ``fd`` of the private ``partial`` (module docstring, Publication), which closes ``fd``. On any
    failure up to the verified publication the partial is kept and the output is neither repaired nor replaced; after
    it the partial is removed only while its name still names the staged file (one replaced meanwhile is left alone;
    one no longer found under its name refuses, saying the output is already published and verified)."""

    from cxr_audit.provenance.status import fsync_dir

    step, publication = "write", "published"
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        step = "fsync"
        os.fsync(fd)
        step = "staged read-back"
        staged = os.fstat(fd)
        _require(_read_fd(fd) == data, "the staged bytes differ from the snapshot")
        step = "link"
        try:
            os.link(partial, out)                            # atomic and exclusive: an existing file is never replaced
        except FileExistsError:
            publication, staged = "reused", None             # another writer's output: compared, never replaced
        step = "published read-back"
        published = _observe(out, rel, staged)
        _require(published == data, f"{rel} holds other bytes than the snapshot" + (
            " (another writer created it; it is preserved, never replaced)" if publication == "reused" else ""))
        step = "directory fsync"
        fsync_dir(out.parent)                                # POSIX only: a no-op on Windows
    except (OSError, CrosswalkError) as exc:
        os.close(fd)
        raise CrosswalkError(f"{rel}: publication failed at the {step} ({type(exc).__name__}: {exc}); the private "
                             f"partial {partial.name} is kept beside it with the bytes it holds, and {rel} is neither "
                             "repaired nor replaced") from exc
    try:                                                     # partial identity check, after verified publication
        own = _same_file(os.lstat(partial), os.fstat(fd))   # the partial's name still names the staged file
    except (OSError, CrosswalkError) as exc:
        lost = "is no longer found under its name" if isinstance(exc, FileNotFoundError) else "cannot be identified"
        raise CrosswalkError(f"{rel} is already published and verified (SHA-256 {sha256_bytes(published)}), but at the "
                             f"partial identity check its partial {partial.name} {lost} ({type(exc).__name__}: {exc}); "
                             "nothing is removed") from exc
    finally:
        os.close(fd)
    if own:                                                  # only its own partial, after verified success
        try:
            partial.unlink()
        except OSError as exc:
            raise CrosswalkError(f"{rel} is published and verified (SHA-256 {sha256_bytes(published)}), but its "
                                 f"partial {partial.name} could not be removed ({type(exc).__name__}: {exc})") from exc
    return published, publication


def write_snapshot(run_root: str | os.PathLike[str], *,
                   repo_root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Write the run root's crosswalk snapshot once (module docstring, Order step 1 and Publication): ``published``,
    or ``reused`` when the identical file is already there; a different one is preserved and refused. Both root chains
    are checked first, then nothing may stand at ``FROZEN.json``'s path, and only then are the binding table, the mode
    and the configuration read; ``sha256`` is the digest of the bytes read back from the output."""

    from cxr_audit.provenance import gating

    root = _chain(run_root, "run root")                      # both chains before any marker, mode or config read (R3)
    repo = _repo(repo_root)
    marker = root / gating.FROZEN
    _require(not os.path.lexists(marker) and not selection._reparse(marker),
             f"{gating.FROZEN} exists, so the crosswalk snapshot is frozen (a link at its path counts too, dangling "
             "or not); the marker is left unchanged")
    activated()                                              # a malformed binding table refuses the producer too
    _inside(root, SYNTHETIC_MARKER, "run root")
    try:
        synthetic = _run_truth(Capture({"run": root}))
    except RecordError as exc:                               # ScopeError is a RecordError
        raise CrosswalkError(str(exc)) from None
    data = snapshot_bytes(synthetic=synthetic, repo_root=repo)
    rel = binding(synthetic)[1]
    out = _inside(root, rel, "run root")
    result = {"path": rel, "synthetic": synthetic}
    if os.path.lexists(out):
        try:
            observed = _observe(out, rel)
        except OSError as exc:
            raise CrosswalkError(f"{rel} could not be read back ({type(exc).__name__}: {exc}); it is preserved, "
                                 "never replaced") from exc
        _require(observed == data, f"{rel} already holds a different crosswalk snapshot; it is preserved, never "
                                   "replaced")
        return {**result, "sha256": sha256_bytes(observed), "publication": "reused"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out = _inside(root, rel, "run root")                     # a directory mkdir just created is not a link either
    fd, name = tempfile.mkstemp(prefix=f".{out.name}.partial-", dir=out.parent)
    published, publication = _publish(fd, Path(name), out, data, rel)
    return {**result, "sha256": sha256_bytes(published), "publication": publication}


def check_snapshot_bytes(raw: bytes, rel: str, *, synthetic: bool,
                         repo_root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Every content check of a snapshot read from ``rel`` (module docstring, Check)."""

    expected_rel = binding(synthetic)[1]
    _require(rel == expected_rel, f"{rel} is not the {_mode(synthetic)} crosswalk location {expected_rel} (Q-XW-14)")
    try:
        doc = strict_json(raw, rel)
    except ScopeError as exc:
        raise CrosswalkError(str(exc)) from None
    _require(isinstance(doc, Mapping) and sorted(doc) == sorted(SNAPSHOT_FIELDS),
             f"{rel}: the fields {sorted(doc) if isinstance(doc, Mapping) else type(doc).__name__} are not exactly "
             f"{sorted(SNAPSHOT_FIELDS)}")
    _require(doc["schema"] == SNAPSHOT_SCHEMA, f"{rel}: schema {doc['schema']!r} is not {SNAPSHOT_SCHEMA}")
    _require(doc["synthetic"] is synthetic, f"{rel}: a {_mode(doc['synthetic'] is True)} snapshot in a "
                                            f"{_mode(synthetic)} run; a synthetic snapshot never satisfies real "
                                            "membership")
    _require(raw == encode(doc), f"{rel} is not in its canonical encoding (sorted keys, compact separators, one LF)")
    group, path = binding(synthetic)
    _require(doc["binding"] == {"group": group, "path": path}, f"{rel}: binding {doc['binding']!r} is not "
                                                                f"{group}:{path}")
    _require(doc["pi_record"] == {"path": PI_RECORD[0], "sha256": PI_RECORD[1]},
             f"{rel}: the PI record is not {PI_RECORD[0]} (SHA-256 {PI_RECORD[1]})")
    _require(doc["amendment"] == AMENDMENT, f"{rel}: the amendment {doc['amendment']!r} is not {AMENDMENT}")
    data, digest = read_config(repo_root)
    source = doc["source_config"]
    _require(isinstance(source, Mapping) and sorted(source) == ["path", "sha256"] and source["path"] == CONFIG
             and is_sha256(source["sha256"]), f"{rel}: source_config needs the path {CONFIG} and a SHA-256")
    _require(source["sha256"] == digest, f"{rel} is stale: it binds {CONFIG} SHA-256 {source['sha256']}, not the "
                                         f"current {digest}")
    _require(doc["crosswalk"] == data, f"{rel}: its crosswalk mapping differs from what {CONFIG} yields")
    if not synthetic:
        _require_real(data, digest)                          # the content just checked equal to the current file
    _require(raw == encode(snapshot(data, digest, synthetic=synthetic)),
             f"{rel} differs from the snapshot the current {CONFIG} yields")
    return dict(doc)


def check_snapshot(run_root: str | os.PathLike[str], rel: str, *, synthetic: bool,
                   repo_root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """:func:`check_snapshot_bytes` of the file at ``rel`` in the run root, read only once both root chains are checked
    and ``rel`` is the mode's location, walked without following a link (module docstring, Roots)."""

    root = _chain(run_root, "run root")                      # both chains before the payload or the config is read
    repo = _repo(repo_root)
    expected_rel = binding(synthetic)[1]
    _require(rel == expected_rel, f"{rel} is not the {_mode(synthetic)} crosswalk location {expected_rel} (Q-XW-14)")
    path = _inside(root, rel, "run root")
    _require(path.is_file(), f"{rel} is missing")
    return check_snapshot_bytes(path.read_bytes(), rel, synthetic=synthetic, repo_root=repo)


def _present(root: Path, rel: str) -> bool:
    """Whether anything stands at ``rel`` (``lexists``: a dangling link counts), walked without following a link."""

    return os.path.lexists(_inside(root, rel, "run root"))


def _deferral(root: Path) -> str | None:
    """The SHA-256 of the run root's own record proposing that this audit bundle defer MIMIC (module docstring, Order
    step 2): ``results/MIMIC_ACCESS_STATUS.json``, read by ``eval.expected_scope``'s strict reader (a real run's
    schema, mode, status and recorded decision), with status ``BLOCKED_DATA_ACCESS`` under exactly the reviewed
    decision ``results_record.BLOCKED_DECISION``. ``None`` when there is no record or its status is ``AVAILABLE``:
    MIMIC is then in this bundle's expected scope (fail-closed). A malformed record, or a blocked one under any other
    decision, refuses. A proposal only: it defers MIMIC once :func:`deferral_admitted` admits it for this bundle."""

    _inside(root, ACCESS_PATH, "run root")
    cap = Capture({"run": root})
    try:
        if not cap.exists("run", ACCESS_PATH):
            return None
        status, ref = _access(cap, False)
        decision = strict_json(cap.read("run", ACCESS_PATH)[0], ACCESS_PATH)["decision"]   # the same bytes, once read
    except RecordError as exc:                               # ScopeError is a RecordError
        raise CrosswalkError(f"the MIMIC scope record: {exc}") from None
    if status != BLOCKED:
        return None
    _require(decision == BLOCKED_DECISION,
             f"the MIMIC scope record: {ACCESS_PATH} records {BLOCKED} under the decision {decision!r}, not the "
             f"reviewed {BLOCKED_DECISION}; only that decision defers MIMIC in this bundle")
    return ref["sha256"]


def _extra(reason: str) -> Callable[[Path], None]:
    def refuse(path: Path) -> None:
        raise CrosswalkError(reason)

    return refuse


def bundle_items(ctx, repo_root: str | os.PathLike[str] | None = None) -> list[Item]:
    """The crosswalk closure items of ``FROZEN.json`` in map ``other`` (module docstring, Order, step 2), built only
    once both root chains are checked: the mode's snapshot whenever the run root holds one (checked in full);
    mandatory in a real run once the reviewed table activates the crosswalk, or once the reviewed approval table holds
    an entry (:func:`approvals`) while MIMIC is in this bundle's expected scope (no deferring scope record, or one that
    :func:`deferral_admitted` does not admit for this bundle, :data:`DEFERRAL_HOLD`), its refusal then also naming a
    current configuration that is not the approved one; in its place, under an approval entry, the admitted scope
    record of a bundle that defers MIMIC; and a refusing item for a snapshot at the other mode's location. A malformed
    binding table refuses every freeze (in either mode), a malformed approval table wherever it is read."""

    root = _chain(ctx.root, "run root")                      # both chains before any marker, config or payload read
    repo = _repo(repo_root)
    synthetic = bool(ctx.synthetic)
    group, rel = binding(synthetic)
    other = binding(not synthetic)[1]
    active = activated()                                     # a malformed binding refuses every freeze (Q-XW-14)
    present, deferral, why = _present(root, rel), None, ""
    if not synthetic and not present:                        # is the absent real snapshot mandatory?
        if active:
            why = "the activated crosswalk is bound by FROZEN.json before any MIMIC label opens (Q-XW-14)"
        elif approvals():                                    # the K46 closure ruling: an approval entry, not activation
            proposed = _deferral(root)
            if proposed is not None and deferral_admitted(root, proposed) is True:
                deferral = proposed                          # an admitted record defers MIMIC in this bundle
            else:                                            # never omitted, whatever the current bytes (review M1)
                digest = read_config(repo)[1]
                if proposed is None:
                    why = (f"the reviewed table approves {CONFIG} for {AMENDMENT} and MIMIC is in this audit bundle's "
                           f"expected scope (no {ACCESS_PATH} defers it), so FROZEN.json binds the snapshot, activated "
                           "or not (K46 closure ruling, Q-XW-14)")
                else:                                        # a valid record alone never authorizes omission (R6)
                    why = (f"{DEFERRAL_HOLD}: {ACCESS_PATH} (SHA-256 {proposed}) records {BLOCKED} under "
                           f"{BLOCKED_DECISION}, but no independently reviewed deferral record and contract admits it "
                           "for this bundle (deferral_admitted), so the record alone does not defer MIMIC and "
                           f"FROZEN.json binds the snapshot that the reviewed table approves for {AMENDMENT}, "
                           "activated or not (review R6, K46 closure ruling)")
                if not approved(digest):
                    why += (f"; PENDING_MIMIC_CROSSWALK: the current {CONFIG} SHA-256 {digest} is not the approved "
                            f"configuration {list(approvals())}, so no snapshot can be written from it")

    def check(path: Path) -> None:
        check_snapshot(root, rel, synthetic=synthetic, repo_root=repo)

    def deferred(path: Path) -> None:
        _require(_deferral(root) == deferral, f"{ACCESS_PATH} no longer defers MIMIC as it did when the inventory was "
                                              "built, so the crosswalk snapshot is mandatory")
        _require(deferral_admitted(root, deferral) is True, f"{DEFERRAL_HOLD}: {ACCESS_PATH} (SHA-256 {deferral}) is "
                                                            "no longer admitted for this bundle (deferral_admitted), "
                                                            "so the crosswalk snapshot is mandatory")

    items = []
    if present or why:                                       # absent before any approval: FROZEN.json binds none
        items.append(Item(rel, group, check, missing=(
            "the MIMIC crosswalk snapshot has not been written (S16 --crosswalk-snapshot, that is "
            f"mimic_crosswalk.write_snapshot, before --freeze){': ' + why if why else ''}; S18 would stay held at "
            "PENDING_MIMIC_CROSSWALK")))
    elif deferral is not None:                               # approved, and this bundle's own record defers MIMIC
        items.append(Item(ACCESS_PATH, group, deferred, missing=f"{ACCESS_PATH} is gone, so the crosswalk snapshot "
                                                                 "is mandatory"))
    if _present(root, other):
        reason = (f"extra: {other} is a {_mode(not synthetic)} crosswalk location in a {_mode(synthetic)} run root; a "
                  "synthetic snapshot never satisfies real membership (Q-XW-14)")
        items.append(Item(other, group, _extra(reason), missing=reason))
    return items


def verify_bound(run_root: str | os.PathLike[str], marker: Any, *, synthetic: bool,
                 repo_root: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """The S18 check of the bound snapshot (module docstring, Order, step 3): a real one only once the crosswalk is
    activated; the mode's exact location, bound by the completed ``FROZEN.json`` ``marker``, whose recorded SHA-256 the
    bytes read must have, and the content check of those very bytes, all after both root chains are checked (module
    docstring, Roots). Returns the record's ``crosswalk`` block."""

    root = _chain(run_root, "run root")                      # both chains before the payload or the config is read
    repo = _repo(repo_root)
    active = activated()                                     # a malformed binding table refuses in either mode
    if not synthetic:                                        # binding happened at the freeze; use needs activation
        _require(active, "PENDING_MIMIC_CROSSWALK: no reviewed amendment activates the real crosswalk (Q-XW-14)")
    group, rel = binding(synthetic)
    bound = getattr(marker, group, None)
    _require(isinstance(bound, Mapping) and is_sha256(bound.get(rel)),
             f"FROZEN.json binds no crosswalk at {group}:{rel}")
    path = _inside(root, rel, "run root")
    _require(path.is_file(), f"{rel} is missing although FROZEN.json binds it")
    raw = path.read_bytes()
    _require(sha256_bytes(raw) == bound[rel], f"{rel} changed after FROZEN.json: it hashes to {sha256_bytes(raw)}, "
                                              f"not the recorded {bound[rel]}")
    check_snapshot_bytes(raw, rel, synthetic=synthetic, repo_root=repo)
    return {"group": group, "path": rel, "sha256": bound[rel]}


# --- mimic_nofinding_negatives (FINAL 4.3; Q6 home: data/mimic.py) ---------------------------------------------------

@dataclass(frozen=True)
class Cell:
    """A typed report cell: ``OBSERVED`` with value 0 or 1, or ``UNCERTAIN`` / ``NOT_MENTIONED`` without a value. For
    ``Y_mimic_report_opacity`` a cell without a value is masked (SM-Y)."""

    state: str
    value: int | None


def _check_cell(name: str, cell: Any) -> None:
    ok = isinstance(cell, Cell) and (
        (cell.state == OBSERVED and type(cell.value) is int and cell.value in (0, 1))
        or (cell.state in (UNCERTAIN, NOT_MENTIONED) and cell.value is None))
    _require(ok, f"{name}: {cell!r} is not a typed cell (OBSERVED 0/1, UNCERTAIN or NOT_MENTIONED)")


def chexpert_cell(raw: Any) -> Cell:
    """SM-E2C of one CheXpert-labeler value: 1.0 and 0.0 ``OBSERVED``, -1.0 ``UNCERTAIN``, blank (``None``)
    ``NOT_MENTIONED``. The primary contract never backfills: no No Finding value enters here."""

    if raw is None:
        return Cell(NOT_MENTIONED, None)
    _require(not isinstance(raw, bool) and isinstance(raw, (int, float)) and raw in CHEXPERT_VALUES,
             f"a CheXpert value is 1.0, 0.0, -1.0 or blank (None), not {raw!r}")
    return Cell(UNCERTAIN, None) if raw == -1.0 else Cell(OBSERVED, int(raw))


def nofinding_targets(data: Mapping[str, Any]) -> tuple[str, ...]:
    """The cells the named sensitivity may fill: every E2C feature CheXpert fills (FINAL 4.1; tier ``E2C_REPORT_NLP``)
    and ``Y_mimic_report_opacity``, from the configuration's ``mimic_chexpert`` rows."""

    names = []
    for row in data["rows"]:
        target = row.get("target")
        if row.get("vocab") != "mimic_chexpert" or row.get("status") == "NOT_A_MEMBER" or not isinstance(target,
                                                                                                         Mapping):
            continue
        if (target.get("kind") == "feature" and row.get("tier") == "E2C_REPORT_NLP") or (
                target.get("kind") == "label_table" and target.get("name") == Y_OPACITY):
            names.append(target["name"])
    return tuple(names)


def nofinding_negatives(no_finding: Any, cells: Mapping[str, Cell], targets: Collection[str]) -> dict[str, Cell]:
    """``mimic_nofinding_negatives`` of one study (FINAL 4.3): when its CheXpert ``No Finding`` is 1.0, every
    ``NOT_MENTIONED`` cell becomes ``OBSERVED`` 0 (a blank ``Y_mimic_report_opacity`` becomes an unmasked 0); an
    ``UNCERTAIN`` or ``OBSERVED`` cell, and every cell of a study whose ``No Finding`` is 0.0, -1.0 or blank, is
    unchanged. ``cells`` may name only ``targets`` (:func:`nofinding_targets`). A named sensitivity only: the primary
    contract (:func:`chexpert_cell`) never calls it."""

    trigger = chexpert_cell(no_finding) == Cell(OBSERVED, 1)
    unknown = sorted(set(cells) - set(targets))
    _require(not unknown, f"{SENSITIVITY} fills only {sorted(targets)}, not {unknown}")
    for name, cell in cells.items():
        _check_cell(name, cell)
    return {name: Cell(OBSERVED, 0) if trigger and cell.state == NOT_MENTIONED else cell
            for name, cell in cells.items()}
