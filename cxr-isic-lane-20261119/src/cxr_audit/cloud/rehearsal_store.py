"""Two-fit rehearsal local storage: the exclusive writers, the environment probe, the locks and admission.

Contract: REV4 sections 5.1 and 5.2 under ruling B2 of
``reviews/20261024_two_fit_rehearsal_REV4_integrator_disposition.md``. The shared ``wave_journal.create_exclusive`` is
neither used nor patched.

:func:`raw_exclusive` stages under a fresh exclusive name and keeps that descriptor open throughout. It writes every byte
(a short write continues, zero progress fails), fsyncs, records the platform file identity (``st_dev``, ``st_ino``;
an unobtainable or zero identity refuses as unsupported) and reads the bytes back through the held descriptor. It then
hard-links the published name, requires that name's identity and re-read bytes to equal the held ones, syncs the
directory, and only then removes the staging name, and only while that name still denotes the held file. Every failure
keeps whatever exists and raises :class:`WriteFailure` naming the step, with the original cause chained. An open that
fails reports that no partial was created. An unexpected name is never deleted or replaced.

**Limits, disclosed.** A concurrent writer between two observations is not excluded. Successful ``os.fsync`` of the
file is engineering assumption A-D1, not a proof that a device or Windows/Docker Desktop name survives a power cut.
Directory sync is ``"done"``, ``"unsupported"`` (no capability; never reported as synced) or a failure; no safety
decision rests on the absence of a file.

**Reading final records (N-1 of the 1714 ruling).** :func:`read_final` never follows a symlink: the name must be a
regular file, it is opened without following links where the platform can refuse them, the opened file must be the one
observed, and the read is bounded. :func:`read_record` additionally requires the record's only link: a final name that
still shares its file with the staging name of an interrupted publication never authorizes anything.

**Staging names (N-2).** Only ``.<final name>.<positive pid>.<16 lowercase hex>.part`` is a staging name
(:func:`partial_target`); the caller decides whether that final name belongs where the staging name lies. Any other
dot-file is unknown.

**Lock liveness (C-1).** A lock records the domain it was observed in: the PID namespace and the source of the boot
identity. A lock is provably dead only when its domain equals the observer's and its PID is absent or started at another
time; a foreign, missing or unreadable domain, or a lock of the earlier ``/1`` schema, is unknown and counts as live.
"""
from __future__ import annotations

import datetime
import errno
import os
import re
import secrets
import stat
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cxr_audit.cloud.rehearsal_terms import (
    RECORD_MAX,
    RehearsalRefusal,
    canonical_bytes,
    check_run_fit,
    parse_strict,
    refuse_unless,
    sha256_hex,
)

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_UNSUPPORTED_SYNC = {errno.EINVAL, getattr(errno, "ENOTSUP", errno.EINVAL), getattr(errno, "EOPNOTSUPP", errno.EINVAL)}
_READ_CHUNK = 2**20


class WriteFailure(RehearsalRefusal):
    """A failed exclusive write. ``partial`` is the staging path when one was created, else ``None``; ``published``
    says whether the final name already denotes the staged file."""

    def __init__(self, step: str, path: Path, *, partial: Path | None, published: bool = False,
                 reason: str = "write_failed"):
        super().__init__(reason, f"step {step} for {path.name}; partial kept: {partial is not None}")
        self.step, self.path, self.partial, self.published = step, path, partial, published


def utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sync_directory(directory: Path) -> str:
    """``"done"``, or ``"unsupported"`` where a directory cannot be synced (Windows, or a filesystem whose fsync
    reports no support); any other failure raises."""
    if os.name == "nt":
        return "unsupported"
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(directory, flags)
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno in _UNSUPPORTED_SYNC:
            return "unsupported"
        raise
    finally:
        os.close(fd)
    return "done"


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _read_all(fd: int, limit: int) -> bytes:
    chunks, total = [], 0
    while total <= limit:
        chunk = os.read(fd, min(_READ_CHUNK, limit + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


def _stage(fd: int, data: bytes, path: Path, tmp: Path) -> tuple[int, int]:
    view, offset = memoryview(data), 0
    while offset < len(data):
        try:
            written = os.write(fd, view[offset:])
        except OSError as exc:
            raise WriteFailure("write", path, partial=tmp) from exc
        if type(written) is not int or written <= 0:
            raise WriteFailure("write", path, partial=tmp)          # zero progress is never retried forever
        offset += written
    try:
        os.fsync(fd)
    except OSError as exc:
        raise WriteFailure("fsync", path, partial=tmp) from exc
    try:
        info = os.fstat(fd)
    except OSError as exc:
        raise WriteFailure("identity", path, partial=tmp) from exc
    if not stat.S_ISREG(info.st_mode) or not info.st_ino:
        raise WriteFailure("identity", path, partial=tmp, reason="write_unsupported")
    if info.st_size != len(data):
        raise WriteFailure("readback", path, partial=tmp)
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        staged = _read_all(fd, len(data))
    except OSError as exc:
        raise WriteFailure("readback", path, partial=tmp) from exc
    if staged != data:
        raise WriteFailure("readback", path, partial=tmp)
    return _identity(info)


def _verify_published(path: Path, data: bytes, held: tuple[int, int], tmp: Path) -> None:
    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or _identity(info) != held or info.st_size != len(data):
            raise WriteFailure("published", path, partial=tmp, published=True)
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
        try:
            if _identity(os.fstat(fd)) != held or _read_all(fd, len(data)) != data:
                raise WriteFailure("published", path, partial=tmp, published=True)
        finally:
            os.close(fd)
    except OSError as exc:
        raise WriteFailure("published", path, partial=tmp, published=True) from exc


def _publish(fd: int, data: bytes, path: Path, tmp: Path) -> dict:
    held = _stage(fd, data, path, tmp)
    try:
        os.link(tmp, path)
    except FileExistsError as exc:
        raise WriteFailure("link", path, partial=tmp, reason="write_exists") from exc   # nothing is overwritten
    except OSError as exc:
        raise WriteFailure("link", path, partial=tmp) from exc
    _verify_published(path, data, held, tmp)
    try:
        dir_sync = sync_directory(path.parent)                 # publication is synced before any cleanup
    except OSError as exc:
        raise WriteFailure("dir_sync", path, partial=tmp, published=True) from exc
    try:
        still_staged = _identity(os.lstat(tmp)) == held
    except OSError as exc:
        raise WriteFailure("cleanup", path, partial=tmp, published=True) from exc
    if not still_staged:
        raise WriteFailure("cleanup", path, partial=tmp, published=True)   # an unexpected name: never deleted
    try:
        os.unlink(tmp)
    except OSError as exc:
        raise WriteFailure("cleanup", path, partial=tmp, published=True) from exc
    return {"path": path.name, "bytes": len(data), "sha256": sha256_hex(data), "device": held[0],
            "inode": held[1], "dir_sync": dir_sync}


def raw_exclusive(path: str | os.PathLike[str], data: bytes) -> dict:
    """Publish ``data`` under ``path``, which must not exist, and return its receipt: name, bytes, SHA-256, device,
    inode and directory-sync outcome."""
    path = Path(path)
    refuse_unless(type(data) is bytes, "write_invalid", "the data must be bytes")
    refuse_unless(_NAME.fullmatch(path.name) is not None, "write_invalid", "the file name must be a plain name")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.part")
    flags = (os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_CLOEXEC", 0))
    try:
        fd = os.open(tmp, flags, 0o644)
    except OSError as exc:
        raise WriteFailure("open", path, partial=None) from exc     # no partial was created
    try:
        receipt = _publish(fd, data, path, tmp)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass                                                  # the original failure is the one reported
        raise
    try:
        os.close(fd)
    except OSError as exc:
        raise WriteFailure("close", path, partial=None, published=True) from exc
    return receipt


def json_exclusive(path: str | os.PathLike[str], obj: Any) -> dict:
    """Canonical JSON (sorted keys, no float, no NaN, UTF-8, one LF), then :func:`raw_exclusive`."""
    return raw_exclusive(path, canonical_bytes(obj, newline=True))


_PARTIAL = re.compile(r"\.([A-Za-z0-9][A-Za-z0-9_.-]{0,127})\.([1-9][0-9]{0,9})\.([0-9a-f]{16})\.part")


def partial_target(name: str) -> str | None:
    """The final name that ``name`` stages if ``name`` is exactly a :func:`raw_exclusive` staging name, else ``None``."""
    match = _PARTIAL.fullmatch(name)
    return None if match is None else match.group(1)


@dataclass(frozen=True)
class FinalBytes:
    raw: bytes
    device: int
    inode: int
    links: int


def read_final(path: str | os.PathLike[str], *, limit: int = RECORD_MAX) -> FinalBytes:
    """The bytes of the regular file ``path`` names, read through one held descriptor, with its identity and link
    count. A symlink, a non-regular file, a file replaced between observation, open and the end of the read, a
    platform that cannot refuse to follow a link, or more than ``limit`` bytes refuses."""
    path = Path(path)
    refuse_unless(hasattr(os, "O_NOFOLLOW"), "record_unsupported",
                  "this platform cannot open a name without following a link; nothing is read")
    try:
        before = os.lstat(path)
    except OSError as exc:
        raise RehearsalRefusal("record_unreadable", f"{path.name} cannot be observed") from exc
    refuse_unless(stat.S_ISREG(before.st_mode), "record_not_regular",
                  f"{path.name} is not a regular file; no link is followed")
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise RehearsalRefusal("record_unreadable", f"{path.name} cannot be opened") from exc
    try:
        info = os.fstat(fd)
        same = stat.S_ISREG(info.st_mode) and _identity(info) == _identity(before)
        raw = _read_all(fd, limit) if same else b""
        held = os.fstat(fd) if same else info
        after = os.lstat(path)
    except OSError as exc:
        raise RehearsalRefusal("record_unreadable", f"{path.name} cannot be read") from exc
    finally:
        os.close(fd)
    refuse_unless(same, "record_replaced", f"{path.name} is not the file that was observed")
    refuse_unless(len(raw) <= limit, "record_too_large", f"{path.name} exceeds {limit} bytes")
    stable = (stat.S_ISREG(after.st_mode) and _identity(after) == _identity(info) == _identity(held)
              and after.st_size == held.st_size == info.st_size == len(raw) and after.st_nlink == info.st_nlink
              and held.st_mtime_ns == info.st_mtime_ns)
    refuse_unless(stable, "record_replaced", f"{path.name} changed while it was read")
    return FinalBytes(raw, info.st_dev, info.st_ino, info.st_nlink)


def read_record(path: str | os.PathLike[str]) -> tuple[bytes, Any]:
    """The exact bytes of a final canonical record and its strict parse; the record must be its file's only link."""
    final = read_final(path)
    refuse_unless(final.links == 1, "record_incomplete",
                  f"{Path(path).name} has {final.links} links: an interrupted publication authorizes nothing")
    return final.raw, parse_strict(final.raw, limit=RECORD_MAX, canonical=True)


# ---- the environment probe (CPU-only, in the exact client environment, before any launch) ----

def probe_environment(directory: str | os.PathLike[str]) -> dict:
    """Shows capability, not durability: an exclusive write, a hard link, a refused second link to an existing name,
    the link count and whether directory sync is supported. Any failure refuses the launch."""
    probe = Path(directory) / f"probe_{secrets.token_hex(8)}"
    try:
        os.mkdir(probe)
        receipt = raw_exclusive(probe / "probe.bin", b"cxr rehearsal environment probe\n")
        second = probe / "probe_link.bin"
        os.link(probe / "probe.bin", second)
        try:
            os.link(probe / "probe.bin", second)
        except FileExistsError:
            pass
        else:
            raise RehearsalRefusal("environment_probe", "a second link to an existing name did not fail")
        first, linked = os.lstat(probe / "probe.bin"), os.lstat(second)
        refuse_unless(_identity(first) == _identity(linked) == (receipt["device"], receipt["inode"])
                      and linked.st_nlink == 2, "environment_probe", "the hard link is not one file with two names")
    except OSError as exc:
        raise RehearsalRefusal("environment_probe", "the environment cannot write, link or stat") from exc
    return {"directory": str(probe), "dir_sync": receipt["dir_sync"], "hard_links": True,
            "second_link_refused": True, "os_name": os.name, "platform": sys.platform}


# ---- locks (REV4 section 5.2) ----

LOCK_SCHEMA_V1 = "cxr_audit.rehearsal_lock/1"           # read only, never written, always of unknown liveness
LOCK_SCHEMA = "cxr_audit.rehearsal_lock/2"
_LOCK_FIELDS = {LOCK_SCHEMA_V1: frozenset({"schema", "number", "mode", "pid", "process_start", "boot_id", "nonce",
                                           "utc"})}
_LOCK_FIELDS[LOCK_SCHEMA] = _LOCK_FIELDS[LOCK_SCHEMA_V1] | {"boot_scope", "pid_namespace"}
BOOT_SCOPE = "linux_proc"           # boot_id read from this kernel's /proc (inside Docker Desktop: the VM's kernel)
DOMAIN = ("boot_scope", "boot_id", "pid_namespace")
RELEASE_SCHEMA = "cxr_audit.rehearsal_lock_release/1"
LOCK_MODES = ("rehearse", "reconcile")
REFUSED_BEFORE_L1 = "refused_before_L1"
RELEASE_STATES = (REFUSED_BEFORE_L1, "at_or_after_L1", "reconcile_done")
_LOCK = re.compile(r"lock_([1-9][0-9]{0,8})\.json")
_RELEASE = re.compile(r"lock_([1-9][0-9]{0,8})_released\.json")
_NONCE = re.compile(r"[0-9a-f]{32}")
_PID_NAMESPACE = re.compile(r"pid:\[[1-9][0-9]{0,19}\]")
_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")


def _proc_start(pid: int) -> str | None:
    """Field 22 of ``/proc/<pid>/stat`` (clock ticks after boot), or ``None`` where it cannot be read."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            text = handle.read(4096).decode("ascii", "replace")
    except OSError:
        return None
    fields = text.rpartition(")")[2].split()
    return fields[19] if len(fields) > 19 and fields[19].isdigit() else None


def _boot_id() -> str | None:
    try:
        with open("/proc/sys/kernel/random/boot_id", "rb") as handle:
            value = handle.read(64).decode("ascii", "replace").strip()
    except OSError:
        return None
    return value or None


def _pid_present(pid: int) -> bool | None:
    """Whether ``/proc/<pid>`` exists in this process's view; ``None`` where that cannot be read."""
    try:
        os.stat(f"/proc/{pid}")
    except FileNotFoundError:
        return False
    except OSError:
        return None
    return True


def _pid_namespace() -> str | None:
    """``pid:[<inode>]`` of this process's PID namespace, or ``None`` where it cannot be read."""
    try:
        value = os.readlink("/proc/self/ns/pid")
    except (OSError, NotImplementedError, ValueError):
        return None
    return value if _PID_NAMESPACE.fullmatch(value) is not None else None


def current_process() -> dict:
    """This process's PID, start time and observation domain; ``None`` where the platform cannot state a value."""
    pid, boot = os.getpid(), _boot_id()
    return {"pid": pid, "process_start": _proc_start(pid), "boot_id": boot,
            "boot_scope": None if boot is None else BOOT_SCOPE, "pid_namespace": _pid_namespace()}


def liveness(lock: Mapping[str, Any], observer: Mapping[str, Any] | None = None) -> bool | None:
    """True if the lock's process is running; False only with comparable-domain proof that it is not; None when that
    cannot be determined, which every caller treats as live. The domain (boot scope, boot identity and PID namespace)
    of the lock and of the observer must both be stated and equal before a missing PID or another start time means
    anything. A ``/1`` lock states no domain and is always None; no domain is ever filled in from the observer."""
    if lock.get("schema") != LOCK_SCHEMA:
        return None
    here = current_process() if observer is None else observer
    if any(lock.get(key) is None or here.get(key) is None or lock.get(key) != here.get(key) for key in DOMAIN):
        return None                                               # a foreign, missing or unreadable domain
    start = lock.get("process_start")
    if start is None:
        return None
    present = _pid_present(lock["pid"])
    if present is None:
        return None
    if not present:
        return False                                              # same kernel boot and PID namespace: no such PID
    now_start = _proc_start(lock["pid"])
    if now_start is None:
        return None
    return now_start == start                                     # another start: the PID was reused


@dataclass(frozen=True)
class LockHandle:
    directory: Path
    number: int
    nonce: str
    mode: str


@dataclass(frozen=True)
class LockState:
    number: int
    record: dict
    release: dict | None


def domain_ok(doc: Mapping[str, Any]) -> bool:
    """Whether a record's observation domain (``boot_scope``, ``boot_id``, ``pid_namespace``) is exactly stated: each
    value null or well-formed, and a boot identity only with its source."""
    return (doc["boot_scope"] in (None, BOOT_SCOPE) and (doc["boot_scope"] is None) == (doc["boot_id"] is None)
            and (doc["boot_id"] is None or type(doc["boot_id"]) is str)
            and (doc["pid_namespace"] is None
                 or (type(doc["pid_namespace"]) is str and _PID_NAMESPACE.fullmatch(doc["pid_namespace"]) is not None)))


def _check_lock(doc: Any, number: int) -> dict:
    """A ``/2`` lock, or an earlier ``/1`` lock read exactly as written (never upgraded or rewritten)."""
    schema = doc.get("schema") if type(doc) is dict else None
    fields = _LOCK_FIELDS.get(schema) if type(schema) is str else None
    refuse_unless(fields is not None and set(doc) == fields, "lock_invalid", "a lock file is not an exact lock record")
    if doc["schema"] == LOCK_SCHEMA:
        refuse_unless(domain_ok(doc), "lock_invalid", "a lock's observation domain is not exact")
    refuse_unless(type(doc["number"]) is int and doc["number"] == number
                  and doc["mode"] in LOCK_MODES and type(doc["pid"]) is int and doc["pid"] > 0
                  and (doc["process_start"] is None or type(doc["process_start"]) is str)
                  and (doc["boot_id"] is None or type(doc["boot_id"]) is str)
                  and type(doc["nonce"]) is str and _NONCE.fullmatch(doc["nonce"]) is not None
                  and type(doc["utc"]) is str and _UTC.fullmatch(doc["utc"]) is not None,
                  "lock_invalid", "a lock file is not an exact rehearsal lock record")
    return doc


def _check_release(doc: Any, lock: dict) -> dict:
    refuse_unless(type(doc) is dict and set(doc) == {"schema", "number", "nonce", "mode", "last_state", "utc"}
                  and doc["schema"] == RELEASE_SCHEMA and type(doc["number"]) is int
                  and doc["number"] == lock["number"] and doc["nonce"] == lock["nonce"] and doc["mode"] == lock["mode"]
                  and doc["last_state"] in RELEASE_STATES
                  and type(doc["utc"]) is str and _UTC.fullmatch(doc["utc"]) is not None,
                  "lock_invalid", "a release file does not release its lock exactly")
    return doc


def read_locks(directory: Path) -> tuple[list[LockState], list[str]]:
    """Every lock with its release, and the names of partial files left by an interrupted acquisition or release.
    Any other entry refuses."""
    if not directory.exists():
        return [], []
    locks, releases, partials = {}, {}, []
    for entry in sorted(os.listdir(directory)):
        if (match := _LOCK.fullmatch(entry)) is not None:
            locks[int(match.group(1))] = entry
        elif (match := _RELEASE.fullmatch(entry)) is not None:
            releases[int(match.group(1))] = entry
        elif (target := partial_target(entry)) is not None and (_LOCK.fullmatch(target) or _RELEASE.fullmatch(target)):
            partials.append(entry)
        else:
            raise RehearsalRefusal("locks_unexpected_file", "the locks directory holds an unknown entry")
    refuse_unless(set(releases) <= set(locks), "lock_invalid", "a release file has no lock")
    states = []
    for number in sorted(locks):
        record = _check_lock(read_record(directory / locks[number])[1], number)
        release = (_check_release(read_record(directory / releases[number])[1], record)
                   if number in releases else None)
        states.append(LockState(number, record, release))
    return states, partials


def acquire_lock(directory: str | os.PathLike[str], mode: str, *, process: Mapping[str, Any] | None = None
                 ) -> LockHandle:
    """``lock_<n>.json`` with n one more than the highest existing n. Two processes colliding on n: one loses the
    link and refuses."""
    refuse_unless(mode in LOCK_MODES, "lock_invalid", "the lock mode must be rehearse or reconcile")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)                  # the locks directory, never the journal
    states, _ = read_locks(directory)
    number = max((s.number for s in states), default=0) + 1
    identity = dict(current_process() if process is None else process)
    nonce = secrets.token_hex(16)
    record = {"schema": LOCK_SCHEMA, "number": number, "mode": mode, "nonce": nonce, "utc": utc_now(),
              **{key: identity.get(key) for key in ("pid", "process_start", *DOMAIN)}}
    _check_lock(record, number)
    try:
        json_exclusive(directory / f"lock_{number}.json", record)
    except WriteFailure as exc:
        if exc.reason == "write_exists":
            raise RehearsalRefusal("lock_collision", "another process took the same lock number") from exc
        raise
    return LockHandle(directory, number, nonce, mode)


def release_lock(handle: LockHandle, last_state: str) -> dict:
    refuse_unless(last_state in RELEASE_STATES, "lock_invalid", "the release state is not in the closed list")
    return json_exclusive(handle.directory / f"lock_{handle.number}_released.json", {
        "schema": RELEASE_SCHEMA, "number": handle.number, "nonce": handle.nonce, "mode": handle.mode,
        "last_state": last_state, "utc": utc_now()})


# ---- the layout and admission (REV4 section 5.2) ----

WAVE_ID = re.compile(r"REH-([0-9]{8}T[0-9]{6}Z)-(convnext_tiny|resnet50)(-p2)?")
APP_NAME = re.compile(r"cxr-reh-([0-9]{8}T[0-9]{6}Z)-(convnext_tiny|resnet50)-([0-9a-f]{8})")


@dataclass(frozen=True)
class FitPaths:
    fit_dir: Path
    journal: Path
    locks: Path


def fit_paths(root: str | os.PathLike[str], run_id: str, fit: str) -> FitPaths:
    """``<root>/<run>/<fit>/journal/`` and ``<root>/<run>/locks/<fit>/``; ``root`` is ``artifacts/rehearsal``."""
    check_run_fit(run_id, fit)
    base = Path(root) / run_id
    return FitPaths(base / fit, base / fit / "journal", base / "locks" / fit)


@dataclass(frozen=True)
class GoAhead:
    """What the PI's separate launch go-ahead names for the run: per fit, its wave ID and App name."""
    run_id: str
    waves: Mapping[str, tuple[str, str]]


def fit_rows(rows: Iterable[Mapping[str, str]], run_id: str, fit: str) -> list[Mapping[str, str]]:
    found = []
    for row in rows:
        match = WAVE_ID.fullmatch(row.get("wave_id", ""))
        if match is not None and match.group(2) == fit and row.get("run_id") == run_id:
            found.append(row)
    return found


def require_lock(paths: FitPaths, own: LockHandle) -> LockState:
    """This process's own unreleased lock of the fit, read again now; any other state refuses."""
    refuse_unless(type(own) is LockHandle and own.directory == paths.locks, "lock_not_held",
                  "the writer needs this process's own lock of the fit")
    states, _ = read_locks(paths.locks)
    return own_lock(states, own)


def own_lock(states: list[LockState], own: LockHandle) -> LockState:
    mine = [s for s in states if s.number == own.number]
    refuse_unless(len(mine) == 1 and mine[0].record["nonce"] == own.nonce and mine[0].record["mode"] == own.mode
                  and mine[0].release is None, "lock_not_held", "this process does not hold its own lock")
    return mine[0]


def admit_rehearse(*, root: str | os.PathLike[str], run_id: str, fit: str, own: LockHandle, go_ahead: GoAhead,
                   ledger_rows: Iterable[Mapping[str, str]]) -> None:
    """Admission for ``rehearse --fit f``, taken after the lock and before both guards, L1, the journal and J0."""
    paths = fit_paths(root, run_id, fit)
    refuse_unless(own.mode == "rehearse" and own.directory == paths.locks, "lock_not_held",
                  "admission needs this process's own rehearse lock for the fit")
    refuse_unless(type(go_ahead) is GoAhead and go_ahead.run_id == run_id and fit in go_ahead.waves,
                  "go_ahead_missing", "the PI's go-ahead does not name this run and fit")
    wave_id, app_name = go_ahead.waves[fit]
    wave, app = WAVE_ID.fullmatch(str(wave_id)), APP_NAME.fullmatch(str(app_name))
    refuse_unless(wave is not None and app is not None and wave.group(2) == app.group(2) == fit,
                  "go_ahead_invalid", "the go-ahead's wave ID or App name is not this fit's")
    rows = list(ledger_rows)
    refuse_unless(not any(row.get("wave_id") == wave_id for row in rows), "ledger_row_exists",
                  "the Modal ledger already holds this wave ID")
    refuse_unless(not fit_rows(rows, run_id, fit), "ledger_row_exists",
                  "the Modal ledger already holds a rehearsal wave of this fit in this run")
    try:
        info = os.lstat(paths.fit_dir)
    except FileNotFoundError:
        info = None
    if info is not None:
        refuse_unless(stat.S_ISDIR(info.st_mode) and not os.listdir(paths.fit_dir), "fit_history",
                      "the fit already has history (a journal, files or partial files)")
    states, partials = read_locks(paths.locks)
    refuse_unless(not partials, "lock_partial", "an interrupted lock acquisition or release is unresolved")
    own_lock(states, own)
    for state in states:
        if state.number == own.number:
            continue
        refuse_unless(state.release is not None, "lock_unreleased", "an earlier lock was never released")
        refuse_unless(state.record["mode"] != "rehearse" or state.release["last_state"] == REFUSED_BEFORE_L1,
                      "lock_after_L1", "an earlier rehearse reached L1 or later")


def admit_reconcile(*, root: str | os.PathLike[str], run_id: str, fit: str, own: LockHandle,
                    ledger_rows: Iterable[Mapping[str, str]],
                    is_live: Callable[[Mapping[str, Any]], bool | None] = liveness) -> None:
    """Admission for ``reconcile --fit f``: no other live (or undeterminable) lock, and a journal or ledger row to
    reconcile. Reconcile has no submission code path."""
    paths = fit_paths(root, run_id, fit)
    refuse_unless(own.mode == "reconcile" and own.directory == paths.locks, "lock_not_held",
                  "admission needs this process's own reconcile lock for the fit")
    states, _ = read_locks(paths.locks)
    own_lock(states, own)
    for state in states:
        if state.number != own.number and state.release is None:
            refuse_unless(is_live(state.record) is False, "lock_live",
                          "another lock is live, or its liveness cannot be determined")
    refuse_unless(paths.journal.is_dir() or bool(fit_rows(ledger_rows, run_id, fit)), "nothing_to_reconcile",
                  "the fit has neither a journal nor a ledger row")


def mkdir_exclusive(path: str | os.PathLike[str]) -> Path:
    """``os.mkdir``, never with exist_ok: an existing entry is a typed ``write_exists`` refusal. The parent directory
    is then synced where the platform supports it (A-D1: an assumption, recorded by the probe, not a proof)."""
    path = Path(path)
    try:
        os.mkdir(path)
    except FileExistsError as exc:
        raise WriteFailure("mkdir", path, partial=None, reason="write_exists") from exc
    except OSError as exc:
        raise WriteFailure("mkdir", path, partial=None) from exc
    try:
        sync_directory(path.parent)
    except OSError as exc:
        raise WriteFailure("mkdir_sync", path, partial=None, published=True) from exc
    return path


def make_journal_dir(root: str | os.PathLike[str], run_id: str, fit: str) -> Path:
    """The journal directory after L1: it fails if it exists and is never created with exist_ok."""
    paths = fit_paths(root, run_id, fit)
    paths.fit_dir.mkdir(parents=True, exist_ok=True)
    return mkdir_exclusive(paths.journal)
