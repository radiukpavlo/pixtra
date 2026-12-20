"""Instrumented reader for S15's declared read closure (schema R11 section 4.2, open item O7; test helper only).

:func:`recorded_opens` records every file the S15 process opens while it is active: Python-level opens through an
audit hook (the ``open`` event of ``open``/``io.open``, ``Path.open``/``read_bytes``/``read_text``, ``np.load`` and
``np.memmap``, ``torch.load`` of a path, ``os.open``) and PyArrow's native Parquet opens through wrappers of
``pyarrow.parquet`` (``read_table``, ``ParquetFile``, ``read_schema``, ``read_metadata``, ``write_table``), which bypass
the hook. A wrapped call records each local path of a scalar or a list/tuple source; it refuses
(:class:`UnobservedSource`) a directory or dataset source, whose member opens it cannot see, any native Arrow file
other than an in-memory one (``BufferReader``, ``BufferOutputStream``) or a ``PythonFile`` (an ``OSFile``, a
``memory_map``, an ``input_stream`` of a path or a filesystem's file opens natively, unobserved), and any other source
form that is not a Python file object or an Arrow buffer. A path is recorded as it was observed, and ``..`` is never
collapsed. A relative name is made absolute differently by entry point (Codex FIX3 fix-check finding 1; reviewer 2
FIX5 note N2):

* the wrapped ``os.open`` joins it to the mapped path of its ``dir_fd`` (unknown: unattributed) or, without
  ``dir_fd``, to the working directory, and then runs the ``O_NOFOLLOW`` test and the descriptor-path match;
* the audit hook joins a relative name of builtin ``open``, ``io.open`` or ``Path.open`` (and of ``np.load`` and the
  others that open through them) to the working directory, and then runs the same two steps; a relative name of an
  ``os.open`` that the hook alone sees (not wrapped) is unattributed, because its ``dir_fd`` is unknown;
* the PyArrow wrappers join it to the working directory and run no descriptor-path match: such a path is recorded
  under its own name and classified by its stored realpath.

An open's attribution is taken when the open is observed and stored with it (:class:`Observed`; reviewer 2 FIX3
fix-check finding 1, option (a)): the descriptor-map match and the realpaths that :func:`classify` uses, so a link
removed or retargeted, a working directory changed or a descriptor closed afterwards cannot change how the open is
classified. Only a fully resolved path is attributed (:func:`_resolved`; Codex FIX4 fix-check finding 1): an
unresolved symbolic alias (a link loop, a dangling final or intermediate link, an ``O_NOFOLLOW`` open whose last
component is a link, so the open names the link object; tested on the spelling given, before a descriptor alias such
as ``/proc/self/fd/<n>`` is replaced by its mapped path, INC-2 FIX6) or a path that cannot be examined is recorded as
unattributed. A path that does not exist (yet) is resolved through its nearest existing ancestor (INC-2 FIX7): when
``lstat`` finds nothing at the path and at each missing ancestor up to an existing one, and that existing ancestor
resolves fully, the path is the ancestor's realpath joined with the missing components, and it is classified like
any other path. So a new output under a resolved parent, and an interpreter import's probe of a bytecode file in a
``__pycache__`` folder that does not exist (outside both roots, so out of scope), both resolve; a missing run-root
name, at any depth, is classified by its run-root path and reported unless the closure admits it. An existing
ancestor that does not resolve (a dangling or looping link), a ``.`` or ``..`` component in the missing part, and an
``lstat`` error other than "not found" (such as a file used as a directory) still give unattributed.
Audit hooks are per process: a worker pool or subprocess needs its own recording (R11, N4).

Root identities (Codex FIX4 fix-check finding 2): :func:`recorded_opens` captures, when it starts, the lexical
(``abspath``) and real (``realpath``) identities of the repository and of the run root the caller names
(``run_root=``); :func:`unlisted`, :func:`opened` and :func:`classify` use the captured identities for a root argument
with the same key as the captured one (:func:`_root_key`, its ``Path`` spelling, so ``./run``, ``run/`` and ``run``
match; INC-2 FIX6), so a relative root after a change of working directory, or a root link retargeted before
classification, is classified as it was recorded. A root not captured (``recorded_opens()`` without ``run_root``, or
another root argument) is resolved when classified: that classification holds only for an absolute root whose lexical
and real identities stay the same until then.

:func:`unlisted` keeps the run-root and repository opens by their lexical path, whatever a link there points to, and
returns those :func:`cxr_audit.stageio.evaluation.etm_read_class` does not admit: a read outside the closure (and
outside the outcome-(i) gate reads, which stay as at main), a write to anything but an O output, and any open whose
path escapes its root through a symbolic link or reparse point (reported as ``escape:<path>``). A ``..`` path keeps
its normalized identity only when it resolves to the same file as its normalized form; otherwise (a ``..`` after a
link) it is reported as ``escape:`` with the ``..`` kept. The escape is decided first: only a non-escaping open of the
repository's own code is excluded, that is, reads of ``src/cxr_audit/**.py``, the bytecode cache under
``src/cxr_audit`` (reads and writes), and the repository's local dependency environment ``.venv/``. A path lexically
outside both roots is classified by its realpath (``lstat``/``readlink`` only), so an inbound alias such as
``/proc/self/root/<run root>/...``, ``/proc/self/cwd/...`` or a link placed outside both roots is classified where it
lands (INC-2 FIX3); files outside both roots by both tests are out of scope (R9).

Residual (what this audit does not see; INC-2 FIX3, named for schema R19): a hard link to a run-root file outside both
roots, whenever it is created, before or during the recording (by ``os.link`` included; Codex FIX3 fix-check finding
2): the audit is pathname-based and keeps no inode inventory, so such a link's realpath is its own name, and
``os.link`` and ``os.rename`` are not recorded; the production class-E evidence admission checks the link count
separately (``st_nlink == 1``); a bind mount that shows a run-root file
elsewhere; opens by native code that bypass the Python audit hook and the wrapped ``os.open`` (other than the wrapped
PyArrow calls), and opens by other processes; an open by another thread while the process-global quiet flag is set
during a wrapped ``os.open``; a descriptor closed other than by ``os.close``, whose reused number could be
attributed to its older path; a run-root file moved or renamed outside both roots, whenever, then opened there
(``os.rename``/``os.replace`` are not recorded; reviewer 2 FIX4 note N1); a link retargeted, or created where the
path or an ancestor did not exist (INC-2 FIX7), between the observation and the open itself, a race inside one call
(reviewer 2 FIX4 note N3); and, for a root not captured by
:func:`recorded_opens`, a relative root after a change of working directory or a root or ancestor link retargeted or
removed before classification (Codex FIX4 fix-check finding 2).

Descriptor attribution (INC-2 O7 delta; reviewer 2's R16 finding 1, integrator allocation 20261112-003700Z Job A). The
audit hook sees an ``os.open`` call's path and flags but neither its ``dir_fd`` nor the descriptor it returns, so
while recording, ``os.open`` and ``os.close`` are wrapped (and the hook's own event for that call is suppressed). The
wrapper keeps a descriptor-to-path map for the process:

* an ``os.open`` with ``dir_fd`` and a relative name is recorded at the path of that directory descriptor joined with
  the name; a ``dir_fd`` the map does not know is recorded as ``unattributed:<name>``. An absolute name ignores
  ``dir_fd``, as POSIX does (Codex FIX2 fix-check finding 1);
* a descriptor path is a reopen (kind ``reopen``). After ``//`` and ``/./`` are collapsed (``..`` never is), it is
  ``/proc/<self|thread-self|own pid>[/task/<tid>]/fd/<n>[/<rest>]``, ``/dev/fd/<n>[/<rest>]`` (reviewer 2 FIX1 and FIX2
  fix-check findings), or ``/dev/stdin``, ``/dev/stdout``, ``/dev/stderr`` as descriptors 0-2. It is attributed to the
  path descriptor ``n`` holds, joined with ``<rest>`` when given, and classified under that path; a descriptor the map
  does not know, or another process's, is recorded as ``unattributed:<path>``. The audit hook resolves a builtin
  ``open`` or ``Path.open`` of such a path through the same map (Codex INC-2 finding 4), a relative name joined to the
  working directory first (so ``open("5")`` in ``/proc/self/fd`` is a reopen; Codex FIX3 fix-check finding 1), and the
  wrapped ``os.open`` resolves it whether the path is given directly, with an ignored ``dir_fd``, relative to a mapped
  directory, or relative to the working directory;
* an ``O_DIRECTORY`` open, ``O_PATH | O_DIRECTORY`` included, is a traversal anchor (kind ``dir``), also when its path
  is a descriptor reopen (the R18 fix-checks): checked for an escape, never a file read (Codex R17 fix-check finding
  2), and mapped when it came through the wrapped ``os.open``. The wrapped ``os.open`` and the audit hook (an
  ``os.open`` not wrapped, such as one saved before the recording) take the kind from one function,
  :func:`_open_kind` (Codex R19 fix-check finding 1);
* any other ``O_PATH`` open (a metadata-only pin, schema R16) is recorded in :attr:`Events.descriptors` as kind
  ``pin`` and, for :func:`unlisted`, as a read of its path, so a pin of a path outside the closure is reported, not
  dropped;
* ``os.close`` drops the descriptor from the map, so a reused number is never attributed to an older path.

:func:`unlisted` reports every ``unattributed:`` entry, directory anchors included (Codex R17 fix-check finding 1).

Class V (INC-2 FIX9; schema R27 section 4.2): while it records, :func:`recorded_opens` wraps
``freeze.check_nonrule_record`` (the function bound on the module when the recording starts) and appends to
:attr:`Events.windows` the event span of each call, by observation order, as FIX4 attributes each open when it is
observed. It also stores the verification set of that window, captured when the call returns (INC-2 FIX10; schema
R28; Codex fix-check 1 finding 1). The set is :func:`cxr_audit.stageio.evaluation.etm_verification_reads` of the
record the call verified and returned, and of the full-train-only receipts read then with the hook silenced. Each
receipt grants names only when its bytes hash to the record's ``path_evidence.sha256`` and hold the R23 structure. A
call that refuses (raises) grants nothing. Under outcome (ii) :func:`unlisted` admits a read inside a window when its
path is in that window's set. A write, an unbound path inside a window, and a bound path read outside every window
stay reported. :func:`unlisted` never reads the record or a receipt itself.
Production code is unchanged.
"""

from __future__ import annotations

import contextlib
import os
import re
import sys
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path

_STATE: dict[str, object] = {"hooked": False, "active": [], "quiet": 0}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_SOURCE = ("src", "cxr_audit")           # the package's source location: imports and their bytecode cache
_DEPENDENCIES = ".venv"                  # the repository's local dependency environment (uv); the image uses /opt/venv
# A path that reopens a descriptor, matched after _normalize: /proc/<self|thread-self|pid>[/task/<tid>]/fd/<n>[/<rest>],
# /dev/fd/<n>[/<rest>] (a link to /proc/self/fd on Linux and in Docker; reviewer 2 FIX1 fix-check finding 1), and
# /dev/stdin, /dev/stdout, /dev/stderr (descriptors 0-2). A <rest> names a path under a directory descriptor (FIX3).
_PROC_FD = re.compile(r"/proc/(?P<pid>self|thread-self|[0-9]+)(?:/task/[0-9]+)?/fd/(?P<fd>[0-9]+)(?P<rest>/.+)?"
                      r"|/dev/fd/(?P<dev>[0-9]+)(?P<devrest>/.+)?"
                      r"|/dev/(?P<std>stdin|stdout|stderr)")
_STD_FDS = {"stdin": 0, "stdout": 1, "stderr": 2}
UNATTRIBUTED = "unattributed:"           # a dir_fd or /proc/self/fd/<n> the descriptor map does not know
_PATH_FLAG, _DIR_FLAG = getattr(os, "O_PATH", 0), getattr(os, "O_DIRECTORY", 0)
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


class UnobservedSource(AssertionError):
    """An audited PyArrow call on a source form whose native file opens the recorder cannot observe."""


class Events(list):
    """The ``(path, write)`` opens of one recording, plus :attr:`descriptors`: one ``(kind, path, fd)`` row per
    wrapped ``os.open`` (kind ``open``, ``pin``, ``reopen`` or ``dir``; ``fd`` ``None`` when the open failed)."""

    def __init__(self) -> None:
        super().__init__()
        self.descriptors: list[tuple[str, str, int | None]] = []
        self.dirs: list[str] = []                      # directory anchors: checked for an escape, never file reads
        self.fds: dict[int, str] = {}                  # the descriptor map, shared by os.open and the audit hook
        self.roots: dict[str, tuple[Path, Path]] = {}  # root argument -> (lexical, real) captured at the start
        # INC-2 FIX9, FIX10 (schemas R27, R28 class V): one (start, end, verification) per call of
        # freeze.check_nonrule_record (the record's section 7 checks): the event-index range of the opens observed
        # during it (membership fixed when an open is observed), and the class-V set captured when that call returned
        # the record it verified (empty when it refused); nothing read later changes it
        self.windows: list[tuple[int, int, frozenset[str]]] = []
        # INC-2 FIX12 (schema R30): the event indices of the opens observed as a successful exclusive creation of a
        # new file (wrapped os.open, O_CREAT | O_EXCL, write access mode, real open succeeded); only such an open of
        # this cell's attempt entry starts Phase B in unlisted (the section 6 writer, freeze._write_once)
        self.created: list[int] = []


def _normalize(name: str) -> str:
    """An absolute path with ``//`` and ``/./`` collapsed and a trailing ``/`` dropped; ``..`` is never collapsed (a
    ``..`` after a link is resolved by :func:`classify`). A relative path is returned as it is."""

    if not name.startswith("/"):
        return name
    return "/" + "/".join(part for part in name.split("/") if part not in ("", "."))


def _procfs_target(path: object, fds: dict[int, str]) -> str | None:
    """For a descriptor path (after :func:`_normalize`: ``/proc/<self|thread-self|pid>[/task/<tid>]/fd/<n>[/<rest>]``,
    ``/dev/fd/<n>[/<rest>]``, or ``/dev/stdin``, ``/dev/stdout``, ``/dev/stderr`` as descriptors 0-2): the path
    descriptor ``n`` holds, joined with ``<rest>`` when given (a path under a directory descriptor), when ``n`` is this
    process's and known to the map; else :data:`UNATTRIBUTED` plus the normalized path. ``None`` for any other path."""

    if isinstance(path, int) or not isinstance(path, (str, bytes, os.PathLike)):
        return None
    name = _normalize(os.fsdecode(os.fspath(path)))
    hit = _PROC_FD.fullmatch(name)
    if hit is None:
        return None
    if hit["pid"] is not None and hit["pid"] not in ("self", "thread-self", str(os.getpid())):
        return UNATTRIBUTED + name                 # another process's descriptor
    if hit["std"] is not None:
        n, rest = _STD_FDS[hit["std"]], None
    else:
        n, rest = int(hit["fd"] if hit["fd"] is not None else hit["dev"]), hit["rest"] or hit["devrest"]
    base = fds.get(n)
    if base is None:
        return UNATTRIBUTED + name
    return base if rest is None else base + rest


def _target(absolute: str, fds: dict[int, str], nofollow: bool) -> tuple[str, bool]:
    """The recorded target of an open of the absolute spelling ``absolute``, and whether it is a descriptor reopen;
    one function for the wrapped ``os.open`` and the audit hook. The ``O_NOFOLLOW`` test (``nofollow``) runs FIRST, on
    the spelling actually given (INC-2 FIX6; Codex FIX5 fix-check finding 1): when its last component is a link, the
    open pins or refuses that link object itself (``/proc/self/fd/<n>`` and ``/dev/fd/<n>`` are such links), so it is
    :data:`UNATTRIBUTED` plus the spelling, never the descriptor's mapped target, and the descriptor it returns is not
    mapped. Only then is a descriptor path replaced by its mapped path (:func:`_procfs_target`)."""

    if nofollow and os.path.islink(absolute):
        return UNATTRIBUTED + absolute, False
    alias = _procfs_target(absolute, fds)
    return (absolute, False) if alias is None else (alias, True)


def _resolve(path: object, dir_fd: int | None, fds: dict[int, str], nofollow: bool = False) -> tuple[str, bool]:
    """The path an ``os.open`` reaches, and whether it is a descriptor reopen. As POSIX does, ``dir_fd`` applies only to
    a relative name (Codex FIX2 fix-check finding 1): an absolute path is taken as it is whatever ``dir_fd`` is; a
    relative one is joined to the ``dir_fd`` directory's mapped path (unknown: :data:`UNATTRIBUTED` plus the name) or
    to the working directory. The absolute spelling then goes to :func:`_target` (the ``O_NOFOLLOW`` test, then the
    descriptor-path match)."""

    name = os.fsdecode(os.fspath(path)) if isinstance(path, (str, bytes, os.PathLike)) else str(path)
    if os.path.isabs(name):
        absolute = name
    elif dir_fd is not None:
        base = fds.get(dir_fd)
        if base is None:
            return UNATTRIBUTED + name, False
        absolute = os.path.join(base, name)
    else:
        absolute = os.path.join(os.getcwd(), name)
    return _target(absolute, fds, nofollow)


def _open_kind(flags: object, alias: bool) -> str:
    """The kind of one observed open, the one classification shared by the wrapped ``os.open`` and the audit hook
    (Codex R19 fix-check finding 1): ``O_DIRECTORY`` first, so a directory open is an anchor even through a descriptor
    alias (the R18 fix-checks) and with ``O_PATH`` (Codex R17 finding 2); then a descriptor reopen (``alias``); then an
    ``O_PATH`` pin; else an ``open``."""

    bits = int(flags or 0)
    return ("dir" if _DIR_FLAG and bits & _DIR_FLAG else "reopen" if alias else
            "pin" if _PATH_FLAG and bits & _PATH_FLAG else "open")


def _exclusive_creation(flags: int) -> bool:
    """An open that, when it succeeds, created a new file (INC-2 FIX12; schema R30): ``O_CREAT | O_EXCL`` with a write
    access mode. ``O_EXCL`` with ``O_CREAT`` fails with ``EEXIST`` when the path exists, also as a symbolic link, so a
    successful open of this kind never reopens an existing file. The conservative write flag (:data:`_WRITE_FLAGS`)
    stays for every open, so a write to an input is still reported; this test only decides the Phase B boundary."""

    access = flags & getattr(os, "O_ACCMODE", os.O_WRONLY | os.O_RDWR)
    return bool(flags & os.O_CREAT) and bool(flags & os.O_EXCL) and access in (os.O_WRONLY, os.O_RDWR)


def _note(events: Events, kind: str, target: str, write: bool) -> None:
    """Record one observed open of kind ``kind`` (:func:`_open_kind`) at ``target`` (from :func:`_target`, the
    ``O_NOFOLLOW`` test already applied), resolved now (:func:`_observed`): a ``dir`` anchor in :attr:`Events.dirs`
    (checked for an escape, never a file read), any other kind as a ``(path, write)`` open."""

    observed = _observed(target)
    if kind == "dir":
        events.dirs.append(observed)
    else:
        events.append((observed, write))


@contextlib.contextmanager
def _descriptor_attribution(events: Events) -> Iterator[None]:
    """Wrap ``os.open`` and ``os.close`` for the recording (see the module docstring)."""

    real_open, real_close = os.open, os.close
    fds = events.fds

    def wrapped_open(path, flags, mode=0o777, *, dir_fd=None):
        target, alias = _resolve(path, dir_fd, fds, bool(_NOFOLLOW and flags & _NOFOLLOW))
        kind = _open_kind(flags, alias)
        index = len(events)
        _note(events, kind, target, bool(flags & _WRITE_FLAGS))
        _STATE["quiet"] += 1
        try:
            fd = real_open(path, flags, mode, dir_fd=dir_fd)
        except OSError:
            events.descriptors.append((kind, target, None))
            raise
        finally:
            _STATE["quiet"] -= 1
        if kind == "open" and _exclusive_creation(flags):
            events.created.append(index)            # INC-2 FIX12: a new file, created by this open (O_EXCL held)
        events.descriptors.append((kind, target, fd))
        if not target.startswith(UNATTRIBUTED):
            fds[fd] = target
        return fd

    def wrapped_close(fd):
        fds.pop(fd, None)
        return real_close(fd)

    os.open, os.close = wrapped_open, wrapped_close
    try:
        yield
    finally:
        os.open, os.close = real_open, real_close


class Observed(str):
    """A recorded path with its attribution taken when the open was observed (INC-2 FIX4; reviewer 2 FIX3 fix-check
    finding 1, option (a)): ``real``, its realpath, and, for a ``..`` path, ``real_normal``, the realpath of its
    normalized form. :func:`classify` uses them, so a link removed or retargeted, a working directory changed or a
    descriptor closed after the open cannot change how the open is classified. It compares equal to the plain path."""

    real: str
    real_normal: str | None


def _resolved(path: str) -> str | None:
    """The realpath of the absolute ``path`` when it resolves fully, else ``None`` (Codex FIX4 fix-check finding 1;
    ``lstat`` and ``readlink`` only). Every link is followed with ``os.path.realpath(strict=True)``, which raises on a
    loop or a dangling link where the default silently keeps the unresolved name. The one exception is a path that
    does not exist (INC-2 FIX7, generalizing FIX5's new-output exception): ``lstat`` finds nothing at ``path`` and at
    each missing ancestor up to the nearest existing one, and that ancestor resolves fully; the result is its realpath
    joined with the missing components. A new output and an import's probe of a ``.pyc`` in a missing ``__pycache__``
    resolve so. A link loop, a dangling final or intermediate link (an existing ancestor that does not resolve), a
    ``.`` or ``..`` component in the missing part, an ``lstat`` error other than "not found", or a path that cannot
    be examined gives ``None``."""

    try:
        return os.path.realpath(path, strict=True)
    except (OSError, ValueError):
        pass
    missing: list[str] = []
    here = path
    while True:
        try:
            os.lstat(here)
        except FileNotFoundError:                  # nothing there (yet): try the next ancestor up
            parent, name = os.path.split(here)
            if not name or name in (os.curdir, os.pardir) or parent == here:
                return None
            missing.append(name)
            here = parent
            continue
        except (OSError, ValueError):
            return None
        break
    if not missing:
        return None                                # it exists, yet does not resolve: a looping or dangling link
    try:
        return os.path.join(os.path.realpath(here, strict=True), *reversed(missing))
    except (OSError, ValueError):
        return None                                # the nearest existing ancestor does not resolve


def _observed(path: str) -> str:
    """``path`` as an :class:`Observed`, resolved now by :func:`_resolved`; an unattributed path (such as an
    ``O_NOFOLLOW`` open of a link, from :func:`_target`) stays as it is. An unresolved path (or, for a ``..`` path, an
    unresolved normalized form) is stored as :data:`UNATTRIBUTED` plus the path."""

    if path.startswith(UNATTRIBUTED):
        return path
    dotdot = os.pardir in Path(path).parts
    real = _resolved(path)
    real_normal = _resolved(os.path.normpath(path)) if dotdot else None
    if real is None or (dotdot and real_normal is None):
        return UNATTRIBUTED + path
    out = Observed(path)
    out.real, out.real_normal = real, real_normal
    return out


def _absolute(source: object) -> str | None:
    """A path argument as an absolute observed path: a relative one joined to the working directory first, keeping
    ``..`` (no abspath or normpath, which would cancel a ``..`` against a link's name; classify resolves it). ``None``
    for a descriptor or any other non-path argument."""

    if isinstance(source, int) or not isinstance(source, (str, bytes, os.PathLike)):
        return None
    path = os.fsdecode(os.fspath(source))
    return path if os.path.isabs(path) else os.path.join(os.getcwd(), path)


def _record(events: list[tuple[str, bool]], source: object, write: bool) -> None:
    path = _absolute(source)
    if path is not None:                           # a descriptor: its file was recorded when it was opened
        events.append((_observed(path), write))


def _record_source(events: list[tuple[str, bool]], source: object, write: bool) -> None:
    """Record a PyArrow source: each local path of a scalar or a list/tuple; refuse a directory, a dataset, a native
    Arrow file that is neither in memory nor a ``PythonFile``, and an unknown form; let an Arrow buffer, an in-memory
    Arrow stream, a ``PythonFile`` or a Python file object pass (a file object's open was recorded by the hook)."""

    import pyarrow as pa

    if isinstance(source, (str, bytes, os.PathLike)):
        path = os.fsdecode(os.fspath(source))
        if os.path.isdir(path):
            raise UnobservedSource(f"directory or dataset source {path!r}: its member opens are not observed")
        _record(events, path, write)
    elif isinstance(source, (list, tuple)):
        if not source or not all(isinstance(s, (str, bytes, os.PathLike)) for s in source):
            raise UnobservedSource("a PyArrow source collection must hold local paths only")
        for item in source:
            _record_source(events, item, write)
    elif isinstance(source, pa.NativeFile):
        if not isinstance(source, (pa.BufferReader, pa.BufferOutputStream, pa.PythonFile)):
            raise UnobservedSource(f"native Arrow file {type(source).__name__}: its native open is not observed")
    elif not (isinstance(source, pa.Buffer) or hasattr(source, "read") or hasattr(source, "write")):
        raise UnobservedSource(f"unsupported PyArrow source form {type(source).__name__}")


def _hook(event: str, args: tuple) -> None:
    active = _STATE["active"]
    if event != "open" or not active or _STATE["quiet"]:      # a wrapped os.open records itself, attributed
        return
    try:
        path, mode, flags = args
        write = any(c in mode for c in "wax+") if isinstance(mode, str) else bool(int(flags or 0) & _WRITE_FLAGS)
        events = active[-1]
        if mode is None and isinstance(path, (str, bytes, os.PathLike)):
            name = os.fsdecode(os.fspath(path))
            if not os.path.isabs(name):            # an unwrapped os.open: its dir_fd is unknown (reviewer 2 FIX4 N2)
                _note(events, _open_kind(flags, False), UNATTRIBUTED + name, bool(int(flags or 0) & _WRITE_FLAGS))
                return
        absolute = _absolute(path)                 # a relative name joins the working directory first (Codex FIX3 L1)
        if absolute is None:
            return                                 # a descriptor: its file was recorded when it was opened
        # the O_NOFOLLOW test on this spelling first (FIX6), then a descriptor path attributed through the map, or
        # unattributed (Codex INC-2 F4); the kind is the wrapped os.open's (O_DIRECTORY first, Codex R19 L1), and the
        # target is resolved now (FIX4; FIX5 strict)
        target, alias = _target(absolute, events.fds, bool(_NOFOLLOW and int(flags or 0) & _NOFOLLOW))
        _note(events, _open_kind(flags, alias), target, write)
    except (TypeError, ValueError):                # never break the audited open itself
        return


def _identity(root: str | Path) -> tuple[Path, Path]:
    """A root's lexical (``abspath``) and real (``realpath``) identity, taken now."""

    return Path(os.path.abspath(root)), Path(os.path.realpath(root))


def _root_key(root: str | Path) -> str:
    """The one key of a root argument, used both when the identities are captured and when they are looked up
    (INC-2 FIX6; Codex FIX5 fix-check finding 2): its :class:`~pathlib.Path` spelling, so ``./run``, ``run/`` and
    ``run`` (str or Path) are one key. Purely lexical: it reads no working directory or file system, and keeps ``..``."""

    return os.fspath(Path(root))


def _window_verification(args: tuple, kwargs: dict, checked: object) -> frozenset[str]:
    """The class-V set of one checker window, captured when the call returns (INC-2 FIX10; schema R28): empty unless
    the call returned the record it verified (a mapping). The set comes from that record and from the full-train-only
    receipts its ``s12_paths`` name. Those receipts are read here, with the audit hook silenced, so these reads are the
    audit's own and are not recorded. :func:`cxr_audit.stageio.evaluation.etm_verification_reads` grants a receipt's
    names only when its bytes hash to the record's ``path_evidence.sha256`` and hold the R23 structure."""

    from cxr_audit.stageio import evaluation
    from cxr_audit.stageio.freeze import FULL_TRAIN_ONLY

    if not isinstance(checked, Mapping):
        return frozenset()
    ctx = args[0] if args else kwargs.get("ctx")
    receipts: dict[str, bytes] = {}
    paths = checked.get("s12_paths")
    _STATE["quiet"] += 1
    try:
        for info in paths.values() if isinstance(paths, Mapping) else ():
            evidence = info.get("path_evidence") if isinstance(info, Mapping) else None
            rel = evidence.get("path") if isinstance(evidence, Mapping) else None
            if not isinstance(rel, str) or info.get("path") != FULL_TRAIN_ONLY or Path(rel).is_absolute() or (
                    ".." in Path(rel).parts):
                continue
            with contextlib.suppress(OSError):
                receipts[rel] = (Path(ctx.root) / rel).read_bytes()
    finally:
        _STATE["quiet"] -= 1
    return evaluation.etm_verification_reads(ctx, checked, receipts)


@contextlib.contextmanager
def recorded_opens(run_root: str | Path | None = None) -> Iterator[Events]:
    """Yield the :class:`Events` (``(absolute path, write)`` opens, and the descriptor rows) made while the context
    is active. The identities of the repository and of ``run_root`` (when given) are captured now, in
    :attr:`Events.roots` (Codex FIX4 fix-check finding 2). While it is active, each call of
    :func:`cxr_audit.stageio.freeze.check_nonrule_record` (the function bound on the module when the recording starts,
    so a test's replacement made before then is wrapped too) adds to :attr:`Events.windows` the event-index range of
    the opens observed during it, with the class-V set captured when it returned (:func:`_window_verification`; INC-2
    FIX9, FIX10; schemas R27, R28 class V)."""

    import pyarrow.parquet as pq

    from cxr_audit.config import repo_root
    from cxr_audit.stageio import freeze

    if not _STATE["hooked"]:
        sys.addaudithook(_hook)
        _STATE["hooked"] = True
    events = Events()
    for root in (repo_root(), run_root):
        if root is not None:
            events.roots[_root_key(root)] = _identity(root)
    originals = {name: getattr(pq, name) for name in ("read_table", "read_schema", "read_metadata", "write_table",
                                                       "ParquetFile")}

    def reader(fn):
        def wrapped(source, *args, **kwargs):
            _record_source(events, source, False)
            return fn(source, *args, **kwargs)
        return wrapped

    def writer(fn):
        def wrapped(table, where, *args, **kwargs):
            _record_source(events, where, True)
            return fn(table, where, *args, **kwargs)
        return wrapped

    class ParquetFile(originals["ParquetFile"]):
        def __init__(self, source, *args, **kwargs):
            _record_source(events, source, False)
            super().__init__(source, *args, **kwargs)

    checker = freeze.check_nonrule_record

    def windowed(*args, **kwargs):
        start, granted = len(events), frozenset()
        end = None
        try:
            checked = checker(*args, **kwargs)
            end = len(events)
            granted = _window_verification(args, kwargs, checked)
            return checked
        finally:
            events.windows.append((start, len(events) if end is None else end, granted))

    _STATE["active"].append(events)
    for name in ("read_table", "read_schema", "read_metadata"):
        setattr(pq, name, reader(originals[name]))
    pq.write_table = writer(originals["write_table"])
    pq.ParquetFile = ParquetFile
    freeze.check_nonrule_record = windowed
    try:
        with _descriptor_attribution(events):
            yield events
    finally:
        freeze.check_nonrule_record = checker
        popped = _STATE["active"].pop()
        for name, fn in originals.items():
            setattr(pq, name, fn)
        assert popped is events


def _code(rel: Path, write: bool) -> bool:
    """The repository's own code and dependency environment: a read of a ``src/cxr_audit`` module, its bytecode cache
    (reads and writes, including the cache writer's temporary), or anything under the top-level ``.venv/``."""

    parts = rel.parts
    if parts[:1] == (_DEPENDENCIES,):
        return True
    if parts[:2] != _SOURCE:
        return False
    if "__pycache__" in parts[:-1] and ".pyc" in parts[-1]:
        return True
    return not write and parts[-1].endswith(".py")


Roots = tuple[tuple[Path, Path, str], ...]       # (lexical, real, prefix) of the run root, then the repository


def _roots(run_root: str | Path, repo: str | Path, captured: dict[str, tuple[Path, Path]] | None) -> Roots:
    """The identities to classify against: the one captured at the recording's start for a root argument equal to the
    captured one (:attr:`Events.roots`), else the root resolved now (the stated root-stability condition)."""

    found = []
    for root, prefix in ((run_root, ""), (repo, "repo:")):
        lexical, real = (captured or {}).get(_root_key(root)) or _identity(root)
        found.append((lexical, real, prefix))
    return tuple(found)


def _locate(path: Path, roots: Roots) -> tuple[str, Path, Path] | None:
    """``(prefix, rel, real root)`` of the first root (the run root, then the repository) whose lexical or real
    identity is a prefix of ``path``, compared part by part (a ``..`` part is a name here, never cancelled)."""

    for lexical, real_root, prefix in roots:
        for base in dict.fromkeys((lexical, real_root)):
            if path.is_relative_to(base):
                return prefix, path.relative_to(base), real_root
    return None


def _classify_real(real: str, roots: Roots, write: bool) -> tuple[str, bool] | None:
    """The realpath fallback (INC-2 FIX3, integrator ruling 20261112-020300Z item 3): a path lexically outside both
    roots is classified by its realpath ``real`` (``lstat`` and ``readlink`` only, no content open; taken when the open
    was observed, :class:`Observed`). An inbound alias that resolves into the run root or the repository
    (``/proc/self/root/...``, ``/proc/self/cwd/...``, a link placed outside both roots) is classified there, under the
    same repository-code exclusion; anything else stays out of scope (``None``)."""

    hit = _locate(Path(real), roots)
    if hit is None:
        return None
    prefix, rel, _ = hit
    if prefix and _code(rel, write):
        return None
    return prefix + rel.as_posix(), False


def classify(path: str, run_root: Path, repo: Path, write: bool = False, *,
             captured: dict[str, tuple[Path, Path]] | None = None) -> tuple[str, bool] | None:
    """``(rel, escaped)`` for a recorded open: ``rel`` is the run-root relative path, or ``repo:`` plus the
    repository-relative path, taken lexically (a link there belongs to that root whatever it points to), and
    ``escaped`` says whether its real path leaves that root.

    A ``..`` path is resolved as the system opens it (each link before the ``..`` that follows it). It keeps its
    normalized identity only if that resolves to the same file; otherwise it is escaped, with its ``..`` kept in
    ``rel``. The escape is decided before the exclusion, so ``None`` is returned only for a non-escaping open of
    repository code (:func:`_code`) and for files outside both roots, lexically and by their realpath
    (:func:`_classify_real`, INC-2 FIX3). Every realpath is the one stored when the open was observed when ``path`` is
    an :class:`Observed` (INC-2 FIX4); a plain string is resolved now. The roots are the identities ``captured`` at the
    recording's start (:attr:`Events.roots`) where they match, else resolved now (INC-2 FIX5)."""

    roots = _roots(run_root, repo, captured)
    real = getattr(path, "real", None) or os.path.realpath(path)
    observed = Path(path)
    if os.pardir in observed.parts:
        normal = Path(os.path.normpath(path))
        real_normal = getattr(path, "real_normal", None) or os.path.realpath(normal)
        if real_normal != real:                                       # the ".." follows a link: no safe identity
            hit = _locate(observed, roots) or _locate(normal, roots) or _locate(Path(real), roots)
            return _classify_real(real, roots, write) if hit is None else (hit[0] + hit[1].as_posix(), True)
        observed = normal
    hit = _locate(observed, roots)
    if hit is None:
        return _classify_real(real, roots, write)
    prefix, rel, real_root = hit
    escaped = not Path(real).is_relative_to(real_root)
    if prefix and not escaped and _code(rel, write):
        return None
    return prefix + rel.as_posix(), escaped


def opened(events: list[tuple[str, bool]], run_root: str | Path, *, write: bool = False) -> set[str]:
    """The run-root and repository paths read (or, with ``write``, written) in ``events``."""

    from cxr_audit.config import repo_root

    captured = getattr(events, "roots", None)
    out = set()
    for path, w in events:
        if path.startswith(UNATTRIBUTED):
            continue
        if w is write and (hit := classify(path, Path(run_root), repo_root(), w, captured=captured)) is not None:
            out.add(hit[0])
    return out


def unlisted(events: list[tuple[str, bool]], *, run_root: str | Path, cell: str, fit_id: str, synthetic: bool,
             frozen_present: bool, class_m: Collection[str] = (), outcome: str = "i",
             evidence: str | None = None, verification: Collection[str] | None = None) -> list[tuple[str, bool]]:
    """The ``(path, write)`` opens S15 may not make: a read :func:`etm_read_class` does not admit (under outcome (i)
    also outside :data:`ETM_OUTCOME_I_GATE_READS`; ``evidence`` is the invocation's own ``--image-evidence`` path, the
    one class-E read), a write to anything but an O output, an open that escapes its root through a link
    (``escape:<path>``, whatever its class; also a directory anchor of :attr:`Events.dirs`), and every
    :data:`UNATTRIBUTED` open (a ``dir_fd`` or ``/proc/self/fd`` reopen the descriptor map does not know).

    Class V (INC-2 FIX9, FIX10; schemas R27, R28): under outcome (ii), a read observed inside one of
    :attr:`Events.windows` (the record's section 7 checks) is admitted when its path is in the verification set that
    window captured when the checks returned (:func:`_window_verification`). Nothing is derived here, and no file is
    read here to grant it. ``verification``, when given, replaces every window's set (unit tests of the window rule).
    The same path read before or after every window, any other path inside a window, and any write stay reported. A
    plain-list copy of the events has no windows, so nothing in it is class V.

    Sealed payloads (INC-2 FIX11; schema R29; Codex FIX10 fix-check 2 finding 1): under outcome (ii) a read of a
    sealed outcome payload (:func:`cxr_audit.stageio.evaluation.etm_sealed_payload`) is reported, whatever row or
    class V it would match. The one exception is the designed Phase B read
    (:data:`~cxr_audit.stageio.evaluation.ETM_PHASE_B_READS`), observed after this cell's attempt entry was created
    and outside every window. Phase B is decided by observation order, as FIX4 attributes each open when it is
    observed.

    The boundary (INC-2 FIX12; schema R30; Codex FIX11 fix-check 3 finding 1) is the observed creation of a new
    attempt entry (:func:`~cxr_audit.stageio.evaluation.etm_attempt_entry`) by the section 6 writer:
    - an open in :attr:`Events.created`, that is, a wrapped ``os.open`` with ``O_CREAT | O_EXCL`` and a write access
      mode whose real open succeeded, so a file that did not exist was created;
    - ``freeze._write_once``, which writes the attempt entry, opens it exactly so.
    Nothing else starts Phase B: not the generic write flag, which also holds for an ``O_RDONLY | O_CREAT`` reopen of
    an existing older attempt; not an ordinary read or a non-exclusive write of an attempt path; and not a plain-list
    copy of the events, which has no :attr:`Events.created`. The boundary's observation index is the one the S15
    instrumented test's ordering assertions use (the entry's first open)."""

    from cxr_audit.config import repo_root
    from cxr_audit.stageio import evaluation

    windows = list(getattr(events, "windows", ()))
    created = set(getattr(events, "created", ()))
    captured = getattr(events, "roots", None)
    attempted = False
    bad = set()
    for path in getattr(events, "dirs", ()):
        if path.startswith(UNATTRIBUTED):          # an anchor through an unknown dir_fd (Codex R17 finding 1)
            bad.add((path, False))
            continue
        hit = classify(path, Path(run_root), repo_root(), captured=captured)
        if hit is not None and hit[1]:
            bad.add(("escape:" + hit[0], False))
    for index, (path, write) in enumerate(events):
        if path.startswith(UNATTRIBUTED):
            bad.add((path, write))
            continue
        hit = classify(path, Path(run_root), repo_root(), write, captured=captured)
        if hit is None:
            continue
        rel, escaped = hit
        if escaped:
            bad.add(("escape:" + rel, write))
            continue
        granted: Collection[str] = ()
        inside = False
        for start, end, captured_set in windows:
            if start <= index < end:
                inside = True
                if not write:
                    granted = captured_set if verification is None else verification
                break
        klass = evaluation.etm_read_class(rel, cell=cell, fit_id=fit_id, synthetic=synthetic, outcome=outcome,
                                          frozen_present=frozen_present, class_m=class_m, evidence=evidence,
                                          verification=granted, phase_b=attempted and not inside and not write)
        gate = outcome == "i" and rel in evaluation.ETM_OUTCOME_I_GATE_READS
        if not (klass == "O" if write else (klass is not None or gate)):
            bad.add((rel, write))
        if index in created and write and outcome == "ii" and evaluation.etm_attempt_entry(rel, cell):
            attempted = True                     # INC-2 FIX11, FIX12: a new attempt entry was created; Phase B
    return sorted(bad)


class Unconsulted:
    """A stand-in for a closure name that must not be consulted under outcome (i): any use fails the test."""

    def __init__(self, name: str) -> None:
        self.name = name

    def _refuse(self, *args, **kwargs):
        raise AssertionError(f"{self.name} was consulted by S15 under outcome (i)")

    __iter__ = __len__ = __contains__ = __getitem__ = __bool__ = __call__ = _refuse
