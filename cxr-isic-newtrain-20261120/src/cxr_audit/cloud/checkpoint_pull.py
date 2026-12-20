"""S10 checkpoint pull: transfer the completed fits of ONE named run from the Modal Volume ``cxr-runs`` to the local run
root, verify every byte against the collected fit records, and promote them into ``checkpoints/`` for the existing S10
steps (``stageio.checkpoints``: :func:`~cxr_audit.stageio.checkpoints.confirm_local_pull`, then ``checkpoint-pull
--step verify``, ``xhw`` and ``freeze``). Stream 2's own cloud module under the Q6 calling contract
(``requests/20261023-1107_stream2_S10_Q6_deletion_contract_and_stub_ANSWER``: the Modal pull lives under ``cloud/``,
not in ``staging.py``). Gap F2b of stream 2's route DATA (20261109-234326Z). It deletes nothing on the Volume and no
payload locally; per-wave and volume deletions stay with
:func:`~cxr_audit.stageio.checkpoints.deletion_preconditions` and the integrator's "Volume deletions" answer. Version 2
closed the eight findings of ``reviews/20261111-120500Z_S10_CHECKPOINT_PULL_V1_CODEX_FRESH1_REQUIRED_REVIEW``; version
4 closes the six of ``reviews/20261111-124700Z_S10_CHECKPOINT_PULL_V3_CODEX_FIXCHECK1_REQUIRED_REVIEW``; version 7
closes findings 1, 3, 4 and 6 of ``reviews/20261111-171200Z_S10_CHECKPOINT_PULL_V6_CODEX_FIXCHECK2_REQUIRED_REVIEW``
and finding 5 inside this module (finding 2, and finding 5 in the shared ``stageio`` readers, are open PI questions).

* **Where a real pull runs.** A real pull imports ``modal``. PI FINAL 20261111-1255 item 1 runs every Modal client in
  a Linux container from image 5734 (offline install at each run), and PI FINAL 20261111-1151 records that the client
  wheels need Linux CPython 3.12; the project lock itself is Linux-only (``pyproject.toml`` ``environments``). A real
  pull therefore runs in that Linux container, on the descriptor branch below. The path fallback (Windows host) is
  refused (fix-check finding 1), so no real route depends on it.
* **What is pulled.** Exactly the completed classifier fits (S06, S07, S08) of one ``run_id`` that the closed wave
  results (``cloud/waves/<wave_id>/results.json``, ``cxr_audit.wave_results/1`` with ``final: true``, written by
  :func:`cxr_audit.cloud.wave_journal.collect`) list as ``completed``, or a named subset of them. The collected fit
  record of each such fit is the manifest: the expected weights SHA-256 (``outputs.selected_weights``, equal to
  ``metrics.best.sha256``) and the canonical SHA-256 of the record itself (``sha256_json``, the hash the S06
  selection binds as ``record_sha256``). The manifest comes from the workstation's own journal, never from the Volume.
  An S09 detector fit holds at :data:`~cxr_audit.stageio.checkpoints.PENDING_S10_DETECTOR` (its local folder and
  sidecar are draft R8/P3) and a W2b fit at :data:`~cxr_audit.stageio.checkpoints.PENDING_W2B_SUPPLEMENTARY_MARKER`;
  both are typed holds, never silent omissions.
* **Volume path allowlist.** Per fit only ``<run_id>/<fit_id>/<name>`` for ``name`` in
  :data:`~cxr_audit.stageio.inputs.FIT_FILES` (``best_weights.pt``, ``best_weights.pt.sha256``, ``fit_record.json``).
  The non-recursive listing of ``<run_id>/<fit_id>`` must hold exactly those three regular files; anything else
  refuses before any byte is read and before any write. ``run_id`` and every fit id are single safe path components.
* **Caps and verification.** Per file :data:`MAX_FILE_BYTES`; at most :data:`MAX_FITS` fits per pull; a stream past
  its listed size stops at the first extra byte, which is kept. Weights: SHA-256 equals the manifest. Sidecar: exactly
  ``"<sha256>  best_weights.pt\\n"``. Record: strict JSON whose canonical SHA-256 equals the collected record's, with
  the expected run and fit id; synthetic exactly when the run root is. Every byte count equals the listed size.
* **Containment.** Every directory the pull, the finalizer or the recovery writes in is a :class:`_Dir`: a validated
  identity ``(st_dev, st_ino)`` holding an ``O_NOFOLLOW | O_DIRECTORY`` descriptor, and every create, link, replace,
  rename, unlink, rmdir, listing and read is relative to that descriptor (``dir_fd``), never through a path. The
  complete chain (the run root's ancestors through ``selection.run_root_chain``, then the identity of every validated
  directory down to the one used) is revalidated before every new name is opened, after the listing, before every
  received chunk is written and after every stream ends; a changed ancestor refuses with ``ancestor_changed``, and the
  failure record is written only if the pull folder's own chain still validates. Reads are bound the same way: the
  discovery of earlier pulls (``s10/pull``), the existence checks and every fixture file the finalizer hashes are
  reached only through held no-follow descriptors, so a linked ancestor or record refuses before anything behind it
  is opened. The shared readers this module calls (``checkpoints.run_mode`` with ``synthetic.verify_marker``, and
  ``synthetic.heads_frozen_document``) still read by path: a contained snapshot of every fixture file (bytes and
  identity, :func:`_contained_fixtures`) precedes them and is taken again after them, so a link refuses before they
  run and a change made while they run refuses after. Where descriptor-relative operations are not available
  (:data:`_USE_FD` false: Windows) every writing entry refuses first with ``containment_unsupported``, before any read
  of the transport or any write.
* **No-clobber promotion.** Each staged fit folder moves, whole, to ``checkpoints/<fit_id>`` by
  ``renameat2(RENAME_NOREPLACE)`` (Linux), which fails if the destination exists, even as an empty directory; other
  platforms refuse (the probe below). A fit is promoted complete or not at all; ``promoted`` lists the fits promoted
  before a later failure.
* **Durability.** File contents are fsynced when each file closes. A directory barrier (:func:`_barrier`, ``fsync``
  of the held descriptor; a failure refuses with ``durability_error``) follows every directory creation and every
  reuse of an existing directory (both on its parent, so a retry reissues the barrier an earlier attempt may have
  lost), every staged file on its fit folder, also when the stream failed and the partial file is kept as evidence
  (the received row records ``barrier``: ``synced`` or why not; the original failure is kept), every published or
  replaced record on its folder, and both sides of every rename; all promotion barriers precede the completed
  ``outcome.json``. A retry, a recovery and the acceptance of an existing receipt reissue the barriers an earlier
  attempt may have lost: every promoted fit folder, ``checkpoints/`` and the staging folder before a recovered outcome
  or a preparation; the marker's file and entry on an exact-new-marker retry; the prepared records on a prepared
  retry; and the marker plus the receipt (file and entry) before an existing receipt is accepted, by the finalizer or
  by a later pull's discovery. A barrier that cannot pass keeps the pull pending. Guarantee, precisely: these are the
  ``fsync`` calls that make the new names durable on a filesystem
  that honours ``fsync`` for the kernel that issued them; in a container they are container-visible barriers only, and
  persistence through a virtual machine, a bind mount or a host power loss is not claimed.
* **Staging filesystem and the probe.** After ``intent.json`` and before any payload read: staging and
  ``checkpoints`` must be on one device; a probe directory is created in staging and its identity is published
  durably (``probe.json``, exclusive, in the pull folder) BEFORE its name is exposed in ``checkpoints/``; it then moves
  into ``checkpoints/s10-pull-probe-<pull_id>`` and back with the no-clobber rename. If a barrier or the return move
  fails, the empty probe with exactly that identity is moved back into the pull folder, else removed; if neither is
  possible its exact state is recorded (``preflight.probe``) and :func:`recover_pull` clears it later, again only an
  entry with the identity ``probe.json`` records. An entry of that name without such proof is never moved or removed:
  recovery refuses and records a hold for the PI. Concurrent-writer policy: no other writer creates or renames an
  entry named ``s10-pull-probe-<pull_id>`` (the name carries the pull's random id) while that pull or its recovery
  runs; within it, the identity check immediately before each move or removal, and again after a move, holds through
  the mutation. Free space is measured on the
  staging directory itself (``statvfs`` of its descriptor): the listed total plus :data:`FREE_MARGIN_BYTES` must fit.
* **Writes and failure records.** Nothing is written before the local checks, the gate and the listing pass. Records
  are published exclusively: a temporary ``tmp-<name>-<hex>`` is owned from its exclusive creation on (its identity
  kept), synced, then hard-linked to the record name; it is removed on every exit only if it is still that same file
  in a revalidated folder, else kept and reported (``leftovers``); a pre-existing temporary is never touched. Any
  refusal after ``intent.json`` writes ``outcome.json`` with ``status: failed``, a code of :data:`FAILURE_CODES`, the
  preflight, every received row and the promoted fits; staged bytes stay as evidence. A received payload is written
  with ``os.write`` straight to its descriptor (no user-space buffer), so the counted bytes are exactly those every
  successful write accepted; on any failure the kept file is read back through its own no-follow descriptor, bound to
  the identity it was created with, and the row records those retained bytes (``bytes``, ``sha256``; the empty-file
  digest before the first byte), or ``retained: unverified ...`` with ``bytes`` and ``sha256`` null when that cannot
  be done, the accepted count separately (``accepted``), and any local write, sync or close error (``local_error``);
  the original transfer failure stays the recorded failure. A crash leaves ``intent.json`` without
  ``outcome.json``: :func:`recover_pull` verifies whatever that pull promoted against its intent, writes the missing
  failed outcome (code ``interrupted``) and clears a stranded probe; a later pull lists such open pulls.
* **Gate.** The run mode is the run root's (:func:`~cxr_audit.stageio.checkpoints.run_mode`). A synthetic run root
  takes only an injected fake transport and no gate. A real run root refuses with :class:`S10Hold`
  (:data:`PENDING_PULL_GATE`) before any write and before any SDK import unless a :class:`PullGate` names an approved
  launch FINAL listed in :data:`APPROVED_PULL_FINALS` (empty: every real pull holds, as the S10 stage entry still
  does), whose file bytes hash to the listed SHA-256 and name the run id. :func:`open_modal_transport` runs
  :func:`check_gate` itself on that :class:`PullGate` immediately before ``import modal``; nothing else authorizes it.
* **Hand-over and the synthetic lifecycle.** A real pull ends at promotion plus its own re-hash of every promoted
  file; the caller then runs ``confirm_local_pull(run_root, fit_ids, synthetic=False)`` and the S10 stage entry, which
  still holds on a real run root. A synthetic run root's ``SYNTHETIC_RUN.json`` binds every fixture file, the pulled
  fit records included, so every synthetic pull that promoted fits (completed, failed after a promotion, or recovered)
  leaves the root :data:`PENDING_SYNTHETIC_FINALIZATION`, and a further pull refuses until
  :func:`finalize_synthetic_pull` (or first :func:`recover_pull` for an interrupted one) has run. The finalizer is an
  idempotent transaction: it proves that the root differs from the marker's binding by exactly this pull's verified
  fit records; durably prepares (a copy of the old marker, ``finalize-<key>-marker-before.json``, and
  ``finalize-<key>.json`` with both marker hashes; both stay in the pull folder as the transaction's evidence, and the
  receipt names the preparation, so a finalized pull folder holds ``intent.json``, ``outcome.json``, these two and
  ``finalized.json``, plus one such pair per other scope attempted and a ``recovery-<hex>.json`` per recovery that
  changed something); replaces
  the marker through the held run-root descriptor (the bytes ``synthetic.write_marker`` writes, :func:`_marker_bytes`);
  requires the unchanged full check (``run_mode``, ``synthetic.verify_marker``) and an unchanged contained snapshot
  after it, restoring the old marker otherwise;
  and publishes ``finalized.json``. A retry after an interruption recognizes the exact prepared old or new marker and
  finishes; a retry after an interruption between the two preparation records (the old-marker copy alone) accepts
  that copy only if it is exactly the current marker, reissues its barrier and completes the preparation, and refuses
  a conflicting copy without replacing it; an existing receipt for the same scope is returned unchanged once the
  marker is the one it names and its barriers pass. A subset is finalized with the fixture
  scope (``cells``, ``seeds``) its fits complete (the selected S06 fits alone: none, none). A synthetic pull stranded
  by a partial promotion whose fits complete no fixture scope (every scope refuses, the old marker is restored, and
  later pulls and S10 steps refuse; nothing is deleted and the failed attempt is kept) is a PI hold (PI FINAL
  20261111-2004, Q-F2 = A), resolved only by rebuilding that disposable synthetic run root under a PI instruction,
  with no automatic recovery and no manual marker rewrite. The advertised sequence is:
  pull, ``finalize_synthetic_pull(run_root, pull_id, cells=..., seeds=...)``, then ``confirm_local_pull(run_root,
  fit_ids, synthetic=True)`` and the S10 steps. The pull refuses once Freeze 2 has started.
"""

from __future__ import annotations

import ctypes
import errno
import fnmatch
import functools
import hashlib
import json
import os
import re
import secrets
import stat
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from cxr_audit.cloud.wave_journal import RESULTS_SCHEMA
from cxr_audit.provenance import gating
from cxr_audit.provenance.hashing import (
    is_sha256,
    sha256_bytes,
    sha256_json,
)
from cxr_audit.provenance.status import utc_now
from cxr_audit.stageio import checkpoints as ck
from cxr_audit.stageio import synthetic
from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.inputs import (
    BEST_WEIGHTS,
    FIT_FILES,
    FIT_RECORD,
    FIT_RECORD_SCHEMA,
    SYNTHETIC_FIT,
)
from cxr_audit.stageio.layout import Layout, jsonable
from cxr_audit.stageio.selection import INVENTORY, SelectionError, run_root_chain

PULL_DIR = "s10/pull"
INTENT_SCHEMA = "cxr_audit.s10_pull_intent/1"                   # PROPOSED with this module
OUTCOME_SCHEMA = "cxr_audit.s10_pull_outcome/1"                 # PROPOSED with this module
FINALIZED_SCHEMA = "cxr_audit.s10_pull_synthetic_finalized/1"   # PROPOSED with this module
PREPARE_SCHEMA = "cxr_audit.s10_pull_synthetic_prepare/1"       # PROPOSED with this module
RECOVERY_SCHEMA = "cxr_audit.s10_pull_recovery/1"               # PROPOSED with this module
PROBE_SCHEMA = "cxr_audit.s10_pull_probe/1"                     # PROPOSED with this module (fix-check 2 finding 4)
PROBE_RECORD = "probe.json"
FINALIZED = "finalized.json"
# synthetic.FIXTURE_GLOBS exactly as _contained_fixtures walks them; a changed tuple refuses until the walk follows.
FIXTURE_GLOBS_WALKED = ("contracts/*.manifest.json", "canvases/**/identity.json", "canvases/**/manifest.json",
                        "checkpoints/*/fit_record.json", "S06/lr_selection.json")
SIDECAR = BEST_WEIGHTS + ".sha256"
MAX_FILE_BYTES = {BEST_WEIGHTS: 512 * 2**20, SIDECAR: 256, FIT_RECORD: 16 * 2**20}
MAX_RECORD_BYTES = 64 * 2**20
MAX_FITS = 256
MAX_RESULTS_BYTES = 64 * 2**20
MAX_GATE_BYTES = 2**20
FREE_MARGIN_BYTES = 10 * 2**30
PENDING_PULL_GATE = "PENDING_PULL_GATE"
PENDING_SYNTHETIC_FINALIZATION = "PENDING_SYNTHETIC_FINALIZATION"
# The reviewed approved launch FINALs, as (file name, SHA-256) pairs. Empty: no launch FINAL exists, so a real pull
# holds. Only a reviewed source change adds one.
APPROVED_PULL_FINALS: tuple[tuple[str, str], ...] = ()
GATE_FINAL_RE = re.compile(r"^[0-9]{8}-[0-9]{4}_PI_[A-Za-z0-9_.+-]+_FINAL\.md$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,120}$")      # wave_journal's simple identifier
PULL_ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$")
NAME_RE = re.compile(r"^[A-Za-z0-9_+-][A-Za-z0-9_.+-]{0,127}$")     # one path component, never "." or ".."
FAILURE_CODES = ("listing_error", "listing_missing", "listing_extra", "listing_not_file", "listing_path",
                 "oversize", "insufficient_space", "cross_device", "transport_error", "partial_transfer",
                 "hash_mismatch", "sidecar_mismatch", "record_mismatch", "destination_exists", "promotion_error",
                 "posthash_mismatch", "ancestor_changed", "durability_error", "containment_unsupported",
                 "interrupted", "unexpected_error")
FALLBACK_REFUSED = ("descriptor-relative directory operations (O_NOFOLLOW, O_DIRECTORY, dir_fd) are not available "
                    "here, so this platform's path fallback is refused: a pull, a finalization or a recovery runs "
                    "only where every mutation is bound to a held directory (the Linux client container of PI FINAL "
                    "20261111-1255); nothing was read or written")
_RENAME_NOREPLACE = 1                                              # Linux <linux/fs.h>

# Exactly the descriptor-relative capabilities this module calls. CPython registers renameat only as ``os.rename`` in
# ``os.supports_dir_fd`` (``os.replace`` takes the same ``src_dir_fd``/``dst_dir_fd`` through renameat but is never
# listed), so ``os.rename`` stands for both. ``os.link`` and ``os.stat`` are called with ``follow_symlinks=False``;
# ``os.listdir`` and ``os.statvfs`` are called on a held descriptor.
_FD_REQUIRED = (("supports_dir_fd", ("open", "mkdir", "link", "unlink", "stat", "rmdir", "rename")),
                ("supports_follow_symlinks", ("link", "stat")),
                ("supports_fd", ("listdir", "statvfs")))
_FD_MISSING = ([] if os.name == "posix" else ["os.name == 'posix'"]) \
    + [f"os.{flag}" for flag in ("O_NOFOLLOW", "O_DIRECTORY") if not hasattr(os, flag)] \
    + [f"os.{func} in os.{group}" for group, funcs in _FD_REQUIRED for func in funcs
       if getattr(os, func, None) not in getattr(os, group, ())]
_USE_FD = not _FD_MISSING


class PullFailure(ck.S10Error):
    """A refusal of the pull; after ``intent.json`` its ``outcome.json`` records it and the staged bytes stay."""

    def __init__(self, code: str, message: str, *, fit_id: str | None = None, name: str | None = None):
        if code not in FAILURE_CODES:
            code, message = "unexpected_error", f"unknown failure code {code!r}: {message}"
        self.code, self.fit_id, self.name = code, fit_id, name
        super().__init__(f"{code}: {message}")


def _fail(message: str) -> None:
    raise ck.S10Error(message)


def _refusing(func: Callable[..., Any]) -> Callable[..., Any]:
    """Malformed input outside the contract (bad JSON, a missing key, a wrong type, an unreadable file) is a refusal
    (:class:`~cxr_audit.stageio.checkpoints.S10Error`), never a traceback; contract errors and holds pass unchanged
    (the ``stageio.checkpoints`` rule)."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except (ContractError, PermissionError):
            raise
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError) as exc:
            raise ck.S10Error(f"{func.__name__}: malformed or unreadable input ({type(exc).__name__}: {exc})") from exc

    return wrapper


def _require_fd() -> None:
    if not _USE_FD:
        raise PullFailure("containment_unsupported", FALLBACK_REFUSED)


# --- validated directories (module docstring: containment, no-clobber promotion, durability) ---------------------

def _is_link(path: Path, st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_reparse_tag", 0)) \
        or (hasattr(path, "is_junction") and path.is_junction())


class _Dir:
    """A directory this pull validated: its path, its run-root-relative name, its parent, its identity
    ``(st_dev, st_ino)`` and the ``O_NOFOLLOW`` descriptor that every operation on its entries uses."""

    def __init__(self, path: Path, rel: str, parent: _Dir | None, ident: tuple[int, int], fd: int):
        self.path, self.rel, self.parent, self.ident, self.fd = path, rel, parent, ident, fd
        self.tree: list[_Dir] = parent.tree if parent is not None else []
        self.leftovers: list[str] = parent.leftovers if parent is not None else []
        self.tree.append(self)

    @classmethod
    def open_root(cls, root: Path) -> _Dir:
        _require_fd()
        _root_chain(root)
        st = os.lstat(root)
        if _is_link(root, st) or not stat.S_ISDIR(st.st_mode):
            raise PullFailure("ancestor_changed", f"run root {root} is not a regular directory")
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        held = os.fstat(fd)
        if (held.st_dev, held.st_ino) != (st.st_dev, st.st_ino):
            os.close(fd)
            raise PullFailure("ancestor_changed", f"run root {root} changed while it was opened")
        return cls(root, ".", None, (st.st_dev, st.st_ino), fd)

    def close_all(self) -> None:
        for node in self.tree:
            if node.fd >= 0:
                os.close(node.fd)
                node.fd = -1

    def entry(self, name: str) -> tuple[Path, str]:
        if not NAME_RE.match(name):
            _fail(f"{name!r} is not a single safe path component")
        return self.path / name, name if self.rel == "." else f"{self.rel}/{name}"

    def check(self) -> None:
        """This directory's path still names the validated directory, without following a link."""

        try:
            st = os.lstat(self.path)
        except OSError:
            raise PullFailure("ancestor_changed", f"{self.rel} is gone") from None
        if _is_link(self.path, st) or not stat.S_ISDIR(st.st_mode) or (st.st_dev, st.st_ino) != self.ident:
            raise PullFailure("ancestor_changed", f"{self.rel} is no longer the directory this pull validated")

    def check_chain(self) -> None:
        """The run root's ancestor chain, then every validated directory from the root down to this one."""

        chain = []
        node: _Dir | None = self
        while node is not None:
            chain.append(node)
            node = node.parent
        _root_chain(chain[-1].path)
        for node in reversed(chain):
            node.check()

    def child(self, name: str, *, create: bool) -> _Dir:
        """The validated child directory ``name`` (created exclusively when ``create``; ``FileExistsError`` then)."""

        _, rel = self.entry(name)
        self.check_chain()
        if create:
            os.mkdir(name, dir_fd=self.fd)
            _sync(self, f"mkdir:{rel}")
        try:
            fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=self.fd)
        except OSError as exc:
            raise PullFailure("ancestor_changed", f"{rel} is not a directory reached without a link ({exc})") from None
        st = os.fstat(fd)
        node = _Dir(self.path / name, rel, self, (st.st_dev, st.st_ino), fd)
        node.check()
        return node

    def ensure(self, name: str) -> _Dir:
        """The child directory ``name``, created if absent; an existing one gets its parent barrier again."""

        try:
            return self.child(name, create=True)
        except FileExistsError:
            node = self.child(name, create=False)
            _sync(self, f"existing:{node.rel}")
            return node

    def has(self, name: str) -> bool:
        return self.kind(name) != "absent"

    def kind(self, name: str, *, checked: bool = False) -> str:
        """``absent``, ``link``, ``dir``, ``file`` or ``other`` for the entry ``name``, never following a link (the
        chain is revalidated first unless the caller just did, ``checked``)."""

        self.entry(name)
        if not checked:
            self.check_chain()
        try:
            st = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
        except FileNotFoundError:
            return "absent"
        if _is_link(self.path / name, st):
            return "link"
        return "dir" if stat.S_ISDIR(st.st_mode) else "file" if stat.S_ISREG(st.st_mode) else "other"

    def ident_of(self, name: str) -> tuple[int, int]:
        """The identity ``(st_dev, st_ino)`` of the entry ``name`` itself (a link is not followed)."""

        self.entry(name)
        self.check_chain()
        st = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
        return st.st_dev, st.st_ino

    def create_fd(self, name: str) -> int:
        """A new regular file ``name``, created exclusively, never through a link."""

        self.entry(name)
        self.check_chain()
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        return os.open(name, flags, 0o644, dir_fd=self.fd)

    def read_fd(self, name: str) -> int:
        _, rel = self.entry(name)
        self.check_chain()
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=self.fd)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise PullFailure("posthash_mismatch", f"{rel} is not a regular file")
        return fd

    def read_bytes(self, name: str, cap: int = MAX_RECORD_BYTES) -> bytes:
        with os.fdopen(self.read_fd(name), "rb") as handle:
            data = handle.read(cap + 1)
        if len(data) > cap:
            _fail(f"{self.rel}/{name} is larger than {cap} bytes")
        return data

    def names(self) -> list[str]:
        self.check_chain()
        return sorted(os.listdir(self.fd))

    def hash_file(self, name: str) -> dict[str, Any]:
        digest, size = hashlib.sha256(), 0
        with os.fdopen(self.read_fd(name), "rb") as handle:
            while chunk := handle.read(2**20):
                digest.update(chunk)
                size += len(chunk)
        return {"name": name, "bytes": size, "sha256": digest.hexdigest()}

    def hash_ident(self, name: str) -> tuple[str, tuple[int, int]]:
        """The SHA-256 of the regular file ``name`` and the identity of the file actually read (no link followed)."""

        digest = hashlib.sha256()
        with os.fdopen(self.read_fd(name), "rb") as handle:
            st = os.fstat(handle.fileno())
            while chunk := handle.read(2**20):
                digest.update(chunk)
        return digest.hexdigest(), (st.st_dev, st.st_ino)

    def sync_file(self, name: str, why: str) -> None:
        """Reissue both barriers of the existing regular file ``name``: its contents (``fsync`` of a no-follow
        descriptor) and its entry (this directory). A failure refuses with ``durability_error``."""

        fd = self.read_fd(name)
        try:
            os.fsync(fd)
        except OSError as exc:
            raise PullFailure("durability_error", f"{why}: {exc}") from None
        finally:
            os.close(fd)
        _sync(self, why)

    def _discard_owned(self, name: str, ident: tuple[int, int]) -> None:
        """Remove the temporary ``name`` only if it is still the file this call created, in a revalidated folder;
        otherwise keep it and report it in ``leftovers``. Never raises: the original outcome of the caller stands."""

        try:
            self.check_chain()
            st = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
        except FileNotFoundError:
            return
        except (OSError, PullFailure) as exc:
            self.leftovers.append(f"{self.rel}/{name}: kept, its folder could not be revalidated ({exc})")
            return
        if (st.st_dev, st.st_ino) != ident:
            self.leftovers.append(f"{self.rel}/{name}: kept, it is not the temporary this call created")
            return
        try:
            os.unlink(name, dir_fd=self.fd)
        except OSError as exc:
            self.leftovers.append(f"{self.rel}/{name}: kept, it could not be removed ({exc})")

    def _owned_temporary(self, name: str, data: bytes) -> tuple[str, tuple[int, int]]:
        """``tmp-<name>-<hex>``: created exclusively (a pre-existing one is never touched), its identity kept from
        that moment on, then written and synced; removed again if the write fails."""

        tmp = f"tmp-{name}-{secrets.token_hex(4)}"
        fd = self.create_fd(tmp)
        st = os.fstat(fd)
        ident = (st.st_dev, st.st_ino)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            self._discard_owned(tmp, ident)
            raise
        return tmp, ident

    def publish_bytes(self, name: str, data: bytes) -> None:
        """Create ``name`` exclusively with complete, synced bytes: an owned synced temporary hard-linked to ``name``
        (the ``wave_journal.create_exclusive`` method), relative to this directory, then the directory barrier."""

        _, rel = self.entry(name)
        tmp, ident = self._owned_temporary(name, data)
        try:
            self.check_chain()
            os.link(tmp, name, src_dir_fd=self.fd, dst_dir_fd=self.fd, follow_symlinks=False)
        finally:
            self._discard_owned(tmp, ident)
        _sync(self, f"published:{rel}")

    def publish_json(self, name: str, obj: Any) -> None:
        self.publish_bytes(name, (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))

    def replace_file(self, name: str, data: bytes) -> None:
        """Replace ``name`` atomically by complete, synced bytes (an owned temporary renamed over it), then the
        directory barrier. Used only for the synthetic marker."""

        _, rel = self.entry(name)
        tmp, ident = self._owned_temporary(name, data)
        try:
            self.check_chain()
            os.replace(tmp, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
        finally:
            self._discard_owned(tmp, ident)
        _sync(self, f"replaced:{rel}")


def _root_chain(root: Path) -> None:
    try:
        run_root_chain(root)
    except SelectionError as exc:
        raise PullFailure("ancestor_changed", f"run root chain: {exc}") from None


def _barrier(d: _Dir) -> None:
    """One directory durability barrier (module docstring, "Durability"): ``fsync`` of the held descriptor."""

    os.fsync(d.fd)


def _sync(d: _Dir, why: str) -> None:
    try:
        _barrier(d)
    except OSError as exc:
        raise PullFailure("durability_error", f"{why}: {exc}") from None


def _retained_barrier(d: _Dir, why: str) -> str:
    """The barrier for a partial file kept as evidence after a failed stream; never raises (the stream's own failure
    stands) and says honestly whether it was issued."""

    try:
        d.check_chain()
        _sync(d, why)
    except PullFailure as exc:
        return f"not synced: {exc}"
    return "synced"


def _read_back(d: _Dir, name: str, ident: tuple[int, int]) -> dict[str, Any] | str:
    """The size and SHA-256 of the kept file ``name``, read through a no-follow descriptor and bound to the identity
    it was created with (fix-check 2 finding 6); a reason instead when that cannot be done. Never raises."""

    digest, size = hashlib.sha256(), 0
    try:
        with os.fdopen(d.read_fd(name), "rb") as handle:
            st = os.fstat(handle.fileno())
            if (st.st_dev, st.st_ino) != ident:
                return "the file at that name is not the one this pull created"
            while chunk := handle.read(2**20):
                digest.update(chunk)
                size += len(chunk)
    except (OSError, ck.S10Error) as exc:
        return f"{type(exc).__name__}: {exc}"
    return {"bytes": size, "sha256": digest.hexdigest()}


def _device(d: _Dir) -> int:
    return d.ident[0]


def _capacity(d: _Dir) -> tuple[int, int]:
    """``(total, free)`` bytes of the filesystem that holds ``d`` itself (``statvfs`` of its descriptor)."""

    d.check_chain()
    st = os.statvfs(d.fd)
    return st.f_blocks * st.f_frsize, st.f_bavail * st.f_frsize


def _renameat2(src_fd: int, src: str, dst_fd: int, dst: str) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    func = getattr(libc, "renameat2", None)
    if func is None:
        raise OSError(errno.ENOSYS, "renameat2 is not available in this C library")
    func.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    func.restype = ctypes.c_int
    if func(src_fd, os.fsencode(src), dst_fd, os.fsencode(dst), _RENAME_NOREPLACE) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def _rename_noreplace(src: _Dir, name: str, dst: _Dir, new: str) -> None:
    """Move ``src/name`` to ``dst/new`` in one atomic step that fails if ``dst/new`` exists (module docstring)."""

    src.entry(name)
    dst.entry(new)
    src.check_chain()
    dst.check_chain()
    if not sys.platform.startswith("linux"):
        raise OSError(errno.ENOTSUP, "no atomic no-clobber rename on this platform")
    _renameat2(src.fd, name, dst.fd, new)


def _rename_failure(exc: OSError, what: str, fit_id: str | None) -> PullFailure:
    if isinstance(exc, FileExistsError) or exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
        return PullFailure("destination_exists", f"{what}: the destination exists ({exc})", fit_id=fit_id)
    if exc.errno == errno.EXDEV:
        return PullFailure("cross_device", f"{what}: staging and checkpoints/ are on different filesystems ({exc})",
                           fit_id=fit_id)
    return PullFailure("promotion_error", f"{what}: no atomic no-clobber rename here ({exc})", fit_id=fit_id)


def _remove_empty_owned(parent: _Dir, name: str, ident: tuple[int, int]) -> None:
    """Remove ``parent/name`` only if it is an empty directory reached without a link and exactly the directory
    ``ident`` (its recorded identity); raises otherwise (``rmdir`` itself never removes a non-empty directory)."""

    _owned_empty(parent, name, ident)
    os.rmdir(name, dir_fd=parent.fd)
    _sync(parent, f"removed:{parent.rel}/{name}")


def _clear_probe(checkpoints: _Dir, probe: str, pull: _Dir, ident: tuple[int, int], target: str) -> dict[str, Any]:
    """Move the empty probe with exactly the recorded identity ``ident`` out of ``checkpoints/`` into the pull folder
    (identity checked immediately before the move and again after it), else remove it; report the state. An entry
    with another identity is never moved or removed (module docstring, the probe and its concurrent-writer policy)."""

    try:
        _owned_empty(checkpoints, probe, ident)
        _rename_noreplace(checkpoints, probe, pull, target)
    except (OSError, PullFailure) as exc:
        first = f"{type(exc).__name__}: {exc}"
    else:
        try:
            _owned_empty(pull, target, ident)                  # the moved entry is still the owned probe
            _sync(checkpoints, f"probe-cleanup-source:{probe}")
            _sync(pull, f"probe-cleanup-destination:{target}")
        except (OSError, PullFailure) as exc:
            return {"at": f"{pull.rel}/{target}", "state": f"STRANDED (moved out of checkpoints/, then "
                    f"{type(exc).__name__}: {exc}); kept in the pull folder, never removed"}
        return {"at": f"{pull.rel}/{target}", "state": "returned after a failure"}
    try:
        _remove_empty_owned(checkpoints, probe, ident)
    except (OSError, PullFailure) as exc:
        return {"state": f"STRANDED ({first}; {type(exc).__name__}: {exc}); recover_pull clears it"}
    return {"at": None, "state": f"removed after a failure ({first})"}


def _owned_empty(parent: _Dir, name: str, ident: tuple[int, int]) -> None:
    parent.entry(name)
    parent.check_chain()
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent.fd)
    try:
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) != tuple(ident) or os.listdir(fd):
            raise PullFailure("promotion_error", f"{parent.rel}/{name} is not the empty directory this pull owns")
    finally:
        os.close(fd)


# --- the transport ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RemoteEntry:
    """One listed Volume entry: its path from the Volume root, ``kind`` (``file``, ``directory`` or ``other``) and
    its size in bytes."""

    path: str
    kind: str
    size: int


class VolumeTransport(Protocol):
    """The only interface the pull uses: a non-recursive listing and a chunked read of one Volume path."""

    def listdir(self, path: str) -> Sequence[RemoteEntry]: ...

    def read(self, path: str) -> Iterable[bytes]: ...


class ModalVolumeTransport:
    """The Modal SDK behind :class:`VolumeTransport`; built only by :func:`open_modal_transport` after the gate."""

    def __init__(self, volume: Any, *, _token: object = None):
        if _token is not _GATE_TOKEN:
            _fail("a ModalVolumeTransport is built only by open_modal_transport after the pull gate")
        self._volume = volume

    def listdir(self, path: str) -> list[RemoteEntry]:
        return [RemoteEntry(str(e.path), _ENTRY_KINDS.get(int(e.type), "other"), int(e.size))
                for e in self._volume.listdir(path, recursive=False)]

    def read(self, path: str) -> Iterable[bytes]:
        yield from self._volume.read_file(path)


_GATE_TOKEN = object()
_ENTRY_KINDS = {1: "file", 2: "directory"}             # modal.types.FileEntryType FILE, DIRECTORY (1.6.1)


@dataclass(frozen=True)
class PullGate:
    """The explicit gate of a real pull: the approved launch FINAL (its file and SHA-256) and the run id."""

    final_path: str
    final_sha256: str
    run_id: str


@_refusing
def check_gate(gate: Any, run_id: str) -> dict[str, Any]:
    """The gate of a real pull, checked before any SDK import; :class:`S10Hold` while none is approved."""

    if gate is None:
        raise ck.S10Hold([(PENDING_PULL_GATE, (
            "a real checkpoint pull needs the approved launch FINAL and the run id (PullGate); none is given, so the "
            "real run root holds before any write or Modal contact"))])
    if not isinstance(gate, PullGate):
        _fail(f"the gate must be a PullGate, not {type(gate).__name__}")
    path = Path(gate.final_path)
    name = path.name
    if not GATE_FINAL_RE.match(name) or not is_sha256(gate.final_sha256):
        _fail(f"the gate must name a PI FINAL file and its SHA-256, not {name!r}")
    if (name, gate.final_sha256) not in APPROVED_PULL_FINALS:
        raise ck.S10Hold([(PENDING_PULL_GATE, (
            f"{name} is not an approved launch FINAL in APPROVED_PULL_FINALS (empty until a reviewed change adds the "
            "approved one); the real run root holds before any write or Modal contact"))])
    if gate.run_id != run_id:
        _fail(f"the gate approves run {gate.run_id!r}, not {run_id!r}")
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_GATE_BYTES:
        _fail(f"the gate FINAL {path} is not a regular file of at most {MAX_GATE_BYTES} bytes")
    data = path.read_bytes()
    if sha256_bytes(data) != gate.final_sha256:
        _fail(f"the gate FINAL {name} does not hash to its approved SHA-256")
    if run_id.encode("utf-8") not in data:
        _fail(f"the gate FINAL {name} does not name the run id {run_id!r}")
    return {"final": name, "final_sha256": gate.final_sha256, "run_id": run_id}


def open_modal_transport(cloud: Mapping[str, Any], gate: Any, run_id: str) -> ModalVolumeTransport:
    """The one place that imports ``modal``: it runs :func:`check_gate` on the real :class:`PullGate` and run id
    itself, immediately before the import, and accepts nothing else as authorization; then the existing runs Volume
    (never created)."""

    check_gate(gate, run_id)
    try:
        import modal
    except ImportError as exc:
        raise ck.S10Error(f"the Modal client is not available ({exc}); nothing was written") from None
    volume = modal.Volume.from_name(str(cloud["modal"]["volumes"]["runs"]),
                                    environment_name=str(cloud["modal"]["environment"]), create_if_missing=False)
    return ModalVolumeTransport(volume, _token=_GATE_TOKEN)


# --- the manifest from the collected wave results -----------------------------------------------------------------

def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate JSON keys {sorted({k for k in keys if keys.count(k) > 1})}")
    return dict(pairs)


def _strict_json(data: bytes) -> Any:
    return json.loads(data.decode("utf-8"), object_pairs_hook=_no_duplicates)


def _weights_digest(rec: Mapping[str, Any]) -> str | None:
    outputs, metrics = rec.get("outputs"), rec.get("metrics")
    best = metrics.get("best") if isinstance(metrics, Mapping) else None
    digest = outputs.get("selected_weights") if isinstance(outputs, Mapping) else None
    if not is_sha256(digest) or not isinstance(best, Mapping) or best.get("sha256") != digest \
            or metrics.get("selected_weights_file") != BEST_WEIGHTS:
        return None
    return digest


@_refusing
def expected_fits(results: Iterable[str | os.PathLike[str]], run_id: str, *, synthetic: bool) -> dict[str, Any]:
    """The pull manifest: every completed fit of ``run_id`` in the closed wave results, with the weights SHA-256 and
    the canonical SHA-256 of its collected record. Detector and W2b fits hold (module docstring)."""

    fits: dict[str, Any] = {}
    paths = list(results)
    if not paths:
        _fail("at least one closed wave results file is required")
    for raw in paths:
        path = Path(raw)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_RESULTS_BYTES:
            _fail(f"{path} is not a regular wave results file of at most {MAX_RESULTS_BYTES} bytes")
        data = path.read_bytes()
        doc = _strict_json(data)
        if not isinstance(doc, dict) or doc.get("schema") != RESULTS_SCHEMA or doc.get("final") is not True \
                or doc.get("run_id") != run_id or not isinstance(doc.get("status"), dict) \
                or not isinstance(doc.get("results"), list):
            _fail(f"{path} is not a final {RESULTS_SCHEMA} of run {run_id!r}")
        completed = sorted(f for f, s in doc["status"].items() if s == "completed")
        by_fit: dict[str, Any] = {}
        for rec in doc["results"]:
            fid = rec.get("fit_id") if isinstance(rec, dict) else None
            if not isinstance(fid, str) or fid in by_fit:
                _fail(f"{path}: every result needs its own fit_id")
            by_fit[fid] = rec
        if sorted(by_fit) != completed:
            _fail(f"{path}: the results {sorted(by_fit)} are not exactly the completed fits {completed}")
        for fid in completed:
            rec = by_fit[fid]
            if not ck.FIT_ID_RE.match(fid):
                _fail(f"{path}: {fid!r} is not a safe fit id")
            if ck.DETECTOR_RE.match(fid) or rec.get("stage") == "S09":
                raise ck.S10Hold([(ck.PENDING_S10_DETECTOR, (
                    f"{fid}: the S09 detector's local folder and sidecar are draft R8 and P3; it is not pulled"))])
            if ck.W2B_RE.match(fid):
                raise ck.S10Hold([(ck.PENDING_W2B_SUPPLEMENTARY_MARKER, (
                    f"{fid}: a W2b fit enters checkpoints/ only once its deferral branch is built"))])
            if rec.get("schema") != FIT_RECORD_SCHEMA or rec.get("run_id") != run_id \
                    or rec.get("status") != "completed" or not rec.get("finished_utc"):
                _fail(f"{path}: {fid} is not a completed {FIT_RECORD_SCHEMA} record of run {run_id!r}")
            if (SYNTHETIC_FIT in rec) is not synthetic:
                _fail(f"{path}: {fid} is a {'synthetic' if SYNTHETIC_FIT in rec else 'real'} fit, but the run root "
                      f"is {'synthetic' if synthetic else 'real'}")
            digest = _weights_digest(rec)
            if digest is None:
                _fail(f"{path}: {fid} has no single weights SHA-256 across outputs and metrics.best")
            if fid in fits:
                _fail(f"{fid} is completed in more than one wave results file")
            fits[fid] = {"weights_sha256": digest, "record_sha256": sha256_json(rec),
                         "wave_id": doc.get("wave_id"), "results_sha256": sha256_bytes(data)}
    if not fits:
        _fail(f"the wave results hold no completed fit of run {run_id!r}")
    return dict(sorted(fits.items()))


# --- the pull ------------------------------------------------------------------------------------------------------

def _has_rel(root_dir: _Dir, rel: str) -> bool:
    """Whether the run-root-relative ``rel`` names an entry, walked under held no-follow descriptors (a linked or
    non-directory ancestor refuses)."""

    *parents, leaf = rel.split("/")
    node = root_dir
    for part in parents:
        if node.kind(part) == "absent":
            return False
        node = node.child(part, create=False)
    return node.has(leaf)


def _pull_folders(root_dir: _Dir) -> list[_Dir]:
    """Every pull folder under ``s10/pull``, reached only through held no-follow descriptors (fix-check 2 finding 5):
    a linked ``s10`` or ``s10/pull`` refuses before it is listed; a linked or non-directory entry is never opened."""

    first, second = PULL_DIR.split("/")
    if root_dir.kind(first) == "absent":
        return []
    s10 = root_dir.child(first, create=False)
    if s10.kind(second) == "absent":
        return []
    base = s10.child(second, create=False)
    return [base.child(name, create=False) for name in base.names() if base.kind(name, checked=True) == "dir"]


def _is_open(folder: _Dir) -> bool:
    """A pull attempt that left its intent (or the owned temporary of it) but no outcome."""

    names = folder.names()
    return "outcome.json" not in names and ("intent.json" in names
                                            or any(n.startswith("tmp-intent.json-") for n in names))


def _finalizable(outcome: Any) -> bool:
    """A synthetic pull outcome that promoted fits: completed, or failed after a promotion (or recovered)."""

    return isinstance(outcome, dict) and outcome.get("synthetic") is True \
        and outcome.get("status") in ("completed", "failed") and bool(outcome.get("promoted"))


def _promotion_barriers(root_dir: _Dir, pull: _Dir, fit_ids: Sequence[str]) -> None:
    """Reissue the barriers of promotions an earlier attempt may have lost (fix-check 2 finding 3): every promoted fit
    folder, ``checkpoints/`` (the destination entries) and the pull's staging folder (the source entries)."""

    if not fit_ids:
        return
    checkpoints = root_dir.child("checkpoints", create=False)
    for fid in fit_ids:
        node = checkpoints.child(fid, create=False)
        _sync(node, f"existing:{node.rel}")
    _sync(checkpoints, f"existing:{checkpoints.rel}")
    if pull.kind("staging") == "dir":
        staging = pull.child("staging", create=False)
        _sync(staging, f"existing:{staging.rel}")


def _finalized_barriers(root_dir: _Dir, pull: _Dir, fit_ids: Sequence[str]) -> None:
    """Every barrier an existing receipt rests on, reissued before it is accepted (fix-check 2 finding 3): the
    promotions, the marker (file and entry) and the receipt (file and entry)."""

    _promotion_barriers(root_dir, pull, fit_ids)
    root_dir.sync_file(synthetic.MARKER, f"existing:{synthetic.MARKER}")
    pull.sync_file(FINALIZED, f"existing:{pull.rel}/{FINALIZED}")


def _pending(root_dir: _Dir, folder: _Dir) -> str | None:
    """What a synthetic pull folder still needs before another pull: ``recover_pull`` for an interrupted synthetic
    attempt, ``finalize_synthetic_pull`` for one that promoted fits, also when its receipt exists but the receipt's
    barriers cannot be reissued now; ``None`` when nothing. Every record is read through a no-follow descriptor."""

    names = folder.names()
    if "outcome.json" in names:
        outcome = _strict_json(folder.read_bytes("outcome.json"))
        if FINALIZED not in names:
            return "finalize_synthetic_pull" if _finalizable(outcome) else None
        try:
            done = _strict_json(folder.read_bytes(FINALIZED))
            fits = done.get("fit_ids") if isinstance(done, dict) else None
            if not (isinstance(fits, list) and all(isinstance(f, str) for f in fits)):
                return "finalize_synthetic_pull"
            _finalized_barriers(root_dir, folder, fits)
        except PullFailure:
            return "finalize_synthetic_pull"                   # a barrier could not pass: still pending
        return None
    if "intent.json" in names:
        doc = _strict_json(folder.read_bytes("intent.json"))
        return "recover_pull" if isinstance(doc, dict) and doc.get("synthetic") is True else None
    return None


def _listing(transport: Any, run_id: str, fid: str) -> list[dict[str, Any]]:
    prefix = f"{run_id}/{fid}"
    try:
        entries = list(transport.listdir(prefix))
    except Exception as exc:  # noqa: BLE001 -- any transport error is a refusal before any write
        raise PullFailure("listing_error", f"{prefix}: {type(exc).__name__}: {exc}", fit_id=fid) from None
    seen: dict[str, dict[str, Any]] = {}
    for e in entries:
        path = str(getattr(e, "path", ""))
        name = path.removeprefix("/")
        if not name.startswith(prefix + "/") or "/" in name[len(prefix) + 1:]:
            raise PullFailure("listing_path", f"{path!r} is not a direct entry of {prefix}/", fit_id=fid)
        name = name[len(prefix) + 1:]
        if name not in FIT_FILES:
            raise PullFailure("listing_extra", f"{prefix}/{name} is not one of {list(FIT_FILES)}", fit_id=fid,
                              name=name)
        if name in seen:
            raise PullFailure("listing_extra", f"{prefix}/{name} is listed twice", fit_id=fid, name=name)
        size = getattr(e, "size", None)
        if getattr(e, "kind", None) != "file" or type(size) is not int or size < 0:
            raise PullFailure("listing_not_file", f"{prefix}/{name} is not a regular file with a size", fit_id=fid,
                              name=name)
        if size > MAX_FILE_BYTES[name]:
            raise PullFailure("oversize", f"{prefix}/{name} lists {size} bytes, over the cap {MAX_FILE_BYTES[name]}",
                              fit_id=fid, name=name)
        seen[name] = {"name": name, "volume_path": f"{prefix}/{name}", "bytes": size}
    missing = [n for n in FIT_FILES if n not in seen]
    if missing:
        raise PullFailure("listing_missing", f"{prefix}/ lacks {missing}", fit_id=fid, name=missing[0])
    return [seen[n] for n in FIT_FILES]


def _receive(transport: Any, entry: Mapping[str, Any], stage: _Dir, fid: str,
             received: list[dict[str, Any]]) -> tuple[str, bytes]:
    """Stream one listed file into ``stage/<name>`` (exclusive, no link followed). The chain is revalidated before
    every received chunk is written and after the stream ends. Each piece goes to the descriptor through ``os.write``
    (no user-space buffer), so the count and SHA-256 are exactly the bytes the successful writes accepted; a failure
    records the bytes actually retained, read back through the file's own identity (module docstring, "Writes and
    failure records"), any local error separately, and keeps the original transfer failure. The fit folder's barrier
    is issued on every exit that keeps the file. Returns the SHA-256 and, for the sidecar and the record, the bytes."""

    name, limit = entry["name"], entry["bytes"]
    fd = stage.create_fd(name)
    created = os.fstat(fd)
    ident = (created.st_dev, created.st_ino)
    digest, count, kept = hashlib.sha256(), 0, bytearray()
    row = {"fit_id": fid, "name": name, "bytes": 0, "sha256": digest.hexdigest(), "complete": False,
           "barrier": "pending"}
    received.append(row)
    local: list[str] = []
    failure: PullFailure | None = None
    try:
        try:
            for chunk in transport.read(entry["volume_path"]):
                stage.check_chain()                        # a blocking transport boundary: revalidate, then write
                if not isinstance(chunk, bytes | bytearray):
                    raise PullFailure("transport_error", f"{entry['volume_path']}: a chunk is not bytes",
                                      fit_id=fid, name=name)
                view = memoryview(bytes(chunk[:limit - count + 1]))
                while view:
                    try:
                        written = os.write(fd, view)
                    except OSError as exc:
                        local.append(f"write: {type(exc).__name__}: {exc}")
                        raise PullFailure("durability_error", f"{fid}/{name}: the local write failed ({exc})",
                                          fit_id=fid, name=name) from None
                    if written <= 0:
                        local.append("write: no byte was written")
                        raise PullFailure("durability_error", f"{fid}/{name}: the local write wrote nothing",
                                          fit_id=fid, name=name)
                    digest.update(view[:written])
                    count += written
                    if name != BEST_WEIGHTS:
                        kept += view[:written]
                    view = view[written:]
                if count > limit:
                    raise PullFailure("oversize", f"{entry['volume_path']} sent more than its listed {limit} bytes",
                                      fit_id=fid, name=name)
        except PullFailure as exc:
            failure = exc
        except Exception as exc:  # noqa: BLE001 -- any transport error is a recorded refusal
            failure = PullFailure("transport_error", f"{entry['volume_path']}: {type(exc).__name__}: {exc}",
                                  fit_id=fid, name=name)
        try:
            os.fsync(fd)
        except OSError as exc:
            local.append(f"fsync: {type(exc).__name__}: {exc}")
            failure = failure or PullFailure("durability_error", f"{fid}/{name}: the local sync failed ({exc})",
                                             fit_id=fid, name=name)
    finally:
        try:
            os.close(fd)
        except OSError as exc:
            local.append(f"close: {type(exc).__name__}: {exc}")
            failure = failure or PullFailure("durability_error", f"{fid}/{name}: the local close failed ({exc})",
                                             fit_id=fid, name=name)
    if failure is not None:
        row["accepted"] = {"bytes": count, "sha256": digest.hexdigest()}
        retained = _read_back(stage, name, ident)
        if isinstance(retained, dict):
            row.update(bytes=retained["bytes"], sha256=retained["sha256"],
                       retained="read back through its own descriptor")
        else:
            row.update(bytes=None, sha256=None, retained=f"unverified: {retained}")
        if local:
            row["local_error"] = "; ".join(local)
        row["barrier"] = _retained_barrier(stage, f"retained:{fid}/{name}")
        raise failure
    row.update(bytes=count, sha256=digest.hexdigest())
    stage.check_chain()
    _sync(stage, f"staged:{fid}/{name}")
    row["barrier"] = "synced"
    if count != limit:
        raise PullFailure("partial_transfer", f"{entry['volume_path']}: received {count} of {limit} bytes",
                          fit_id=fid, name=name)
    row["complete"] = True
    return digest.hexdigest(), bytes(kept)


def _verify_fit(fid: str, run_id: str, want: Mapping[str, Any], digests: Mapping[str, str],
                kept: Mapping[str, bytes]) -> None:
    if digests[BEST_WEIGHTS] != want["weights_sha256"]:
        raise PullFailure("hash_mismatch", f"{fid}/{BEST_WEIGHTS} is not the collected weights", fit_id=fid,
                          name=BEST_WEIGHTS)
    if kept[SIDECAR] != f"{want['weights_sha256']}  {BEST_WEIGHTS}\n".encode("ascii"):
        raise PullFailure("sidecar_mismatch", f"{fid}/{SIDECAR} is not the sidecar of the collected weights",
                          fit_id=fid, name=SIDECAR)
    try:
        rec = _strict_json(kept[FIT_RECORD])
    except (UnicodeDecodeError, ValueError):
        rec = None
    if not isinstance(rec, dict) or rec.get("fit_id") != fid or rec.get("run_id") != run_id \
            or sha256_json(rec) != want["record_sha256"]:
        raise PullFailure("record_mismatch", f"{fid}/{FIT_RECORD} is not the collected fit record", fit_id=fid,
                          name=FIT_RECORD)


def _preflight(root_dir: _Dir, pull: _Dir, staging: _Dir, checkpoints: _Dir, pull_id: str, listed: int,
               record: dict[str, Any]) -> None:
    """Same filesystem and atomic no-clobber rename into ``checkpoints/`` (the probe, tracked at every transition
    and cleared on a handled failure), then the staging filesystem's free space; all before any payload is read."""

    record["devices"] = {"staging": _device(staging), "checkpoints": _device(checkpoints)}
    if record["devices"]["staging"] != record["devices"]["checkpoints"]:
        raise PullFailure("cross_device", f"staging and checkpoints/ are on different devices {record['devices']}")
    probe = f"s10-pull-probe-{pull_id}"                   # NAME_RE-safe; a fit id starts with "S<2 digits>-"
    node = staging.child("probe", create=True)
    state: dict[str, Any] = {"name": probe, "ident": list(node.ident), "at": f"{staging.rel}/probe",
                             "state": "created in staging"}
    record["probe"] = state
    pull.publish_json(PROBE_RECORD, {"schema": PROBE_SCHEMA, "pull_id": pull_id, "name": probe,
                                     "ident": list(node.ident), "utc": utc_now()})
    state["ownership"] = f"{pull.rel}/{PROBE_RECORD}"           # durable before the name is exposed (finding 4)
    try:
        try:
            _rename_noreplace(staging, "probe", checkpoints, probe)
        except OSError as exc:
            raise _rename_failure(exc, "the rename probe into checkpoints/", None) from None
        state.update(at=f"{checkpoints.rel}/{probe}", state="in checkpoints/")
        _sync(staging, "probe-source")
        _sync(checkpoints, "probe-destination")
        try:
            _rename_noreplace(checkpoints, probe, pull, "probe")
        except OSError as exc:
            raise _rename_failure(exc, "the rename probe back out of checkpoints/", None) from None
        state.update(at=f"{pull.rel}/probe", state="returned")
        _sync(checkpoints, "probe-back-source")
        _sync(pull, "probe-back-destination")
    except PullFailure:
        if state["at"] == f"{checkpoints.rel}/{probe}":
            state.update(_clear_probe(checkpoints, probe, pull, node.ident, "probe"))
        raise
    total, free = _capacity(staging)
    record["capacity"] = {"path": staging.rel, "total": total, "free": free, "listed": listed,
                          "required": listed + FREE_MARGIN_BYTES, "root": root_dir.rel}
    if free < listed + FREE_MARGIN_BYTES:
        raise PullFailure("insufficient_space", f"{free} bytes free on the staging filesystem ({staging.rel}), need "
                          f"{listed} + {FREE_MARGIN_BYTES}")


def _handover(synthetic_mode: bool, pull_id: str, ids: Sequence[str], holds: Sequence[str]) -> dict[str, Any]:
    if synthetic_mode:
        return {"next": [(f"finalize_synthetic_pull(run_root, {pull_id!r}, cells=<the fixture cells these fits "
                          "complete>, seeds=<their seeds>)"),
                         f"stageio.checkpoints.confirm_local_pull(run_root, {list(ids)!r}, synthetic=True)",
                         ("S10 checkpoint-pull --step verify, then xhw, then freeze (synthetic: --xhw-settings, "
                          "--xhw-evidence)")],
                "synthetic_lifecycle": PENDING_SYNTHETIC_FINALIZATION, "real_run_holds": []}
    return {"next": [f"stageio.checkpoints.confirm_local_pull(run_root, {list(ids)!r}, synthetic=False)",
                     "S10 checkpoint-pull --step verify, then xhw, then freeze (each holds on a real run root)"],
            "synthetic_lifecycle": None, "real_run_holds": list(holds)}


@_refusing
def pull_checkpoints(run_root: str | os.PathLike[str], run_id: str, results: Iterable[str | os.PathLike[str]], *,
                     transport: Any = None, gate: PullGate | None = None,
                     fit_ids: Iterable[str] | None = None) -> dict[str, Any]:
    """Pull, verify and promote the completed fits of ``run_id`` (module docstring); returns the outcome document."""

    if not (isinstance(run_id, str) and RUN_ID_RE.match(run_id)):
        _fail(f"run_id must be a simple identifier, not {run_id!r}")
    _require_fd()                                              # before any transport read or write
    root = Path(run_root)
    root_dir = _Dir.open_root(root)                            # every run-root read below is relative to it
    try:
        return _pull(root, root_dir, run_id, results, transport, gate, fit_ids)
    finally:
        root_dir.close_all()


def _pull(root: Path, root_dir: _Dir, run_id: str, results: Iterable[str | os.PathLike[str]], transport: Any,
          gate: PullGate | None, fit_ids: Iterable[str] | None) -> dict[str, Any]:
    synthetic_env = os.environ.get(synthetic.ENV) == "1"
    snapshot = _contained_fixtures(root_dir) if synthetic_env else None
    folders = _pull_folders(root_dir)                          # discovery under held descriptors (finding 5)
    if synthetic_env:
        pending = sorted(f"{d.path.name} ({need})" for d in folders if (need := _pending(root_dir, d)) is not None)
        if pending:
            _fail(f"synthetic pulls {pending} are {PENDING_SYNTHETIC_FINALIZATION}: run recover_pull for an "
                  "interrupted one and finalize_synthetic_pull for one that promoted fits, before another pull or "
                  "any S10 step (module docstring, synthetic lifecycle)")
    synthetic_mode = ck.run_mode(root)                         # the chain check, then the root's own mode
    if snapshot is not None and _contained_fixtures(root_dir) != snapshot:
        _fail("a fixture file changed its bytes or identity while the run root's mode was checked; nothing written")
    for frozen in (gating.FROZEN_ENCODERS, INVENTORY):
        if _has_rel(root_dir, frozen):
            _fail(f"{frozen} exists: Freeze 2 has started, so nothing more is pulled into this run root")
    manifest = expected_fits(results, run_id, synthetic=synthetic_mode)
    ids = sorted(manifest) if fit_ids is None else list(fit_ids)
    if not ids or len(set(ids)) != len(ids) or any(f not in manifest for f in ids) or len(ids) > MAX_FITS:
        _fail(f"fit_ids must be distinct completed fits of the run (at most {MAX_FITS}), not {ids!r}")
    ids = sorted(ids)
    present = root_dir.kind("checkpoints")
    if present not in ("absent", "dir"):
        _fail("checkpoints/ is not a directory")
    if present == "dir":
        existing = root_dir.child("checkpoints", create=False)
        taken = [f for f in ids if existing.has(f)]
        if taken:
            _fail(f"checkpoints/{taken} already exist: a pull never overwrites")
    holds: list[str] = []
    if synthetic_mode:
        if gate is not None:
            _fail("a synthetic run root takes no pull gate")
        if transport is None or isinstance(transport, ModalVolumeTransport):
            _fail("a synthetic run root is pulled only through an injected fake transport, never Modal")
        gate_record: dict[str, Any] = {"mode": "synthetic"}
    else:
        gate_record = check_gate(gate, run_id)                 # S10Hold before any write or import
        if transport is not None:
            _fail("a real pull uses only the Modal transport that open_modal_transport builds")
        from cxr_audit.config import load_v4

        cloud = load_v4("cloud")
        holds = [code for code, _ in ck.real_run_holds(ck.load_tolerance_overlay())]
        transport = open_modal_transport(cloud, gate, run_id)  # checks the gate itself again, then imports modal
    listing = {fid: _listing(transport, run_id, fid) for fid in ids}       # read-only; nothing written yet
    listed = sum(e["bytes"] for files in listing.values() for e in files)
    pull_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(4)}"
    earlier_open = sorted(d.path.name for d in folders if _is_open(d))
    s10 = root_dir.ensure(PULL_DIR.split("/")[0])
    pull = s10.ensure(PULL_DIR.split("/")[1]).child(pull_id, create=True)
    intent = {"schema": INTENT_SCHEMA, "pull_id": pull_id, "run_id": run_id, "synthetic": synthetic_mode,
              "fit_ids": ids, "manifest": {f: manifest[f] for f in ids}, "listing": listing,
              "listed_bytes": listed, "gate": gate_record,
              "caps": {"max_file_bytes": MAX_FILE_BYTES, "max_fits": MAX_FITS,
                       "free_margin_bytes": FREE_MARGIN_BYTES},
              "containment": "descriptor-relative, O_NOFOLLOW",
              "earlier_open_pulls": earlier_open, "utc": utc_now()}
    pull.publish_json("intent.json", intent)
    return _transfer(transport, root_dir, pull, pull_id, run_id, ids, manifest, listing, listed, synthetic_mode,
                     holds)


def _transfer(transport: Any, root_dir: _Dir, pull: _Dir, pull_id: str, run_id: str, ids: Sequence[str],
              manifest: Mapping[str, Any], listing: Mapping[str, Any], listed: int, synthetic_mode: bool,
              holds: Sequence[str]) -> dict[str, Any]:
    received: list[dict[str, Any]] = []
    promoted: list[str] = []
    preflight: dict[str, Any] = {}
    staged: dict[str, dict[str, Any]] = {}
    try:
        staging = pull.child("staging", create=True)
        checkpoints = root_dir.ensure("checkpoints")
        _preflight(root_dir, pull, staging, checkpoints, pull_id, listed, preflight)
        for fid in ids:
            stage_dir = staging.child(fid, create=True)
            digests, kept = {}, {}
            for entry in listing[fid]:
                digests[entry["name"]], kept[entry["name"]] = _receive(transport, entry, stage_dir, fid, received)
            _verify_fit(fid, run_id, manifest[fid], digests, kept)
            staged[fid] = {"files": [{"name": e["name"], "bytes": e["bytes"], "sha256": digests[e["name"]]}
                                     for e in listing[fid]]}
        for fid in ids:
            try:
                _rename_noreplace(staging, fid, checkpoints, fid)
            except OSError as exc:
                raise _rename_failure(exc, f"checkpoints/{fid}", fid) from None
            promoted.append(fid)
            _sync(staging, f"promoted-source:{fid}")
            _sync(checkpoints, f"promoted-destination:{fid}")
        for fid in ids:                                        # the promoted bytes, read back
            dest = checkpoints.child(fid, create=False)
            if dest.names() != sorted(FIT_FILES) or [dest.hash_file(n) for n in FIT_FILES] != staged[fid]["files"]:
                raise PullFailure("posthash_mismatch", f"checkpoints/{fid} differs from the verified staging",
                                  fit_id=fid)
    except Exception as exc:
        failure = exc if isinstance(exc, PullFailure) else PullFailure(
            "unexpected_error", f"{type(exc).__name__}: {exc}")
        try:
            pull.check_chain()
        except PullFailure as changed:
            raise PullFailure("ancestor_changed", f"{failure}; the pull folder itself changed ({changed}), so no "
                              "outcome was written through it") from exc
        pull.publish_json("outcome.json", {
            "schema": OUTCOME_SCHEMA, "pull_id": pull_id, "run_id": run_id, "status": "failed",
            "synthetic": synthetic_mode,
            "failure": {"code": failure.code, "fit_id": failure.fit_id, "name": failure.name,
                        "message": str(failure)},
            "preflight": preflight, "received": received, "promoted": promoted,
            "partial_evidence": f"{pull.rel}/staging", "leftovers": list(root_dir.leftovers), "utc": utc_now()})
        if failure is exc:
            raise
        raise failure from exc
    outcome = {"schema": OUTCOME_SCHEMA, "pull_id": pull_id, "run_id": run_id, "status": "completed",
               "synthetic": synthetic_mode, "fits": staged, "promoted": promoted, "received": received,
               "preflight": preflight, "handover": _handover(synthetic_mode, pull_id, ids, holds),
               "leftovers": list(root_dir.leftovers), "deletes": "nothing", "utc": utc_now()}
    pull.publish_json("outcome.json", outcome)
    return outcome


# --- recovery of an interrupted pull or a stranded probe ---------------------------------------------------------

def _pull_dir(root_dir: _Dir, pull_id: str) -> _Dir:
    if not (isinstance(pull_id, str) and PULL_ID_RE.match(pull_id)):
        _fail(f"{pull_id!r} is not a pull id")
    first, second = PULL_DIR.split("/")
    return root_dir.child(first, create=False).child(second, create=False).child(pull_id, create=False)


def _verify_promoted(checkpoints: _Dir, fid: str, run_id: str, want: Mapping[str, Any],
                     listed: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """A promoted fit folder checked byte for byte against the pull's intent (sizes, weights, sidecar, record)."""

    dest = checkpoints.child(fid, create=False)
    if dest.names() != sorted(FIT_FILES):
        raise PullFailure("posthash_mismatch", f"checkpoints/{fid} does not hold exactly {sorted(FIT_FILES)}",
                          fit_id=fid)
    files = [dest.hash_file(n) for n in FIT_FILES]
    if [f["bytes"] for f in files] != [e["bytes"] for e in listed]:
        raise PullFailure("posthash_mismatch", f"checkpoints/{fid}: the sizes differ from the listing", fit_id=fid)
    _verify_fit(fid, run_id, want, {f["name"]: f["sha256"] for f in files},
                {n: dest.read_bytes(n) for n in (SIDECAR, FIT_RECORD)})
    return files


def _probe_owner(pull: _Dir, names: Sequence[str], outcome: Any, pull_id: str, probe: str) -> tuple[int, int] | str:
    """The probe identity this pull published durably before exposing the probe's name (``probe.json``, fix-check 2
    finding 4), cross-checked with the outcome's when one exists; the reason instead when there is no such proof."""

    if PROBE_RECORD not in names:
        return f"no {PROBE_RECORD}: this pull never recorded a probe of its own before that name was exposed"
    doc = _strict_json(pull.read_bytes(PROBE_RECORD))
    ident = doc.get("ident") if isinstance(doc, dict) else None
    if not isinstance(doc, dict) or doc.get("schema") != PROBE_SCHEMA or doc.get("pull_id") != pull_id \
            or doc.get("name") != probe or not isinstance(ident, list) or len(ident) != 2 \
            or not all(type(x) is int for x in ident):
        return f"{PROBE_RECORD} is not this pull's probe record"
    preflight = outcome.get("preflight") if isinstance(outcome, dict) else None
    recorded = preflight.get("probe") if isinstance(preflight, dict) else None
    if isinstance(recorded, dict) and recorded.get("ident") != ident:
        return f"{PROBE_RECORD} and outcome.json record different probe identities"
    return ident[0], ident[1]


@_refusing
def recover_pull(run_root: str | os.PathLike[str], pull_id: str) -> dict[str, Any]:
    """The supported recovery of one pull (module docstring): an interrupted pull (intent, no outcome) gets its failed
    outcome (code ``interrupted``) listing exactly the fits it promoted, each verified against its intent, after the
    barriers of those promotions are reissued; a probe stranded in ``checkpoints/`` is moved back into the pull folder
    or removed, only if it is the empty directory whose identity this pull recorded in ``probe.json`` before exposing
    it. Writes a recovery record when it changed anything; refuses, writing nothing, when a promoted fit fails; an
    entry of the probe's name without that proof is left untouched, and recovery refuses after recording the hold."""

    _require_fd()
    root_dir = _Dir.open_root(Path(run_root))
    try:
        pull = _pull_dir(root_dir, pull_id)
        names = pull.names()
        intent = _strict_json(pull.read_bytes("intent.json"))
        if not isinstance(intent, dict) or intent.get("schema") != INTENT_SCHEMA or intent.get("pull_id") != pull_id:
            _fail(f"{pull.rel}/intent.json is not the intent of pull {pull_id}")
        outcome = _strict_json(pull.read_bytes("outcome.json")) if "outcome.json" in names else None
        actions: list[str] = []
        checkpoints = root_dir.child("checkpoints", create=False) if root_dir.has("checkpoints") else None
        promoted: list[str] = []
        rows: list[dict[str, Any]] = []
        if outcome is None and checkpoints is not None:
            for fid in intent["fit_ids"]:
                if checkpoints.has(fid):
                    files = _verify_promoted(checkpoints, fid, intent["run_id"], intent["manifest"][fid],
                                             intent["listing"][fid])
                    promoted.append(fid)
                    rows += [{"fit_id": fid, **f, "complete": True, "barrier": "recovered"} for f in files]
            _promotion_barriers(root_dir, pull, promoted)          # before the recovered outcome (finding 3)
        probe = f"s10-pull-probe-{pull_id}"
        if checkpoints is not None and checkpoints.has(probe):
            owner = _probe_owner(pull, names, outcome, pull_id, probe)
            if isinstance(owner, tuple) and checkpoints.ident_of(probe) != owner:
                owner = f"checkpoints/{probe} is not the directory {PROBE_RECORD} records (another identity)"
            if isinstance(owner, str):
                hold = f"probe {probe}: HOLD ({owner}); the entry is left untouched in checkpoints/ for the PI"
                pull.publish_json(f"recovery-{secrets.token_hex(4)}.json", {
                    "schema": RECOVERY_SCHEMA, "pull_id": pull_id, "actions": actions, "hold": hold,
                    "promoted": promoted, "utc": utc_now()})
                raise PullFailure("promotion_error", hold)
            target = "probe" if not pull.has("probe") else "probe-recovered"
            state = _clear_probe(checkpoints, probe, pull, owner, target)
            if str(state["state"]).startswith("STRANDED"):
                raise PullFailure("promotion_error", f"checkpoints/{probe}: {state['state']}")
            actions.append(f"probe {probe}: {state['state']}")
        if outcome is None:
            pull.publish_json("outcome.json", {
                "schema": OUTCOME_SCHEMA, "pull_id": pull_id, "run_id": intent["run_id"], "status": "failed",
                "synthetic": intent["synthetic"],
                "failure": {"code": "interrupted", "fit_id": None, "name": None,
                            "message": "interrupted: the pull stopped without an outcome; recovered by recover_pull"},
                "preflight": {}, "received": rows, "promoted": promoted,
                "partial_evidence": f"{pull.rel}/staging", "leftovers": list(root_dir.leftovers),
                "recovered": True, "utc": utc_now()})
            actions.append(f"outcome.json written: interrupted, promoted {promoted}")
        record = {"schema": RECOVERY_SCHEMA, "pull_id": pull_id, "actions": actions, "promoted": promoted,
                  "utc": utc_now()}
        if actions:
            pull.publish_json(f"recovery-{secrets.token_hex(4)}.json", record)
        return record
    finally:
        root_dir.close_all()


# --- the synthetic lifecycle (module docstring, "Hand-over and the synthetic lifecycle") -------------------------

def _contained_fixtures(root_dir: _Dir) -> dict[str, tuple[str, tuple[int, int]]]:
    """Every file a pre-Freeze-2 synthetic marker binds (``synthetic.FIXTURE_GLOBS`` and the fixture markers), found
    and hashed only under held no-follow directory descriptors (fix-check 2 finding 5): a link anywhere on these trees
    refuses before anything behind it is opened. ``{rel: (sha256, (st_dev, st_ino))}``, so two equal snapshots
    around a step prove that no bound file changed its bytes or identity in between."""

    if tuple(synthetic.FIXTURE_GLOBS) != FIXTURE_GLOBS_WALKED:
        _fail(f"synthetic.FIXTURE_GLOBS {synthetic.FIXTURE_GLOBS} is not the set this walk follows")
    found: dict[str, tuple[str, tuple[int, int]]] = {}

    def kind(d: _Dir, name: str, *, checked: bool = False) -> str:
        found_kind = d.kind(name, checked=checked)
        if found_kind == "link":
            raise PullFailure("ancestor_changed", f"{d.entry(name)[1]} is a link; a fixture path is never followed")
        return found_kind

    def take(d: _Dir, name: str) -> None:
        found[d.entry(name)[1]] = d.hash_ident(name)

    def canvases(d: _Dir) -> None:                         # canvases/**/identity.json, canvases/**/manifest.json
        for name in d.names():
            found_kind = kind(d, name, checked=True)
            if found_kind == "dir":
                canvases(d.child(name, create=False))
            elif found_kind == "file" and name in ("identity.json", "manifest.json"):
                take(d, name)

    if kind(root_dir, "contracts") == "dir":
        contracts = root_dir.child("contracts", create=False)
        for name in contracts.names():
            if fnmatch.fnmatchcase(name, "*.manifest.json") and kind(contracts, name, checked=True) == "file":
                take(contracts, name)
    if kind(root_dir, "canvases") == "dir":
        canvases(root_dir.child("canvases", create=False))
    if kind(root_dir, "checkpoints") == "dir":
        checkpoints = root_dir.child("checkpoints", create=False)
        for name in checkpoints.names():
            if kind(checkpoints, name, checked=True) == "dir":
                fit = checkpoints.child(name, create=False)
                if kind(fit, FIT_RECORD) == "file":
                    take(fit, FIT_RECORD)
    if kind(root_dir, "S06") == "dir":
        s06 = root_dir.child("S06", create=False)
        if kind(s06, "lr_selection.json") == "file":
            take(s06, "lr_selection.json")
    for name in synthetic.fixture_markers(synthetic.FREEZE2_DEFERRED):
        if kind(root_dir, name) == "file":
            take(root_dir, name)
    return dict(sorted(found.items()))


def _marker_bytes(root: Path, *, seed: int, cells: Sequence[str], seeds: Sequence[int],
                  fixtures: Mapping[str, str]) -> bytes:
    """Exactly the bytes ``synthetic.write_marker(Layout(root), seed=..., cells=..., seeds=..., freeze2=deferred)``
    writes (``layout.write_json``), computed without writing, so the marker is replaced through a held directory. The
    fixture hashes are the contained snapshot's (:func:`_contained_fixtures`); the frozen-heads document must bind
    the S01 manifest hash that snapshot holds."""

    layout = Layout(root)
    heads = synthetic.heads_frozen_document(layout)
    manifest = layout.contract("padchest_gr", "manifest").relative_to(root).as_posix()
    if heads.get("source_s01_manifest_sha256") != fixtures.get(manifest):
        _fail(f"{manifest} changed while the frozen-heads document was built; the marker is not computed")
    doc = {"schema": synthetic.MARKER_SCHEMA, "synthetic": True, "seed": int(seed), "cells": list(cells),
           "seeds": [int(x) for x in seeds], "freeze2": synthetic.FREEZE2_DEFERRED, "fixtures": dict(fixtures),
           synthetic.HEADS_KEY: heads,
           synthetic.CATEGORY_LABELS_KEY: {k: list(v) for k, v in synthetic.CATEGORY_LABELS.items()},
           "note": "synthetic integration fixture; never evidence"}
    return (json.dumps(jsonable(doc), indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _promoted_rows(outcome: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {}
    for fid in outcome["promoted"]:
        mine = {r["name"]: r for r in outcome["received"] if r.get("fit_id") == fid and r.get("complete") is True}
        if sorted(mine) != sorted(FIT_FILES):
            _fail(f"the outcome does not record all of {sorted(FIT_FILES)} for the promoted fit {fid}")
        rows[fid] = [{"name": n, "bytes": mine[n]["bytes"], "sha256": mine[n]["sha256"]} for n in FIT_FILES]
    return rows


def _check_binding(before: bytes, pulled: Mapping[str, str], fixtures: Mapping[str, str]) -> dict[str, Any]:
    """The old marker binds the run root exactly, except this pull's fit records (each present with its hash), judged
    on the contained snapshot ``fixtures`` (no path is opened here)."""

    data = _strict_json(before)
    if not isinstance(data, dict) or data.get("schema") != synthetic.MARKER_SCHEMA \
            or data.get("synthetic") is not True or type(data.get("seed")) is not int or data.get("freeze2") != synthetic.FREEZE2_DEFERRED \
            or not isinstance(data.get("fixtures"), dict):
        _fail(f"{synthetic.MARKER} is not a pre-Freeze-2 synthetic marker")
    listed = data["fixtures"]
    markers = set(synthetic.fixture_markers(synthetic.FREEZE2_DEFERRED))
    present = set(fixtures) - markers
    if set(pulled) & set(listed) or present != (set(listed) - markers) | set(pulled):
        _fail("the run root differs from the marker's binding by more than this pull's fit records")
    for rel, digest in sorted({**listed, **pulled}.items()):
        if fixtures.get(rel) != digest:
            _fail(f"{rel} differs from the file the marker or this pull binds")
    return data


@_refusing
def finalize_synthetic_pull(run_root: str | os.PathLike[str], pull_id: str, *, cells: Sequence[str],
                            seeds: Sequence[int]) -> dict[str, Any]:
    """Re-bind a synthetic run root's marker after the synthetic pull ``pull_id`` promoted fits, with the fixture
    scope (``cells``, ``seeds``) they complete: an idempotent, recoverable transaction (module docstring)."""

    if os.environ.get(synthetic.ENV) != "1":
        _fail(f"finalize_synthetic_pull runs on synthetic run roots only ({synthetic.ENV}=1)")
    if not (all(isinstance(c, str) for c in cells) and all(type(s) is int for s in seeds)):
        _fail("cells must be names and seeds integers")
    _require_fd()
    root = Path(run_root)
    root_dir = _Dir.open_root(root)
    try:
        return _finalize(root, root_dir, pull_id, list(cells), list(seeds))
    finally:
        root_dir.close_all()


def _finalize(root: Path, root_dir: _Dir, pull_id: str, cells: list[str], seeds: list[int]) -> dict[str, Any]:
    pull = _pull_dir(root_dir, pull_id)
    names = pull.names()
    outcome = _strict_json(pull.read_bytes("outcome.json")) if "outcome.json" in names else None
    if not _finalizable(outcome):
        _fail(f"{pull.rel} is not a synthetic pull that promoted fits (completed, or failed after a promotion; an "
              "interrupted one needs recover_pull first)")
    core = {"pull_id": pull_id, "fit_ids": list(outcome["promoted"]), "cells": cells, "seeds": seeds}
    rows = _promoted_rows(outcome)
    checkpoints = root_dir.child("checkpoints", create=False)
    for fid, want in rows.items():
        dest = checkpoints.child(fid, create=False)
        if dest.names() != sorted(FIT_FILES) or [dest.hash_file(n) for n in FIT_FILES] != want:
            _fail(f"checkpoints/{fid} is not the fit this pull promoted")
    current = root_dir.read_bytes(synthetic.MARKER)
    if FINALIZED in names:
        done = _strict_json(pull.read_bytes(FINALIZED))
        if not (isinstance(done, dict) and {k: done.get(k) for k in core} == core):
            _fail(f"{pull.rel} was already finalized with another scope")
        if done.get("marker_after_sha256") != sha256_bytes(current):
            _fail(f"{synthetic.MARKER} is not the marker this finalization published")
        _finalized_barriers(root_dir, pull, core["fit_ids"])     # before an existing receipt is accepted (finding 3)
        return done                                        # idempotent: this exact finalization is complete
    _promotion_barriers(root_dir, pull, core["fit_ids"])       # a promotion barrier a failure may have lost
    pulled = {f"checkpoints/{fid}/{FIT_RECORD}": next(r["sha256"] for r in want if r["name"] == FIT_RECORD)
              for fid, want in rows.items()}
    snapshot = _contained_fixtures(root_dir)                   # every bound file, contained (finding 5)
    fixtures = {rel: digest for rel, (digest, _) in snapshot.items()}
    key = sha256_json({"cells": cells, "seeds": seeds})[:16]
    prepare, saved = f"finalize-{key}.json", f"finalize-{key}-marker-before.json"
    if prepare in names:
        prep = _strict_json(pull.read_bytes(prepare))
        before = pull.read_bytes(saved)
        if not isinstance(prep, dict) or {k: prep.get(k) for k in core} != core \
                or prep.get("marker_before_sha256") != sha256_bytes(before):
            _fail(f"{pull.rel}/{prepare} is not this finalization's preparation")
        pull.sync_file(saved, f"existing:{pull.rel}/{saved}")
        pull.sync_file(prepare, f"existing:{pull.rel}/{prepare}")
    elif saved in names:                                       # the old-marker copy alone (finding 1)
        before = pull.read_bytes(saved)
        if before != current:
            _fail(f"{pull.rel}/{saved} is a conflicting old-marker copy (not the current marker); it is kept and "
                  "nothing is replaced")
        pull.sync_file(saved, f"existing:{pull.rel}/{saved}")
        prep = None
    else:
        prep, before = None, current
    data = _check_binding(before, pulled, fixtures)
    after = _marker_bytes(root, seed=data["seed"], cells=cells, seeds=seeds, fixtures=fixtures)
    if prep is None:
        if saved not in names:
            pull.publish_bytes(saved, before)
        prep = {"schema": PREPARE_SCHEMA, **core, "key": key, "marker_before_sha256": sha256_bytes(before),
                "marker_after_sha256": sha256_bytes(after), "utc": utc_now()}
        pull.publish_json(prepare, prep)
    elif prep.get("marker_after_sha256") != sha256_bytes(after):
        _fail("the run root changed since this finalization was prepared")
    if _contained_fixtures(root_dir) != snapshot:
        _fail("a fixture file changed its bytes or identity during this finalization; the marker is not replaced")
    if current == before:
        root_dir.replace_file(synthetic.MARKER, after)
    elif current == after:
        root_dir.sync_file(synthetic.MARKER, f"existing:{synthetic.MARKER}")  # exact-new-marker retry (finding 3)
    else:
        _fail(f"{synthetic.MARKER} is neither the prepared old nor the prepared new marker")
    try:
        ck.run_mode(root)                                      # the unchanged full check (synthetic.verify_marker)
    except (ContractError, OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        # the same catch set as the snapshot below (reviewer 2 finding 1): the old marker is restored on every
        # ordinary failure of the check. run_mode's own _refusing already turns most read errors (EIO, ValueError)
        # into S10Error, a ContractError; what reaches this handler raw is chiefly a PermissionError, which it
        # passes through unchanged (Codex fix-check 5 finding 1)
        root_dir.replace_file(synthetic.MARKER, before)
        if isinstance(exc, ContractError):
            raise ck.S10Error(f"the pulled fits do not complete the fixture scope cells={cells} seeds={seeds}; the "
                              f"previous marker is restored ({exc})") from None
        raise
    try:                                                       # the snapshot again after run_mode (V7 D1)
        drifted = _contained_fixtures(root_dir) != snapshot
    except (ContractError, OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        # every ordinary failure of the walk (PullFailure and other contract refusals, a local read error such as
        # EIO, the malformed-input errors _refusing translates) restores the old marker first and then propagates
        # unchanged (fix-check 3 finding 1); a BaseException (a process crash) is never rolled back here
        root_dir.replace_file(synthetic.MARKER, before)
        raise
    if drifted:
        root_dir.replace_file(synthetic.MARKER, before)
        _fail("a fixture file changed its bytes or identity while the new marker was checked; the previous marker "
              "is restored")
    receipt = {"schema": FINALIZED_SCHEMA, **core, "outcome_status": outcome["status"], "prepare": prepare,
               "marker_before_sha256": sha256_bytes(before), "marker_after_sha256": sha256_bytes(after),
               "utc": utc_now()}
    pull.publish_json(FINALIZED, receipt)
    return receipt
