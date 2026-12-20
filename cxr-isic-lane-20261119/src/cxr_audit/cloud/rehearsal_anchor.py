"""Generated L1 anchor (increment 2a): one ``wave_submitted`` row appended to a generated Modal ledger through one
held descriptor, under the fit's own lock and the ledger lock, then read back through the same descriptor and bound
before it can supply a generated checked :class:`~cxr_audit.cloud.rehearsal_authority.LedgerRow`.

Rulings: ``requests/20261025-0119_Codex_integrator_to_Stream2_0109_Q1_Q2_AND_INCREMENT2a_RULINGS.md`` (increment 2a),
R-1 and R-3 of ``requests/20261025-0211_Codex_integrator_to_Stream2_bfe0600_SOURCE_AND_r21_PRELAUNCH_RULING.md``,
B4 of ``reviews/20261024_two_fit_rehearsal_REV4_integrator_disposition.md`` and section 1 of
``requests/20261024-1729_Codex_integrator_to_Stream2_successor_AUTHORITY_SCHEMA_LOCK_RULINGS.md``.

* **Generated ledgers only.** The caller names a fresh generated ledger. Nothing here locates, creates or reads the
  project's ledger, and nothing is wired to the CLI or to the plan. An anchor confers no PI go-ahead and no permission
  to submit.
* **One held descriptor (R-1, R-3).** The platform must provide positive ``O_NOFOLLOW`` and ``O_NONBLOCK`` flags and
  ``os.pread``; otherwise nothing is opened (``ledger_unreadable``), before the fit's lock is read or the ledger lock
  is taken. The ledger's name must denote a regular file when it is observed; it is then opened once, read-write and
  append-only, without following a link, without blocking and without creating or truncating, and the descriptor must
  denote that same regular file. A link, FIFO or other non-regular name, also one swapped in after the observation,
  is refused before any read. Every later step uses this descriptor; nothing reopens the name.
* **The order, all under the fit's own ``rehearse`` lock and the ledger lock:** one bounded read through the
  descriptor (at most ``LEDGER_READ_MAX`` bytes, never more than the size observed before the read); admission
  (:func:`~cxr_audit.cloud.rehearsal_store.admit_rehearse`: no row for the wave ID or the fit, no fit history, no
  unreleased earlier lock); the wave's binding to the go-ahead and to the App constants; the project guard and writer
  checks on the rows of that read (``budget.approve_rows``, ``budget.submission_row`` and
  ``budget.format_ledger_rows``, the functions ``approve_wave`` and ``record_submission`` use, with the credits the
  caller states); the reservation check; the check that nothing changed; the append and sync; one read-back.
* **Nothing changed before any effect.** Immediately before the append, the name must still denote the held file and
  the held file must still hold exactly the bytes that were read; otherwise ``ledger_changed`` and nothing is written.
* **The exact amount (B4).** The legacy writer's row stores ``projected_usd`` with ``:.4f``. That string is the one
  written, and it must cover the exact ``Decimal`` envelope before the write; after the write it must be read back
  unchanged. A rounded float is never the exact amount. The USD5 rehearsal ceiling guard is not replaced: the
  orchestration runs it before the anchor (increment 2b).
* **The bindings.** The row binds the run ID and the wave ID, whose pattern names the fit. The ledger has no App-name
  column: the App name is bound through the go-ahead's (wave ID, App name) pair for this fit, which admission checks;
  it is written neither to the row nor to its note, which is free text and binds nothing. The App ID does not exist
  before J2 and is never invented.
* **The read-back.** Through the same descriptor, at most the earlier bytes plus the row: the held file must be
  exactly its earlier bytes followed by exactly the written row, the row must carry the bound values, and the name
  must still denote the held file. Anything else, or a failed write or sync, is ``l1_uncertain``.
* **Uncertainty is kept.** A refusal raised before the append leaves the ledger as it was, so the lock may be released
  as ``refused_before_L1``. ``l1_uncertain`` means the submission may have been consumed: nothing is retried,
  restored, deleted or back-filled, an unexpected name is never removed and missing bytes are never read as no
  submission; release such a lock only as ``at_or_after_L1``. A crash between L1 and J0 leaves a row that admission
  refuses (``ledger_row_exists``) and that :func:`~cxr_audit.cloud.rehearsal_authority.orphan_status` classifies.
  A failure of the ledger lock's own file operations, or of closing the held descriptor, is ``ledger_unreadable``
  before the append may have started and ``l1_uncertain`` from then on.
  In this process a lock handle attempts its L1 write at most once: a second call with it refuses ``l1_spent``, even
  when the first left no bytes. Another process needs its own lock, which admission refuses while an earlier lock is
  unreleased or was released as ``at_or_after_L1``.
* **Durability.** A successful file fsync is the stated engineering assumption only (A-D1). This component makes no
  power-cut, directory-durability or operational-storage claim.
"""
from __future__ import annotations

import csv
import io
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from cxr_audit.cloud.budget import (
    MODAL_ACTIONS,
    MODAL_LEDGER_COLUMNS,
    BudgetExceeded,
    LedgerError,
    WaveSpec,
    approve_rows,
    format_ledger_rows,
    ledger_lock,
    submission_row,
)
from cxr_audit.cloud.rehearsal_app import CPU_CORES, GPU, MEMORY_MIB
from cxr_audit.cloud.rehearsal_authority import LedgerRow
from cxr_audit.cloud.rehearsal_store import (
    GoAhead,
    LockHandle,
    admit_rehearse,
    fit_paths,
    fit_rows,
    require_lock,
)
from cxr_audit.cloud.rehearsal_terms import (
    RehearsalRefusal,
    canonical_bytes,
    check_run_fit,
    refuse_unless,
    sha256_hex,
    stored_reservation_covers,
    utc_seconds,
)

ANCHOR_SCHEMA = "cxr_audit.rehearsal_l1_anchor/1"
UNCERTAIN = "l1_uncertain"
LEDGER_READ_MAX = 16 * 2**20            # an engineering bound on one held read of a generated ledger, not a term
_CHUNK = 1 << 20
_SPENT: set[tuple[str, int, str]] = set()   # this process's lock handles whose L1 write may have started
# The held descriptor's primitives, named here so that generated tests can inject faults at exact boundaries.
_pread = getattr(os, "pread", None)
_write = os.write
_fsync = os.fsync


@dataclass(frozen=True)
class Anchor:
    """What the held read-back proved about the one L1 row. Generated-ledger evidence only."""
    run_id: str
    fit: str
    wave_id: str
    app_name: str
    exact_usd: Decimal
    reservation: str                    # the stored projected_usd
    recorded_utc: str                   # the stored utc
    device: int
    inode: int
    size_before: int
    size_after: int
    prefix_sha256: str
    row_bytes: bytes

    def ledger_row(self) -> LedgerRow:
        return LedgerRow(self.run_id, self.wave_id, self.app_name, self.reservation, self.recorded_utc)

    def record(self) -> dict:
        return {"schema": ANCHOR_SCHEMA, "scope": "GENERATED_LEDGER_ONLY", "run_id": self.run_id, "fit": self.fit,
                "wave_id": self.wave_id, "app_name": self.app_name, "exact_usd": format(self.exact_usd, "f"),
                "reservation_usd": self.reservation, "recorded_utc": self.recorded_utc,
                "ledger": {"device": self.device, "inode": self.inode, "size_before": self.size_before,
                           "size_after": self.size_after, "prefix_sha256": self.prefix_sha256},
                "row_sha256": sha256_hex(self.row_bytes)}

    def evidence_bytes(self) -> bytes:
        return canonical_bytes(self.record(), newline=True)


def _held_flags() -> int:
    """The held descriptor's open flags, or a refusal when the platform cannot refuse a link or a blocking open. A
    zero, boolean or missing flag is not a capability."""
    nofollow, nonblock = getattr(os, "O_NOFOLLOW", None), getattr(os, "O_NONBLOCK", None)
    refuse_unless(type(nofollow) is int and nofollow > 0 and type(nonblock) is int and nonblock > 0
                  and callable(_pread), "ledger_unreadable",
                  "this platform cannot open the ledger without following a link or blocking; nothing is opened")
    return os.O_RDWR | os.O_APPEND | nofollow | nonblock | getattr(os, "O_CLOEXEC", 0)


def _open_held(path: Path, flags: int) -> tuple[int, tuple[int, int]]:
    """One descriptor of the regular file the name denotes: the name is observed first and a non-regular name is never
    opened; the open neither follows a link, blocks, creates nor truncates; the descriptor must denote the file
    observed."""
    try:
        named = os.lstat(path)
    except OSError:
        raise RehearsalRefusal("ledger_unreadable", "the generated ledger cannot be observed") from None
    refuse_unless(stat.S_ISREG(named.st_mode), "ledger_unreadable",
                  "the generated ledger's name is not a regular file; it is not opened")
    try:
        fd = os.open(path, flags)
    except OSError:
        raise RehearsalRefusal("ledger_unreadable", "the generated ledger cannot be opened") from None
    try:
        held = os.fstat(fd)
    except OSError:
        os.close(fd)
        raise RehearsalRefusal("ledger_unreadable", "the opened ledger cannot be observed") from None
    if not (stat.S_ISREG(held.st_mode) and (held.st_dev, held.st_ino) == (named.st_dev, named.st_ino)):
        os.close(fd)
        raise RehearsalRefusal("ledger_unreadable", "the opened descriptor is not the regular file observed")
    return fd, (held.st_dev, held.st_ino)


def _read_held(fd: int, identity: tuple[int, int], limit: int) -> bytes:
    """The held file's bytes from offset 0: a regular file of at most ``limit`` bytes, read in chunks that never ask
    for more than the size observed before the read, and the same file and size after it."""
    try:
        info = os.fstat(fd)
        refuse_unless(stat.S_ISREG(info.st_mode) and (info.st_dev, info.st_ino) == identity
                      and info.st_size <= limit, "ledger_unreadable",
                      "the held ledger is not a bounded regular file")
        parts, offset = [], 0
        while offset < info.st_size:
            chunk = _pread(fd, min(_CHUNK, info.st_size - offset), offset)
            if not chunk:
                break
            parts.append(chunk)
            offset += len(chunk)
        after = os.fstat(fd)
    except RehearsalRefusal:
        raise
    except OSError:                     # a RehearsalRefusal is an OSError too; it is re-raised unchanged above
        raise RehearsalRefusal("ledger_unreadable", "the held ledger cannot be read") from None
    refuse_unless(offset == info.st_size and (after.st_dev, after.st_ino, after.st_size)
                  == (info.st_dev, info.st_ino, info.st_size), "ledger_unreadable",
                  "the held ledger changed during the read")
    return b"".join(parts)


def _names_held(path: Path, identity: tuple[int, int]) -> bool:
    """Whether the name still denotes the held regular file (observed without following a link)."""
    try:
        named = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(named.st_mode) and (named.st_dev, named.st_ino) == identity


def _unchanged(path: Path, fd: int, identity: tuple[int, int], before: bytes) -> None:
    """Immediately before the append: the name still denotes the held file, which holds exactly the bytes read."""
    refuse_unless(_names_held(path, identity), "ledger_changed", "the ledger's name no longer denotes the held file")
    try:
        current = _read_held(fd, identity, len(before))
    except RehearsalRefusal:
        raise RehearsalRefusal("ledger_changed", "the held ledger changed after it was read") from None
    refuse_unless(current == before, "ledger_changed", "the held ledger's bytes changed after they were read")


def _append_held(fd: int, data: bytes) -> None:
    """Append ``data`` through the held append-only descriptor, then sync it. A failure may follow a partial write."""
    view = memoryview(data)
    while view:
        written = _write(fd, view)
        if type(written) is not int or written <= 0:
            raise OSError("the held append made no progress")
        view = view[written:]
    _fsync(fd)


def _rows(raw: bytes) -> list[dict[str, str]]:
    try:
        text = raw.decode("utf-8")
        reader = csv.DictReader(io.StringIO(text, newline=""))
        refuse_unless(tuple(reader.fieldnames or ()) == MODAL_LEDGER_COLUMNS, "ledger_invalid",
                      "the generated ledger does not have the Modal ledger header")
        rows = [dict(row) for row in reader]
    except (UnicodeDecodeError, csv.Error):
        raise RehearsalRefusal("ledger_invalid", "the generated ledger is not a UTF-8 Modal ledger") from None
    refuse_unless(all(set(row) == set(MODAL_LEDGER_COLUMNS) and None not in row.values() for row in rows),
                  "ledger_invalid", "a ledger row does not have exactly the Modal ledger columns")
    return rows


def _check_wave(wave: Any, wave_id: str) -> None:
    refuse_unless(type(wave) is WaveSpec and wave.wave_id == wave_id and type(wave.n_fits) is int
                  and wave.n_fits == 1, "wave_unbound", "the wave is not this fit's single go-ahead wave")
    refuse_unless(type(wave.stage) is str and wave.stage != "" and not {"\n", "\r"} & set(wave.stage),
                  "wave_unbound", "the wave's stage is not one line of text")   # checked before any write
    refuse_unless(wave.gpu == GPU and wave.cpu_cores == CPU_CORES[1] and wave.memory_gib == MEMORY_MIB[1] / 1024,
                  "wave_unbound", "the wave's resources are not the App constants")


def _read_back(path: Path, fd: int, identity: tuple[int, int], *, before: bytes, data: bytes, run_id: str,
               fit: str, wave: WaveSpec, stored: str, client: str, exact_usd: Decimal) -> dict[str, str]:
    after = _read_held(fd, identity, len(before) + len(data))
    refuse_unless(after == before + data, UNCERTAIN,
                  "the held ledger is not its earlier bytes followed by exactly the written row")
    refuse_unless(_names_held(path, identity), UNCERTAIN, "the ledger's name denotes another file after the write")
    refuse_unless(data.endswith(b"\n") and data.count(b"\n") == 1, UNCERTAIN, "the written row is not one line")
    try:
        values = next(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))
    except (UnicodeDecodeError, csv.Error, StopIteration):
        raise RehearsalRefusal(UNCERTAIN, "the written row does not parse") from None
    refuse_unless(len(values) == len(MODAL_LEDGER_COLUMNS), UNCERTAIN, "the written row has other columns")
    row = dict(zip(MODAL_LEDGER_COLUMNS, values))
    expected = {"action": "wave_submitted", "wave_id": wave.wave_id, "stage": wave.stage, "run_id": run_id,
                "n_fits": "1", "gpu": wave.gpu, "est_hours_per_fit": f"{wave.est_hours_per_fit:g}",
                "projected_usd": stored, "actual_usd": "", "volume": "", "remote_path": "", "local_path": "",
                "bytes": "", "sha256": "", "client": client}
    refuse_unless(all(row[key] == value for key, value in expected.items()), UNCERTAIN,
                  "the written row is not the bound L1 row")
    try:
        utc_seconds(row["utc"], "L1 utc")
        stored_reservation_covers(row["projected_usd"], exact_usd)
    except RehearsalRefusal:
        raise RehearsalRefusal(UNCERTAIN, "the written row's time or reservation is not valid") from None
    rows = _rows(after)
    refuse_unless(sum(r["action"] == "wave_submitted" and r["wave_id"] == wave.wave_id for r in rows) == 1
                  and fit_rows(rows, run_id, fit) == [row], UNCERTAIN, "the ledger does not hold exactly this L1 row")
    return row


def append_l1(ledger_path: str | os.PathLike[str], *, root: str | os.PathLike[str], run_id: str, fit: str,
              own: LockHandle, go_ahead: GoAhead, wave: WaveSpec, exact_usd: Decimal,
              cloud_cfg: Mapping[str, Any], credits_remaining_usd: float | None, client: str = "") -> Anchor:
    """Append and bind the fit's single L1 row in a generated ledger. Refusals before the append leave the ledger
    unchanged; any failure from the append on is ``l1_uncertain`` and nothing is undone."""
    check_run_fit(run_id, fit)
    refuse_unless(type(exact_usd) is Decimal and exact_usd.is_finite() and exact_usd > 0, "money_invalid",
                  "the exact envelope must be a finite, positive Decimal")
    refuse_unless(type(client) is str and "\n" not in client and "\r" not in client, "client_invalid",
                  "the client label is not one line of text")
    flags = _held_flags()               # before any lock or ledger is read, created or opened
    require_lock(fit_paths(root, run_id, fit), own)
    spent = (str(own.directory), own.number, own.nonce)
    refuse_unless(spent not in _SPENT, "l1_spent", "this lock already attempted its L1 write; it is never retried")
    ledger = Path(ledger_path)
    try:
        with ledger_lock(ledger):
            fd, identity = _open_held(ledger, flags)
            try:
                return _anchor(ledger, fd, identity, root=root, run_id=run_id, fit=fit, own=own,
                               go_ahead=go_ahead, wave=wave, exact_usd=exact_usd, cloud_cfg=cloud_cfg,
                               credits_remaining_usd=credits_remaining_usd, client=client, spent=spent)
            finally:
                os.close(fd)
    except RehearsalRefusal:
        raise
    except LedgerError:                 # only the ledger lock raises it here; every other source is converted
        raise RehearsalRefusal("ledger_locked", "the generated ledger's lock is held by another client") from None
    except OSError:                     # the ledger lock's own file operations, or closing the held descriptor
        if spent in _SPENT:
            raise RehearsalRefusal(UNCERTAIN, "the ledger lock failed after the L1 write may have started") from None
        raise RehearsalRefusal("ledger_unreadable", "the generated ledger's lock failed before any write") from None


def _anchor(ledger: Path, fd: int, identity: tuple[int, int], *, root: str | os.PathLike[str], run_id: str,
            fit: str, own: LockHandle, go_ahead: GoAhead, wave: WaveSpec, exact_usd: Decimal,
            cloud_cfg: Mapping[str, Any], credits_remaining_usd: float | None, client: str,
            spent: tuple[str, int, str]) -> Anchor:
    before = _read_held(fd, identity, LEDGER_READ_MAX)
    rows = _rows(before)
    admit_rehearse(root=root, run_id=run_id, fit=fit, own=own, go_ahead=go_ahead, ledger_rows=rows)
    wave_id, app_name = go_ahead.waves[fit]
    _check_wave(wave, wave_id)
    try:
        projection = approve_rows(wave, rows, cloud_cfg, credits_remaining_usd)
        row = submission_row(wave, projection, rows, run_id=run_id, client=client)
        data = format_ledger_rows([row], MODAL_LEDGER_COLUMNS, MODAL_ACTIONS).encode("utf-8")
    except (BudgetExceeded, LedgerError, ValueError, KeyError, TypeError):
        raise RehearsalRefusal("project_guard", "the project guard or writer does not approve this wave") from None
    stored = row["projected_usd"]
    stored_reservation_covers(stored, exact_usd)                  # ledger_reservation_short, before any write
    _unchanged(ledger, fd, identity, before)                      # ledger_changed, before any write
    _SPENT.add(spent)                                             # from here on the write may have started
    try:
        _append_held(fd, data)
    except Exception as exc:                                      # the write may have started: never undone
        raise RehearsalRefusal(UNCERTAIN, "the L1 write failed after it may have started") from exc
    try:
        written = _read_back(ledger, fd, identity, before=before, data=data, run_id=run_id, fit=fit, wave=wave,
                             stored=stored, client=client, exact_usd=exact_usd)
    except RehearsalRefusal as exc:
        if exc.reason == UNCERTAIN:
            raise
        raise RehearsalRefusal(UNCERTAIN, "the L1 row cannot be read back") from exc
    return Anchor(run_id, fit, wave_id, app_name, exact_usd, written["projected_usd"], written["utc"], identity[0],
                  identity[1], len(before), len(before) + len(data), sha256_hex(before), data)


__all__ = ["ANCHOR_SCHEMA", "LEDGER_READ_MAX", "UNCERTAIN", "Anchor", "append_l1"]
