"""Projected-cost guards and append-only cloud ledgers.

A7-BG-20261018 drafts a $200 cumulative cap, pending PI confirmation. Every Modal
wave fits both that cap and current credit after the $10 reserve and 1.5 safety
factor. Default spend limit $0 stops compute at credit exhaustion, but storage
can still accrue. Colab calculation helpers and ledger schema remain for
historical records and synthetic tests; no Colab study run is authorized.

Every submitting client's Modal ledger read-modify-write is serialized under
ledger_lock; a wave id receives one wave_submitted row. Unreconciled projections
remain in-flight commitments until dashboard reconciliation. The configured cap,
current credits, storage reserve and safety factor all constrain approval.
The Modal local entrypoint uses only the standard library here.
"""

from __future__ import annotations

import csv
import io
import math
import os
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MODAL_LEDGER_COLUMNS = ("utc", "action", "wave_id", "stage", "run_id", "n_fits", "gpu", "est_hours_per_fit",
                        "projected_usd", "actual_usd", "volume", "remote_path", "local_path", "bytes", "sha256",
                        "client", "note")
COLAB_LEDGER_COLUMNS = ("utc", "action", "wave_id", "stage", "run_id", "cell", "seed", "fold", "gpu", "route", "n_fits",
                        "est_hours_per_fit", "projected_units", "balance_units", "drive_path", "local_path", "bytes",
                        "sha256", "compute_units", "note")
# Decision 36: the account cannot hide Colab's AI features, so every study wave records its route: the Colab CLI
# from the container, or an agent-generated code-only notebook run without editing.
COLAB_ROUTES = ("cli", "notebook")
MODAL_ACTIONS = ("wave_submitted", "wave_completed", "wave_reconciled", "charge", "upload", "delete")
COLAB_ACTIONS = ("upload", "download", "delete", "wave_submitted", "wave_completed", "guard_refusal", "run_started",
                 "run_completed", "weights")


class BudgetExceeded(RuntimeError):
    """A wave would breach the cumulative cap; nothing may be submitted."""


class LedgerError(RuntimeError):
    """A ledger file is missing, has the wrong header, or holds an invalid row."""


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


# ----------------------------------------------------------------------------- rates and projection


@dataclass(frozen=True)
class Rates:
    gpu_usd_per_hour: Mapping[str, float]
    cpu_usd_per_core_hour: float
    memory_usd_per_gib_hour: float
    volume_usd_per_gib_month: float
    snapshot_date: str

    @classmethod
    def from_config(cls, cloud_cfg: Mapping[str, Any]) -> Rates:
        r = cloud_cfg["rates_snapshot"]
        return cls(gpu_usd_per_hour={str(k): float(v) for k, v in r["gpu_usd_per_hour"].items()},
                   cpu_usd_per_core_hour=float(r["cpu_usd_per_core_hour"]),
                   memory_usd_per_gib_hour=float(r["memory_usd_per_gib_hour"]),
                   volume_usd_per_gib_month=float(r["volume_usd_per_gib_month"]),
                   snapshot_date=str(r["date"]))


@dataclass(frozen=True)
class BudgetPolicy:
    cap_usd: float
    safety_factor: float
    storage_reserve_usd: float
    credits_only: bool = False

    @classmethod
    def from_config(cls, cloud_cfg: Mapping[str, Any]) -> BudgetPolicy:
        b = cloud_cfg["budget"]
        policy = cls(float(b["cap_usd"]), float(b["safety_factor"]), float(b["storage_reserve_usd"]),
                     bool(b.get("credits_only", False)))
        if policy.cap_usd <= 0 or policy.safety_factor < 1.0 or policy.storage_reserve_usd < 0:
            raise ValueError(f"invalid budget policy {policy}")
        return policy


@dataclass(frozen=True)
class WaveSpec:
    wave_id: str
    stage: str
    n_fits: int
    est_hours_per_fit: float
    gpu: str
    cpu_cores: float
    memory_gib: float
    fixed_usd: float = 0.0          # USD per wave, added once after the hourly product (rehearsal REV4 section 6.4)

    def __post_init__(self) -> None:
        if not self.wave_id or "," in self.wave_id:
            raise ValueError("wave_id must be a non-empty identifier without commas")
        if self.n_fits < 1:
            raise ValueError("a wave needs at least one fit")
        if self.est_hours_per_fit <= 0 or self.cpu_cores <= 0 or self.memory_gib <= 0:
            raise ValueError("hours, CPU cores and memory must be positive")
        if (type(self.fixed_usd) not in (int, float) or not math.isfinite(self.fixed_usd)
                or self.fixed_usd < 0):
            raise ValueError("fixed_usd must be a finite, nonnegative number of US dollars")


@dataclass(frozen=True)
class Projection:
    wave_id: str
    hourly_usd: float
    projected_usd: float
    guarded_usd: float
    committed_usd: float
    storage_reserve_usd: float
    cap_usd: float
    headroom_after_usd: float
    approved: bool
    credits_remaining_usd: float | None = None
    in_flight_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hourly_rate(wave: WaveSpec, rates: Rates) -> float:
    if wave.gpu not in rates.gpu_usd_per_hour:
        raise KeyError(f"no rate for GPU {wave.gpu!r} in the {rates.snapshot_date} snapshot")
    return (rates.gpu_usd_per_hour[wave.gpu] + wave.cpu_cores * rates.cpu_usd_per_core_hour
            + wave.memory_gib * rates.memory_usd_per_gib_hour)


def project_wave(wave: WaveSpec, rates: Rates) -> float:
    """The one projection both :func:`check_wave` and every caller use: the hourly product, then ``fixed_usd`` once."""
    return wave.n_fits * wave.est_hours_per_fit * hourly_rate(wave, rates) + wave.fixed_usd


def check_wave(wave: WaveSpec, rates: Rates, policy: BudgetPolicy, committed_usd: float,
               credits_remaining_usd: float | None = None, in_flight_usd: float = 0.0) -> Projection:
    """Projection of ``wave``; raises :class:`BudgetExceeded` if it could breach the cap or, under the credits-only
    rule, the credits remaining (read from the Modal dashboard just before the wave) less the guarded projections of
    the waves still in flight (``in_flight_usd``: submitted, not yet reconciled)."""

    if policy.credits_only and credits_remaining_usd is None:
        raise BudgetExceeded(f"wave {wave.wave_id}: enter the credits remaining from the Modal dashboard "
                             "(credits-only rule, ADR-0004 decision 32); nothing was submitted")
    hourly = hourly_rate(wave, rates)
    projected = project_wave(wave, rates)
    guarded = projected * policy.safety_factor
    cap_headroom = policy.cap_usd - committed_usd - policy.storage_reserve_usd - guarded
    if in_flight_usd < 0:
        raise ValueError("in-flight commitments cannot be negative")
    in_flight_guarded = in_flight_usd * policy.safety_factor
    credit_headroom = (credits_remaining_usd - policy.storage_reserve_usd - in_flight_guarded - guarded
                       if credits_remaining_usd is not None else cap_headroom)
    headroom = min(cap_headroom, credit_headroom)
    projection = Projection(wave.wave_id, hourly, projected, guarded, committed_usd, policy.storage_reserve_usd,
                            policy.cap_usd, headroom, headroom >= -1e-9,   # tolerance for float round-off only
                            credits_remaining_usd=credits_remaining_usd, in_flight_usd=in_flight_usd)
    if not projection.approved:
        credits = ("" if credits_remaining_usd is None else
                   f"; credits remaining ${credits_remaining_usd:.2f} less in-flight ${in_flight_guarded:.2f}")
        raise BudgetExceeded(
            f"wave {wave.wave_id}: committed ${committed_usd:.2f} + storage reserve ${policy.storage_reserve_usd:.2f} + "
            f"projected ${projected:.2f} x safety {policy.safety_factor:g}; headroom under the ${policy.cap_usd:.2f} "
            f"cap ${cap_headroom:.2f}{credits} (headroom ${credit_headroom:.2f}); nothing was submitted")
    return projection


# ----------------------------------------------------------------------------- Colab compute units (decision 35)


@dataclass(frozen=True)
class ComputeUnitPolicy:
    safety_factor: float
    est_l4_hours_per_fit: float
    units_per_l4_hour: float | None = None          # measured at S04; None refuses every wave

    @classmethod
    def from_config(cls, cloud_cfg: Mapping[str, Any]) -> ComputeUnitPolicy:
        b = cloud_cfg["colab"]["budget"]
        rate = b.get("units_per_l4_hour")
        policy = cls(float(b["safety_factor"]), float(b["est_l4_hours_per_fit"]), None if rate is None else float(rate))
        if (policy.safety_factor < 1.0 or policy.est_l4_hours_per_fit <= 0
                or (policy.units_per_l4_hour is not None and policy.units_per_l4_hour <= 0)):
            raise ValueError(f"invalid compute-unit policy {policy}")
        return policy


@dataclass(frozen=True)
class UnitProjection:
    wave_id: str
    stage: str
    n_fits: int
    est_hours_per_fit: float
    projected_units: float
    guarded_units: float
    balance_units: float
    headroom_after_units: float
    approved: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_colab_wave(wave_id: str, stage: str, n_fits: int, policy: ComputeUnitPolicy, balance_units: float | None,
                     est_hours_per_fit: float | None = None) -> UnitProjection:
    """Projection of a Colab wave in compute units; raises :class:`BudgetExceeded` unless the guarded projection fits
    the balance read on the Colab page just before the wave. Until S04 has measured the units per L4-hour, every wave
    is refused."""

    if not wave_id or "," in wave_id:
        raise ValueError("wave_id must be a non-empty identifier without commas")
    if n_fits < 1:
        raise ValueError("a wave needs at least one fit")
    hours = policy.est_l4_hours_per_fit if est_hours_per_fit is None else float(est_hours_per_fit)
    if hours <= 0:
        raise ValueError("L4-hours per fit must be positive")
    if policy.units_per_l4_hour is None:
        raise BudgetExceeded(f"wave {wave_id}: the compute units per L4-hour are not measured yet (S04); "
                             "nothing was started")
    if balance_units is None or balance_units < 0:
        raise BudgetExceeded(f"wave {wave_id}: enter the compute-unit balance read on the Colab page just before the "
                             "wave (ADR-0004 decision 35); nothing was started")
    projected = n_fits * hours * policy.units_per_l4_hour
    guarded = projected * policy.safety_factor
    headroom = balance_units - guarded
    projection = UnitProjection(wave_id, stage, n_fits, hours, projected, guarded, float(balance_units), headroom,
                                headroom >= -1e-9)                     # tolerance for float round-off only
    if not projection.approved:
        raise BudgetExceeded(
            f"wave {wave_id}: projected {projected:.1f} compute units x safety {policy.safety_factor:g} = {guarded:.1f} "
            f"exceeds the balance {balance_units:.1f}; the PI decides before the wave (buying units is a card charge); "
            "nothing was started")
    return projection


def record_colab_submission(ledger_path: str | os.PathLike[str], projection: UnitProjection, *, run_id: str, gpu: str,
                            route: str, note: str = "") -> Path:
    """Append the ``wave_submitted`` row of an approved Colab wave, with the balance the PI entered and its route."""

    if not projection.approved:
        raise BudgetExceeded("only an approved projection can be recorded as submitted")
    if route not in COLAB_ROUTES:
        raise ValueError(f"a Colab study wave runs by route {COLAB_ROUTES}, not {route!r} (decision 36)")
    return append_ledger(ledger_path, [{
        "action": "wave_submitted", "wave_id": projection.wave_id, "stage": projection.stage, "run_id": run_id,
        "gpu": gpu, "route": route, "n_fits": projection.n_fits, "est_hours_per_fit": f"{projection.est_hours_per_fit:g}",
        "projected_units": f"{projection.projected_units:.2f}", "balance_units": f"{projection.balance_units:.2f}",
        "note": note,
    }], COLAB_LEDGER_COLUMNS, COLAB_ACTIONS)


# ----------------------------------------------------------------------------- ledgers


def ensure_ledger(path: str | os.PathLike[str], columns: tuple[str, ...]) -> Path:
    """Create a header-only ledger if absent; refuse an existing ledger with another header."""

    p = Path(path)
    if p.exists():
        read_ledger(p, columns)
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerow(columns)
    return p


def read_ledger(path: str | os.PathLike[str], columns: tuple[str, ...]) -> list[dict[str, str]]:
    p = Path(path)
    if not p.is_file():
        raise LedgerError(f"{p} not found; ledgers are tracked files and are never recreated silently")
    with p.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != tuple(columns):
            raise LedgerError(f"{p}: header {reader.fieldnames} differs from {list(columns)}")
        return [dict(row) for row in reader]


def append_ledger(path: str | os.PathLike[str], rows: Iterable[Mapping[str, Any]], columns: tuple[str, ...],
                  actions: tuple[str, ...] | None = None) -> Path:
    """Append rows (header checked first; ``utc`` filled when empty; unknown keys refused)."""

    p = Path(path)
    read_ledger(p, columns)
    text = format_ledger_rows(rows, columns, actions)
    with p.open("a", encoding="utf-8", newline="") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    return p


def format_ledger_rows(rows: Iterable[Mapping[str, Any]], columns: tuple[str, ...],
                       actions: tuple[str, ...] | None = None) -> str:
    """The CSV text :func:`append_ledger` appends for ``rows`` (``utc`` filled when empty; unknown keys and actions
    refused). It reads and writes nothing; the held L1 writer of the rehearsal anchor writes it through its own
    descriptor."""

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), lineterminator="\n", extrasaction="raise")
    for row in rows:
        record = {k: ("" if row.get(k) is None else row.get(k, "")) for k in columns}
        extra = set(row) - set(columns)
        if extra:
            raise LedgerError(f"unknown ledger fields {sorted(extra)}")
        if actions is not None and record["action"] not in actions:
            raise LedgerError(f"unknown ledger action {record['action']!r}; expected one of {actions}")
        record["utc"] = record["utc"] or utc_now()
        writer.writerow(record)
    return buffer.getvalue()


def _money(value: str) -> float:
    return float(value) if value not in ("", None) else 0.0


def in_flight_spend(rows: Iterable[Mapping[str, str]]) -> float:
    """Projections of the submitted waves that are not reconciled yet (they may still be running)."""

    rows = list(rows)
    reconciled = {r["wave_id"] for r in rows if r["action"] == "wave_reconciled"}
    return sum(_money(r.get("projected_usd", "")) for r in rows
               if r["action"] == "wave_submitted" and r["wave_id"] not in reconciled)


def committed_spend(rows: Iterable[Mapping[str, str]]) -> float:
    """Reconciled actual charges plus the projections of submitted waves that are not reconciled yet."""

    rows = list(rows)
    actual = sum(_money(r.get("actual_usd", "")) for r in rows if r["action"] in ("wave_reconciled", "charge"))
    return actual + in_flight_spend(rows)


@contextmanager
def ledger_lock(ledger_path: str | os.PathLike[str], *, timeout_s: float = 60.0,
                poll_s: float = 0.05) -> Iterator[Path]:
    """Exclusive lock file ``<ledger>.lock`` around a read-modify-write of the ledger (all clients, all processes).

    A lock left behind by a client that died while holding it is never broken automatically: check that no other
    client is submitting or collecting, then delete the file by hand."""

    lock = Path(ledger_path).with_name(Path(ledger_path).name + ".lock")
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise LedgerError(f"{lock} is held by another client; if none is running, delete it after "
                                  "checking") from None
            time.sleep(poll_s)
    try:
        os.write(fd, f"pid={os.getpid()} utc={utc_now()}\n".encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        yield lock
    finally:
        lock.unlink(missing_ok=True)


def approve_wave(wave: WaveSpec, ledger_path: str | os.PathLike[str], cloud_cfg: Mapping[str, Any],
                 credits_remaining_usd: float | None = None) -> Projection:
    """Read the ledger and the configuration, then :func:`check_wave` (raises on breach)."""

    return approve_rows(wave, read_ledger(ledger_path, MODAL_LEDGER_COLUMNS), cloud_cfg, credits_remaining_usd)


def approve_rows(wave: WaveSpec, rows: Iterable[Mapping[str, str]], cloud_cfg: Mapping[str, Any],
                 credits_remaining_usd: float | None = None) -> Projection:
    """:func:`check_wave` over Modal ledger rows the caller has already read: the one guard computation of
    :func:`approve_wave`. Only the rows of the caller's own checked, bounded read of the ledger it will append to
    (the held L1 read of the rehearsal anchor) belong here."""

    rows = list(rows)
    return check_wave(wave, Rates.from_config(cloud_cfg), BudgetPolicy.from_config(cloud_cfg), committed_spend(rows),
                      credits_remaining_usd, in_flight_spend(rows))


def record_submission(ledger_path: str | os.PathLike[str], wave: WaveSpec, projection: Projection, *, run_id: str,
                      client: str = "", note: str = "") -> Path:
    if not projection.approved or projection.wave_id != wave.wave_id:
        raise BudgetExceeded("only an approved projection of this wave can be recorded as submitted")
    row = submission_row(wave, projection, read_ledger(ledger_path, MODAL_LEDGER_COLUMNS), run_id=run_id,
                         client=client, note=note)
    return append_ledger(ledger_path, [row], MODAL_LEDGER_COLUMNS, MODAL_ACTIONS)


def submission_row(wave: WaveSpec, projection: Projection, ledger_rows: Iterable[Mapping[str, str]], *,
                   run_id: str, client: str = "", note: str = "") -> dict[str, Any]:
    """The ``wave_submitted`` row :func:`record_submission` appends, checked against Modal ledger rows the caller has
    already read: only an approved projection of this wave, and one ``wave_submitted`` row per wave ID. It reads and
    writes nothing."""

    if not projection.approved or projection.wave_id != wave.wave_id:
        raise BudgetExceeded("only an approved projection of this wave can be recorded as submitted")
    if any(r["action"] == "wave_submitted" and r["wave_id"] == wave.wave_id for r in ledger_rows):
        raise LedgerError(f"wave {wave.wave_id!r} already has a wave_submitted row; a wave id is submitted once")
    if projection.credits_remaining_usd is not None:           # credits-only rule: keep the figure the PI entered
        note = "; ".join(x for x in (f"credits_remaining_usd={projection.credits_remaining_usd:.2f}", note) if x)
    return {
        "action": "wave_submitted", "wave_id": wave.wave_id, "stage": wave.stage, "run_id": run_id,
        "n_fits": wave.n_fits, "gpu": wave.gpu, "est_hours_per_fit": f"{wave.est_hours_per_fit:g}",
        "projected_usd": f"{projection.projected_usd:.4f}", "client": client, "note": note,
    }


def record_reconciliation(ledger_path: str | os.PathLike[str], wave_id: str, actual_usd: float, *, note: str = "") -> Path:
    """Record the actual cost of a wave read from the Modal dashboard (replaces its projection in the total)."""

    rows = read_ledger(ledger_path, MODAL_LEDGER_COLUMNS)
    if not any(r["action"] == "wave_submitted" and r["wave_id"] == wave_id for r in rows):
        raise LedgerError(f"wave {wave_id!r} was never submitted")
    if any(r["action"] == "wave_reconciled" and r["wave_id"] == wave_id for r in rows):
        raise LedgerError(f"wave {wave_id!r} is already reconciled")
    if actual_usd < 0:
        raise ValueError("actual cost cannot be negative")
    return append_ledger(ledger_path, [{"action": "wave_reconciled", "wave_id": wave_id,
                                        "actual_usd": f"{actual_usd:.4f}", "note": note}],
                         MODAL_LEDGER_COLUMNS, MODAL_ACTIONS)


def budget_summary(ledger_path: str | os.PathLike[str], cloud_cfg: Mapping[str, Any]) -> dict[str, Any]:
    policy = BudgetPolicy.from_config(cloud_cfg)
    committed = committed_spend(read_ledger(ledger_path, MODAL_LEDGER_COLUMNS))
    return {"cap_usd": policy.cap_usd, "committed_usd": round(committed, 4),
            "storage_reserve_usd": policy.storage_reserve_usd, "safety_factor": policy.safety_factor,
            "available_for_projections_usd": round(policy.cap_usd - committed - policy.storage_reserve_usd, 4)}
