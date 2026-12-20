"""Cost projection and the hard spend guard of the ISIC Modal route (allocation 20261119-114150Z item A). Pure Python:
no Modal import, no network. Exploratory, not pre-registered.

Projection basis (ESTIMATES; the numbers live in isic/configs/isic2017_modal.yaml ``steps``):

* GPU: L40S, the CXR project's Modal GPU, with a measured strict-FP32 training step at canvas 512 and microbatch 16:
  S04 attempt 3 (Modal, NVIDIA L40S, 2026-10-20), ``cloud/qualification/S04-train-qualify-20261020T151228Z/report.json``
  ``cells.<cell>.epochs[1..2]``: ConvNeXt-T 256 training images in 5.21-5.24 s (about 49 img/s), ResNet-50 256 in
  3.43-3.46 s (about 74 img/s), 64 evaluation images in 0.26 s (about 246 img/s), a checkpoint in about 1.2 s
  (``record.json``: strict_fp32_verified true). ISIC epochs (isic/MELUXINA_PLAN_DRAFT.md section 6): 1280 fit plus
  160 select images per fold epoch, 2000 per full-train epoch; at most 30 epochs.
* Per epoch (3 s allowed per checkpoint on the Volume): ConvNeXt fold 1280/49 + 160/246 + 3 = about 30 s; ResNet fold
  about 21 s; ConvNeXt full 2000/49 + 3 = about 44 s; ResNet full about 30 s.
* Per fit: ``expected_s`` = 20 epochs (fold; patience 6) or 15 (full) + extraction, Grad-CAM and the randomisation
  control (about 20 s fold, 8 s full) + 180 s in-step start (imports, cache and audit verification, weights);
  ``worst_s`` = 30 epochs + the same + 300 s. ConvNeXt fold 800 / 1220 s, ResNet fold 620 / 950 s, ConvNeXt full
  850 / 1630 s, ResNet full 640 / 1210 s. Smoke, data, cache, audit, validation and test steps are judgement
  estimates (MeluXina plan 5.3 and 6 scaled to the L40S) and are the least certain rows.
* Every submission adds ``startup_overhead_s_per_attempt`` (container start and image load are billed but run before
  the step clock starts).
* A100-40GB is not chosen: its strict-FP32 rate (19.5 TFLOPS against the L40S's about 91) and the GTX 1080 based
  estimate of MeluXina plan section 6 (12-48 GPU-hours) would not fit USD 40; no A100 timing exists [VERIFY].

The guard (``reserve``) reads the remaining cap from a local append-only JSON-lines ledger: remaining = cap_usd minus,
per submission key, its latest settlement or else its reservation. A submission reserves its CEILING: hours_cap (the
step clock over all attempts, enforced in the container) plus one billed start-up per allowed attempt
(1 + max_restarts), at the rate in force at the end of that window. A reservation above the remaining cap is refused
before anything is started.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path

import yaml

SCHEMA = "isic2017.modal_ledger/1"
EVENTS = ("reserve", "submitted", "result", "settle")


class SpendStop(RuntimeError):
    """A refusal of the spend guard: nothing is started."""


def load_modal_config(path: str | os.PathLike) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _utc(s: str | _dt.datetime) -> _dt.datetime:
    if isinstance(s, _dt.datetime):
        return s.astimezone(_dt.UTC)
    return _dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.UTC)


def gpu_rate(cfg: dict, gpu: str, window_end: str | _dt.datetime) -> float:
    """The GPU's hourly rate in force at ``window_end``: the new rate after the 1 Dec boundary (no time zone given,
    so the earliest possible instant); a missing rate refuses."""
    rates = cfg["rates"]["gpu_usd_per_hour"].get(gpu)
    if not rates:
        raise SpendStop(f"no rate for GPU {gpu!r}")
    after = _utc(window_end) > _utc(cfg["rates"]["boundary_utc"])
    rate = rates.get("after" if after else "before")
    if rate is None:
        raise SpendStop(f"no {'post' if after else 'pre'}-boundary rate for GPU {gpu!r}")
    return float(rate)


def hourly_usd(cfg: dict, step: str, window_end: str | _dt.datetime) -> float:
    """Billed USD per hour of one container of ``step`` (GPU plus its CPU cores and memory, or CPU and memory)."""
    s, m, r = cfg["steps"][step], cfg["modal"], cfg["rates"]
    if s["kind"] == "gpu":
        return (gpu_rate(cfg, m["gpu"], window_end) + m["gpu_cores"] * r["cpu_usd_per_core_hour"]
                + m["gpu_memory_mib"] / 1024 * r["memory_usd_per_gib_hour"])
    if s["kind"] == "cpu":
        return s["cores"] * r["cpu_usd_per_core_hour"] + s["memory_gib"] * r["memory_usd_per_gib_hour"]
    raise SpendStop(f"unknown step kind {s['kind']!r}")


def ceiling_hours(cfg: dict, step: str) -> float:
    """The most one submission of ``step`` can bill: its hours cap plus a billed start-up per allowed attempt."""
    s, m = cfg["steps"][step], cfg["modal"]
    attempts = 1 + int(m["max_restarts"])
    return float(s["hours_cap"]) + attempts * float(cfg["budget"]["startup_overhead_s_per_attempt"]) / 3600


def reservation_usd(cfg: dict, step: str, start: str | _dt.datetime) -> float:
    hours = ceiling_hours(cfg, step)
    end = _utc(start) + _dt.timedelta(hours=hours)
    return round(hours * hourly_usd(cfg, step, end), 4)


def projection(cfg: dict, start: str | _dt.datetime) -> dict:
    """Expected and worst (no restart) cost of the whole study, plus the ceiling if every submission used its cap.
    Every row is priced at the rate in force at the end of the worst-case study window (conservative)."""
    over = float(cfg["budget"]["startup_overhead_s_per_attempt"])
    steps = cfg["steps"]
    worst_h = sum(s["count"] * (s["worst_s"] + over) for s in steps.values()) / 3600
    end = _utc(start) + _dt.timedelta(hours=worst_h)
    rows, tot = [], {"expected": 0.0, "worst": 0.0, "ceiling": 0.0}
    for name, s in steps.items():
        rate = hourly_usd(cfg, name, end)
        row = {"step": name, "kind": s["kind"], "count": s["count"], "usd_per_hour": round(rate, 4),
               "expected_usd": s["count"] * (s["expected_s"] + over) / 3600 * rate,
               "worst_usd": s["count"] * (s["worst_s"] + over) / 3600 * rate,
               "ceiling_usd": s["count"] * ceiling_hours(cfg, name) * rate,
               "available": s.get("available", True)}
        rows.append(row)
        for k in tot:
            tot[k] += row[f"{k}_usd"]
    b = cfg["budget"]
    storage = b["storage_gib"] * b["storage_months"] * cfg["rates"]["volume_usd_per_gib_month"]
    tot = {k: round(v + storage, 2) for k, v in tot.items()}
    return {"start_utc": _utc(start).strftime("%Y-%m-%dT%H:%M:%SZ"), "priced_at_utc": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gpu": cfg["modal"]["gpu"], "rows": rows, "storage_usd": round(storage, 2), "totals": tot,
            "safety_factor": b["safety_factor"], "gate_usd": round(tot["expected"] * b["safety_factor"], 2),
            "cap_usd": b["cap_usd"], "label": "ESTIMATE"}


def check_projection(cfg: dict, start: str | _dt.datetime, remaining: float | None = None) -> dict:
    """The study-level gate: expected total x safety factor must not exceed the remaining cap."""
    p = projection(cfg, start)
    left = float(cfg["budget"]["cap_usd"]) if remaining is None else remaining
    if p["gate_usd"] > left:
        raise SpendStop(f"projected {p['gate_usd']} USD (expected x {p['safety_factor']}) exceeds the remaining "
                        f"{left:.2f} USD")
    return p


# ------------------------------------------------------------------------------------------------ ledger
def read_ledger(path: str | os.PathLike) -> list[dict]:
    """All ledger entries; a missing file is an empty ledger; any malformed line refuses (fail closed)."""
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        try:
            e = json.loads(line)
        except ValueError:
            raise SpendStop(f"ledger line {i} is not JSON") from None
        if not (isinstance(e, dict) and e.get("schema") == SCHEMA and e.get("event") in EVENTS
                and isinstance(e.get("key"), str)):
            raise SpendStop(f"ledger line {i} is not a {SCHEMA} entry")
        if e["event"] in ("reserve", "settle") and not (isinstance(e.get("usd"), (int, float)) and e["usd"] >= 0):
            raise SpendStop(f"ledger line {i} has no valid usd")
        out.append(e)
    return out


def remaining_usd(cfg: dict, entries: list[dict]) -> float:
    held: dict[str, float] = {}
    for e in entries:
        if e["event"] == "reserve":
            held.setdefault(e["key"], float(e["usd"]))
        elif e["event"] == "settle":
            held[e["key"]] = float(e["usd"])                 # the latest settlement replaces the reservation
    return round(float(cfg["budget"]["cap_usd"]) - sum(held.values()), 4)


def _append(path: str | os.PathLike, entry: dict) -> dict:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    entry = {"schema": SCHEMA, **entry, "utc": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return entry


def reserve(ledger: str | os.PathLike, cfg: dict, step: str, key: str, start: str | _dt.datetime,
            params: dict | None = None) -> dict:
    """Reserve the ceiling of one submission, or refuse (SpendStop) when it exceeds the remaining cap."""
    entries = read_ledger(ledger)
    if any(e["key"] == key for e in entries):
        raise SpendStop(f"submission key {key} is already in the ledger")
    usd = reservation_usd(cfg, step, start)
    left = remaining_usd(cfg, entries)
    if usd > left:
        raise SpendStop(f"{step}: reservation {usd:.2f} USD exceeds the remaining cap {left:.2f} USD; nothing started")
    return _append(ledger, {"event": "reserve", "key": key, "step": step, "params": params or {}, "usd": usd,
                            "gpu": cfg["modal"]["gpu"] if cfg["steps"][step]["kind"] == "gpu" else None})


def record_submitted(ledger: str | os.PathLike, key: str, call_id: str) -> dict:
    if not any(e["key"] == key and e["event"] == "reserve" for e in read_ledger(ledger)):
        raise SpendStop(f"no reservation for {key}")
    return _append(ledger, {"event": "submitted", "key": key, "call_id": call_id})


def record_result(ledger: str | os.PathLike, key: str, result: dict) -> dict:
    if not any(e["key"] == key and e["event"] == "reserve" for e in read_ledger(ledger)):
        raise SpendStop(f"no reservation for {key}")
    return _append(ledger, {"event": "result", "key": key, "exit": int(result["exit"]),
                            "reason": str(result.get("reason", ""))[:300],
                            "restart_count": result.get("restart_count"),
                            "attempts_n": len(result.get("attempts") or [])})


def attempts_upper_usd(cfg: dict, step: str, attempts: list[dict]) -> float:
    """An upper bound of the billed cost from the in-container attempt records: each attempt's step clock (end, else
    last heartbeat) plus one billed start-up, at the post-boundary rate when it ended after the boundary."""
    over = float(cfg["budget"]["startup_overhead_s_per_attempt"])
    usd = 0.0
    for a in attempts:
        last = a.get("end_ts") or a.get("heartbeat_ts") or a["start_ts"]
        end = _dt.datetime.fromtimestamp(float(last), _dt.UTC)
        usd += (float(last) - float(a["start_ts"]) + over) / 3600 * hourly_usd(cfg, step, end)
    return round(usd, 4)


def settle(ledger: str | os.PathLike, key: str, usd: float, basis: str) -> dict:
    if basis not in ("attempt_records_upper_bound", "billing_report"):
        raise SpendStop(f"unknown settlement basis {basis!r}")
    if not any(e["key"] == key and e["event"] == "reserve" for e in read_ledger(ledger)):
        raise SpendStop(f"no reservation for {key}")
    if not usd >= 0:
        raise SpendStop("a settlement needs usd >= 0")
    return _append(ledger, {"event": "settle", "key": key, "usd": round(float(usd), 4), "basis": basis})
