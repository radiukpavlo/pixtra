#!/usr/bin/env python3
"""T01-T03: the time model (docs/STRESS_TEST_AGENTS_PROMPT.md, Section 4 S6 and Section 6).

T01  collects the measured rates from the result JSON files in --results (default: --out), each with its median,
     IQR where available, source test and matched metric path; missing inputs become NE rows with a reason. It
     also times the MLP comparator proxy (t_mlp) itself on the CPU and the GPU, labelled PROXY.
T02  applies Section 6's workload formulas with low, expected and high scenarios (early stopping 0.5 / 0.75 / 1.0
     of the maximum epochs; I/O overhead +5 / +15 / +30 % on GPU and ingest jobs; planning allowance 3x / 4x / 5x)
     and compares every row with the projections of env §4.2 and §4.3, flagging deviations above 25 %.
T03  maps the machine time onto the milestones next to SPECIFICATION.md §15 and the data-access lead times.
Also writes time_model.md (tables) into --out. Reads result JSON files only; never reads cohort data.

Sources (every T01 row records the exact metric path it used):
  r_cls      G05 metrics.resnet50_training_memory.rows[*] (img_s, peak_reserved_gib) + G05 free_gib_at_start pick
             the microbatch by env §10.2's probe rule; the rate is G07 det_img_s at that microbatch when G07 has it
             per microbatch, else G05's; then a single G07 det_img_s; then E02's epochs (cross-check always shown)
  r_det      E04 deterministic_training[*] by the probe rule over {8, 4, 2, 1}; BLOCKED -> the labelled
             non-deterministic comparison rate, shown only as a lower bound on time;  r_det_inf  E04 inference
  r_A        E02 matrix_a.images_per_s (batch 32, 6 decode workers)
  r_dec      D05 eight_processes.images_per_s;  r_hash  D03 locations[/workspace/data].hashlib_mb_per_s
  t_ridge    P03 nested_ridge.full.nested_fit_s;  t_boot, speedup_8  P05 timing_by_n_jobs
  t_mlp      timed here (PROXY)
Missing structures fall back to a lenient regular-expression search or to labelled E02 proxies. Any rate can be
set by hand with --rate NAME=VALUE[@SOURCE], labelled MANUAL.

    docker compose run --rm cxr python scripts/stress/timemodel.py --out artifacts/stress/<run_id>
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import torch
from common import Result, median_iqr, parse_args, protocol_mode, wanted

SEED = 17
SCENARIOS = {"low": {"f_es": 0.5, "io": 1.05, "allowance": 3},
             "expected": {"f_es": 0.75, "io": 1.15, "allowance": 4},
             "high": {"f_es": 1.0, "io": 1.30, "allowance": 5}}
# Section 6 workload table (env §4.1, frozen configuration)
W = {"train_images": 3190, "max_epochs": 40, "seeds": 3, "val_images": 680, "det_images": 3000, "det_epochs": 30,
     "a_images": 41000, "det_inf_images": 30000, "ingest_images": 41000, "archive_mb": 75_000, "mlp_fits": 400,
     "wedd_refits": 500, "boot_fixed": 2000, "boot_refit": 200, "probe_images": 100}
ASSUMPTIONS = {
    "val_images": "ASSUMED: validation passes over (4,555 - 3,190) / 2 = 680 images per epoch at r_A; the "
                  "specification gives no validation count",
    "n_jobs_eff": "ASSUMED 5.0 (the P05 pass threshold) when P05 gives no 8-worker speed-up",
    "t_refit": "PROXY: one downstream refit = one nested ridge fit (t_ridge); WEDD and rules are not implemented",
    "t_boot_wedd": "PROXY: one WEDD stability refit = one P05 bootstrap replicate (Section 6)",
    "io": "the I/O factor multiplies the GPU jobs and the ingest row, not the pure CPU compute rows",
}
# Projections being replaced, in hours: (low, high, citation). The citations refer to the environment
# specification before its revision 4 (2026-09-26), which replaced these figures with this module's output.
ENV = {"probes": (10 / 60, 20 / 60, "env §4.2"), "classifier": (3.6, 5.4, "env §4.2"),
       "detector": (1.9, 3.1, "env §4.2"), "matrix_a": (0.5, 0.5, "env §4.2 (about 0.5 h)"),
       "detector_inference": (17 / 60, 25 / 60, "env §4.2"), "gpu_total": (6.0, 10.0, "env §4.2"),
       "ingest": (10 / 60, 20 / 60, "env §4.3 decode, QC, hashing (CheXmask join not modelled)"),
       "transition": (0.3, 1.5 + 10 / 60, "env §4.3 nested ridge < 10 min + nonlinear 0.3-1.5 h"),
       "wedd": (0.2, 1.0, "env §4.3"), "evaluation": (0.5 + 2.0, 2.0 + 6.0, "env §4.3 fixed 0.5-2 h + refit 2-6 h"),
       "cpu_total": (5.0, 12.0, "env §4.3"), "gpu_days_with_allowance": (1.0, 3.0, "env §4.2")}
MILESTONES = [  # SPECIFICATION.md §15 indicative efforts (weeks) and the machine jobs that fall in each group
    ("M0-M4", (5, 7), ["ingest"], "adapters and bindings dominate; M1-M3 ingest, decode and hashing"),
    ("M5-M6", (2, 2), ["probes", "classifier", "detector", "matrix_a", "detector_inference"], "training and matrix A"),
    ("M7-M11", (4, 5), ["transition", "wedd"], "transition (M7), WEDD (M9), rules and routing"),
    ("M12", (1, 2), [], "optional ETM (not measured; env §4.2 optional +3-5 GPU-h)"),
    ("M13-M15", (3, 4), ["evaluation"], "locked evaluations, refit bootstrap, release"),
]


# ---------------------------------------------------------------- reading results

def load_results(folder: Path) -> dict[str, dict]:
    results = {}
    for path in sorted(folder.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and "test_id" in data and not str(data["test_id"]).startswith("T0"):
            results[data["test_id"]] = data
    return results


def leaves(obj, path: tuple = ()):
    """(dotted path, number) for every finite numeric leaf; booleans are skipped."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from leaves(value, (*path, str(key)))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from leaves(value, (*path, str(i)))
    elif isinstance(obj, int | float) and not isinstance(obj, bool) and math.isfinite(obj):
        yield ".".join(path), float(obj)


def search(results: dict, test_id: str, include: list[str], prefer: tuple = (), exclude: tuple = ()) -> tuple:
    """Best numeric leaf of <test_id>.metrics whose lower-case path matches every `include` pattern and no
    `exclude` pattern, ranked by how many `prefer` patterns it matches (first wins ties). A '.median' leaf
    brings its sibling q1 and q3."""
    res = results.get(test_id)
    if res is None:
        return None, f"{test_id}.json missing"
    flat = dict(leaves(res.get("metrics", {})))
    cands = [(p, v) for p, v in flat.items()
             if all(re.search(i, p.lower()) for i in include) and not any(re.search(e, p.lower()) for e in exclude)]
    if not cands:
        return None, f"no metric in {test_id} matches {include}"
    path, value = max(cands, key=lambda item: sum(bool(re.search(x, item[0].lower())) for x in prefer))
    found = {"value": value, "source": f"{test_id}:metrics.{path}", "candidates": len(cands),
             "smoke_input": bool(res.get("smoke"))}
    if path.endswith(".median"):
        stem = path[: -len("median")]
        found |= {"q1": flat.get(stem + "q1"), "q3": flat.get(stem + "q3")}
    return found, None


def dig(obj, *keys):
    """obj[k1][k2]... or None when any level is missing."""
    for key in keys:
        if not isinstance(obj, dict) or key not in obj:
            return None
        obj = obj[key]
    return obj


def batch_table(obj, rate_key: str) -> dict[int, dict]:
    """{microbatch: row} from anywhere below obj: dicts that carry 'microbatch' (or 'batch') and a numeric
    `rate_key`, or a `rate_key` dict keyed by batch numbers ({'8': 8.2} or {'8': {'median': 8.2}})."""
    out: dict[int, dict] = {}

    def visit(node) -> None:
        if isinstance(node, list):
            for item in node:
                visit(item)
        elif isinstance(node, dict):
            mb = node.get("microbatch", node.get("batch"))
            if isinstance(mb, int) and isinstance(node.get(rate_key), int | float):
                out.setdefault(mb, node)
            value = node.get(rate_key)
            if isinstance(value, dict):
                for key, item in value.items():
                    num = item.get("median") if isinstance(item, dict) else item
                    if str(key).isdigit() and isinstance(num, int | float):
                        out.setdefault(int(key), {rate_key: num})
            for child in node.values():
                if isinstance(child, dict | list):
                    visit(child)

    visit(obj)
    return out


def probe_rule(rates: dict[int, float], reserved: dict[int, float], free_gib: float | None,
               candidates: list[int]) -> tuple[int | None, list[str]]:
    """Env §10.2 [PROPOSED]: largest first; qualifies with no OOM (a rate exists), peak reserved <= 90 % of the
    VRAM free at start, and images/s >= 70 % of the next-smaller candidate's rate."""
    order = sorted(candidates, reverse=True)
    trail = []
    for i, mb in enumerate(order):
        if mb not in rates:
            trail.append(f"mb {mb}: no rate (OOM, raised or not measured)")
            continue
        mem = reserved.get(mb)
        mem_ok = mem is None or free_gib is None or mem <= 0.9 * free_gib
        smaller = [m for m in order[i + 1:] if m in rates]
        speed_ok = not smaller or rates[mb] >= 0.7 * rates[smaller[0]]
        trail.append(f"mb {mb}: {rates[mb]:.2f} img/s, reserved {mem} GiB of free {free_gib}: "
                     f"memory {'ok' if mem_ok else 'too high'}, speed {'ok' if speed_ok else '< 70 % of next'}")
        if mem_ok and speed_ok:
            return mb, trail
    return None, trail


# ---------------------------------------------------------------- T01 rate resolvers

def row(name: str, unit: str, value=None, source=None, status="NE", note="", **extra) -> dict:
    return {"name": name, "unit": unit, "value": value, "source": source, "status": status if value is not None
            else "NE", "note": note} | extra


def e02_result(results: dict) -> dict | None:
    return results.get("E02") or results.get("E02_run1")


def rate_cls(results: dict) -> dict:
    notes, extra = [], {}
    e02 = e02_result(results)
    if e02:
        rates = [e["images_per_s"] for e in e02.get("metrics", {}).get("epochs", [])]
        if rates:
            stats = median_iqr(rates)
            extra["e02_training_images_per_s"] = {"median": stats["median"], "q1": stats.get("q1"),
                                                  "q3": stats.get("q3"), "microbatch": e02["params"].get("microbatch"),
                                                  "includes": "synthetic 1024^2 PNG decode with 6 workers",
                                                  "source": f"{e02['test_id']}:metrics.epochs[*].images_per_s"}
    # G05 rows: ResNet-50 training steps under protocol settings with img_s and peak reserved memory per microbatch;
    # G07 det_img_s: deterministic training images/s (a number, or per microbatch).
    g05 = results.get("G05")
    rows5 = batch_table(dig(g05, "metrics") or {}, "img_s")
    rates5 = {mb: r_["img_s"] for mb, r_ in rows5.items()}
    # G07's channels_last arm is a labelled comparison in another memory format, never the protocol rate.
    g07_metrics = {k: v for k, v in (dig(results.get("G07"), "metrics") or {}).items() if k != "channels_last"}
    rates7 = {mb: r_["det_img_s"] for mb, r_ in batch_table(g07_metrics, "det_img_s").items()}
    reserved = {mb: r_.get("peak_reserved_gib") for mb, r_ in rows5.items()}
    free, _ = search(results, "G05", [r"free_gib_at_start"])
    free_gib = free["value"] if free else None
    if g05:
        extra["g05_image_px"] = g05.get("params", {}).get("image_px")
        if extra["g05_image_px"] not in (None, 512):
            notes.append(f"G05 measured at {extra['g05_image_px']} px, not 512")
    table, label = (rates5, "G05 resnet50_training_memory rows") if len(rates5) >= 2 else (rates7, "G07 det_img_s")
    if len(table) >= 2:
        pick, trail = probe_rule(table, reserved, free_gib, [16, 8, 4])
        extra["probe_rule"] = {"input": label, "vram_free_gib": free_gib, "pick": pick, "trail": trail}
        if pick is not None:
            if pick in rates7:
                value, source = rates7[pick], f"G07:metrics det_img_s[mb={pick}]"
            else:
                value, source = rates5[pick], f"G05:metrics.resnet50_training_memory.rows[mb={pick}].img_s"
            return row("r_cls", "img/s", value, source, "MEASURED",
                       f"microbatch {pick} picked by the env §10.2 probe rule over {label}"
                       + "".join(f"; {n}" for n in notes),
                       microbatch=pick, g07_det_img_s_by_mb=rates7, g05_img_s_by_mb=rates5, **extra)
        notes.append(f"probe rule over {label} picked nothing")
    single, why = search(results, "G07", [r"(^|\.)det_img_s($|\.)"], prefer=(r"median",))
    if single:
        return row("r_cls", "img/s", single["value"], single["source"], "MEASURED",
                   "G07 det_img_s (probe rule not applicable: fewer than two microbatches)", **extra)
    notes.append(why)
    if "e02_training_images_per_s" in extra:
        e = extra["e02_training_images_per_s"]
        return row("r_cls", "img/s", e["median"], e["source"], "MEASURED",
                   "E02 epochs (G07 unavailable); includes synthetic decode; " + "; ".join(notes),
                   q1=e["q1"], q3=e["q3"], **extra)
    return row("r_cls", "img/s", note="; ".join(notes + ["E02 missing"]), **extra)


def rate_det(results: dict) -> tuple[dict, dict]:
    e04 = results.get("E04")
    if e04 is None:
        return row("r_det", "img/s", note="E04.json missing"), row("r_det_inf", "img/s", note="E04.json missing")
    m = e04.get("metrics", {})
    runs = m.get("deterministic_training", [])
    rates = {x["microbatch"]: x["images_per_s"] for x in runs if x.get("status") == "ok"}
    reserved = {x["microbatch"]: x.get("peak_reserved_gib") for x in runs}
    pick, trail = probe_rule(rates, reserved, m.get("vram_free_at_start_gib"), [8, 4, 2, 1])
    raised = [x for x in runs if x.get("status") == "determinism_error"]
    if pick is not None:
        det = row("r_det", "img/s", rates[pick], f"E04:metrics.deterministic_training[mb={pick}].images_per_s",
                  "MEASURED", f"microbatch {pick} by the env §10.2 probe rule", microbatch=pick, trail=trail)
    elif raised and m.get("nondeterministic_training_comparison", {}).get("status") == "ok":
        comp = m["nondeterministic_training_comparison"]
        det = row("r_det", "img/s", comp["images_per_s"], "E04:metrics.nondeterministic_training_comparison",
                  "BLOCKED", f"deterministic training raises ({raised[0].get('operation')}); the non-deterministic "
                  "rate is shown only as a lower bound on time, not a protocol rate", trail=trail,
                  microbatch=comp.get("microbatch"))
    else:
        det = row("r_det", "img/s", note="no deterministic or comparison rate in E04", trail=trail)
    inf = m.get("inference", {})
    det_inf = row("r_det_inf", "img/s", inf.get("images_per_s"), "E04:metrics.inference.images_per_s",
                  "MEASURED", f"eval, batch {inf.get('batch')}")
    for r_ in (det, det_inf):
        r_["smoke_input"] = bool(e04.get("smoke"))
    return det, det_inf


def rate_a(results: dict) -> dict:
    e02 = e02_result(results)
    g07, _ = search(results, "G07", [r"inf|extract|no_grad", r"img_s|images_per_s"], prefer=(r"32", r"median"),
                    exclude=(r"train",))
    extra = {"g07_inference": g07}
    if e02 and "matrix_a" in e02.get("metrics", {}):
        mat = e02["metrics"]["matrix_a"]
        return row("r_A", "img/s", mat["images_per_s"], f"{e02['test_id']}:metrics.matrix_a.images_per_s",
                   "MEASURED", f"batch 32 with 6 decode workers; GPU forward only "
                   f"{mat.get('forward_images_per_s')} img/s", smoke_input=bool(e02.get("smoke")), **extra)
    if g07:
        return row("r_A", "img/s", g07["value"], g07["source"], "MEASURED", "G07 (E02 missing)", **extra)
    return row("r_A", "img/s", note="E02 and G07 inference rates missing", **extra)


def generic_rate(results, name, unit, test_id, include, prefer=(), exclude=(), note="") -> dict:
    found, why = search(results, test_id, include, prefer, exclude)
    if found is None:
        return row(name, unit, note=why)
    return row(name, unit, found["value"], found["source"], "MEASURED",
               f"{note} (lenient match among {found['candidates']} candidates; check the path)".strip(),
               q1=found.get("q1"), q3=found.get("q3"), smoke_input=found["smoke_input"])


def rate_boot(results: dict) -> tuple[dict, dict]:
    """t_boot (seconds per replicate, one worker) and the 8-worker speed-up from P05's timing_by_n_jobs."""
    p05 = results.get("P05")
    runs = dig(p05, "metrics", "timing_by_n_jobs") or {}
    if dig(runs, "1", "seconds_per_replicate") is not None:
        boot = row("t_boot", "s/replicate", runs["1"]["seconds_per_replicate"],
                   "P05:metrics.timing_by_n_jobs.1.seconds_per_replicate", "MEASURED",
                   "resample, ridge refit and AUROC; one worker, one BLAS thread", smoke_input=bool(p05.get("smoke")))
    else:
        e02 = e02_result(results)
        b = (e02 or {}).get("metrics", {}).get("bootstrap")
        boot = (row("t_boot", "s/replicate", b["seconds_per_replicate_wall"] * b["n_jobs"],
                    f"{e02['test_id']}:metrics.bootstrap (wall per replicate x {b['n_jobs']} jobs)", "PROXY",
                    "P05 missing; E02's 600-row logistic bootstrap, a smaller workload")
                if b else row("t_boot", "s/replicate", note="P05 and E02 bootstrap missing"))
    top = "8" if "8" in runs else max((k for k in runs if k.isdigit() and int(k) <= 8), key=int, default=None)
    spd = (row("speedup_8", "x", runs[top].get("speedup_vs_1"), f"P05:metrics.timing_by_n_jobs.{top}.speedup_vs_1",
               "MEASURED", f"P05, {top} workers against 1") if top and top != "1"
           else row("speedup_8", "x", note="P05 timing_by_n_jobs missing"))
    return boot, spd


def rate_ridge(results: dict) -> dict:
    nested = dig(results.get("P03"), "metrics", "nested_ridge") or {}
    full = dig(nested, "full", "nested_fit_s")
    if isinstance(full, dict) and full.get("median") is not None:
        return row("t_ridge", "s/nested fit", full["median"], "P03:metrics.nested_ridge.full.nested_fit_s.median",
                   "MEASURED", "full-SVD PCA as in the pipeline; randomized PCA "
                   f"{dig(nested, 'randomized', 'nested_fit_s', 'median')} s", q1=full.get("q1"), q3=full.get("q3"),
                   smoke_input=bool(results["P03"].get("smoke")))
    e02 = e02_result(results)
    ridge = (e02 or {}).get("metrics", {}).get("ridge")
    if ridge:
        return row("t_ridge", "s/nested fit", ridge["seconds"], f"{e02['test_id']}:metrics.ridge.seconds", "PROXY",
                   "P03 missing; E02's 600 x 2048 x 20-target nested fit, a much smaller workload (underestimate)")
    return row("t_ridge", "s/nested fit", note="P03 and E02 ridge timings missing")


def rate_dec(results: dict) -> dict:
    """D05: decode + VOI LUT + letterbox + tensor with 8 processes over the synthetic format mix."""
    d05 = results.get("D05")
    m = dig(d05, "metrics") or {}
    eight, one = dig(m, "eight_processes", "images_per_s"), dig(m, "one_process", "images_per_s")
    png = dig(m, "one_process", "seconds_per_image_by_format", "png16", "median")
    if eight is None:
        return generic_rate(results, "r_dec", "img/s", "D05", [r"img|images", r"_s$|per_s|median"],
                            prefer=(r"eight|(^|\D)8(\D|$)", r"median"), exclude=(r"jpeg_?ls|fault|error",),
                            note="D05 (eight_processes.images_per_s absent)")
    extra = {"png16_s_per_image_1_process": png}
    if png and one:
        extra["padchest_png16_8_process_estimate_img_s"] = round((eight / one) / png, 3)
    return row("r_dec", "img/s", eight, "D05:metrics.eight_processes.images_per_s", "MEASURED",
               "8 processes over the synthetic format mix (PNG16, JPEG, DICOM variants)",
               smoke_input=bool(d05.get("smoke")), **extra)


def rate_hash(results: dict) -> dict:
    """D03: Python hashlib throughput on the data volume, where manifests are hashed."""
    d03 = results.get("D03")
    rows = dig(d03, "metrics", "locations") or []
    data = next((x for x in rows if x.get("mount") == "/workspace/data" and "hashlib_mb_per_s" in x), None)
    if data is None:
        return generic_rate(results, "r_hash", "MB/s", "D03", [r"mb_?(per_)?s"], prefer=(r"hashlib", r"median"),
                            note="D03 (data-volume hashlib row absent)")
    return row("r_hash", "MB/s", data["hashlib_mb_per_s"], "D03:metrics.locations[/workspace/data].hashlib_mb_per_s",
               "MEASURED", f"Python hashlib; sha256sum {data.get('sha256sum_mb_per_s')} MB/s",
               smoke_input=bool(d03.get("smoke")))


def mlp_fit_seconds(device: str, epochs: int, repeats: int = 3) -> dict:
    """PROXY for one comparator fit: configs/transition.yaml's MLP (128 -> 128 -> 64 -> 75, GELU, dropout 0.1),
    AdamW, minibatch 256, `epochs` full passes over 3,190 x 128 synthetic rows (the M7 fold scale)."""
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    x, y = torch.randn(3190, 128, generator=gen).to(device), torch.randn(3190, 75, generator=gen).to(device)
    model = torch.nn.Sequential(torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Dropout(0.1),
                                torch.nn.Linear(128, 64), torch.nn.GELU(), torch.nn.Dropout(0.1),
                                torch.nn.Linear(64, 75)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    def fit(n: int) -> None:
        for _ in range(n):
            perm = torch.randperm(3190, generator=gen).to(device)
            for start in range(0, 3190, 256):
                idx = perm[start:start + 256]
                loss = torch.nn.functional.mse_loss(model(x[idx]), y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        if device == "cuda":
            torch.cuda.synchronize()

    fit(1)   # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fit(epochs)
        times.append(time.perf_counter() - t0)
    return {"s": median_iqr(times), "epochs_per_fit": epochs, "threads": torch.get_num_threads()}


# ---------------------------------------------------------------- T02 projection

def hours(value_s: float | None) -> float | None:
    return None if value_s is None else value_s / 3600


def projection(rates: dict[str, dict], t_mlp_cpu: float | None) -> list[dict]:
    """Section 6 formulas per scenario; a row is NE when any rate it needs is missing."""
    v = {k: r_["value"] for k, r_ in rates.items()}
    status = {k: r_["status"] for k, r_ in rates.items()}
    v["t_mlp"], status["t_mlp"] = t_mlp_cpu, "PROXY"
    speed = v.get("speedup_8") or 5.0
    rows = []

    def add(job, device, needs, fn, formula, io=True):
        entry = {"job": job, "device": device, "formula": formula, "needs": needs}
        missing = [n for n in needs if v.get(n) is None]
        if missing:
            entry |= {"status": "NE", "reason": "missing " + ", ".join(missing)}
        else:
            for name, sc in SCENARIOS.items():
                entry[name] = round(fn(sc) * (sc["io"] if io else 1.0), 3)
            states = {status[n] for n in needs}
            entry["status"] = next((s for s in ("BLOCKED", "MANUAL", "PROXY") if s in states), "MEASURED")
        low, high, cite = ENV.get(job, (None, None, None))
        if cite and entry.get("expected") is not None:
            mid = (low + high) / 2
            entry |= {"env_low": round(low, 3), "env_high": round(high, 3), "env_source": cite,
                      "deviation_vs_env_mid": round(entry["expected"] / mid - 1, 3),
                      "flag_over_25pct": abs(entry["expected"] / mid - 1) > 0.25}
        rows.append(entry)

    add("probes", "GPU", ["r_cls", "r_det"],
        lambda sc: hours(3 * W["probe_images"] / v["r_cls"] + 4 * W["probe_images"] / v["r_det"]),
        "(3 x 100 / r_cls + 4 x 100 / r_det) / 3600")
    add("classifier", "GPU", ["r_cls", "r_A"],
        lambda sc: hours(W["train_images"] * W["max_epochs"] * sc["f_es"] * W["seeds"] / v["r_cls"]
                         + W["val_images"] * W["max_epochs"] * sc["f_es"] * W["seeds"] / v["r_A"]),
        "3190 x 40 x f_es x 3 / r_cls / 3600 + 680 x 40 x f_es x 3 / r_A / 3600 (validation, ASSUMED size)")
    add("detector", "GPU", ["r_det"], lambda sc: hours(W["det_images"] * W["det_epochs"] / v["r_det"]),
        "3000 x 30 / r_det / 3600 (no early stopping in detector.yaml)")
    add("matrix_a", "GPU", ["r_A"], lambda sc: hours(W["a_images"] * W["seeds"] / v["r_A"]), "41000 x 3 / r_A / 3600")
    add("detector_inference", "GPU", ["r_det_inf"], lambda sc: hours(W["det_inf_images"] / v["r_det_inf"]),
        "30000 / r_det_inf / 3600")
    add("ingest", "CPU", ["r_dec", "r_hash"],
        lambda sc: hours(W["ingest_images"] / v["r_dec"] + W["archive_mb"] / v["r_hash"]),
        "41000 / r_dec + 75,000 MB / r_hash, / 3600")
    add("transition", "CPU", ["t_ridge", "t_mlp"], lambda sc: hours(v["t_ridge"] + W["mlp_fits"] * v["t_mlp"]),
        "(t_ridge + 400 x t_mlp[CPU]) / 3600", io=False)
    add("wedd", "CPU", ["t_boot"], lambda sc: hours(W["wedd_refits"] * v["t_boot"]),
        "500 x t_boot_wedd / 3600, PROXY t_boot_wedd = t_boot", io=False)
    add("evaluation", "CPU", ["t_boot", "t_ridge"],
        lambda sc: hours(W["boot_fixed"] * v["t_boot"] / speed + W["boot_refit"] * v["t_ridge"]),
        f"(2000 x t_boot / n_jobs_eff + 200 x t_refit) / 3600, n_jobs_eff = {speed:.2f}, t_refit = t_ridge", io=False)

    for device, total_job in (("GPU", "gpu_total"), ("CPU", "cpu_total")):
        parts = [x for x in rows if x["device"] == device]
        entry = {"job": total_job, "device": device, "formula": "sum of the rows above",
                 "status": "INCOMPLETE (NE rows omitted)" if any(x["status"] == "NE" for x in parts) else "COMPLETE"}
        for name in SCENARIOS:
            vals = [x[name] for x in parts if x.get(name) is not None]
            entry[name] = round(sum(vals), 3) if vals else None
            entry[f"{name}_with_allowance"] = round(sum(vals) * SCENARIOS[name]["allowance"], 3) if vals else None
        entry["complete"] = all(x["status"] != "NE" for x in parts)
        low, high, cite = ENV[total_job]
        if entry["expected"] is not None:
            entry |= {"env_low": low, "env_high": high, "env_source": cite,
                      "deviation_vs_env_mid": round(entry["expected"] / ((low + high) / 2) - 1, 3),
                      "flag_over_25pct": abs(entry["expected"] / ((low + high) / 2) - 1) > 0.25}
        rows.append(entry)
    gpu = rows[-2]
    if gpu.get("expected_with_allowance") is not None:
        days = {n: round(gpu[f"{n}_with_allowance"] / 24, 2) for n in SCENARIOS}
        low, high, cite = ENV["gpu_days_with_allowance"]
        rows.append({"job": "gpu_days_with_allowance", "device": "GPU", "formula": "gpu_total x allowance / 24",
                     "status": gpu["status"], **days, "env_low": low, "env_high": high, "env_source": cite,
                     "deviation_vs_env_mid": round(days["expected"] / ((low + high) / 2) - 1, 3),
                     "flag_over_25pct": abs(days["expected"] / ((low + high) / 2) - 1) > 0.25})
    return rows


# ---------------------------------------------------------------- T03 calendar

def calendar(rows: list[dict]) -> list[dict]:
    by_job = {x["job"]: x for x in rows}
    out = []
    for group, (w_lo, w_hi), jobs, what in MILESTONES:
        exp = [by_job[j].get("expected") for j in jobs if j in by_job]
        high = [by_job[j]["high"] * SCENARIOS["high"]["allowance"] for j in jobs
                if j in by_job and by_job[j].get("high") is not None]
        missing = [j for j in jobs if by_job.get(j, {}).get("expected") is None]
        exp_h = round(sum(x for x in exp if x is not None), 2) if jobs else 0.0
        high_h = round(sum(high), 2) if jobs else 0.0
        out.append({"milestones": group, "engineering_weeks": f"{w_lo}-{w_hi}", "machine_jobs": jobs,
                    "machine_hours_expected": exp_h, "machine_hours_high_with_5x_allowance": high_h,
                    "overnight_runs_of_10h_high": math.ceil(high_h / 10) if high_h else 0,
                    "share_of_calendar_high": round(high_h / (w_lo * 7 * 24), 4) if high_h else 0.0,
                    "missing_inputs": missing, "what": what})
    return out


# ---------------------------------------------------------------- report

def fmt(value, digits: int = 2) -> str:
    if value is None:
        return "NE"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def write_markdown(path: Path, run_id: str, rates: list[dict], rows: list[dict], cal: list[dict], smoke: bool) -> None:
    lines = [f"# Time model, run {run_id}", "",
             f"Generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} by scripts/stress/timemodel.py."
             + (" **Smoke inputs: timings are meaningless.**" if smoke else ""), "",
             "## T01 Rates", "", "| Rate | Value | Unit | IQR | Status | Source | Note |", "|---|---|---|---|---|---|---|"]
    for r_ in rates:
        iqr = f"{fmt(r_.get('q1'))}-{fmt(r_.get('q3'))}" if r_.get("q1") is not None else ""
        lines.append(f"| {r_['name']} | {fmt(r_['value'], 4)} | {r_['unit']} | {iqr} | {r_['status']} | "
                     f"{r_.get('source') or ''} | {r_.get('note', '')} |")
    lines += ["", "## T02 Projection (hours; the GPU-day row is in days)", "",
              "| Job | Device | Low | Expected | High | env range | Deviation vs env mid | > 25 % | Status |",
              "|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        env = f"{fmt(x.get('env_low'))}-{fmt(x.get('env_high'))} ({x.get('env_source')})" if x.get("env_source") else ""
        dev = f"{x['deviation_vs_env_mid']:+.0%}" if x.get("deviation_vs_env_mid") is not None else ""
        lines.append(f"| {x['job']} | {x['device']} | {fmt(x.get('low'))} | {fmt(x.get('expected'))} | "
                     f"{fmt(x.get('high'))} | {env} | {dev} | {'FLAG' if x.get('flag_over_25pct') else ''} | "
                     f"{x['status']}{': ' + x['reason'] if x.get('reason') else ''} |")
    totals = [x for x in rows if x["job"] in ("gpu_total", "cpu_total")]
    lines += ["", "With the planning allowance (3x / 4x / 5x): " + "; ".join(
        f"{x['job']} {fmt(x.get('low_with_allowance'))} / {fmt(x.get('expected_with_allowance'))} / "
        f"{fmt(x.get('high_with_allowance'))} h" for x in totals) + ".", "",
        "Scenarios: " + "; ".join(f"{k}: early stopping {s['f_es']}, I/O x{s['io']}, allowance {s['allowance']}x"
                                  for k, s in SCENARIOS.items()) + ".", "", "Assumptions and proxies:", ""]
    lines += [f"- {k}: {v}" for k, v in ASSUMPTIONS.items()]
    lines += ["", "Formulas:", ""] + [f"- {x['job']}: {x['formula']}" for x in rows if "formula" in x]
    lines += ["", "## T03 Calendar (SPECIFICATION.md §15; data access env §12 step 8)", "",
              ("| Milestones | Engineering weeks | Machine jobs | Machine h (expected) | Machine h (high x 5) | "
               "10-h overnight runs (high) | Share of calendar (high) | Missing |"), "|---|---|---|---|---|---|---|---|"]
    for c in cal:
        lines.append(f"| {c['milestones']} | {c['engineering_weeks']} | {', '.join(c['machine_jobs']) or '-'} | "
                     f"{fmt(c['machine_hours_expected'])} | {fmt(c['machine_hours_high_with_5x_allowance'])} | "
                     f"{c['overnight_runs_of_10h_high']} | {c['share_of_calendar_high']:.1%} | "
                     f"{', '.join(c['missing_inputs'])} |")
    lines += ["", ("Engineering effort: 15-20 weeks in total (SPECIFICATION.md §15). Data access: approvals take days "
                   "to weeks and transfers 2-12 h for about 75 GB (env §12, step 8). Machine time occupies the PC for "
                   "a number of overnight runs inside milestones whose calendar is set by engineering and access."), ""]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> int:
    def add(p):
        p.add_argument("--results", default=None, help="folder of result JSON files (default: --out)")
        p.add_argument("--rate", action="append", default=[], metavar="NAME=VALUE[@SOURCE]",
                       help="set or replace a T01 rate by hand (labelled MANUAL), e.g. r_dec=6.5@D05")
    args = parse_args(__doc__.splitlines()[0], add)
    folder = Path(args.results or args.out)
    results = load_results(folder)
    smoke_inputs = any(r_.get("smoke") for r_ in results.values())
    base = {"results_folder": str(folder), "inputs": sorted(results)}

    rates: dict[str, dict] = {}
    t_mlp_cpu = None
    if wanted(args, "T01") or wanted(args, "T02") or wanted(args, "T03"):
        with Result(args, "T01", "S6", base) as r:
            rates["r_cls"] = rate_cls(results)
            rates["r_det"], rates["r_det_inf"] = rate_det(results)
            rates["r_A"] = rate_a(results)
            rates["r_dec"] = rate_dec(results)
            rates["r_hash"] = rate_hash(results)
            rates["t_ridge"] = rate_ridge(results)
            rates["t_boot"], rates["speedup_8"] = rate_boot(results)
            epochs = 3 if args.smoke else 100
            cpu = mlp_fit_seconds("cpu", epochs)
            t_mlp_cpu = cpu["s"]["median"]
            rates["t_mlp_cpu"] = row("t_mlp_cpu", "s/fit", t_mlp_cpu, "T01 (this module)", "PROXY",
                                     f"{epochs} epochs of the transition.yaml MLP on 3,190 x 128 -> 75, CPU "
                                     f"{cpu['threads']} threads", q1=cpu["s"].get("q1"), q3=cpu["s"].get("q3"))
            if torch.cuda.is_available():
                protocol_mode(True)
                gpu = mlp_fit_seconds("cuda", epochs)
                rates["t_mlp_gpu"] = row("t_mlp_gpu", "s/fit", gpu["s"]["median"], "T01 (this module)", "PROXY",
                                         f"{epochs} epochs, GPU, protocol settings",
                                         q1=gpu["s"].get("q1"), q3=gpu["s"].get("q3"))
            for spec in args.rate:   # manual replacements, e.g. when a lenient match picked the wrong metric
                name, _, rest = spec.partition("=")
                value, _, source = rest.partition("@")
                rates[name.strip()] = row(name.strip(), rates.get(name.strip(), {}).get("unit", "?"), float(value),
                                          source or "manual", "MANUAL", "set with --rate")
            r.metric("rates", list(rates.values()))
            r.metric("ne_rates", [x["name"] for x in rates.values() if x["status"] == "NE"])
            r.metric("smoke_inputs", smoke_inputs)
            if smoke_inputs:
                r.note("Some inputs are smoke results; their timings are meaningless.")
    rows = projection(rates, rates.get("t_mlp_cpu", {}).get("value"))
    if wanted(args, "T02") or wanted(args, "T03"):
        with Result(args, "T02", "S6", base | {"scenarios": SCENARIOS, "workloads": W, "assumptions": ASSUMPTIONS}) as r:
            r.metric("rows", rows)
            r.metric("flags_over_25pct", [x["job"] for x in rows if x.get("flag_over_25pct")])
            r.metric("ne_rows", [x["job"] for x in rows if x["status"] == "NE"])
            if rates.get("t_mlp_gpu", {}).get("value") is not None:
                r.metric("transition_with_gpu_mlp_h", round(hours(
                    (rates["t_ridge"]["value"] or 0) + W["mlp_fits"] * rates["t_mlp_gpu"]["value"]), 3))
    cal = calendar(rows)
    if wanted(args, "T03"):
        with Result(args, "T03", "S6", base | {"milestones": [m[0] for m in MILESTONES]}) as r:
            r.metric("calendar", cal)
            r.metric("engineering_weeks_total", "15-20 (SPECIFICATION.md §15)")
            r.metric("data_access", "days to weeks for approvals; 2-12 h of transfer (env §12, step 8)")
            r.note("Engineering effort and data-access approvals dominate the calendar; machine time is a number "
                   "of overnight runs inside M5-M6 and M13-M14.")
    write_markdown(Path(args.out) / "time_model.md", args.run_id, list(rates.values()), rows, cal, smoke_inputs)
    print(f"[T0x] wrote {Path(args.out) / 'time_model.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
