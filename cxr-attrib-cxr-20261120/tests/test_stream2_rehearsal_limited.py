"""Generated controls of the limited synthetic closure under PI D6-Q-OBS B (REV6 as modified by R6-1 to R6-6, C-1 to C-5,
N-1 to N-5, R6-S1 to R6-S7 and R62-1 to R62-2).

Every term, record, read, window, attestation, allocation, accounting view, reservation, receipt and clock here is
generated; nothing is a provider statement, a PI decision, a bill, a credit balance, a window confirmation or an
approval. The profile is the selected R1 profile (N_w=2, P=30, L=30, lambda=120, sigma=30) with the configured snapshot
rate and an egress term that makes E_f the ruling's counterexample, US$0.198934. Every generated PI read states a
strictly positive display unit (usually u = US$0.000001); no dashboard precision or rounding mode is inferred. Exact
zero-uncertainty arithmetic appears only where a test builds a :class:`PiRead` directly, outside the accepted PI-read
pipeline (R6-S6)."""
from __future__ import annotations

import ast
import dataclasses
import datetime
import json
from decimal import Decimal
from pathlib import Path

import pytest
from stream2_rehearsal_fixtures import (
    APP_ID,
    CALL_ID,
    CLOUD_RAW,
    GENERATED,
    GENERATED_COMMIT,
    M4_T0,
    PROCESS,
    RUN,
    WEIGHTS,
    Fit,
    generated,
    provider_readers,
    read_go_ahead,
    read_ledger_row,
    read_rate,
    read_source,
    terms_raw,
)

from cxr_audit.cloud import rehearsal_authority as authority
from cxr_audit.cloud import rehearsal_frame as frame
from cxr_audit.cloud import rehearsal_journal as journal
from cxr_audit.cloud import rehearsal_limited as limited
from cxr_audit.cloud import rehearsal_store as store
from cxr_audit.cloud import rehearsal_terms as terms

FILES = journal.FILES
FIT1, FIT2 = terms.FITS
R1 = {"_kind": "m4", "n_w": 2, "p_s": "30", "l_s": "30", "sigma_s": "30", "lambda_s": "120",
      "egress_usd_per_gib": "0.04", "retention_usd": "0", "other_fees_usd": "0", "cost_rounding_usd": "0.000001"}
T0_S = terms.utc_seconds(M4_T0, "t0")
CREDIT = {"path": "requests/20261025-1830_PI_credit_entry_GENERATED.md", "sha256": "c" * 64}
SOURCE = {"path": "requests/20261025-1820_PI_cost_read_GENERATED.md", "sha256": "d" * 64}
M5 = "e" * 64
ALLOCATION = "alloc-generated-1"
E_F = Decimal("0.198934")
U = "0.000001"                                                      # a generated display unit, never a real one


def refuses(reason):
    return pytest.raises(terms.RehearsalRefusal, match=f"^{reason}:")


def utc(seconds: int) -> str:
    return datetime.datetime.fromtimestamp(seconds, datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_window(raw: bytes) -> limited.PiWindow:
    doc = json.loads(raw)
    assert doc.pop("generated") == GENERATED                         # only generated evidence is ever interpreted
    return limited.PiWindow(**doc)


def pi_read(fit: str, index: int, total: str, *, unit: str | None = U, purpose: str | None = None,
            read: str = "2026-10-25T18:10:00Z", recorded: str = "2026-10-25T18:11:00Z", items: dict | None = None,
            credit: dict | None = None, **changes) -> bytes:
    purpose = purpose or (limited.CLOSING if index == 1 else limited.SUPPLEMENTAL)
    doc = {"schema": limited.PI_READ_SCHEMA, "run_id": RUN, "fit": fit, "app_id": APP_ID, "read_index": index,
           "purpose": purpose, "read_utc": read, "recorded_utc": recorded, "scope": limited.READ_SCOPE,
           "currency": "USD", "display_unit_usd": unit, "total_usd": total, "items": items, "source": dict(SOURCE),
           "credit_entry": credit, "completeness": None, **changes}
    return terms.canonical_bytes(doc, newline=True)


def reads_of(*raws: bytes, fit: str = FIT1) -> tuple[limited.PiRead, ...]:
    return limited.read_pi_reads(raws, tuple(terms.sha256_hex(raw) for raw in raws), run_id=RUN, fit=fit,
                                 app_id=APP_ID)


class Run:
    """What the fits of one generated run share: the one allocation, the accounting view with a durable-reservation
    model (R6-S7), the PI desk's accepted reads, and each reservation's pin of its admission record."""

    def __init__(self, t0_s: int):
        self.allocation = limited.Allocation(ALLOCATION, RUN, terms.FITS, M5)
        self.tail = limited.AccountingTail("0.0310", "0.0000", {}, "100.00", dict(CREDIT), "0", True, utc(t0_s - 1800),
                                           True)
        self.reads: dict[str, list[bytes]] = {FIT1: [], FIT2: []}
        self.pins: dict[bytes, str] = {}
        self.reservations: dict[bytes, bytes] = {}                  # the durable L1 row -> its admission record
        self.fits: dict[str, LimitedFit] = {}                       # each fit of the run, for its current state

    def reserve(self, fit: str, row_raw: bytes, admission: authority.LimitedAdmission) -> None:
        """L1 in the generated model: the row is acknowledged with its pin of the admitting record, and the view now
        holds its projection P once."""
        projected = json.loads(row_raw)["projected_usd"]

        def plus(amount: str) -> str:
            return format(Decimal(amount) + Decimal(projected), "f")

        tail = self.tail
        self.tail = dataclasses.replace(tail, committed_usd=plus(tail.committed_usd),
                                        in_flight_usd=plus(tail.in_flight_usd),
                                        represented_usd={**tail.represented_usd, fit: projected})
        self.pins[row_raw], self.reservations[row_raw] = admission.sha256, admission.record


class LimitedFit:
    """One generated limited_b fit of the run: its own t0, window, read set, capture chain and journal."""

    def __init__(self, tmp_path, fit: str = FIT1, *, t0_offset: int = 0, run: Run | None = None, **term_overrides):
        self.fit, self.t0_s = fit, T0_S + t0_offset
        self.run = run or Run(self.t0_s)
        stamp = utc(self.t0_s).replace("-", "").replace(":", "")
        self.wave, self.app_name = f"REH-{stamp}-{fit}", f"cxr-reh-{stamp}-{fit}-0a1b2c3d"
        self.now = self.t0_s - 120                                   # the preflight runs before L1 at t0 - 60
        self.captured: list[tuple[str, bytes, int]] = []            # the trusted collector's order of capture
        self.damage = None                                           # a generated damaged tail of the capture log
        self.window = {"run_id": RUN, "fit": fit, "start_utc": self.at(-600), "end_utc": self.at(3600),
                       "confirmed_utc": self.at(-900), "reachability": limited.REACHABILITY}
        self.inputs = authority.CheckedInputs(
            go_ahead=read_go_ahead, ledger_row=read_ledger_row, accepted_source=read_source, rate=read_rate,
            clock=lambda: self.now, window=read_window, allocation=lambda: self.run.allocation,
            accounting=lambda: self.run.tail, pi_reads=lambda run_id, fit: tuple(self.run.reads[fit]),
            read_pins=lambda run_id, fit: tuple(terms.sha256_hex(raw) for raw in self.run.reads[fit]),
            capture_log=self.capture_log, admission_pin=lambda row: self.run.pins[row], prior_state=self.prior_state)
        self.run.fits[fit] = self
        self.readers = provider_readers()
        self.terms_raw = terms_raw(**{**R1, **term_overrides})
        self.evidence = {key: generated(doc) for key, doc in {
            "go_ahead": {"run_id": RUN, "waves": {fit: [self.wave, self.app_name]}},
            "ledger_row": {"run_id": RUN, "wave_id": self.wave, "app_name": self.app_name, "projected_usd": "0.2000",
                           "recorded_utc": self.at(-60)},
            "source": {"commit": GENERATED_COMMIT},
            "rate": {"usd_per_s": "0.0006", "observed_date": utc(self.t0_s)[:10]}}.items()}
        root = tmp_path / fit
        self.paths = store.fit_paths(root, RUN, fit)
        self.own = store.acquire_lock(self.paths.locks, "rehearse", process=PROCESS)
        self.journal = store.make_journal_dir(root, RUN, fit)
        self.ctx: authority.FitContext | None = None
        self.admission: authority.LimitedAdmission | None = None

    # -- the shared run state --

    @property
    def tail(self) -> limited.AccountingTail:
        return self.run.tail

    @tail.setter
    def tail(self, value: limited.AccountingTail) -> None:
        self.run.tail = value

    @property
    def allocation(self) -> limited.Allocation:
        return self.run.allocation

    @allocation.setter
    def allocation(self, value: limited.Allocation) -> None:
        self.run.allocation = value

    @property
    def reads(self) -> list[bytes]:
        return self.run.reads[self.fit]

    # -- plumbing --

    def at(self, offset: int) -> str:
        return utc(self.t0_s + offset)

    def clock(self, offset: int) -> None:
        self.now = self.t0_s + offset

    def window_raw(self) -> bytes:
        return generated(self.window)

    def row(self) -> bytes:
        return self.evidence["ledger_row"]

    def kw(self) -> dict:
        return {"own": self.own, "context": self.ctx, "inputs": self.inputs, "readers": self.readers}

    def capture_log(self):
        """The generated trusted collector: one receipt per capture, in capture order, rooted in this fit's J0."""
        j0 = terms.sha256_hex(self.ctx.j0_bytes())
        prev, lines = limited.domain_root(RUN, self.fit, j0), []
        for seq, (name, raw, at_s) in enumerate(self.captured):
            line = limited.receipt_line(run_id=RUN, fit=self.fit, j0_sha256=j0, seq=seq, name=name, raw=raw,
                                        utc_s=at_s, prev=prev)
            lines.append(line)
            prev = terms.sha256_hex(line)
        return iter(lines if self.damage is None else self.damage(lines))

    def prior_state(self, run_id: str, fit: str) -> authority.Authority:
        """The generated trusted current-state boundary (R62-1): the named fit of this run, authorized now."""
        assert run_id == RUN
        return self.run.fits[fit].authorize()

    def raw(self, name: str) -> bytes:
        return (self.journal / name).read_bytes()

    def sha(self, name: str) -> str:
        return terms.sha256_hex(self.raw(name))

    def put(self, name: str, raw: bytes, offset: int | None = None) -> None:
        store.raw_exclusive(self.journal / name, raw)
        if offset is not None:
            self.captured.append((name, raw, self.t0_s + offset))

    def record(self, key: str, name: str, offset: int | None = None, **fields) -> dict:
        doc = {"schema": authority.RECORD_SCHEMAS[key], "run_id": RUN, "fit": self.fit, **fields}
        self.put(name, terms.canonical_bytes(doc, newline=True), offset)
        return doc

    def marker(self, **changes) -> dict:
        values = {"task_id": "ta-1", "input_id": "in-1", "function_call_id": CALL_ID, "container_utc": self.at(5),
                  "nonce": "0" * 31 + "1", **changes}
        return frame.make_marker(run_id=RUN, fit=self.fit, **values)

    def authorize(self) -> authority.Authority:
        return authority.authorize(self.paths, context=self.ctx, inputs=self.inputs, readers=self.readers)

    # -- admission, the reservation, the live path and the stop --

    def preflight(self, prior=None, **changes) -> authority.LimitedAdmission:
        values = {"run_id": RUN, "fit": self.fit, "weights_length": len(WEIGHTS), "cloud_raw": CLOUD_RAW,
                  "terms_raw": self.terms_raw, "terms_sha256": terms.sha256_hex(self.terms_raw),
                  "go_ahead_raw": self.evidence["go_ahead"], "source_raw": self.evidence["source"],
                  "rate_raw": self.evidence["rate"], "window_raw": self.window_raw(), "inputs": self.inputs,
                  "prior": prior, **changes}
        return authority.limited_preflight(**values)

    def reserve(self, admission: authority.LimitedAdmission) -> authority.LimitedAdmission:
        self.run.reserve(self.fit, self.row(), admission)
        self.admission = admission
        return admission

    def admitted(self, prior=None) -> authority.LimitedAdmission:
        """The preflight, then the modeled durable L1 that pins the admission it decided on."""
        return self.reserve(self.preflight(prior))

    def context(self, admission, **changes) -> authority.FitContext:
        values = {"run_id": RUN, "fit": self.fit, "t0_utc": self.at(0), "weights_length": len(WEIGHTS),
                  "cloud_raw": CLOUD_RAW, "terms_raw": self.terms_raw, "terms_sha256": terms.sha256_hex(self.terms_raw),
                  "go_ahead_raw": self.evidence["go_ahead"], "ledger_row_raw": self.row(),
                  "source_raw": self.evidence["source"], "rate_raw": self.evidence["rate"], "inputs": self.inputs,
                  "admission": admission, "admission_raw": None if admission is None else admission.record,
                  "window_raw": self.window_raw(), **changes}
        return authority.fit_context(**values)

    def recovery(self, **changes) -> authority.FitContext:
        """G-1: the stop-only context rebuilt from what L1 fixed, with the durable record the reservation holds."""
        values = {"run_id": RUN, "fit": self.fit, "t0_utc": self.at(0), "weights_length": len(WEIGHTS),
                  "cloud_raw": CLOUD_RAW, "terms_raw": self.terms_raw, "terms_sha256": terms.sha256_hex(self.terms_raw),
                  "go_ahead_raw": self.evidence["go_ahead"], "ledger_row_raw": self.row(),
                  "source_raw": self.evidence["source"], "rate_raw": self.evidence["rate"], "inputs": self.inputs,
                  "admission_raw": self.run.reservations[self.row()], "window_raw": self.window_raw(), **changes}
        return authority.stop_context(**values)

    def use(self) -> int:
        return authority.limited_use_check(self.ctx, self.inputs, self.row())

    def admit(self, prior=None) -> None:
        self.ctx = self.context(self.admitted(prior))
        assert self.use() == self.now                               # the at-use checks pass before J0

    def live(self, *, streams: tuple[str | None, ...] = (None,)) -> None:
        """J0 to J6 ``completed``: J0 captured at t0 + 1, then J2, the streams and the published weight frame."""
        self.put(FILES["J0"], self.ctx.j0_bytes(), 1)
        self.clock(150)
        self.record("J2", FILES["J2"], j0_sha256=self.sha(FILES["J0"]), app_name=self.app_name, app_id=APP_ID)
        for n, text in enumerate(streams, 1):
            line = frame.marker_line(self.marker())
            self.put(journal.numbered_name("STREAM", n), (f"noise\n{line}\n" if text is None else text).encode())
        weight_frame = frame.weight_frame(run_id=RUN, fit=self.fit, marker=self.marker(), weights=WEIGHTS,
                                          f_cap=self.ctx.lifecycle.f_cap)
        j3_raw, _ = authority.record_received(self.paths, received=weight_frame, **self.kw())
        verified, j3v_raw, _ = authority.validate_received(self.paths, j3_raw=j3_raw, **self.kw())
        authority.publish(self.paths, verified=verified, j3v_raw=j3v_raw, **self.kw())
        authority.write_outcome(self.paths, outcome="completed", by="client", **self.kw())

    def stop(self, *, branch: str = "after_outcome") -> None:
        identity = self.sha(FILES["J2"])
        self.record("J7I", journal.numbered_name("J7I", 1), 180, round=1, app_id=APP_ID, identity_sha256=identity,
                    branch=branch, outcome_sha256=self.sha(FILES["J6"]) if branch == "after_outcome" else None)
        self.put(journal.numbered_name("J7R", 1), generated({"app_id": APP_ID, "state": "stopped"}), 190)
        self.record("J8", FILES["J8"], 200, round=1, intent_sha256=self.sha(journal.numbered_name("J7I", 1)),
                    raw_sha256=self.sha(journal.numbered_name("J7R", 1)), app_id=APP_ID, identity_sha256=identity)
        self.clock(250)

    # -- the PI reads, the closure and the later records --

    def read(self, total: str, *, read: int = 300, recorded: int = 400, **changes) -> bytes:
        raw = pi_read(self.fit, len(self.reads) + 1, total, read=self.at(read), recorded=self.at(recorded), **changes)
        self.reads.append(raw)
        return raw

    def close(self, *, now: int = 700, capture: int = 710) -> dict:
        self.clock(now)
        doc = authority.write_limited_closure(self.paths, **self.kw())
        self.captured.append((FILES["J12L"], self.raw(FILES["J12L"]), self.t0_s + capture))
        self.clock(max(now, capture) + 50)
        return doc

    def post(self, *, now: int, capture: int) -> dict:
        self.clock(now)
        doc = authority.write_post_closure(self.paths, **self.kw())
        name = journal.numbered_name("PCC", doc["n"])
        self.captured.append((name, self.raw(name), self.t0_s + capture))
        self.clock(max(now, capture) + 50)
        return doc

    def closed(self, total: str = "0.198933", **read) -> dict:
        self.admit()
        self.live()
        self.stop()
        self.read(total, **read)
        return self.close()


def credit_read(fit: LimitedFit, total: str = "0.198933", **changes) -> bytes:
    values = {"read": 900, "recorded": 950, "purpose": limited.PRE_FIT2_CREDIT, "credit": dict(CREDIT), **changes}
    return fit.read(total, **values)


def first_ready(tmp_path, *, t0_offset: int = 0) -> LimitedFit:
    """Fit 1 closed limited with its fresh credit-bound read recorded."""
    first = LimitedFit(tmp_path, t0_offset=t0_offset)
    first.closed()
    credit_read(first)
    first.post(now=1000, capture=1010)
    return first


def two_fits(tmp_path, *, t0_offset: int = 0) -> tuple[LimitedFit, LimitedFit]:
    """Fit 1 ready; fit 2 admitted on fit 1's current authority after it, closed on one read."""
    first = first_ready(tmp_path, t0_offset=t0_offset)
    second = LimitedFit(tmp_path, FIT2, t0_offset=t0_offset + 1500, run=first.run)
    second.admit(prior=first.authorize())
    second.live()
    second.stop()
    second.read("0.150000")
    second.close()
    return first, second


def summaries(first: LimitedFit, second: LimitedFit) -> list[dict]:
    return [first.authorize().limited, second.authorize().limited]


def runl(states, **changes) -> bytes:
    values = {"run_id": RUN, "allocation_id": ALLOCATION, "m5_sha256": M5, "summaries": states, **changes}
    return terms.canonical_bytes(limited.completion_record(**values), newline=True)


def check_runl(raw, states, **changes) -> Decimal:
    values = {"run_id": RUN, "allocation_id": ALLOCATION, "m5_sha256": M5, "summaries": states, **changes}
    return limited.check_completion(raw, **values)


def reason(result, name):
    grant = result.grants[name]
    return None if grant.granted else grant.reason


# ---- the R1 profile, H = 585 and the money (R6-1, R6-4, C-1, R6-S6) ----

def test_the_r1_profile_gives_h_585_x_f_300_and_the_counterexample_envelope(tmp_path):
    fit = LimitedFit(tmp_path)
    fit.admit()
    life, env = fit.ctx.lifecycle, fit.ctx.envelope
    assert (life.horizon_s, life.per_attempt_s, life.n_total, life.x_f_s) == (585, 150, 2, 300)
    assert env.rate_usd_per_s == terms.pinned_configured_rate(CLOUD_RAW)            # r = max(fresh, configured)
    assert (env.compute_usd, env.egress_usd, env.total_usd) == (Decimal("0.188934"), Decimal("0.010000"), E_F)
    assert limited.reservation(env.total_usd) == Decimal("0.1990")


@pytest.mark.parametrize(("total", "items", "interval", "numerator"), [
    ("0.198933", None, ["315.876499", "315.879676"], "total_unitemized"),             # v + u = E_f exactly
    ("0.198933", {"compute": "0.188934", "egress": "0.009999"}, ["299.999470", "300.002647"], "compute_item"),
    ("0.198934", {"compute": "0.188934", "egress": "0.010000"}, ["299.999470", "300.002647"], "compute_item"),
])
def test_a_lawful_bounded_charge_closes_without_a_seconds_breach(tmp_path, total, items, interval, numerator):
    fit = LimitedFit(tmp_path)
    if total == "0.198934":
        fit.terms_raw = terms_raw(**{**R1, "egress_usd_per_gib": "0.040004"})       # E_f covers the rounded compute
    doc = fit.closed(total, items=items)
    assert fit.authorize().granted("closed_limited") and doc["status"] == limited.CLOSURE_STATUS
    q = doc["claims"]["charge_quotient"]
    assert (q["seconds_interval"], q["numerator"], q["proves_billed_seconds"]) == (interval, numerator, False)
    assert Decimal(q["seconds_interval"][1]) > 300 and doc["provenance"]["charge_quotient"] == limited.DERIVED_FROM_CHARGE
    assert doc["claims"]["seconds_scope_300_held"] is None and "seconds_scope_300_held" in doc["gaps"]
    assert doc["claims"]["money_check"] == limited.PASS and doc["claims"]["display_unit_usd"] == U


@pytest.mark.parametrize(("total", "unit", "items", "expected"), [
    ("0.198936", U, None, "envelope_breach"),                                    # v - u one micro-dollar over E_f
    ("0.198000", U, {"compute": "0.188001", "egress": "0.009999"}, None),
    ("0.198002", U, {"compute": "0.188000", "egress": "0.010002"}, "envelope_breach"),   # egress over its bound
    ("0.197937", U, {"compute": "0.188937", "egress": "0.009000"}, "envelope_breach"),   # compute + rounding
    ("0.188934", U, {"compute": "0.188934"}, None),                                      # within the rounding
    ("0.20", "0.01", None, "cost_indeterminate"),                     # [0.19, 0.21] straddles E_f = 0.198934
    ("0.15", "0.01", None, None),                                     # 0.16 <= E_f: a clear PASS
    ("0.25", "0.01", None, "envelope_breach"),                        # 0.24 > E_f: a confirmed BREACH
    ("0.198934", U, None, "cost_indeterminate"),                      # E_f itself with any positive unit cannot PASS
    ("0.10", None, None, "cost_indeterminate"),                       # no supported unit: never PASS
    ("0.198934", "0", None, "display_unit_invalid"),                  # zero uncertainty is no PI observation
    ("0.205", "0.01", None, "cost_read_invalid"),                     # more places than the displayed unit
    ("0.100000", U, {"compute": "0.050000", "gpu_tax": "0.050000"}, "cost_item_unmapped"),
    ("0.100000", U, {"compute": "0.050000"}, "cost_read_invalid"),            # items disagree with the total
])
def test_money_checks_are_three_valued_on_a_positive_unit(tmp_path, total, unit, items, expected):
    fit = LimitedFit(tmp_path)
    fit.admit()
    fit.live()
    fit.stop()
    fit.read(total, unit=unit, items=items)
    fit.clock(700)
    if expected is None:
        authority.write_limited_closure(fit.paths, **fit.kw())
        return
    with refuses(expected):
        authority.write_limited_closure(fit.paths, **fit.kw())
    assert reason(fit.authorize(), "closed_limited") == expected and not (fit.journal / FILES["J12L"]).exists()


@pytest.mark.parametrize("unit", ["0", "0.000000", "-0.01", "0.05", "0.010", "1.0", "1e-2", "0.25", 1, ""])
def test_a_display_unit_is_a_strictly_positive_power_of_ten_written_exactly(unit):
    with refuses("display_unit_invalid"):
        reads_of(pi_read(FIT1, 1, "0", unit=unit))


@pytest.mark.parametrize("unit", ["0.000001", "0.01", "1", "10"])
def test_supported_display_units_are_accepted_as_displayed(unit):
    (read,) = reads_of(pi_read(FIT1, 1, "0", unit=unit))
    assert read.unit == Decimal(unit) and read.upper == Decimal(unit)


@pytest.mark.parametrize(("total", "items", "check", "liability"), [
    ("0.198933", None, limited.PASS, "0.1990"),                       # v + u = E_f
    ("0.198934", None, limited.INDETERMINATE, "0.1990"),              # v + u over E_f, v - u under it
    ("0.198935", None, limited.INDETERMINATE, "0.1990"),              # v - u = E_f is not beyond it
    ("0.198936", None, limited.BREACH, "0.1990"),                     # v - u over E_f; R_f still bounds v + u
    ("0.199000", None, limited.BREACH, "0.199001"),                   # v + u over R_f raises L_f
    ("0.188934", {"compute": "0.188934"}, limited.PASS, "0.1990"),    # compute v + u = its bound plus the rounding
    ("0.188935", {"compute": "0.188935"}, limited.INDETERMINATE, "0.1990"),
    ("0.188937", {"compute": "0.188937"}, limited.BREACH, "0.1990"),
])
def test_positive_unit_boundaries_for_totals_components_and_liability(total, items, check, liability):
    (read,) = reads_of(pi_read(FIT1, 1, total, items=items))
    assert limited.money_check(read, _envelope(), Decimal(U))[0] == check
    assert limited.liability(E_F, [read]) == Decimal(liability)


def test_exact_zero_uncertainty_is_pure_generated_arithmetic_only():
    exact = limited.PiRead("a" * 64, 1, limited.CLOSING, "2026-10-25T18:10:00Z", "2026-10-25T18:11:00Z", E_F,
                           Decimal(0), None, None)                    # built directly: never an accepted PI read
    assert limited.money_check(exact, _envelope(), Decimal(U)) == (limited.PASS, None)
    with refuses("display_unit_invalid"):
        reads_of(pi_read(FIT1, 1, "0.198934", unit="0"))


def test_a_zero_read_still_contributes_its_unit_and_never_releases_the_reservation():
    small = dataclasses.replace(_envelope(), total_usd=Decimal("0.005"))
    zero = reads_of(pi_read(FIT1, 1, "0.00", unit="0.01"))
    assert limited.liability(small.total_usd, zero) == Decimal("0.01")              # max(R_f = 0.0050, 0 + u)
    assert limited.liability(E_F, zero) == Decimal("0.1990")                        # max(R_f, u)
    assert limited.liability(E_F, reads_of(pi_read(FIT1, 1, "0.10", unit=None))) is None    # unbounded: holds


def test_the_fit_and_allocation_caps_are_exact_and_separate_from_the_envelope():
    env = dataclasses.replace(_envelope(), total_usd=Decimal("3.00"))
    read = reads_of(pi_read(FIT1, 1, "2.500002"))[0]
    assert limited.money_check(read, env, Decimal(0)) == (limited.BREACH, "fit_usd_cap")
    allocation = limited.Allocation(ALLOCATION, RUN, terms.FITS, M5)
    assert limited.allocation_check(allocation, run_id=RUN, fit=FIT2, liabilities={FIT1: Decimal("2.50")},
                                    new_usd=Decimal("2.50"))["allocation_total_usd"] == "5.00"
    with refuses("usd_ceiling"):
        limited.allocation_check(allocation, run_id=RUN, fit=FIT2, liabilities={FIT1: Decimal("2.500001")},
                                 new_usd=Decimal("2.50"))
    with refuses("fit_usd_cap"):
        limited.allocation_check(allocation, run_id=RUN, fit=FIT1, liabilities={}, new_usd=Decimal("2.500001"))


def _envelope() -> terms.Envelope:
    raw = terms_raw(**R1)
    t = terms.read_terms(raw, terms.sha256_hex(raw), purpose=terms.REHEARSAL_PURPOSE)
    return terms.fit_envelope(FIT1, t, terms.pinned_configured_rate(CLOUD_RAW), weights_length=len(WEIGHTS))


# ---- reservations and liability (R6-2, C-1) ----

@pytest.mark.parametrize("totals", [("0",), ("0.150000", "0.100000"), ("0.198933", "0", "0.000001")])
def test_zero_and_decreasing_reads_never_release_the_reservation(totals):
    raws = [pi_read(FIT1, n, total) for n, total in enumerate(totals, 1)]
    assert limited.liability(E_F, reads_of(*raws)) == Decimal("0.1990") == limited.reservation(E_F)


def test_a_later_larger_read_raises_the_liability_and_holds_advancement(tmp_path):
    fit = LimitedFit(tmp_path)
    j12l = fit.closed("0")
    before = fit.raw(FILES["J12L"])
    fit.read("0.25", unit="0.01", read=900, recorded=950)
    pcc = fit.post(now=1000, capture=1010)
    result = fit.authorize()
    state = result.limited
    assert (pcc["check"], pcc["contradiction"], pcc["liability_after_usd"]) == (limited.BREACH, "envelope_breach",
                                                                                "0.26")
    assert state["liability_usd"] == "0.26" and state["contradiction"] == "envelope_breach"
    assert fit.raw(FILES["J12L"]) == before and result.granted("closed_limited")        # J12L preserved, not reopened
    assert j12l["claims"]["liability_usd"] == "0.1990"
    with refuses("prior_fit_contradicted"):
        LimitedFit(tmp_path, FIT2, t0_offset=1500, run=fit.run).preflight(prior=result)


def test_an_indeterminate_later_read_holds_advancement(tmp_path):
    fit = first_ready(tmp_path)
    fit.read("0.20", unit="0.01", read=960, recorded=970)
    pcc = fit.post(now=1100, capture=1110)
    state = fit.authorize().limited
    assert pcc["check"] == limited.INDETERMINATE and pcc["contradiction"] is None and state["indeterminate"] is True
    with refuses("cost_indeterminate"):
        LimitedFit(tmp_path, FIT2, t0_offset=1500, run=fit.run).preflight(prior=fit.authorize())


def test_an_unrecorded_later_read_counts_and_holds_until_its_record_is_appended(tmp_path):
    fit = LimitedFit(tmp_path)
    fit.closed()
    credit_read(fit)
    state = fit.authorize().limited
    assert state["pending"] == 1 and state["closed"] is True
    with refuses("prior_fit_held"):
        LimitedFit(tmp_path, FIT2, t0_offset=1500, run=fit.run).preflight(prior=fit.authorize())


def test_the_effective_view_counts_excess_liability_once_or_holds():
    tail = limited.AccountingTail("1.0000", "0.4000", {FIT1: "0.1000"}, "50.00", dict(CREDIT), "0", True,
                                  "2026-10-25T17:30:00Z", True)
    view = limited.effective_view(tail, {FIT1: Decimal("0.1990")})
    assert (view["committed_usd"], view["in_flight_usd"], view["excess_usd"]) == (
        Decimal("1.0990"), Decimal("0.4990"), Decimal("0.0990"))                       # +0.0990, never +0.1990
    covered = limited.effective_view(dataclasses.replace(tail, represented_usd={FIT1: "0.2000"}),
                                     {FIT1: Decimal("0.1990")})
    assert covered["excess_usd"] == 0 and covered["committed_usd"] == Decimal("1.0000")
    for broken in (dataclasses.replace(tail, complete=False), dataclasses.replace(tail, represented_usd={}),
                   dataclasses.replace(tail, committed_usd="1e3"), dataclasses.replace(tail, credit_entry={})):
        with refuses("accounting_incomplete"):
            limited.effective_view(broken, {FIT1: Decimal("0.1990")})
    policy = limited.guard_policy({"budget": {"cap_usd": 200.0, "safety_factor": 1.5, "storage_reserve_usd": 10.0,
                                              "credits_only": True}})
    assert limited.guard(view, policy, new_usd=E_F)["guarded_usd"] == "0.2984010"
    with refuses("budget_guard"):
        limited.guard({**view, "credits_usd": Decimal("10.9473")}, policy, new_usd=E_F)


def test_the_limited_boundaries_are_unavailable_by_default(tmp_path):
    production = authority.CheckedInputs()
    assert all(getattr(production, name) is None for name in (
        "window", "allocation", "accounting", "pi_reads", "read_pins", "capture_log", "admission_pin", "prior_state"))
    for name in ("accounting", "allocation", "window"):
        fit = LimitedFit(tmp_path / name)
        fit.inputs = dataclasses.replace(fit.inputs, **{name: None})
        with refuses("authority_unavailable"):
            fit.preflight()


def test_usd5_belongs_to_the_allocation_and_a_new_run_id_creates_no_authority(tmp_path):
    fit = LimitedFit(tmp_path)
    fit.allocation = limited.Allocation(ALLOCATION, "reh-test-2", terms.FITS, M5)    # bound to another run
    with refuses("allocation_unbound"):
        fit.preflight()
    fit.allocation = limited.Allocation(ALLOCATION, RUN, (FIT2, FIT1), M5)
    with refuses("allocation_unbound"):
        fit.preflight()
    allocation = limited.Allocation(ALLOCATION, RUN, terms.FITS, M5)
    with refuses("allocation_order"):
        limited.allocation_check(allocation, run_id=RUN, fit=FIT2, liabilities={}, new_usd=E_F)


# ---- the US$0 cash attestation (C-3) ----

@pytest.mark.parametrize(("change", "expected"), [
    ({}, None),
    ({"cash_limit_usd": "0.00"}, None),
    ({"cash_limit_usd": "0.01"}, "cash_limit_unattested"),
    ({"credits_only": False}, "cash_limit_unattested"),
    ({"attested_utc": "2026-10-25T15:57:59Z"}, "cash_limit_unattested"),       # more than 2 hours before
    ({"attested_utc": "2026-10-25T18:00:00Z"}, "cash_limit_unattested"),       # after the preflight
    ({"cash_limit_usd": "none"}, "cash_limit_unattested"),
])
def test_each_l1_needs_a_fresh_pi_attestation_of_a_usd0_cash_limit(tmp_path, change, expected):
    fit = LimitedFit(tmp_path)
    fit.tail = dataclasses.replace(fit.tail, **change)
    if expected is not None:
        with refuses(expected):
            fit.preflight()
        return
    fit.admit()
    cash = fit.ctx.limited["cash_limit"]
    assert cash["software_account_setting_verification"] == "UNAVAILABLE" and cash["source"] == CREDIT


def test_an_attestation_stale_at_l1_refuses_the_context(tmp_path):
    fit = LimitedFit(tmp_path)
    fit.tail = dataclasses.replace(fit.tail, attested_utc=fit.at(-60 - 7201))   # stale at L1 (t0 - 60) by 1 s
    fit.now = fit.t0_s - 61                                                      # the preflight exactly 2 h after it
    admission = fit.admitted()
    with refuses("admission_unbound"):
        fit.context(admission)


# ---- the read schedule and pins (R6-3, N-5) ----

def test_the_full_two_fit_schedule_completes_with_fit2_closing_on_one_read(tmp_path):
    first, second = two_fits(tmp_path)
    s1, s2 = summaries(first, second)
    assert [read["purpose"] for read in s1["reads"]] == [limited.CLOSING, limited.PRE_FIT2_CREDIT]
    assert [read["purpose"] for read in s2["reads"]] == [limited.CLOSING]
    record = limited.completion_record(run_id=RUN, allocation_id=ALLOCATION, m5_sha256=M5, summaries=[s1, s2])
    assert record["satisfies"] == limited.SATISFIES and record["study_wave_go_ahead"] is False
    assert record["run_liability_usd"] == "0.3980" and "charges_outside_app_scope" in record["not_resolved"]
    assert check_runl(terms.canonical_bytes(record, newline=True), [s1, s2]) == Decimal("0.3980")
    assert second.ctx.limited["prior"] == limited.prior_binding(s1) and s2["prior"] == limited.prior_binding(s1)
    assert (s1["run_id"], s1["allocation_id"], s1["m5_sha256"]) == (RUN, ALLOCATION, M5)
    assert s1["admission_sha256"] == first.admission.sha256 and s1["j0_sha256"] == first.sha(FILES["J0"])


def test_supplemental_reads_have_no_index_limit_and_are_never_discarded(tmp_path):
    fit = LimitedFit(tmp_path)
    fit.closed()
    credit_read(fit)
    fit.read("0.100000", read=1100, recorded=1150)
    fit.read("0.000000", read=1300, recorded=1350)
    for n in range(3):
        fit.post(now=1400 + 100 * n, capture=1410 + 100 * n)
    state = fit.authorize().limited
    assert [read["read_index"] for read in state["reads"]] == [1, 2, 3, 4] and state["pending"] == 0
    assert [read["purpose"] for read in state["reads"]][2:] == [limited.SUPPLEMENTAL] * 2
    assert len(state["post_closure"]) == 3 and state["liability_usd"] == "0.1990"
    raws = tuple(pi_read(FIT1, n, "0.1") for n in range(1, limited.READS_MAX + 2))
    with refuses("boundary_invalid"):
        reads_of(*raws)


@pytest.mark.parametrize(("fit_name", "purposes", "expected"), [
    (FIT1, [limited.CLOSING, limited.PRE_FIT2_CREDIT], None),
    (FIT2, [limited.CLOSING, limited.SUPPLEMENTAL], None),                    # a later fit-2 observation is kept
    (FIT2, [limited.CLOSING, limited.PRE_FIT2_CREDIT], "cost_read_invalid"),  # fit 2 never names a credit entry
    (FIT1, [limited.PRE_FIT2_CREDIT], "cost_read_invalid"),                   # read 1 always closes
    (FIT1, [limited.SUPPLEMENTAL], "cost_read_invalid"),
    (FIT1, [limited.CLOSING, limited.PRE_FIT2_CREDIT, limited.PRE_FIT2_CREDIT], "cost_read_invalid"),
    (FIT1, [limited.CLOSING, "required_second"], "cost_read_invalid"),
])
def test_only_one_later_first_fit_read_is_the_fresh_credit_bound_read(fit_name, purposes, expected):
    raws = [pi_read(fit_name, n, "0.1", purpose=purpose,
                    credit=dict(CREDIT) if purpose == limited.PRE_FIT2_CREDIT else None)
            for n, purpose in enumerate(purposes, 1)]
    if expected is None:
        assert len(reads_of(*raws, fit=fit_name)) == len(purposes)
        return
    with refuses(expected):
        reads_of(*raws, fit=fit_name)


@pytest.mark.parametrize(("change", "expected"), [
    ({"token": "secret-looking"}, "cost_read_invalid"),             # no extra field is admitted
    ({"completeness": "COMPLETE"}, "cost_read_invalid"),            # completeness is never claimed
    ({"scope": "ACCOUNT"}, "cost_read_invalid"),
    ({"currency": "EUR"}, "cost_read_invalid"),
    ({"source": {"path": "../outside.md", "sha256": "d" * 64}}, "cost_read_invalid"),
    ({"credit_entry": dict(CREDIT)}, "cost_read_invalid"),          # the closing read names no credit entry
    ({"app_id": "ap-other"}, "cost_read_unbound"),
    ({"read_index": 2}, "cost_read_invalid"),
    ({"read_utc": "2026-10-25T18:12:00Z"}, "cost_timing"),          # recorded before it was read
])
def test_a_read_record_is_exact(change, expected):
    with refuses(expected):
        reads_of(pi_read(FIT1, 1, "0.1", **change))


def test_reads_are_accepted_only_through_their_expected_pins(tmp_path):
    raw = pi_read(FIT1, 1, "0.1")
    with refuses("cost_read_unpinned"):
        limited.read_pi_reads((raw,), ("0" * 64,), run_id=RUN, fit=FIT1, app_id=APP_ID)
    with refuses("cost_read_unpinned"):
        limited.read_pi_reads((raw,), (), run_id=RUN, fit=FIT1, app_id=APP_ID)
    fit = LimitedFit(tmp_path)
    fit.admit()
    fit.live()
    fit.stop()
    fit.read("0.1")
    fit.inputs = dataclasses.replace(fit.inputs, read_pins=None)               # a self-consistent file is not enough
    fit.clock(700)
    with refuses("authority_unavailable"):
        authority.write_limited_closure(fit.paths, **fit.kw())
    assert fit.authorize().limited is None


@pytest.mark.parametrize(("credit", "read_at", "expected"), [
    ({"path": CREDIT["path"], "sha256": "f" * 64}, 900, "credit_entry_unbound"),   # another credit entry
    (dict(CREDIT), 1450, "cost_timing"),                                           # after this L1's preflight
    (dict(CREDIT), 650, "cost_timing"),                                            # before fit 1's closure
])
def test_the_fresh_read_binds_the_consumed_credit_entry_between_closure_and_l1(tmp_path, credit, read_at, expected):
    first = LimitedFit(tmp_path)
    first.closed()
    credit_read(first, read=read_at, recorded=max(read_at, 950), credit=credit)
    first.post(now=1460, capture=1470)
    second = LimitedFit(tmp_path, FIT2, t0_offset=1600, run=first.run)
    second.now = first.t0_s + 1400 if read_at == 1450 else second.now
    with refuses(expected):
        second.preflight(prior=first.authorize())


def test_advancement_refuses_a_missing_fresh_read_and_a_hand_built_prior(tmp_path):
    first = LimitedFit(tmp_path)
    first.closed()
    s1 = first.authorize().limited
    second = LimitedFit(tmp_path, FIT2, t0_offset=1500, run=first.run)
    with refuses("credit_entry_unbound"):
        second.preflight(prior=first.authorize())
    with refuses("completion_pending"):
        limited.completion_record(run_id=RUN, allocation_id=ALLOCATION, m5_sha256=M5, summaries=[s1, s1])
    with refuses("prior_fit_unbound"):
        second.preflight(prior=dataclasses.replace(first.authorize()))       # a copy is unchecked
    with refuses("prior_fit_unbound"):
        second.preflight()
    with refuses("prior_fit_unbound"):
        LimitedFit(tmp_path / "fresh").preflight(prior=first.authorize())    # the first fit has no prior


def test_a_later_report_after_completion_raises_liability_and_a_breach_blocks_while_the_record_stays(tmp_path):
    first, second = two_fits(tmp_path)
    raw = runl(summaries(first, second))
    j12l = second.raw(FILES["J12L"])
    second.read("0.19", unit="0.0001", read=900, recorded=950)          # a later supplemental report, PASS
    second.post(now=1000, capture=1010)
    later = summaries(first, second)
    assert later[1]["liability_usd"] == "0.1990" and check_runl(raw, later) == Decimal("0.3980")
    second.read("0.30", unit="0.01", read=1100, recorded=1150)          # a later charge over E_2
    pcc = second.post(now=1200, capture=1210)
    late = summaries(first, second)
    assert pcc["contradiction"] == "envelope_breach" and late[1]["liability_usd"] == "0.31"
    with refuses("completion_contradicted"):
        check_runl(raw, late)
    assert second.raw(FILES["J12L"]) == j12l and second.authorize().granted("closed_limited")


# ---- a current prior and one identity through the transition and RUNL (R6-S3, R6-S4) ----

@pytest.mark.parametrize("later", ["larger_unrecorded", "breach_recorded", "indeterminate_recorded", "pass_recorded"])
def test_a_cached_first_fit_authority_never_admits_the_second_fit_after_a_later_read(tmp_path, later):
    first = first_ready(tmp_path)
    cached = first.authorize()
    total, unit = {"larger_unrecorded": ("0.25", "0.01"), "breach_recorded": ("0.25", "0.01"),
                   "indeterminate_recorded": ("0.20", "0.01"), "pass_recorded": ("0.100000", U)}[later]
    first.read(total, unit=unit, read=1100, recorded=1150)
    if later.endswith("_recorded"):
        first.post(now=1200, capture=1210)
    second = LimitedFit(tmp_path, FIT2, t0_offset=1500, run=first.run)
    with refuses("prior_fit_stale"):
        second.preflight(prior=cached)                               # checked, but derived before the later read
    current = {"larger_unrecorded": "prior_fit_contradicted", "breach_recorded": "prior_fit_contradicted",
               "indeterminate_recorded": "cost_indeterminate", "pass_recorded": None}[later]
    if current is None:
        second.admit(prior=first.authorize())                       # a genuinely current complete prior admits
        assert second.ctx.limited["prior"]["reads"] == [terms.sha256_hex(raw) for raw in first.reads]
        return
    with refuses(current):
        second.preflight(prior=first.authorize())


@pytest.mark.parametrize("change", [{"allocation_id": "alloc-generated-2"}, {"m5_sha256": "f" * 64}])
def test_the_second_fit_is_admitted_only_under_the_first_fits_allocation_and_m5(tmp_path, change):
    first = first_ready(tmp_path)
    prior = first.authorize()
    second = LimitedFit(tmp_path, FIT2, t0_offset=1500, run=first.run)
    first.run.allocation = dataclasses.replace(first.run.allocation, **change)
    with refuses("allocation_unbound"):
        second.preflight(prior=prior)


def test_runl_binds_one_run_allocation_and_m5_and_the_admitted_transition(tmp_path):
    first, second = two_fits(tmp_path / "a")
    states = summaries(first, second)
    raw = runl(states)
    for change in ({"run_id": "reh-test-2"}, {"allocation_id": "alloc-generated-2"}, {"m5_sha256": "f" * 64}):
        with refuses("completion_unbound"):
            runl(states, **change)
        with refuses("completion_unbound"):
            check_runl(raw, states, **change)
        relabelled = [{**state, **change} for state in states]      # summaries relabelled into another identity
        with refuses("completion_unbound"):
            check_runl(raw, relabelled)
    _, other_second = two_fits(tmp_path / "b", t0_offset=100)
    mixed = [states[0], other_second.authorize().limited]           # same identity, admitted on another fit 1
    with refuses("completion_unbound"):
        runl(mixed)
    with refuses("completion_unbound"):
        check_runl(raw, mixed)
    with refuses("completion_unbound"):
        runl(list(reversed(states)))
    assert check_runl(raw, states) == Decimal("0.3980")             # the matching positive


# ---- immutable checked authority (R6-S2) ----

@pytest.mark.parametrize("path", [("allocation", "m5_sha256"), ("allocation", "allocation_id"),
                                  ("cash_limit", "attested_utc"), ("window", "end_utc"), ("credit_entry", "sha256"),
                                  ("operator", "role"), ("acceptance_authority", 0, "sha256")])
def test_a_detached_copy_never_changes_the_checked_admission(tmp_path, path):
    fit = LimitedFit(tmp_path)
    fit.admit()
    j0, block = fit.ctx.j0_bytes(), fit.ctx.limited
    copy = fit.ctx.limited
    target = copy
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = "f" * 64
    assert copy != block and fit.ctx.limited == block == json.loads(fit.admission.record)["limited"]
    assert fit.ctx.j0_bytes() == j0 and fit.ctx.admission_raw == fit.admission.record
    fit.live()
    assert fit.authorize().granted("j0")


def test_a_detached_summary_never_changes_the_prior_authority(tmp_path):
    first = first_ready(tmp_path)
    prior = first.authorize()
    state = prior.limited
    state["reads"][1]["credit_entry"]["sha256"] = "f" * 64
    state["liability_usd"], state["allocation_id"] = "0", "alloc-generated-2"
    assert prior.limited["reads"][1]["credit_entry"] == CREDIT and prior.limited["liability_usd"] == "0.1990"
    second = LimitedFit(tmp_path, FIT2, t0_offset=1500, run=first.run)
    second.admit(prior=prior)
    assert second.ctx.limited["prior"]["liability_usd"] == "0.1990"


# ---- window, order, the pre-L1 record, the reservation and time (R6-4, C-4, C-5, N-1, R6-S7) ----

@pytest.mark.parametrize(("change", "expected"), [
    ({"end_utc": 584}, "window_too_short"),                 # L1 + H = t0 + 525 fits, the planned t0 + 585 does not
    ({"end_utc": 585}, None),
    ({"start_utc": -50}, "window_not_open"),
    ({"confirmed_utc": -55}, "window_not_confirmed"),
    ({"fit": FIT2}, "window_unbound"),
    ({"reachability": "UNSTATED"}, "window_unbound"),
])
def test_the_window_covers_l1_plus_h_and_t0_plus_h_from_the_checked_terms(tmp_path, change, expected):
    fit = LimitedFit(tmp_path)
    fit.window.update({key: (fit.at(value) if key.endswith("_utc") else value) for key, value in change.items()})
    if expected is None:
        fit.ctx = fit.context(fit.admitted())
        assert fit.ctx.limited["window"]["end_utc"] == fit.at(585)
        return
    with refuses(expected):
        fit.context(fit.admitted())


def test_the_actual_submission_rechecks_the_window_and_the_use(tmp_path):
    fit = LimitedFit(tmp_path)
    fit.window["end_utc"] = fit.at(590)
    fit.admit()
    for late, expected in ((5, None), (6, "window_too_short")):
        fit.clock(late)
        if expected is None:
            assert authority.limited_submission_check(fit.ctx, fit.inputs, fit.window_raw(), fit.row()) == fit.t0_s + 5
            continue
        with refuses(expected):
            authority.limited_submission_check(fit.ctx, fit.inputs, fit.window_raw(), fit.row())
    with refuses("admission_unbound"):
        authority.limited_submission_check(fit.ctx, fit.inputs, generated({**fit.window, "end_utc": fit.at(900)}),
                                           fit.row())
    fit.clock(5)
    fit.tail = dataclasses.replace(fit.tail, credits_remaining_usd="99.00")
    with refuses("guard_basis_changed"):
        authority.limited_submission_check(fit.ctx, fit.inputs, fit.window_raw(), fit.row())


def test_preflight_needs_no_j0_and_j0_3_binds_exactly_the_durable_pre_l1_record(tmp_path):
    fit = LimitedFit(tmp_path)
    admission = fit.preflight()
    assert not (fit.journal / FILES["J0"]).exists() and admission.checked_utc == fit.at(-120)
    record = json.loads(admission.record)
    assert record["schema"] == authority.ADMISSION_SCHEMA and admission.sha256 == terms.sha256_hex(admission.record)
    assert record["guard"]["basis"] == limited.tail_record(fit.tail) and FIT1 not in fit.tail.represented_usd
    fit.reserve(admission)
    fit.ctx = fit.context(admission)
    j0 = fit.ctx.j0_record()
    assert j0["schema"] == authority.J0_LIMITED_SCHEMA and fit.ctx.acceptance == limited.ACCEPTANCE
    assert j0["evidence"]["admission_sha256"] == admission.sha256 and j0["limited"] == record["limited"]
    block = j0["limited"]
    assert block["acceptance_authority"] == limited.acceptance_authority()
    assert block["operator"] == {"role": "codex_integrator_sole", "authority": {
        "path": "requests/20261026-0850_PI_D6_rehearsal_operator_A_FINAL.md",
        "sha256": "3ad4cc060f21ee75b980fce2f8501de4f95150174a1b5122ebb5ce740aa04c2b"}}
    assert block["window"]["sha256"] == terms.sha256_hex(fit.window_raw()) and block["prior"] is None
    assert block["allocation"] == {"allocation_id": ALLOCATION, "m5_sha256": M5}


def test_a_mutation_between_check_and_j0_refuses_and_keeps_the_fit_held(tmp_path):
    fit = LimitedFit(tmp_path)
    admission = fit.admitted()
    doc = json.loads(admission.record)
    doc["guard"]["excess_usd"] = "0.000001"
    with refuses("admission_unbound"):                                   # the durable record changed
        fit.context(admission, admission_raw=terms.canonical_bytes(doc, newline=True))
    with refuses("admission_unbound"):                                   # an input changed
        fit.context(admission, window_raw=generated({**fit.window, "end_utc": fit.at(3500)}))
    with refuses("admission_unchecked"):
        fit.context(dataclasses.replace(admission))
    with refuses("admission_unchecked"):
        fit.context(None)                                                # a window without any admission
    late = LimitedFit(tmp_path / "late")
    late.now = late.t0_s - 30                                           # a preflight after the L1 row
    with refuses("admission_unbound"):
        late.context(late.admitted())


def test_the_reservation_pins_the_checked_admission_in_process_and_in_a_recovery(tmp_path):
    fit = LimitedFit(tmp_path)
    admission = fit.admitted()
    row, pinned = fit.row(), fit.inputs
    kept = (dict(fit.run.pins), dict(fit.run.reservations), fit.tail)
    for pin, expected in ((None, "authority_unavailable"), (lambda raw: "0" * 64, "admission_unbound")):
        fit.inputs = dataclasses.replace(pinned, admission_pin=pin)
        for given in (admission, None):                                 # in process and in a recovery
            with refuses(expected):
                fit.context(given, admission_raw=admission.record)
    assert (fit.run.pins, fit.run.reservations, fit.tail) == kept      # the reservation stays as it is
    fit.inputs = pinned
    in_process, recovered = fit.context(admission), fit.context(None, admission_raw=fit.run.reservations[row])
    assert in_process.j0_bytes() == recovered.j0_bytes() and in_process.limited == json.loads(admission.record)["limited"]
    assert in_process.evidence["admission_sha256"] == admission.sha256 == fit.run.pins[row]
    assert authority.limited_use_check(recovered, fit.inputs, row) == fit.now
    unreserved = LimitedFit(tmp_path / "unreserved")
    with refuses("boundary_failed"):                                    # no durable L1 pins it: held
        unreserved.context(unreserved.preflight())


@pytest.mark.parametrize(("change", "expected"), [
    ("allocation_id", "allocation_unbound"),
    ("m5", "allocation_unbound"),
    ("credit_entry", "credit_entry_unbound"),
    ("stale_attestation", "cash_limit_unattested"),
    ("committed", "guard_basis_changed"),
    ("credits", "guard_basis_changed"),
    ("unreserved", "guard_basis_changed"),
    ("reserved_twice", "guard_basis_changed"),
    ("pin_missing", "authority_unavailable"),
    ("pin_wrong", "admission_unbound"),
    ("row", "admission_unbound"),
])
def test_values_that_may_change_after_l1_are_rechecked_at_use(tmp_path, change, expected):
    fit = LimitedFit(tmp_path)
    fit.admit()
    run, row = fit.run, fit.row()
    basis = json.loads(fit.admission.record)["guard"]["basis"]
    if change == "allocation_id":
        run.allocation = dataclasses.replace(run.allocation, allocation_id="alloc-generated-2")
    elif change == "m5":
        run.allocation = dataclasses.replace(run.allocation, m5_sha256="f" * 64)
    elif change == "credit_entry":
        fit.tail = dataclasses.replace(fit.tail, credit_entry={**CREDIT, "sha256": "f" * 64}, attested_utc=fit.at(-200))
    elif change == "stale_attestation":
        fit.clock(-1800 + 7201)
    elif change == "committed":
        fit.tail = dataclasses.replace(fit.tail, committed_usd="0.2311")
    elif change == "credits":
        fit.tail = dataclasses.replace(fit.tail, credits_remaining_usd="99.00")
    elif change == "unreserved":
        fit.tail = dataclasses.replace(fit.tail, committed_usd=basis["committed_usd"],
                                       in_flight_usd=basis["in_flight_usd"], represented_usd={})
    elif change == "reserved_twice":
        run.reserve(fit.fit, row, fit.admission)
    elif change == "pin_missing":
        fit.inputs = dataclasses.replace(fit.inputs, admission_pin=None)
    elif change == "pin_wrong":
        fit.inputs = dataclasses.replace(fit.inputs, admission_pin=lambda raw: "0" * 64)
    kept = (dict(run.pins), dict(run.reservations))
    with refuses(expected):
        authority.limited_use_check(fit.ctx, fit.inputs, b"another row" if change == "row" else row)
    assert (run.pins, run.reservations) == kept and run.pins[row] == fit.admission.sha256
    if change not in ("allocation_id", "m5", "pin_missing", "pin_wrong"):
        assert fit.context(fit.admission).j0_bytes() == fit.ctx.j0_bytes()    # values fixed at L1: rebuildable


def test_the_second_fit_holds_at_use_on_a_later_first_fit_read(tmp_path):
    first = first_ready(tmp_path)
    second = LimitedFit(tmp_path, FIT2, t0_offset=1500, run=first.run)
    second.admit(prior=first.authorize())
    assert second.use() == second.now
    first.read("0.100000", read=1450, recorded=1460)                   # a later accepted first-fit read, even a PASS
    with refuses("prior_fit_stale"):
        second.use()
    assert first.run.pins[second.row()] == second.admission.sha256


# ---- the first fit's current state and the final submission time (R62-1, R62-2) ----

PRIOR_DAMAGE = {"partial_tail": "capture_tail_held", "bad_link": "capture_tail_held", "j12l_changed": "prior_fit_held",
                "pcc_changed": "prior_fit_held"}


def _damage_prior(first: LimitedFit, kind: str):
    """A later damage of the first fit that changes no allocation, accounting or accepted read; returns its undo."""
    if kind in ("partial_tail", "bad_link"):
        first.damage = _damage("partial" if kind == "partial_tail" else "link", len(first.captured))
        return lambda: setattr(first, "damage", None)
    name = FILES["J12L"] if kind == "j12l_changed" else journal.numbered_name("PCC", 1)
    original = first.raw(name)
    doc = json.loads(original)
    if kind == "j12l_changed":
        doc["claims"]["aggregate_billed_seconds"] = "120"
    else:
        doc["displayed_total_usd"] = "0.100000"
    (first.journal / name).write_bytes(terms.canonical_bytes(doc, newline=True))
    return lambda: (first.journal / name).write_bytes(original)


def _kept(run: Run) -> tuple:
    return dict(run.pins), dict(run.reservations), run.tail, {fit: list(raws) for fit, raws in run.reads.items()}


def submit(fit: LimitedFit) -> int:
    return authority.limited_submission_check(fit.ctx, fit.inputs, fit.window_raw(), fit.row())


@pytest.mark.parametrize("kind", sorted(PRIOR_DAMAGE))
def test_a_first_fit_authority_cached_before_later_damage_never_admits_the_second_fit(tmp_path, kind):
    first = first_ready(tmp_path)
    cached = first.authorize()                                       # genuine, checked, closed and intact
    second = LimitedFit(tmp_path, FIT2, t0_offset=1500, run=first.run)
    undo = _damage_prior(first, kind)
    kept = _kept(first.run)
    with refuses(PRIOR_DAMAGE[kind]):
        second.preflight(prior=cached)                               # the first fit's cost reads are unchanged
    assert _kept(first.run) == kept
    undo()
    second.admit(prior=cached)                                       # the intact current state admits it
    assert second.ctx.limited["prior"] == limited.prior_binding(cached.limited)


@pytest.mark.parametrize("kind", sorted(PRIOR_DAMAGE))
def test_later_first_fit_damage_holds_the_second_fit_at_use_and_submission(tmp_path, kind):
    first = first_ready(tmp_path)
    second = LimitedFit(tmp_path, FIT2, t0_offset=1500, run=first.run)
    second.admit(prior=first.authorize())
    undo = _damage_prior(first, kind)
    kept = _kept(first.run)
    with refuses(PRIOR_DAMAGE[kind]):
        second.use()
    with refuses(PRIOR_DAMAGE[kind]):
        submit(second)
    assert _kept(first.run) == kept and first.run.pins[second.row()] == second.admission.sha256
    undo()
    assert second.use() == second.now
    assert submit(second) == second.now


PRIOR_BOUNDARY = {"missing": "authority_unavailable", "raising": "boundary_failed", "summary": "boundary_invalid",
                  "unchecked_copy": "prior_state_unbound", "another_first_fit": "prior_state_unbound",
                  "the_second_fit": "prior_state_unbound", "later_reads": "prior_fit_stale"}


@pytest.mark.parametrize("point", ["preflight", "use"])
@pytest.mark.parametrize("kind", sorted(PRIOR_BOUNDARY))
def test_the_current_prior_boundary_is_required_and_bound_to_the_admitting_identity(tmp_path, kind, point):
    first = first_ready(tmp_path / "run")
    second = LimitedFit(tmp_path / "run", FIT2, t0_offset=1500, run=first.run)
    prior = first.authorize()
    if point == "use":
        second.admit(prior=prior)
    other = None
    if kind == "another_first_fit":                                  # the same run ID, another J0 and admission
        other = first_ready(tmp_path / "other", t0_offset=100).authorize()
    elif kind == "the_second_fit":
        other = two_fits(tmp_path / "pair")[1].authorize()
    elif kind == "later_reads":                                      # the current state has a later PASS read that
        accepted = list(first.reads)                                 # the read boundaries do not return
        first.read("0.100000", read=1100, recorded=1150)
        first.post(now=1200, capture=1210)
        other = first.authorize()
        first.run.reads[FIT1][:] = accepted

    def boundary(run_id: str, fit: str):
        if kind == "raising":
            raise OSError("generated boundary failure")
        if kind == "summary":
            return first.authorize().limited
        if kind == "unchecked_copy":
            return dataclasses.replace(first.authorize())
        return other
    second.inputs = dataclasses.replace(second.inputs, prior_state=None if kind == "missing" else boundary)
    kept = _kept(first.run)
    with refuses(PRIOR_BOUNDARY[kind]):
        if point == "preflight":
            second.preflight(prior=prior)
        else:
            second.use()
    assert _kept(first.run) == kept


@pytest.mark.parametrize(("ticks", "expected"), [
    ((4, 5, 5), 5),                        # on the boundary: the final t + H is the window's end
    ((5, 6, 6), "window_too_short"),       # the reviewed counterexample: the use check's later time is past end - H
    ((5, 5, 6), "window_too_short"),       # the final anchor after the capture log crosses end - H
    ((4, 5, 3), "boundary_invalid"),       # the trusted clock went back
])
def test_the_submission_anchors_one_final_time_after_its_reads(tmp_path, ticks, expected):
    fit = LimitedFit(tmp_path)
    fit.window["end_utc"] = fit.at(590)
    fit.admit()
    times = iter(fit.t0_s + tick for tick in ticks)
    fit.inputs = dataclasses.replace(fit.inputs, clock=lambda: next(times))
    kept = _kept(fit.run)
    if type(expected) is int:
        assert submit(fit) == fit.t0_s + expected
    else:
        with refuses(expected):
            submit(fit)
    assert next(times, None) is None and _kept(fit.run) == kept      # exactly three trusted times were read


@pytest.mark.parametrize(("slow", "start", "end", "expected"), [
    ("capture_log", 4, 590, 5),
    ("capture_log", 5, 590, "window_too_short"),
    ("capture_log", 5399, 7000, 5400),                       # the attestation (t0 - 1800) is exactly 2 hours old
    ("capture_log", 5400, 7000, "cash_limit_unattested"),    # the delay makes it 2 hours and 1 second old
    ("prior_state", 4, 590, 5),
    ("prior_state", 5, 590, "window_too_short"),
])
def test_a_delaying_boundary_read_moves_the_final_anchor(tmp_path, slow, start, end, expected):
    if slow == "prior_state":
        first = first_ready(tmp_path)
        fit = LimitedFit(tmp_path, FIT2, t0_offset=1500, run=first.run)
        fit.window["end_utc"] = fit.at(end)
        fit.admit(prior=first.authorize())
    else:
        fit = LimitedFit(tmp_path)
        fit.window["end_utc"] = fit.at(end)
        fit.admit()
    boundary = getattr(fit.inputs, slow)

    def delayed(*args):
        fit.now += 1                                                 # the read takes one second
        return boundary(*args)
    fit.inputs = dataclasses.replace(fit.inputs, **{slow: delayed})
    fit.clock(start)
    kept = _kept(fit.run)
    if type(expected) is int:
        assert submit(fit) == fit.t0_s + expected
    else:
        with refuses(expected):
            submit(fit)
    assert _kept(fit.run) == kept


# ---- stop-only recovery from the placed and captured J0 /3 (G-1) ----

LIVE = ("admission_pin", "allocation", "accounting", "pi_reads", "read_pins", "prior_state")
LIVE_FAULTS = {"allocation_id": "allocation_unbound", "m5": "allocation_unbound", "pin_missing": "authority_unavailable",
               "pin_wrong": "admission_unbound", "allocation_raises": "boundary_failed"}


def stopped(tmp_path, branch: str) -> LimitedFit:
    """A genuine /3 fit admitted under valid inputs, its J0 and J2 placed and captured and its stop recorded: the
    after_outcome stop follows the published outcome; the bounded safety stop follows a gap, with no outcome."""
    fit = LimitedFit(tmp_path)
    fit.admit()
    if branch == "after_outcome":
        fit.live()
    else:
        fit.put(FILES["J0"], fit.ctx.j0_bytes(), 1)
        fit.clock(150)
        fit.record("J2", FILES["J2"], j0_sha256=fit.sha(FILES["J0"]), app_name=fit.app_name, app_id=APP_ID)
        fit.put("zz_unknown.json", b"{}\n")                         # a gap: no outcome, no closure
    fit.stop(branch=branch)
    return fit


def _raises(*_args):
    raise OSError("generated boundary failure")


def _live_fault(fit: LimitedFit, change: str) -> None:
    if change == "allocation_id":
        fit.run.allocation = dataclasses.replace(fit.run.allocation, allocation_id="alloc-generated-2")
    elif change == "m5":
        fit.run.allocation = dataclasses.replace(fit.run.allocation, m5_sha256="f" * 64)
    else:
        boundary = {"pin_missing": ("admission_pin", None), "pin_wrong": ("admission_pin", lambda raw: "0" * 64),
                    "allocation_raises": ("allocation", _raises)}[change]
        fit.inputs = dataclasses.replace(fit.inputs, **dict([boundary]))


def _records(fit: LimitedFit) -> dict:
    return {path.relative_to(fit.journal).as_posix(): path.read_bytes() for path in sorted(fit.journal.rglob("*"))
            if path.is_file()}


def _writers(fit: LimitedFit) -> dict:
    kw = fit.kw()
    return {"record_received": lambda: authority.record_received(fit.paths, received=b"frame", **kw),
            "validate_received": lambda: authority.validate_received(fit.paths, j3_raw=b"{}", **kw),
            "publish": lambda: authority.publish(fit.paths, verified=None, j3v_raw=b"{}", **kw),
            "write_outcome": lambda: authority.write_outcome(fit.paths, outcome="completed", by="client", **kw),
            "write_publication_state": lambda: authority.write_publication_state(fit.paths, **kw),
            "write_limited_closure": lambda: authority.write_limited_closure(fit.paths, **kw),
            "write_post_closure": lambda: authority.write_post_closure(fit.paths, **kw)}


@pytest.mark.parametrize("branch", ["after_outcome", "safety"])
@pytest.mark.parametrize("change", ["intact", *sorted(LIVE_FAULTS)])
def test_a_stop_only_recovery_keeps_the_stop_without_any_live_admission_read(tmp_path, change, branch):
    fit = stopped(tmp_path, branch)
    if change != "intact":
        _live_fault(fit, change)
        with refuses(LIVE_FAULTS[change]):                           # the full path still needs every live check
            fit.context(None, admission_raw=fit.run.reservations[fit.row()])
    calls = []

    def trap(name: str):
        def called(*_args):
            calls.append(name)
            raise AssertionError(name)
        return called
    fit.inputs = dataclasses.replace(fit.inputs, **{name: trap(name) for name in LIVE})
    kept, records = _kept(fit.run), _records(fit)
    fit.ctx = fit.recovery()                                         # the in-process context is discarded
    assert fit.ctx.j0_bytes() == fit.raw(FILES["J0"])
    result = fit.authorize()
    names = (*authority.GRANTS, *authority.LIMITED_GRANTS)
    assert [name for name in names if result.granted(name)] == list(authority.STOP_GRANTS)
    assert {reason(result, name) for name in names if name not in authority.STOP_GRANTS} == {"stop_scope_only"}
    assert result.limited is None and result.outcome is None and result.validation is None
    assert (result.app_id, result.identity_source) == (APP_ID, "J2")
    assert fit.ctx.checked is authority._STOP_ONLY and result.checked is authority._STOP_ONLY
    _, work = authority._authorize(fit.paths, fit.ctx, fit.inputs, fit.readers)     # no worker bypass (R6-S1)
    for advance in (work.limited_reads, work.closure_basis, lambda: work.post_closure_doc(1, "0" * 64)):
        with refuses("stop_scope_only"):
            advance()
    for write in _writers(fit).values():
        with refuses("stop_scope_only"):
            write()
    for check in (fit.use, lambda: submit(fit)):
        with refuses("context_unchecked"):
            check()
    with refuses("prior_state_unbound"):                             # never a first fit's current state
        authority._prior_now(authority.CheckedInputs(prior_state=lambda run_id, f: result), run_id=RUN, admitted={})
    with refuses("completion_unbound"):
        limited.completion_record(run_id=RUN, allocation_id=ALLOCATION, m5_sha256=M5,
                                  summaries=[result.limited, result.limited])
    assert calls == [] and _kept(fit.run) == kept and _records(fit) == records
    second = LimitedFit(tmp_path, FIT2, t0_offset=1500, run=fit.run)
    with refuses("prior_fit_unbound"):                               # never a prior closure proof
        second.preflight(prior=result)


RECOVERY_FAULTS = {"no_j0": "j0_absent", "tampered_j0": "j0_unvalidated", "other_l1_row": "j0_unvalidated",
                   "other_admission": "j0_unvalidated", "no_capture_boundary": "authority_unavailable",
                   "fault_before_j0": "capture_tail_held"}


@pytest.mark.parametrize("kind", sorted(RECOVERY_FAULTS))
def test_a_stop_only_recovery_needs_the_genuine_placed_and_captured_j0(tmp_path, kind):
    if kind == "no_j0":
        fit = LimitedFit(tmp_path)
        fit.admit()                                                  # admitted, but no J0 placed: nothing to recover
    else:
        fit = stopped(tmp_path, "after_outcome")
    changes = {}
    if kind == "tampered_j0":
        doc = json.loads(fit.raw(FILES["J0"]))
        doc["weights_length"] += 1
        (fit.journal / FILES["J0"]).write_bytes(terms.canonical_bytes(doc, newline=True))
    elif kind == "other_l1_row":
        changes["ledger_row_raw"] = generated({**json.loads(fit.row()), "projected_usd": "0.2001"})
    elif kind == "other_admission":
        doc = json.loads(fit.run.reservations[fit.row()])
        doc["guard"]["excess_usd"] = "0.000001"                      # self-consistent, but not the admitted record
        changes["admission_raw"] = terms.canonical_bytes(doc, newline=True)
    elif kind == "no_capture_boundary":
        fit.inputs = dataclasses.replace(fit.inputs, capture_log=None)
    elif kind == "fault_before_j0":
        fit.damage = _damage("partial", 0)
    fit.ctx = fit.recovery(**changes)
    result = fit.authorize()
    assert reason(result, "j0") == RECOVERY_FAULTS[kind]
    assert not any(result.granted(name) for name in (*authority.GRANTS, *authority.LIMITED_GRANTS))


def test_a_stop_only_context_is_built_from_exact_l1_bytes_and_never_upgraded(tmp_path):
    fit = stopped(tmp_path, "safety")
    with refuses("admission_unbound"):                               # another window than the one J0 /3 binds
        fit.recovery(window_raw=generated({**fit.window, "end_utc": fit.at(3500)}))
    with refuses("admission_unbound"):                               # no durable record: no limited_b fit
        fit.recovery(admission_raw=None)
    late = json.loads(fit.run.reservations[fit.row()])
    late["checked_utc"] = fit.at(-30)                                # a preflight after the L1 row
    with refuses("admission_unbound"):
        fit.recovery(admission_raw=terms.canonical_bytes(late, newline=True))
    recovered = fit.recovery()
    with refuses("context_unchecked"):                               # a copy is neither stop-only nor full
        authority.authorize(fit.paths, context=dataclasses.replace(recovered), inputs=fit.inputs, readers=fit.readers)
    full = fit.context(None, admission_raw=fit.run.reservations[fit.row()])
    assert full.j0_bytes() == recovered.j0_bytes()
    fit.ctx = full                                                   # the full path, with every live check, is full
    assert all(fit.authorize().granted(name) for name in authority.STOP_GRANTS) and fit.use() == fit.now


def test_limited_b_is_for_the_synthetic_rehearsal_only(tmp_path):
    for purpose in ("W1", "S06"):
        with refuses("acceptance_not_for_study_waves"):
            LimitedFit(tmp_path / purpose).preflight(purpose=purpose)
    with refuses("acceptance_not_for_study_waves"):
        LimitedFit(tmp_path / "written", _kind="written2").preflight()


def test_a_fit_already_represented_has_no_pre_reservation_basis(tmp_path):
    fit = LimitedFit(tmp_path)
    fit.admitted()
    with refuses("reservation_exists"):                                 # a retry after L1 creates no new authority
        fit.preflight()


@pytest.mark.parametrize(("read", "recorded", "now", "expected"), [
    (150, 400, 700, "cost_timing"),                  # read before the stop was captured
    (3700, 3700, 3800, None),                        # read after the window's end: no read deadline (N-1)
    (300, 4000, 3800, "cost_timing"),                # recorded after the trusted clock
])
def test_read_desk_capture_and_publication_times_stay_distinct(tmp_path, read, recorded, now, expected):
    fit = LimitedFit(tmp_path)
    fit.admit()
    fit.live()
    fit.stop()
    fit.read("0.1", read=read, recorded=recorded)
    if expected is None:
        doc = fit.close(now=now, capture=now + 10)
        assert fit.authorize().granted("closed_limited") and doc["read"]["read_utc"] == fit.at(read)
        return
    fit.clock(now)
    with refuses(expected):
        authority.write_limited_closure(fit.paths, **fit.kw())


def test_a_closure_is_never_backdated_or_future_dated(tmp_path):
    fit = LimitedFit(tmp_path)
    fit.admit()
    fit.live()
    fit.stop()
    fit.read("0.1")
    fit.clock(580)                                   # t0 + 580 is not after t0 + H
    with refuses("closure_timing"):
        authority.write_limited_closure(fit.paths, **fit.kw())
    fit.close(now=700, capture=690)                  # captured before its own time
    assert reason(fit.authorize(), "closed_limited") == "closure_timing"


# ---- the closure writer rests on the final snapshot (R6-S1) ----

@pytest.mark.parametrize("change", [None, "content", "entry"])
def test_a_journal_change_inside_the_closure_writer_writes_no_j12l(tmp_path, monkeypatch, change):
    fit = LimitedFit(tmp_path)
    fit.admit()
    fit.live()
    fit.stop()
    fit.read("0.198933")
    fit.clock(700)
    stream = fit.journal / journal.numbered_name("STREAM", 1)
    original = authority._Authorizer.limited_summary

    def between_snapshots(self):                                       # after the grants, before the second scan
        result = original(self)
        if change == "content":
            stream.write_bytes(b"changed\n")
        elif change == "entry":
            (fit.journal / "zz_unknown.json").write_bytes(b"{}\n")
        return result

    monkeypatch.setattr(authority._Authorizer, "limited_summary", between_snapshots)
    if change is None:
        authority.write_limited_closure(fit.paths, **fit.kw())
        assert (fit.journal / FILES["J12L"]).exists()
        return
    with refuses("snapshot_changed"):
        authority.write_limited_closure(fit.paths, **fit.kw())
    assert not (fit.journal / FILES["J12L"]).exists()
    assert stream.read_bytes() == b"changed\n" if change == "content" else (fit.journal / "zz_unknown.json").exists()
    assert fit.run.pins[fit.row()] == fit.admission.sha256              # the reservation stays as it is


# ---- the strict path stays as it was (R6-4) ----

def test_a_valid_strict_journal_is_unchanged_and_never_limited(tmp_path):
    fit = Fit(tmp_path)
    fit.closed()
    result = fit.authorize()
    assert all(result.granted(name) for name in authority.GRANTS)
    assert reason(result, "closed_limited") == "limited_not_accepted" and result.limited is None
    assert json.loads(fit.raw(FILES["J0"]))["schema"] == authority.J0_SCHEMA == "cxr_audit.rehearsal_submit_intent/2"
    fit.put(FILES["J12L"], b"{}\n")                                    # a limited record in a strict journal
    result = fit.authorize()
    assert FILES["J12L"] in result.state.survivors and not result.granted("closed")


def test_limited_records_never_satisfy_a_strict_grant(tmp_path):
    fit = LimitedFit(tmp_path)
    fit.closed()
    result = fit.authorize()
    assert result.granted("closed_limited") and result.granted("stopped")
    assert reason(result, "accounted") == "strict_not_for_limited"
    assert [reason(result, name) for name in ("retention", "cost", "closed")] == [
        "accounted_withheld", "retention_withheld", "cost_withheld"]
    fit.put(FILES["J12"], fit.raw(FILES["J12L"]))                       # J12L's bytes under the strict name
    result = fit.authorize()
    assert FILES["J12"] in result.state.survivors and not result.granted("closed")
    assert not result.granted("closed_limited")                       # the survivor is a gap for both paths


# ---- safety stop, attempts and provenance (R6-4, R6-5, C-2) ----

def test_a_safety_stop_never_waits_for_the_optional_closure(tmp_path):
    fit = LimitedFit(tmp_path)
    fit.admit()
    fit.put(FILES["J0"], fit.ctx.j0_bytes(), 1)
    fit.clock(150)
    fit.record("J2", FILES["J2"], j0_sha256=fit.sha(FILES["J0"]), app_name=fit.app_name, app_id=APP_ID)
    fit.put("zz_unknown.json", b"{}\n")                                  # a gap: no outcome, no closure
    fit.stop(branch="safety")
    fit.inputs = dataclasses.replace(fit.inputs, pi_reads=None, read_pins=None, accounting=None, allocation=None)
    result = fit.authorize()
    assert result.granted("stopped") and reason(result, "closed_limited") == "outcome_withheld"
    assert result.limited is None                                      # nothing advances on an unknown read set


@pytest.mark.parametrize(("streams", "expected"), [
    ((None, None), 1),                                                 # one attempt seen in two streams and the frame
    ((None, "x\nCXR_REHEARSAL_ATTEMPT {garbage}\n"), "attempts_unresolved"),
])
def test_repeated_marker_observations_count_once(tmp_path, streams, expected):
    fit = LimitedFit(tmp_path)
    fit.admit()
    fit.live(streams=streams)
    fit.stop()
    fit.read("0.1")
    if expected == 1:
        doc = fit.close()
        assert doc["claims"]["attempt_count_lower_bound"] == 1 and doc["claims"]["attempt_census"] is None
        assert doc["provenance"]["attempt_count_lower_bound"] == limited.DERIVED_FROM_BOUND_INPUTS
        return
    fit.clock(700)
    with refuses(expected):
        authority.write_limited_closure(fit.paths, **fit.kw())


def test_conflicting_observations_of_one_attempt_hold_and_too_many_contradict():
    def line(task, nonce):
        return frame.marker_line(frame.make_marker(run_id=RUN, fit=FIT1, task_id=task, input_id=None,
                                                   function_call_id=None, container_utc="2026-10-25T18:00:05Z",
                                                   nonce=nonce))
    same, other_nonce, other_task = line("ta-1", "1" * 32), line("ta-1", "2" * 32), line("ta-2", "1" * 32)
    assert limited.observed_attempts([same, same], None, run_id=RUN, fit=FIT1, n_total=2)["lower_bound"] == 1
    for lines in ([same, other_nonce], [same, other_task]):
        with refuses("attempt_conflict"):
            limited.observed_attempts(lines, None, run_id=RUN, fit=FIT1, n_total=2)
    many = [line(f"ta-{n}", f"{n:032x}") for n in range(1, 4)]
    with refuses("provider_terms_contradicted"):
        limited.observed_attempts(many, None, run_id=RUN, fit=FIT1, n_total=2)
    assert limited.observed_attempts([], None, run_id=RUN, fit=FIT1, n_total=2) == {"markers": [], "lower_bound": 0}


def test_every_claim_has_one_label_and_unobservable_claims_are_null(tmp_path):
    doc = LimitedFit(tmp_path).closed()
    claims, labels = doc["claims"], doc["provenance"]
    assert set(claims) == set(labels) and set(labels.values()) <= set(limited.LABELS)
    assert doc["gaps"] == sorted([*limited.UNCONDITIONAL_GAPS, *limited.ITEMIZATION_GAPS])
    assert all(claims[name] is None for name in doc["gaps"]) and doc["ledger_reconciled"] is False
    assert {f"retention_{item}" for item in authority.RETENTION_ITEMS} | {"charges_outside_app_scope"} <= set(doc["gaps"])
    assert limited.RETENTION_ITEMS == authority.RETENTION_ITEMS
    assert any("outside the App" in risk for risk in doc["residual_risks"])
    with refuses("unobservable_field_filled"):
        limited.check_provenance({**claims, "aggregate_billed_seconds": "0"}, labels)
    with refuses("unobservable_field_filled"):
        limited.check_provenance({**claims, "displayed_total_usd": None}, labels)


def test_an_itemized_read_moves_only_the_conditional_gaps(tmp_path):
    doc = LimitedFit(tmp_path).closed("0.198933", items={"compute": "0.188934", "egress": "0.009999"})
    assert doc["gaps"] == sorted(limited.UNCONDITIONAL_GAPS) and doc["claims"]["item_conformance"] == limited.PASS
    assert doc["provenance"]["items_usd"] == limited.PI_SUPPLIED


def test_a_tampered_closure_is_unbound_and_nothing_advances_on_it(tmp_path):
    fit = LimitedFit(tmp_path)
    fit.closed()
    doc = json.loads(fit.raw(FILES["J12L"]))
    doc["claims"]["aggregate_billed_seconds"] = "120"
    (fit.journal / FILES["J12L"]).write_bytes(terms.canonical_bytes(doc, newline=True))
    assert reason(fit.authorize(), "closed_limited") == "closure_unbound"
    fit.read("0.1", read=900, recorded=950)
    state = fit.authorize().limited
    assert state["closed"] is False and state["pending"] == 2


# ---- the capture chain: a validated prefix and a sticky fault (R6-5, R6-S5) ----

def _read_chain(lines, j0="a" * 64):
    return limited.read_capture_chain(iter(lines), run_id=RUN, fit=FIT1, j0_sha256=j0, j0_name=FILES["J0"])


def _valid_lines(n=2):
    j0 = "a" * 64
    prev, out = limited.domain_root(RUN, FIT1, j0), []
    for seq in range(n):
        doc = {"schema": limited.CAPTURE_SCHEMA, "run_id": RUN, "fit": FIT1, "j0_sha256": j0, "seq": seq,
               "name": FILES["J0"] if seq == 0 else f"06s_stream_raw_{seq}.json",
               "sha256": j0 if seq == 0 else "b" * 64, "bytes": 5, "utc_s": 100 + seq, "prev": prev}
        line = terms.canonical_bytes(doc, newline=True)
        out.append(line)
        prev = terms.sha256_hex(line)
    return out


def _relink(lines, index, **change):
    docs = [json.loads(line) for line in lines]
    docs[index].update(change)
    prev, out = docs[0]["prev"], []
    for doc in docs:
        doc["prev"] = prev
        line = terms.canonical_bytes(doc, newline=True)
        out.append(line)
        prev = terms.sha256_hex(line)
    return out


def test_a_valid_chain_binds_name_bytes_size_time_and_order():
    chain = _read_chain(_valid_lines(3))
    assert chain.fault is None
    assert list(chain.receipts) == [FILES["J0"], "06s_stream_raw_1.json", "06s_stream_raw_2.json"]
    assert chain.receipts["06s_stream_raw_2.json"] == limited.ChainedReceipt(2, "06s_stream_raw_2.json", "b" * 64, 5,
                                                                             102)
    root = json.loads(_valid_lines(1)[0])["prev"]
    assert root == limited.domain_root(RUN, FIT1, "a" * 64) != limited.domain_root(RUN, FIT2, "a" * 64)
    assert _read_chain([]) == limited.CaptureChain({}, None)          # empty: no receipt, so nothing is captured


@pytest.mark.parametrize(("mutate", "fault", "kept"), [
    (lambda ls: [ls[0], ls[1][:-1]], "capture_partial", 1),
    (lambda ls: [ls[0], ls[1].replace(b'"seq":1', b'"seq":1,"seq":1')], "capture_unbound", 1),   # duplicate key
    (lambda ls: [ls[0], ls[1].replace(b"{", b"{ ", 1)], "capture_unbound", 1),                     # not canonical
    (lambda ls: _relink(ls, 1, seq=2), "capture_unbound", 1),
    (lambda ls: [ls[0], json.dumps({**json.loads(ls[1]), "prev": "0" * 64}, sort_keys=True,
                                   separators=(",", ":")).encode() + b"\n"], "capture_unbound", 1),
    (lambda ls: _relink(ls, 1, utc_s=99), "capture_unbound", 1),                                   # time goes back
    (lambda ls: _relink(ls, 1, fit=FIT2), "capture_unbound", 1),                                   # another domain
    (lambda ls: _relink(ls, 1, j0_sha256="f" * 64), "capture_unbound", 1),
    (lambda ls: _relink(ls, 0, name="02_app.json"), "capture_unbound", 0),                         # receipt 0 not J0
    (lambda ls: _relink(ls, 1, name=FILES["J0"]), "capture_unbound", 1),                           # captured twice
    (lambda ls: _relink(ls, 1, seq=True), "capture_unbound", 1),
    (lambda ls: [ls[0], "text"], "boundary_invalid", 1),
])
def test_a_broken_chain_keeps_only_its_validated_prefix_and_its_fault(mutate, fault, kept):
    chain = _read_chain(mutate(_valid_lines()))
    assert chain.fault == fault and list(chain.receipts) == [FILES["J0"], "06s_stream_raw_1.json"][:kept]


def test_no_valid_link_resumes_after_a_fault():
    lines = _valid_lines(3)
    bad = _relink(lines, 1, utc_s=99)[1]                               # links to receipt 0 but goes back in time
    chain = _read_chain([lines[0], bad, *lines[1:]])                   # receipt 1 still links to receipt 0
    assert chain.fault == "capture_unbound" and list(chain.receipts) == [FILES["J0"]]
    partial = _read_chain([lines[0], lines[1][:-1], lines[1], lines[2]])   # a partial line joins the next chunk
    assert partial.fault == "capture_unbound" and list(partial.receipts) == [FILES["J0"]]


def test_receipt_logs_are_bounded_while_streaming():
    line = _valid_lines(1)[0]
    long = _read_chain([line, b"x" * (limited.CAPTURE_LINE_MAX + 1)])
    assert long.fault == "capture_log_too_large" and list(long.receipts) == [FILES["J0"]]
    pulled = []

    def endless():
        while True:
            pulled.append(1)
            yield b"y" * 4096
    assert _read_chain(endless()).fault == "capture_log_too_large"
    assert len(pulled) * 4096 <= limited.CAPTURE_TOTAL_MAX + 4096                         # stopped at the bound
    many = _valid_lines(limited.CAPTURE_COUNT_MAX + 1)
    over = _read_chain(many)
    assert over.fault == "capture_log_too_large" and len(over.receipts) == limited.CAPTURE_COUNT_MAX
    exact = _read_chain(many[:limited.CAPTURE_COUNT_MAX])
    assert exact.fault is None and len(exact.receipts) == limited.CAPTURE_COUNT_MAX

    def failing():
        yield line
        raise OSError("generated read failure")
    failed = _read_chain(failing())
    assert failed.fault == "boundary_failed" and list(failed.receipts) == [FILES["J0"]]


def _damage(kind: str, at: int):
    """A generated damaged tail after the first ``at`` receipts, followed (except for a partial last line) by the
    original receipts, which would link to the last valid one: none may be resumed."""
    def damage(lines: list[bytes]) -> list[bytes]:
        if kind == "partial":
            return [*lines[:at], b'{"schema":"cxr_audit.rehearsal_capture_rec']
        bad = lines[0] if kind == "link" else b"x" * limited.CAPTURE_LINE_MAX + b"\n"
        return [*lines[:at], bad, *lines[at:]]
    return damage


FAULTS = {"partial": "capture_partial", "link": "capture_unbound", "bound": "capture_log_too_large"}


@pytest.mark.parametrize(("kind", "at", "granted", "held", "writer"), [
    ("partial", 4, ("j0", "identity", "stopped"), "closed_limited", "capture_tail_held"),   # after J0, J7I, J7R, J8
    ("link", 4, ("j0", "identity", "stopped"), "closed_limited", "capture_tail_held"),
    ("bound", 4, ("j0", "identity", "stopped"), "closed_limited", "capture_tail_held"),
    ("link", 1, ("j0", "identity"), "stopped", "capture_tail_held"),     # before the stop receipts
    ("partial", 0, (), "j0", "publication_withheld"),                     # before J0: no identity at all
])
def test_a_damaged_capture_tail_keeps_the_prefix_for_safety_and_holds_closure(tmp_path, kind, at, granted, held,
                                                                             writer):
    fit = LimitedFit(tmp_path)
    fit.admit()
    fit.live()
    fit.stop()
    fit.read("0.198933")
    fit.damage = _damage(kind, at)
    result = fit.authorize()
    assert all(result.granted(name) for name in granted) and reason(result, held) == "capture_tail_held"
    assert result.capture_fault == FAULTS[kind] and not result.granted("closed_limited")
    if granted:
        assert result.limited["capture_fault"] == FAULTS[kind] and result.limited["closed"] is False
    fit.clock(700)
    with refuses(writer):
        authority.write_limited_closure(fit.paths, **fit.kw())
    assert not (fit.journal / FILES["J12L"]).exists()
    with refuses("capture_tail_held"):
        authority.limited_submission_check(fit.ctx, fit.inputs, fit.window_raw(), fit.row())
    fit.damage = None
    assert fit.authorize().capture_fault is None                       # an intact log grants as before


def test_a_damaged_tail_after_closure_holds_advancement_and_completion(tmp_path):
    first, second = two_fits(tmp_path)
    raw = runl(summaries(first, second))
    second.damage = _damage("partial", len(second.captured))
    result = second.authorize()
    assert result.granted("stopped") and reason(result, "closed_limited") == "capture_tail_held"
    with refuses("capture_tail_held"):
        runl(summaries(first, second))
    with refuses("capture_tail_held"):
        check_runl(raw, summaries(first, second))
    ready = first_ready(tmp_path / "prior")
    ready.damage = _damage("link", len(ready.captured))
    with refuses("capture_tail_held"):
        LimitedFit(tmp_path / "prior", FIT2, t0_offset=1500, run=ready.run).preflight(prior=ready.authorize())


def test_a_self_consistent_caller_chain_is_no_authority_without_the_trusted_boundary(tmp_path):
    fit = LimitedFit(tmp_path)
    fit.closed()
    log = b"".join(fit.capture_log())                                  # perfectly consistent, written by a caller
    fit.put("capture_receipts.log", log)
    fit.inputs = dataclasses.replace(fit.inputs, capture_log=None, capture=lambda name, raw: authority.Capture(
        T0_S + 1, 0, name, terms.sha256_hex(raw)))                     # and an echo receipt
    result = fit.authorize()
    assert reason(result, "j0") == "authority_unavailable" and not result.granted("closed_limited")
    assert "capture_receipts.log" in result.state.survivors


@pytest.mark.parametrize("mode", ["rehearse", "reconcile"])
def test_no_ledger_code_is_reached_and_the_cloud_routes_stay_disabled(capsys, mode):
    from cxr_audit import cli

    for module in (limited, authority):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        names |= {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        assert not any("budget" in name or "ledger" in name for name in names)    # no wave_reconciled is written
    assert cli.main(["rehearsal", "--mode", mode, "--fit", FIT1]) == cli.EXIT_REFUSED
    assert capsys.readouterr().err == "rehearsal refused: cloud_route_disabled\n"
