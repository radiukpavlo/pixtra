"""Generated inputs for the two-fit rehearsal tests (Stream 2). Nothing here is a provider statement, a rate, a
result, a PI go-ahead, an accepted source, a ledger row, a bill or a study input: every term, ID, time and byte string
is a synthetic test value, labelled as such, and every boundary function below interprets only these generated
formats. None of them is ever used outside tests."""
from __future__ import annotations

import datetime
import json
from decimal import Decimal
from pathlib import Path

from cxr_audit import config
from cxr_audit.cloud import rehearsal_authority as authority
from cxr_audit.cloud import rehearsal_frame as frame
from cxr_audit.cloud import rehearsal_inventory as inventory
from cxr_audit.cloud import rehearsal_journal as journal_mod
from cxr_audit.cloud import rehearsal_store as store
from cxr_audit.cloud import rehearsal_terms as terms

RUN = "reh-test-1"
FIT = "convnext_tiny"
T0 = "2026-10-24T12:00:00Z"
APP_ID = "ap-generated1"
CALL_ID = "fc-generated1"
WEIGHTS = b"generated synthetic weight bytes, never a model\n" * 64
CAP = 1 << 20
VERBATIM = "GENERATED TEST FIXTURE: not a provider statement"
GENERATED = "GENERATED TEST FIXTURE: not a PI decision, ledger row, accepted source, bill or provider record"
WAVE = "REH-20261024T120000Z-convnext_tiny"
APP_NAME = "cxr-reh-20261024T120000Z-convnext_tiny-0a1b2c3d"
GENERATED_COMMIT = "0123456789abcdef0123456789abcdef01234567"
PROCESS = {"pid": 4242, "process_start": "777", "boot_id": "generated-boot", "boot_scope": store.BOOT_SCOPE,
           "pid_namespace": "pid:[4026531836]"}
FILES = journal_mod.FILES
CLOUD_RAW = config.v4_config_path("cloud").read_bytes()      # the reviewed frozen snapshot (F-G)


M4_LIMITATION = "GENERATED TEST FIXTURE: these assumed values are not a launch profile or a provider statement"
M4_RECORDED = "2026-10-25T17:00:00Z"                         # after the PI FINAL it rests on
M4_T0 = "2026-10-25T18:00:00Z"                               # a generated t0 after the M-4 record


def terms_doc(**overrides) -> dict:
    """A generated terms record: ``_kind`` "v1" (the legacy written-provider /1, the default), "written2" (/2,
    modal_written) or "m4" (/2, the PI M-4 assumed basis with the real pinned authority and generated values)."""
    kind = overrides.pop("_kind", "v1")
    values = {"n_w": 2, "window_kind": "absolute", "window_s": None, "p_s": "10", "l_s": "5", "sigma_s": "30",
              "lambda_s": "60", "h_max_s": None, "o_ser_bytes": 4096, "egress_usd_per_gib": "0.10",
              "retention_usd": "0.001", "other_fees_usd": "0", "inventory_settle_s": "600",
              "inventory_complete": True, "listing_settle_s": "60", "listing_complete": False,
              "cost_rounding_usd": "0.01", "timeouts_enforced_per_attempt": True,
              "termination_causes": ["completed", "preempted", "timeout"]}
    values.update(overrides)
    written = [{"question": "Q-M1", "verbatim": VERBATIM, "received_utc": "2026-10-24T10:00:00Z"}]
    if kind == "v1":
        return {"schema": terms.TERMS_SCHEMA, "recorded_utc": "2026-10-24T11:00:00Z", "sources": written,
                "terms": values}
    head = {"schema": terms.TERMS_SCHEMA_V2, "purpose": terms.REHEARSAL_PURPOSE, "recorded_utc": "2026-10-24T11:00:00Z"}
    if kind == "written2":
        return {**head, "basis": terms.BASIS_WRITTEN, "sources": written, "terms": values}
    assert kind == "m4"
    return {**head, "recorded_utc": M4_RECORDED, "basis": terms.BASIS_M4, "sources": [dict(terms.M4_SOURCE)],
            "labels": {name: "ASSUMED" for name in sorted(terms.TERM_FIELDS)},
            "limitations": [M4_LIMITATION], "terms": values}


def terms_raw(**overrides) -> bytes:
    return terms.canonical_bytes(terms_doc(**overrides), newline=True)


def read_terms(**overrides) -> terms.Terms:
    raw = terms_raw(**overrides)
    return terms.read_terms(raw, terms.sha256_hex(raw), purpose=terms.REHEARSAL_PURPOSE)


def marker(*, run_id: str = RUN, fit: str = FIT, task_id: str = "ta-1", nonce: str = "0" * 31 + "1",
           input_id: str | None = "in-1", function_call_id: str | None = CALL_ID,
           container_utc: str = "2026-10-24T12:00:05Z") -> dict:
    return frame.make_marker(run_id=run_id, fit=fit, task_id=task_id, input_id=input_id,
                             function_call_id=function_call_id, container_utc=container_utc, nonce=nonce)


def raw_frame(header: dict | bytes, payload: bytes = b"") -> bytes:
    """A frame from an arbitrary header (a dict is serialized canonically; bytes are used as they are)."""
    raw = header if type(header) is bytes else terms.canonical_bytes(header, newline=False)
    return frame.MAGIC + len(raw).to_bytes(8, "big") + raw + payload


def weights_header(weights: bytes = WEIGHTS, **overrides) -> dict:
    header = {"schema": frame.FRAME_SCHEMA, "kind": "weights", "run_id": RUN, "fit": FIT, "marker": marker(),
              "fit_record": frame.fit_record(RUN, FIT), "weights_length": len(weights),
              "weights_sha256": terms.sha256_hex(weights)}
    header.update(overrides)
    return header


def good_weight_frame() -> bytes:
    return frame.weight_frame(run_id=RUN, fit=FIT, marker=marker(), weights=WEIGHTS, f_cap=CAP)


def good_refusal_frame(reason: str = "deadline") -> bytes:
    return frame.refusal_frame(run_id=RUN, fit=FIT, marker=marker(), reason=reason)


class Timebase:
    """The generated timebase of one fit (CF1 of the 0314 ruling): its t0, and every generated instant, wave ID and
    App name derived from it. The default t0 reproduces the original fixture values byte for byte."""

    def __init__(self, t0: str = T0):
        self.t0 = t0
        self.t0_s = terms.utc_seconds(t0, "t0")
        stamp = t0.replace("-", "").replace(":", "")
        self.wave = f"REH-{stamp}-{FIT}"
        self.app_name = f"cxr-reh-{stamp}-{FIT}-0a1b2c3d"

    def at(self, offset: int) -> str:
        """This t0 plus ``offset`` seconds as a strict UTC instant."""
        moment = datetime.datetime.fromtimestamp(self.t0_s + offset, tz=datetime.UTC)
        return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


DEFAULT_TIMEBASE = Timebase()
assert (DEFAULT_TIMEBASE.wave, DEFAULT_TIMEBASE.app_name) == (WAVE, APP_NAME)
T0_S = DEFAULT_TIMEBASE.t0_s


def at(offset: int) -> str:
    """The default generated t0 plus ``offset`` seconds as a strict UTC instant."""
    return DEFAULT_TIMEBASE.at(offset)


def generated(doc: dict) -> bytes:
    return terms.canonical_bytes({"generated": GENERATED, **doc}, newline=True)


# ---- generated evidence and the generated boundaries that read it ----

def evidence(*, tb: Timebase = DEFAULT_TIMEBASE, **overrides) -> dict[str, bytes]:
    docs = {"go_ahead": {"run_id": RUN, "waves": {FIT: [tb.wave, tb.app_name]}},
            "ledger_row": {"run_id": RUN, "wave_id": tb.wave, "app_name": tb.app_name, "projected_usd": "0.2000",
                           "recorded_utc": tb.at(-1)},
            "source": {"commit": GENERATED_COMMIT},
            "rate": {"usd_per_s": "0.0007", "observed_date": tb.t0[:10]}}
    for key, changes in overrides.items():
        docs[key] = {**docs[key], **changes}
    return {key: generated(doc) for key, doc in docs.items()}


def _doc(raw: bytes) -> dict:
    doc = json.loads(raw)
    assert doc.pop("generated") == GENERATED                         # only generated evidence is ever interpreted
    return doc


def read_go_ahead(raw: bytes) -> store.GoAhead:
    doc = _doc(raw)
    return store.GoAhead(doc["run_id"], {fit: tuple(wave) for fit, wave in doc["waves"].items()})


def read_ledger_row(raw: bytes) -> authority.LedgerRow:
    return authority.LedgerRow(**_doc(raw))


def read_source(raw: bytes) -> str:
    return _doc(raw)["commit"]


def read_rate(raw: bytes) -> terms.RateEntry:
    doc = _doc(raw)
    return terms.rate_entry(doc["usd_per_s"], doc["observed_date"])


def read_cost(raw: bytes) -> authority.CostEvidence:
    doc = _doc(raw)
    return authority.CostEvidence(doc["items"], doc["recorded_utc"])


def read_run_money(raw: bytes) -> authority.RunMoney:
    doc = _doc(raw)
    return authority.RunMoney(tuple(doc["prior_actual_usd"]), tuple(doc["outstanding_usd"]))


def read_reconciled(raw: bytes) -> authority.ReconciledRow:
    return authority.ReconciledRow(**_doc(raw))


def read_app_list(raw: bytes, app_name: str, t0_utc: str) -> tuple:
    return tuple(authority.AppMatch(app["app_id"], app["name"], app["created_utc"]) for app in _doc(raw)["apps"]
                 if app["name"] == app_name)


def read_stopped(raw: bytes, app_id: str) -> authority.StopProof:
    doc = _doc(raw)
    return authority.StopProof(doc["app_id"], doc["state"] == "stopped")


def read_retention(raw: bytes, item: str) -> authority.RetentionProof:
    entry = _doc(raw)["items"][item]
    return authority.RetentionProof(item, entry["closed_by"], entry["end_utc"])


EXACT_ELAPSED = inventory.BillingMapping(
    "generated_exact_elapsed", 1, terms.sha256_hex(b"GENERATED TEST MAPPING, not a provider statement"),
    lambda entry, start, end, billed: billed == Decimal(end - start))


class Clockwork:
    """Generated capture times (UTC seconds after the generated t0, in capture order) and a generated trusted clock."""

    def __init__(self, t0_s: int = T0_S):
        self.t0_s = t0_s
        self.times: dict[str, int] = {}
        self.now: int | None = None

    def set(self, name: str, offset: int) -> None:
        self.times[name] = self.t0_s + offset

    def capture(self, name: str, raw: bytes) -> authority.Capture:
        order = sorted(self.times, key=lambda key: (self.times[key], list(self.times).index(key)))
        return authority.Capture(self.times[name], order.index(name), name, terms.sha256_hex(raw))

    def clock(self) -> int:
        return self.now


def checked_inputs(work: Clockwork, **overrides) -> authority.CheckedInputs:
    functions = {"go_ahead": read_go_ahead, "ledger_row": read_ledger_row, "accepted_source": read_source,
                 "rate": read_rate, "capture": work.capture, "clock": work.clock, "cost": read_cost,
                 "run_money": read_run_money, "reconciled_row": read_reconciled}
    functions.update(overrides)
    return authority.CheckedInputs(**functions)


def provider_readers(**overrides) -> authority.ProviderReaders:
    functions = {"app_list": read_app_list, "stopped": read_stopped, "inventory": lambda raw: raw,
                 "retention": read_retention, "billing": EXACT_ELAPSED}
    functions.update(overrides)
    return authority.ProviderReaders(**functions)


def fit_context(inputs: authority.CheckedInputs, *, evidence_overrides: dict | None = None,
                cloud_raw: bytes = CLOUD_RAW, t0: str = T0, **term_overrides) -> authority.FitContext:
    raw = terms_raw(**term_overrides)
    ev = evidence(tb=Timebase(t0), **(evidence_overrides or {}))
    return authority.fit_context(run_id=RUN, fit=FIT, t0_utc=t0, weights_length=len(WEIGHTS),
                                 cloud_raw=cloud_raw, terms_raw=raw, terms_sha256=terms.sha256_hex(raw),
                                 go_ahead_raw=ev["go_ahead"], ledger_row_raw=ev["ledger_row"],
                                 source_raw=ev["source"], rate_raw=ev["rate"], inputs=inputs)


def inventory_entry(task: str = "ta-1", *, tb: Timebase = DEFAULT_TIMEBASE, **changes) -> dict:
    entry = {"task_id": task, "app_id": APP_ID, "function": "rehearse_fit", "function_call_id": CALL_ID,
             "input_id": "in-1", "created_utc": tb.at(2), "start_utc": tb.at(3), "end_utc": tb.at(51),
             "termination_cause": "completed", "billed_seconds": "48"}
    entry.update(changes)
    return entry


# ---- one generated fit, built record by record ----

class Fit:
    """A generated fit: its layout, its own lock, a checked context from generated evidence, generated boundaries and
    a journal whose every record is valid and bound unless a test changes it. ``t0`` sets its whole generated
    timebase (CF1): every instant, the wave ID, the App name, the marker time and the trusted clock."""

    def __init__(self, tmp_path: Path, *, t0: str = T0, **term_overrides):
        self.tb = Timebase(t0)
        self.work = Clockwork(self.tb.t0_s)
        self.inputs = checked_inputs(self.work)
        self.readers = provider_readers()
        self.ctx = fit_context(self.inputs, t0=t0, **term_overrides)
        self.paths = store.fit_paths(tmp_path, RUN, FIT)
        self.own = store.acquire_lock(self.paths.locks, "rehearse", process=PROCESS)
        self.journal = store.make_journal_dir(tmp_path, RUN, FIT)
        self.inventory_reads: list[bytes] = []

    # -- plumbing --

    def kw(self) -> dict:
        return {"own": self.own, "context": self.ctx, "inputs": self.inputs, "readers": self.readers}

    def marker(self, **changes) -> dict:
        return marker(**{"container_utc": self.tb.at(5), **changes})

    def weight_frame(self) -> bytes:
        return frame.weight_frame(run_id=RUN, fit=FIT, marker=self.marker(), weights=WEIGHTS, f_cap=CAP)

    def authorize(self) -> authority.Authority:
        return authority.authorize(self.paths, context=self.ctx, inputs=self.inputs, readers=self.readers)

    def scan(self) -> journal_mod.JournalState:
        return journal_mod.scan(self.journal, run_id=RUN, fit=FIT)

    def raw(self, name: str) -> bytes:
        return (self.journal / name).read_bytes()

    def sha(self, name: str) -> str:
        return terms.sha256_hex(self.raw(name))

    def ref(self, name: str) -> dict:
        return {"name": name, "sha256": self.sha(name)}

    def put(self, name: str, raw: bytes, offset: int | None = None) -> None:
        store.raw_exclusive(self.journal / name, raw)
        if offset is not None:
            self.work.set(name, offset)

    def record(self, key: str, name: str, offset: int | None = None, **fields) -> dict:
        doc = {"schema": authority.RECORD_SCHEMAS[key], "run_id": RUN, "fit": FIT, **fields}
        self.put(name, terms.canonical_bytes(doc, newline=True), offset)
        return doc

    # -- the live path --

    def j0(self, offset: int = 1) -> None:
        self.put(FILES["J0"], self.ctx.j0_bytes(), offset)

    def j1(self) -> dict:
        return self.record("J1", FILES["J1"], j0_sha256=self.sha(FILES["J0"]), argv=["modal", "run", "generated"],
                           **PROCESS)

    def j2(self, app_id: str = APP_ID) -> dict:
        return self.record("J2", FILES["J2"], j0_sha256=self.sha(FILES["J0"]), app_name=self.tb.app_name,
                           app_id=app_id)

    def stream(self, n: int = 1, text: str | None = None) -> None:
        line = frame.marker_line(self.marker())
        self.put(journal_mod.numbered_name("STREAM", n), (f"noise\n{line}\n" if text is None else text).encode())

    def at_j2(self, *, j1: bool = True) -> None:
        self.j0()
        if j1:
            self.j1()
        self.j2()

    def receive(self, received=None):
        j3_raw, j3 = authority.record_received(self.paths, received=self.weight_frame() if received is None
                                               else received, **self.kw())
        return j3_raw, j3

    def validate(self, j3_raw: bytes):
        return authority.validate_received(self.paths, j3_raw=j3_raw, **self.kw())

    def publish(self, verified, j3v_raw: bytes) -> dict:
        return authority.publish(self.paths, verified=verified, j3v_raw=j3v_raw, **self.kw())

    def outcome(self, outcome: str, by: str = "client") -> dict:
        return authority.write_outcome(self.paths, outcome=outcome, by=by, **self.kw())

    def live(self) -> None:
        """J0 to J6 ``completed``, with one captured stream."""
        self.at_j2()
        self.stream()
        j3_raw, _ = self.receive()
        verified, j3v_raw, _ = self.validate(j3_raw)
        self.publish(verified, j3v_raw)
        self.outcome("completed")

    # -- stop, accounting, retention, cost and closure --

    def identity_name(self) -> str:
        return FILES["J2"] if (self.journal / FILES["J2"]).exists() else journal_mod.APP_LOOKUP["recovered"]

    def stop(self, *, rounds: int = 1, branch: str = "after_outcome", state: str = "stopped",
             offset: int = 200) -> None:
        identity = self.sha(self.identity_name())
        for n in range(1, rounds + 1):                              # captured in order, each round before J8
            at_n = offset - 20 * (rounds - n + 1)
            self.record("J7I", journal_mod.numbered_name("J7I", n), at_n, round=n, app_id=APP_ID,
                        identity_sha256=identity, branch=branch,
                        outcome_sha256=self.sha(FILES["J6"]) if branch == "after_outcome" else None)
            self.put(journal_mod.numbered_name("J7R", n), generated({"app_id": APP_ID, "state": state}), at_n + 10)
        self.record("J8", FILES["J8"], offset, round=rounds,
                    intent_sha256=self.sha(journal_mod.numbered_name("J7I", rounds)),
                    raw_sha256=self.sha(journal_mod.numbered_name("J7R", rounds)), app_id=APP_ID,
                    identity_sha256=identity)

    def expected(self) -> inventory.Expected:
        return inventory.expected_for(run_id=RUN, fit=FIT, app_id=APP_ID, function_call_id=None, t0_utc=self.tb.t0,
                                      lifecycle=self.ctx.lifecycle, terms=self.ctx.terms, billing=EXACT_ELAPSED)

    def account(self, entries: list[dict] | None = None, *, offsets: tuple[int, int] = (800, 1400),
                delivering: dict | None = "default") -> dict:
        read = generated({"app_id": APP_ID, "entries": [inventory_entry(tb=self.tb)] if entries is None else entries})
        read = terms.canonical_bytes({key: value for key, value in json.loads(read).items() if key != "generated"},
                                     newline=False)                 # the normalized read is the raw read here
        names = [journal_mod.numbered_name("J9R", n) for n in (1, 2)]
        for name, offset in zip(names, offsets):
            self.put(name, read, offset)
        streams = [journal_mod.numbered_name("STREAM", n) for n in self.scan().numbered["STREAM"]]
        lines = []
        for name in streams:
            lines.extend(self.raw(name).decode().split("\n"))
        markers = inventory.marker_lines_from(lines, frame.MARKER_PREFIX)
        core = inventory.inventory_record([read, read], self.expected(), markers,
                                          self.marker() if delivering == "default" else delivering)
        return self.record("J9", FILES["J9"], j8_sha256=self.sha(FILES["J8"]), reads=[self.ref(n) for n in names],
                           streams=[self.ref(n) for n in streams], marker_lines=markers, core=core)

    def retain(self, *, offset: int = 1500, closed_by: str = "deletion_receipt", end: str | None = None) -> dict:
        raw_name = journal_mod.numbered_name("J10R", 1)
        self.put(raw_name, generated({"items": {item: {"closed_by": closed_by, "end_utc": end}
                                                for item in authority.RETENTION_ITEMS}}))
        items = [{"item": item, "raw": self.ref(raw_name), "closed_by": closed_by} for item in authority.RETENTION_ITEMS]
        return self.record("J10", FILES["J10"], offset, j9_sha256=self.sha(FILES["J9"]), items=items)

    def cost(self, *, items: dict | None = None, recorded: int = 1600, prior: tuple = (), outstanding: tuple = (),
             offset: int = 1700) -> dict:
        items = {"compute": "0.0336"} if items is None else items
        self.put(FILES["J11C"], generated({"items": items, "recorded_utc": self.tb.at(recorded)}))
        self.put(FILES["J11L"], generated({"prior_actual_usd": list(prior), "outstanding_usd": list(outstanding)}))
        core9 = json.loads(self.raw(FILES["J9"]))["core"]
        core = inventory.reconcile_cost(core9, items, terms_basis=self.ctx.terms.basis_record(),
                                        rate_usd_per_s=self.ctx.envelope.rate_usd_per_s,
                                        rounding_usd=self.ctx.terms.cost_rounding_usd)
        doc = self.record("J11", FILES["J11"], offset, j9_sha256=self.sha(FILES["J9"]),
                          j10_sha256=self.sha(FILES["J10"]), evidence=self.ref(FILES["J11C"]),
                          run_ledger=self.ref(FILES["J11L"]), core=core)
        if self.work.now is None or self.work.now < self.tb.t0_s + offset:
            self.work.now = self.tb.t0_s + offset                    # the trusted clock has reached J11
        return doc

    def close(self, *, utc: int = 1900, recorded: int = 1800, now: int = 2000, actual: str | None = None) -> dict:
        core = json.loads(self.raw(FILES["J11"]))["core"]
        self.put(FILES["J12R"], generated({"run_id": RUN, "wave_id": self.tb.wave, "recorded_utc": self.tb.at(recorded),
                                           "actual_usd": core["actual_total_usd"] if actual is None else actual}))
        self.work.now = self.tb.t0_s + now
        shas = {f"{key.lower()}_sha256": self.sha(FILES[key]) for key in ("J0", "J6", "J8", "J9", "J10", "J11")}
        return self.record("J12", FILES["J12"], reconciled=self.ref(FILES["J12R"]), utc=self.tb.at(utc),
                           terms=self.ctx.terms.basis_record(), **shas)

    def closed(self) -> None:
        """The complete live path through a verified closure."""
        self.live()
        self.stop()
        self.account()
        self.retain()
        self.cost()
        self.close()


def frame_reads(monkeypatch) -> list[tuple[str, int | None, int | None]]:
    """F-H: spy on every identity read of a saved file, recording its folder-relative name, the limit it was read under
    (None: streamed and hashed only) and how many bytes it kept. It wraps the reviewed reader without changing it."""
    calls, original = [], journal_mod.matches_identity

    def spy(path: Path, identity, *, limit=None):
        ok, data = original(path, identity, limit=limit)
        calls.append((f"{path.parent.name}/{path.name}", limit, None if data is None else len(data)))
        return ok, data

    monkeypatch.setattr(journal_mod, "matches_identity", spy)
    monkeypatch.setattr(authority, "matches_identity", spy)
    return calls


def placeholder(directory: Path, name: str) -> None:
    """A presence-only file for the observational scan's placement tests; it never confers authority."""
    store.json_exclusive(directory / name, {"generated": name})
