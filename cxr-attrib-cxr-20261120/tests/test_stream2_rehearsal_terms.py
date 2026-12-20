"""Rehearsal terms, lifecycle envelope and the exact US$5 guard (REV4 sections 3.2-3.4 and 6.2; ruling B4).

Generated terms only: :mod:`stream2_rehearsal_fixtures` labels every value as a test fixture, never a provider
statement or a current rate."""
from __future__ import annotations

import hashlib
import math
import re
import subprocess
import sys
from decimal import ROUND_CEILING, Decimal, localcontext

import pytest
from conftest import REPO
from stream2_rehearsal_fixtures import read_terms, terms_doc, terms_raw

from cxr_audit import config
from cxr_audit.cloud import rehearsal_terms as terms


def _refusal(reason: str):
    return pytest.raises(terms.RehearsalRefusal, match=f"^{reason}:")


# ---- the terms record ----

def test_a_complete_generated_terms_record_reads_into_exact_decimals():
    t = read_terms()
    assert (t.n_w, t.window_kind, t.window_s) == (2, "absolute", None)
    assert (t.p_s, t.l_s, t.sigma_s, t.lambda_s, t.h_max_s) == (Decimal(10), Decimal(5), Decimal(30),
                                                                 Decimal(60), None)
    assert all(type(v) is Decimal for v in (t.egress_usd_per_gib, t.retention_usd, t.cost_rounding_usd))
    assert t.termination_causes == ("completed", "preempted", "timeout")


def test_the_record_must_have_its_pinned_lowercase_sha256():
    raw = terms_raw()
    with _refusal("terms_unpinned"):
        terms.read_terms(raw, terms.sha256_hex(raw).upper())
    with _refusal("terms_unpinned"):
        terms.read_terms(raw, "0" * 64)
    with _refusal("terms_unpinned"):
        terms.read_terms(raw + b" ", terms.sha256_hex(raw))


@pytest.mark.parametrize("raw", [
    b'{"schema":"cxr_audit.modal_provider_terms/1","schema":"x"}\n',            # duplicate keys
    b'{"n":1.5}\n',                                                              # a float
    b'{"n":NaN}\n',                                                              # NaN
    b'{ "n": 1 }\n',                                                             # valid but not canonical
    b'{"n":1}',                                                                  # no final LF
    b"\xff\n",                                                                   # not UTF-8
])
def test_a_record_that_is_not_strict_canonical_json_refuses(raw):
    with _refusal("record_invalid"):
        terms.read_terms(raw, terms.sha256_hex(raw))


@pytest.mark.parametrize(("overrides", "reason"), [
    ({"window_kind": "rolling"}, "window_kind_unstated"),
    ({"window_kind": None}, "window_kind_unstated"),
    ({"window_kind": "absolute", "window_s": "100"}, "window_kind_unstated"),
    ({"window_kind": "sliding", "window_s": None}, "window_kind_unstated"),
    ({"window_kind": "fixed", "window_s": None}, "window_kind_unstated"),
    ({"inventory_complete": False}, "inventory_unproved"),
    ({"inventory_complete": None}, "inventory_unproved"),
    ({"timeouts_enforced_per_attempt": False}, "timeouts_unproved"),
    ({"termination_causes": []}, "terms_invalid"),
    ({"termination_causes": ["done", "done"]}, "terms_invalid"),
    ({"n_w": 0}, "term_invalid"),
    ({"n_w": True}, "term_invalid"),
    ({"p_s": "1e3"}, "term_invalid"),
    ({"p_s": "-1"}, "term_invalid"),
    ({"p_s": 10}, "term_invalid"),
    ({"egress_usd_per_gib": "0.1.0"}, "term_invalid"),
    ({"window_kind": "sliding", "window_s": "0"}, "term_invalid"),
])
def test_unstated_or_malformed_terms_refuse(overrides, reason):
    with _refusal(reason):
        read_terms(**overrides)


def test_an_extra_or_missing_term_refuses():
    doc = terms_doc()
    doc["terms"]["surprise"] = "1"
    raw = terms.canonical_bytes(doc, newline=True)
    with _refusal("terms_invalid"):
        terms.read_terms(raw, terms.sha256_hex(raw))
    doc = terms_doc()
    del doc["terms"]["h_max_s"]
    raw = terms.canonical_bytes(doc, newline=True)
    with _refusal("terms_invalid"):
        terms.read_terms(raw, terms.sha256_hex(raw))


# ---- the horizon and the number of starts ----

def test_the_horizon_is_d_plus_c_plus_lambda_sigma_and_l_or_h_max_whichever_is_smaller():
    assert terms.D_CLIENT == 105 and terms.C_CLIENT == 300
    assert terms.horizon_seconds(read_terms()) == 105 + 300 + 60 + 30 + 5
    assert terms.horizon_seconds(read_terms(h_max_s="450")) == 450
    assert terms.horizon_seconds(read_terms(h_max_s="900")) == 500
    assert terms.horizon_seconds(read_terms(lambda_s=None, h_max_s="450")) == 450       # H_max alone
    assert terms.horizon_seconds(read_terms(sigma_s=None, h_max_s="449.2")) == 450      # rounded up
    assert terms.horizon_seconds(read_terms(lambda_s="60.1")) == 501


@pytest.mark.parametrize("overrides", [{"lambda_s": None}, {"sigma_s": None}, {"lambda_s": None, "sigma_s": None}])
def test_a_horizon_that_is_not_finite_refuses(overrides):
    with _refusal("horizon_not_finite"):
        terms.horizon_seconds(read_terms(**overrides))


@pytest.mark.parametrize(("kind", "window", "expected"), [
    ("absolute", None, 2), ("sliding", "100", 2 * 5), ("fixed", "100", 2 * 6), ("sliding", "300", 2 * 2),
    ("fixed", "300", 2 * 3), ("sliding", "500", 2), ("fixed", "499.9", 2 * 3)])
def test_absolute_sliding_and_fixed_windows_give_n_total(kind, window, expected):
    assert terms.total_starts(read_terms(window_kind=kind, window_s=window), 500) == expected


def test_total_starts_needs_a_positive_integer_horizon():
    for horizon in (0, -1, 1.5, True, Decimal(500)):
        with _refusal("horizon_not_finite"):
            terms.total_starts(read_terms(), horizon)


# ---- the lifecycle (reading A) ----

def test_the_lifecycle_bounds_seconds_frame_cap_and_bytes():
    life = terms.lifecycle(read_terms(), weights_length=100)
    assert (life.horizon_s, life.n_total, life.per_attempt_s, life.x_f_s) == (500, 2, 105, 210)
    assert life.f_cap == 256 * 2**20 // 2 - 4096 - 4 * 2**10 - 64 * 2**10
    assert life.b_f == 2 * (life.f_cap + 4096 + 4 * 2**10 + 64 * 2**10) <= terms.PER_FIT_BYTES
    assert life.to_record()["x_f_s"] == 210


def test_seconds_round_up_and_the_300_second_ceiling_is_exact():
    life = terms.lifecycle(read_terms(p_s="10.5"), weights_length=100)
    assert (life.per_attempt_s, life.x_f_s) == (106, 211)                    # 105.5 -> 106; 2 * 105.5 -> 211
    assert terms.lifecycle(read_terms(p_s="60", l_s="0"), weights_length=1).x_f_s == 300
    with _refusal("seconds_ceiling"):
        terms.lifecycle(read_terms(p_s="60", l_s="0.000001"), weights_length=1)
    with _refusal("seconds_ceiling"):
        terms.lifecycle(read_terms(window_kind="sliding", window_s="100"), weights_length=1)


def test_the_frame_cap_admits_the_refusal_frame_and_the_exact_weight_frame_or_refuses():
    life = terms.lifecycle(read_terms(), weights_length=1)
    largest = life.f_cap - terms.FRAME_PREFIX - terms.HEADER_MAX
    assert terms.lifecycle(read_terms(), weights_length=largest).f_cap == life.f_cap
    with _refusal("frame_cap_too_small"):
        terms.lifecycle(read_terms(), weights_length=largest + 1)
    with _refusal("frame_cap_nonpositive"):
        terms.frame_cap(read_terms(o_ser_bytes=terms.PER_FIT_BYTES), 1)
    with _refusal("frame_cap_too_small"):
        terms.lifecycle(read_terms(o_ser_bytes=128 * 2**20 - 4 * 2**10 - 64 * 2**10 - 100), weights_length=1)
    for weights_length in (0, -1, True, 1.0):
        with _refusal("term_invalid"):
            terms.lifecycle(read_terms(), weights_length=weights_length)


# ---- money (B4) ----

def test_money_rounds_up_to_six_places_and_seconds_and_bytes_to_integers():
    assert terms.ceil_usd(Decimal("0.0000001")) == Decimal("0.000001")
    assert terms.ceil_usd(Decimal("0.1260000")) == Decimal("0.126000")
    assert terms.ceil_int(Decimal("104.000001")) == 105
    assert terms.ceil_int(Decimal(105)) == 105


def test_the_fit_envelope_is_exact():
    rate = Decimal("0.0006")
    envelope = terms.fit_envelope("convnext_tiny", read_terms(), rate, weights_length=100)
    assert envelope.compute_usd == Decimal("0.126000")                        # 210 s * r
    assert envelope.egress_usd == Decimal("0.025000")                         # 256 MiB = 0.25 GiB * 0.10
    assert (envelope.retention_usd, envelope.other_fees_usd) == (Decimal("0.001000"), Decimal("0.000000"))
    assert envelope.total_usd == Decimal("0.152000")
    record = envelope.to_record()
    assert record["total_usd"] == "0.152000" and record["x_f_s"] == 210
    tiny = terms.fit_envelope("resnet50", read_terms(), Decimal("0.0000001"), weights_length=100)
    assert tiny.to_record()["rate_usd_per_s"] == "0.0000001"                 # never "1E-7"
    for bad in (0.0006, Decimal(0), Decimal(-1), Decimal("NaN"), "0.0006"):
        with _refusal("rate_invalid"):
            terms.fit_envelope("resnet50", read_terms(), bad, weights_length=100)


def test_the_usd_ceiling_has_no_tolerance():
    envelope = terms.fit_envelope("convnext_tiny", read_terms(), Decimal("0.0006"), weights_length=100)
    assert terms.ceiling_check(closed_actual_usd=[Decimal("4.848")], unclosed_envelope_usd=[],
                               new_envelope=envelope, total_bytes=[]) == Decimal("5.000000")
    with _refusal("usd_ceiling"):
        terms.ceiling_check(closed_actual_usd=[Decimal("4.848000001")], unclosed_envelope_usd=[],
                            new_envelope=envelope, total_bytes=[])
    with _refusal("usd_ceiling"):
        terms.ceiling_check(closed_actual_usd=[], unclosed_envelope_usd=[Decimal("4.848001")],
                            new_envelope=envelope, total_bytes=[])
    with _refusal("bytes_ceiling"):
        terms.ceiling_check(closed_actual_usd=[], unclosed_envelope_usd=[], new_envelope=envelope,
                            total_bytes=[terms.TOTAL_BYTES - envelope.lifecycle.b_f + 1])
    for bad in ([0.5], [Decimal("-0.1")], [Decimal("Infinity")]):
        with _refusal("money_invalid"):
            terms.ceiling_check(closed_actual_usd=bad, unclosed_envelope_usd=[], new_envelope=envelope,
                                total_bytes=[])


def test_the_after_fit_check_is_a_terminal_breach():
    terms.after_fit_check(billed_seconds=Decimal(300), actual_total_usd=Decimal("2.50"))
    with _refusal("envelope_breach"):
        terms.after_fit_check(billed_seconds=Decimal("300.000001"), actual_total_usd=Decimal(0))
    with _refusal("envelope_breach"):
        terms.after_fit_check(billed_seconds=Decimal(1), actual_total_usd=Decimal("2.500001"))
    with _refusal("money_invalid"):
        terms.after_fit_check(billed_seconds=300, actual_total_usd=Decimal(0))


def test_the_ledger_string_never_under_reserves():
    assert terms.ledger_reservation(Decimal("0.152000")) == "0.1520"
    assert terms.ledger_reservation(Decimal("0.15200001")) == "0.1521"
    terms.stored_reservation_covers("0.1521", Decimal("0.15200001"))
    with _refusal("ledger_reservation_short"):
        terms.stored_reservation_covers("0.1520", Decimal("0.15200001"))
    for stored in (0.1521, "1e-1", " 0.1521", None):
        with _refusal("ledger_reservation_short"):
            terms.stored_reservation_covers(stored, Decimal("0.1"))
    for bad in (0.1, Decimal("-0.1"), Decimal("NaN")):
        with _refusal("money_invalid"):
            terms.ledger_reservation(bad)


CLOUD_YAML_SHA256 = "a486980717459ec9af9540f82180d3d1bb1e4ff21d5a1a6923e48aebf3a5c69b"
RAW_RATE_TOKENS = {"gpu": "1.95", "cpu": "0.0473", "memory": "0.008"}


def test_the_frozen_snapshot_tokens_agree_with_the_shortest_representations():
    """Pins the raw tokens of the current frozen file independently of the loader (R3); not a general literal reader."""
    raw = (REPO / "configs" / "v4" / "cloud.yaml").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == CLOUD_YAML_SHA256
    text = raw.decode("utf-8")
    found = {"gpu": re.search(r"^  gpu_usd_per_hour: \{L40S: ([0-9.]+),", text, re.MULTILINE),
             "cpu": re.search(r"^  cpu_usd_per_core_hour: ([0-9.]+)$", text, re.MULTILINE),
             "memory": re.search(r"^  memory_usd_per_gib_hour: ([0-9.]+)$", text, re.MULTILINE)}
    assert {key: match.group(1) for key, match in found.items() if match} == RAW_RATE_TOKENS
    snapshot = config.load_v4("cloud")["rates_snapshot"]
    loaded = {"gpu": snapshot["gpu_usd_per_hour"]["L40S"], "cpu": snapshot["cpu_usd_per_core_hour"],
              "memory": snapshot["memory_usd_per_gib_hour"]}
    assert {key: repr(value) for key, value in loaded.items()} == RAW_RATE_TOKENS


def test_the_configured_rate_converts_each_loaded_number_through_its_shortest_repr():
    cfg = config.load_v4("cloud")
    snapshot = cfg["rates_snapshot"]
    hourly = (Decimal(repr(snapshot["gpu_usd_per_hour"]["L40S"])) + 4 * Decimal(repr(snapshot["cpu_usd_per_core_hour"]))
              + 16 * Decimal(repr(snapshot["memory_usd_per_gib_hour"])))
    with localcontext() as context:
        context.prec, context.rounding = 60, ROUND_CEILING
        expected = hourly / 3600
    assert terms.configured_usd_per_second(cfg) == expected
    for bad in (math.nan, -1.0, True, "1.95"):
        broken = {"rates_snapshot": {**snapshot, "gpu_usd_per_hour": {"L40S": bad}}}
        with _refusal("rate_invalid"):
            terms.configured_usd_per_second(broken)


def test_the_envelope_rate_is_the_larger_rate_and_refuses_a_stale_list_rate():
    entry = terms.rate_entry("0.0007", "2026-10-24")
    assert terms.envelope_rate(entry, Decimal("0.0006"), launch_date="2026-10-24") == Decimal("0.0007")
    assert terms.envelope_rate(entry, Decimal("0.0008"), launch_date="2026-10-24") == Decimal("0.0008")
    with _refusal("rate_stale"):
        terms.envelope_rate(entry, Decimal("0.0006"), launch_date="2026-10-25")
    for value, day in ((0.0007, "2026-10-24"), ("0.0007", "24.10.2026")):
        with pytest.raises(terms.RehearsalRefusal):
            terms.rate_entry(value, day)


# ---- strict records ----

def test_canonical_bytes_refuse_floats_and_non_string_keys():
    assert terms.canonical_bytes({"b": [1, "é"], "a": None}, newline=True) == '{"a":null,"b":[1,"é"]}\n'.encode()
    for bad in ({"x": 1.0}, {1: "x"}, {"x": (1, 2)}, {"x": float("nan")}, {"x": b"bytes"}):
        with _refusal("record_invalid"):
            terms.canonical_bytes(bad, newline=False)


def test_run_and_fit_identities_are_closed():
    terms.check_run_fit("reh-test-1", "resnet50")
    for run_id, fit in (("", "resnet50"), ("a/b", "resnet50"), ("x" * 65, "resnet50"), ("ok", "vit_b_16"),
                        (1, "resnet50")):
        with pytest.raises(terms.RehearsalRefusal):
            terms.check_run_fit(run_id, fit)


def test_no_rehearsal_module_imports_a_cloud_client_torch_or_a_study_module():
    code = ("import sys; sys.path.insert(0, sys.argv[1]);"
            "import cxr_audit.cloud.rehearsal_terms, cxr_audit.cloud.rehearsal_frame,"
            " cxr_audit.cloud.rehearsal_store, cxr_audit.cloud.rehearsal_journal,"
            " cxr_audit.cloud.rehearsal_inventory, cxr_audit.cloud.rehearsal_authority;"
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('modal', 'torch', 'torchvision', 'numpy')"
            " or (m.startswith('cxr_audit.') and not m.startswith('cxr_audit.cloud'))))")
    out = subprocess.run([sys.executable, "-c", code, str(REPO / "src")], capture_output=True, text=True,
                         timeout=120, check=True)
    assert out.stdout.strip() == "[]"
