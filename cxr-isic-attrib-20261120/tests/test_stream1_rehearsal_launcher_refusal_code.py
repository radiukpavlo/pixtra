"""Step C (PI FINAL 20261115-1744 item 2): the real adapter keeps ONLY a worker refusal's code token from a failed
result's ``exception`` text (modal 1.6.1: ``repr(exc)``), never the message, and the launcher records it as
``refusal_code`` only if it is one of P's fixed codes. Pure checks with fakes: no SDK, network, credential or state
folder."""
from __future__ import annotations

import time
import types

import pytest

from cxr_audit.cloud import rehearsal_minimal_payload as P
from cxr_audit.cloud import rehearsal_terms as terms
from cxr_rehearsal_launcher import launcher, sdk_modal

MSGMARK = "MESSAGEMARKER4b7d"
LIMIT = 2**20
LITERAL_CODES = ("fit_invalid", "frame_cap_nonpositive", "frame_cap_too_large", "header_too_large", "marker_identity",
                 "marker_invalid", "run_invalid")


def refused(reason, function, *args, **kwargs):
    with pytest.raises(terms.RehearsalRefusal) as caught:
        function(*args, **kwargs)
    assert caught.value.reason == reason, caught.value
    return caught.value


class _Result:
    GENERIC_STATUS_SUCCESS = 1

    def __init__(self, status, exception):
        self.status, self.exception = status, exception


class _Item:
    def __init__(self, result):
        self.idx, self.result, self.data_format = 0, result, 1


class _Response:
    def __init__(self, items):
        self.outputs = items


PB = types.SimpleNamespace(FunctionGetOutputsResponse=_Response, FunctionGetOutputsItem=_Item, GenericResult=_Result,
                           DATA_FORMAT_PICKLE=1)


def test_every_p_code_is_read_back_from_its_repr():
    codes = set(P._MESSAGES) | set(LITERAL_CODES)
    assert codes == launcher.P_REFUSAL_CODES
    for code in codes:
        assert sdk_modal.refusal_token(repr(P.PayloadRefusal(code, P._MESSAGES.get(code, MSGMARK)))) == code
        assert sdk_modal.refusal_token(repr(P.PayloadRefusal(code, MSGMARK + " it's"))) == code   # double quotes
        assert sdk_modal.refusal_token(f"PayloadRefusal('{code}: {MSGMARK}')") == code


def test_only_the_token_of_a_payload_refusal_repr_is_taken():
    assert sdk_modal.refusal_token("PayloadRefusal('run_invalid: " + MSGMARK + "')") == "run_invalid"
    assert sdk_modal.refusal_token('PayloadRefusal("runtime_invalid_input_id_colon: ' + MSGMARK + '")') == \
        "runtime_invalid_input_id_colon"
    for bad in (None, 7, b"PayloadRefusal('run_invalid: x')", "", "ValueError('run_invalid: x')",
                "xPayloadRefusal('run_invalid: x')", "PayloadRefusal('Run_invalid: x')", "PayloadRefusal(run_invalid: x)",
                "PayloadRefusal('run_invalid:x')", "PayloadRefusal('" + "a" * 65 + ": x')", "PayloadRefusal('9a: x')"):
        assert sdk_modal.refusal_token(bad) is None


def test_a_failed_result_carries_the_token_alone():
    text = 'PayloadRefusal("runtime_invalid_input_id_colon: ' + MSGMARK + '")'
    exc = refused("result_status", vars(sdk_modal)["_own_blob_id"], _Response([_Item(_Result(2, text))]), PB)
    assert exc.refusal_token == "runtime_invalid_input_id_colon"
    assert MSGMARK not in str(exc) and MSGMARK not in repr(exc) and MSGMARK not in repr(vars(exc))
    other = refused("result_status", vars(sdk_modal)["_own_blob_id"], _Response([_Item(_Result(2, "boom"))]), PB)
    assert other.refusal_token is None


def test_the_adapter_keeps_the_observed_token_and_nothing_else(monkeypatch):
    def failing(*_args):
        refusal = terms.RehearsalRefusal("result_status", "the SDK adapter refused; no provider text is kept")
        refusal.refusal_token = "runtime_invalid_call_id_colon"
        raise refusal

    monkeypatch.setattr(sdk_modal, "_rpc", failing)
    adapter = sdk_modal.ModalAdapter()
    assert adapter.observed_refusal is None
    refused("result_status", adapter.collect, "fc-test", timeout_s=5.0, blob_limit=LIMIT)
    assert adapter.observed_refusal == "runtime_invalid_call_id_colon"
    assert adapter.observed_host is None


def test_another_refusal_leaves_no_token(monkeypatch):
    def failing(*_args):
        raise terms.RehearsalRefusal("collect_rpc", "the SDK adapter refused; no provider text is kept")

    monkeypatch.setattr(sdk_modal, "_rpc", failing)
    adapter = sdk_modal.ModalAdapter()
    refused("collect_rpc", adapter.collect, "fc-test", timeout_s=5.0, blob_limit=LIMIT)
    assert adapter.observed_refusal is None


class _FakeFit:
    def __init__(self):
        self.call_id, self.run_id, self.fit = "fc-test", "reh-20261112-a", "convnext_tiny"
        self.unresolved = []
        self.records = []

    def record(self, phase, **fields):
        self.records.append((phase, fields))
        return fields


class _RefusingAdapter:
    observed_host = None
    observed_refusal = None

    def __init__(self, token):
        self.token = token

    def collect(self, *_args, **_kwargs):
        self.observed_refusal = self.token
        raise terms.RehearsalRefusal("result_status", "the SDK adapter refused; no provider text is kept")


@pytest.mark.parametrize(("token", "recorded"), [
    ("runtime_invalid_input_id_colon", "runtime_invalid_input_id_colon"), ("run_invalid", "run_invalid"),
    (None, "unrecognized"), ("not_a_p_code", "unrecognized"), ("runtime_invalid_input_id_chars", "unrecognized")])
def test_the_collect_record_carries_the_fixed_code_alone(token, recorded):
    fit = _FakeFit()
    code = vars(launcher)["_collect"](fit, _RefusingAdapter(token), time.monotonic, time.monotonic() + 5.0,
                                      launcher.DEFAULT_BINDINGS)
    assert code == launcher.EXIT_COLLECT_FAILED
    assert fit.records == [(launcher.COLLECT_FAILED,
                            {"blob_host": None, "reason": "result_status", "refusal_code": recorded})]
