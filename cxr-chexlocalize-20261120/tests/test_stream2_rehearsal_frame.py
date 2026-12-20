"""Rehearsal frames, the bounded verifier and the sidecar: every generated control of REV4 section 7.3.5.

Every control must refuse with a typed reason before any deserialization; nothing here loads torch data. Only the
exact-size test builds the two randomly initialized torchvision models (``weights=None``) on the CPU."""
from __future__ import annotations

import pytest
from stream2_rehearsal_fixtures import (
    CAP,
    FIT,
    RUN,
    WEIGHTS,
    good_refusal_frame,
    good_weight_frame,
    marker,
    raw_frame,
    read_terms,
    weights_header,
)

from cxr_audit.cloud import rehearsal_frame as frame
from cxr_audit.cloud import rehearsal_terms as terms


def _verify(raw, *, f_cap=CAP, run_id=RUN, fit=FIT):
    return frame.verify_frame(raw, f_cap=f_cap, run_id=run_id, fit=fit)


def _refused(raw, step, reason=None, **kwargs):
    with pytest.raises(frame.FrameRefusal) as caught:
        _verify(raw, **kwargs)
    assert caught.value.step == step
    if reason is not None:
        assert caught.value.reason == reason
    return caught.value


# ---- positive frames ----

def test_a_positive_weight_frame_verifies_over_exact_domains():
    raw = good_weight_frame()
    verified = _verify(raw)
    assert verified.kind == "weights" and verified.weights == WEIGHTS and verified.reason is None
    assert raw == frame.MAGIC + len(verified.header_raw).to_bytes(8, "big") + verified.header_raw + WEIGHTS
    record = verified.validation_record()
    assert record["weights_sha256"] == terms.sha256_hex(WEIGHTS) and record["weights_length"] == len(WEIGHTS)
    assert record["header_sha256"] == terms.sha256_hex(verified.header_raw)
    assert terms.sha256_hex(raw) not in raw.decode("latin-1")             # frame_sha256 is never inside a frame
    assert verified.header["marker"] == marker()


@pytest.mark.parametrize("reason", frame.REFUSAL_REASONS)
def test_a_positive_refusal_frame_verifies_and_carries_no_weights(reason):
    raw = good_refusal_frame(reason)
    verified = _verify(raw)
    assert (verified.kind, verified.weights, verified.reason) == ("refusal", None, reason)
    assert len(raw) == terms.FRAME_PREFIX + len(verified.header_raw) <= terms.FRAME_PREFIX + terms.HEADER_MAX
    assert verified.validation_record()["reason"] == reason


def test_a_weight_frame_over_f_cap_becomes_a_payload_over_cap_refusal_frame():
    exact = len(good_weight_frame())
    assert frame.weight_frame(run_id=RUN, fit=FIT, marker=marker(), weights=WEIGHTS, f_cap=exact) == good_weight_frame()
    over = frame.weight_frame(run_id=RUN, fit=FIT, marker=marker(), weights=WEIGHTS, f_cap=exact - 1)
    verified = _verify(over, f_cap=exact - 1)
    assert (verified.kind, verified.reason, verified.weights) == ("refusal", "payload_over_cap", None)


def test_frame_builders_refuse_bad_inputs():
    with pytest.raises(terms.RehearsalRefusal, match="^frame_weights:"):
        frame.weight_frame(run_id=RUN, fit=FIT, marker=marker(), weights=b"", f_cap=CAP)
    with pytest.raises(terms.RehearsalRefusal, match="^frame_weights:"):
        frame.weight_frame(run_id=RUN, fit=FIT, marker=marker(), weights=bytearray(WEIGHTS), f_cap=CAP)
    for cap in (0, -1, True, 1.0):
        with pytest.raises(terms.RehearsalRefusal, match="^frame_cap_nonpositive:"):
            frame.weight_frame(run_id=RUN, fit=FIT, marker=marker(), weights=WEIGHTS, f_cap=cap)
    with pytest.raises(terms.RehearsalRefusal, match="^frame_reason:"):
        frame.refusal_frame(run_id=RUN, fit=FIT, marker=marker(), reason="other")
    with pytest.raises(terms.RehearsalRefusal, match="^marker_identity:"):
        frame.refusal_frame(run_id=RUN, fit=FIT, marker=marker(fit="resnet50"), reason="deadline")


# ---- step 1: bounded before anything is parsed ----

def test_a_received_object_that_is_not_bytes_or_is_over_f_cap_refuses_at_step_1():
    raw = good_weight_frame()
    for received in (bytearray(raw), memoryview(raw), raw.decode("latin-1"), None):
        _refused(received, 1, "payload_refused")
    _refused(raw, 1, "payload_refused", f_cap=len(raw) - 1)
    for cap in (0, -5, True):
        with pytest.raises(terms.RehearsalRefusal, match="^frame_cap_nonpositive:"):
            _verify(raw, f_cap=cap)


# ---- byte flips ----

def _flip(raw: bytes, index: int) -> bytes:
    return raw[:index] + bytes([raw[index] ^ 0x01]) + raw[index + 1:]


def test_byte_flips_in_the_magic_the_length_field_the_header_and_w_refuse():
    raw = good_weight_frame()
    header_length = int.from_bytes(raw[8:16], "big")
    header = raw[16:16 + header_length]
    for index in range(8):
        _refused(_flip(raw, index), 3, "frame_magic")
    _refused(raw[:8] + bytes([0x80]) + raw[9:], 4, "frame_header_length")         # a huge length
    _refused(_flip(raw, 15), 5, "frame_header")                                   # the header boundary moves
    _refused(_flip(raw, 16), 5, "frame_header")                                   # "{" -> "z"
    kind_at = 16 + header.index(b'"kind":"weights"') + len(b'"kind":"')
    _refused(_flip(raw, kind_at), 5, "frame_header")                              # "weights" -> "veights"
    run_at = 16 + header.index(b'"run_id":"reh-test-1","schema":"cxr_audit.rehearsal_frame/1"') + len(
        b'"run_id":"reh-test-')
    _refused(_flip(raw, run_at), 5, "frame_identity")                             # another run
    _refused(_flip(raw, 16 + header_length), 7, "frame_weights")                  # first byte of W
    _refused(_flip(raw, len(raw) - 1), 7, "frame_weights")                        # last byte of W


def test_a_header_flip_that_leaves_a_valid_marker_is_left_to_the_inventory_step():
    """The header carries no digest of itself (non-circular domains), so a flip inside the marker's nonce yields a
    well-formed frame; step 8, the delivering marker against the streamed markers and the inventory, refuses it
    (see the inventory tests). The whole-frame digest in J3 still differs from the sent frame's."""
    raw = good_weight_frame()
    at = raw.index(b'"nonce":"') + len(b'"nonce":"')
    flipped = _flip(raw, at)
    verified = _verify(flipped)
    assert verified.header["marker"]["nonce"] != marker()["nonce"]
    assert terms.sha256_hex(flipped) != terms.sha256_hex(raw)


# ---- length errors ----

def test_length_errors_refuse():
    raw = good_weight_frame()
    _refused(raw[:-1], 7, "frame_weights")                                        # truncated
    _refused(raw + b"\x00", 7, "frame_weights")                                   # trailing bytes
    _refused(raw[:10], 3, "frame_magic")                                          # shorter than the prefix
    for delta in (-1, 1):
        header = weights_header(weights_length=len(WEIGHTS) + delta)
        _refused(raw_frame(header, WEIGHTS), 7, "frame_weights")
    empty = raw_frame(b"", WEIGHTS)
    _refused(empty, 4, "frame_header_length")                                     # length zero
    big = frame.MAGIC + (terms.HEADER_MAX + 1).to_bytes(8, "big") + b"{" * (terms.HEADER_MAX + 1)
    _refused(big, 4, "frame_header_length", f_cap=len(big))                       # above 64 KiB
    past = frame.MAGIC + (100).to_bytes(8, "big") + b"{}"
    _refused(past, 4, "frame_header_length")                                      # past the end


# ---- header errors ----

def test_header_errors_refuse_at_step_5():
    header = weights_header()
    canonical = terms.canonical_bytes(header, newline=False)
    _refused(raw_frame(canonical.replace(b",", b", ", 1), WEIGHTS), 5, "frame_header")       # valid, not canonical
    duplicate = canonical[:-1] + b',"kind":"weights"}'
    _refused(raw_frame(duplicate, WEIGHTS), 5, "frame_header")
    nan = canonical.replace(f'"weights_length":{len(WEIGHTS)}'.encode(), b'"weights_length":NaN')
    _refused(raw_frame(nan, WEIGHTS), 5, "frame_header")
    floated = canonical.replace(f'"weights_length":{len(WEIGHTS)}'.encode(), f'"weights_length":{len(WEIGHTS)}.0'.encode())
    _refused(raw_frame(floated, WEIGHTS), 5, "frame_header")
    _refused(raw_frame(canonical + b"\n", WEIGHTS), 5, "frame_header")
    _refused(raw_frame(b"[1,2]", WEIGHTS), 5, "frame_header")


@pytest.mark.parametrize("change", [
    {"schema": "cxr_audit.rehearsal_frame/2"}, {"kind": "other"}, {"extra": 1}, {"run_id": "reh-other"},
    {"fit": "resnet50"}, {"fit_record": {**frame.fit_record(RUN, FIT), "synthetic": 1}},     # true is never 1
    {"fit_record": {**frame.fit_record(RUN, FIT), "architecture": "resnet50"}},
    {"marker": marker(run_id="reh-other")}, {"marker": {**marker(), "nonce": "short"}},
])
def test_a_header_with_the_wrong_schema_kind_identity_or_marker_refuses_at_step_5(change):
    _refused(raw_frame(weights_header(**change), WEIGHTS), 5)


# ---- kind errors ----

def test_kind_errors_refuse():
    refusal = good_refusal_frame()
    _refused(refusal + b"x", 6, "frame_refusal")                                  # a refusal with a payload
    header = weights_header()
    for missing in ("weights_sha256", "weights_length"):
        partial = {key: value for key, value in header.items() if key != missing}
        _refused(raw_frame(partial, WEIGHTS), 5, "frame_header")                  # no digest fields
    for bad in ({"weights_sha256": "A" * 64}, {"weights_sha256": "0" * 63}, {"weights_length": 0},
                {"weights_length": True}, {"weights_length": str(len(WEIGHTS))}):
        _refused(raw_frame(weights_header(**bad), WEIGHTS), 7, "frame_weights")
    reason_header = {key: value for key, value in header.items() if key not in ("weights_length", "weights_sha256")}
    _refused(raw_frame({**reason_header, "kind": "refusal", "reason": "other"}), 6, "frame_refusal")
    _refused(raw_frame({**reason_header, "kind": "refusal", "reason": "deadline", "weights_length": 1}), 5)


# ---- the sidecar and the published outputs ----

def test_the_sidecar_is_one_exact_lf_line_and_output_names_are_fixed():
    digest = terms.sha256_hex(WEIGHTS)
    assert frame.sidecar(digest, FIT) == f"{digest}  convnext_tiny.weights.pt\n".encode()
    assert frame.output_names("resnet50") == ("resnet50.weights.pt", "resnet50.header.json",
                                              "resnet50.weights.pt.sha256")
    for bad in (digest.upper(), digest[:-1], None):
        with pytest.raises(terms.RehearsalRefusal, match="^sidecar_invalid:"):
            frame.sidecar(bad, FIT)
    with pytest.raises(terms.RehearsalRefusal, match="^fit_invalid:"):
        frame.output_names("vit")


def _outputs(**changes):
    verified = _verify(good_weight_frame())
    values = {"weights_raw": WEIGHTS, "header_raw": verified.header_raw,
              "sidecar_raw": frame.sidecar(terms.sha256_hex(WEIGHTS), FIT)}
    values.update(changes)
    frame.verify_outputs(fit=FIT, verified=verified, **values)


def test_the_published_outputs_verify_and_sidecar_errors_refuse():
    _outputs()
    digest = terms.sha256_hex(WEIGHTS)
    for sidecar_raw in (f"{'0' * 64}  convnext_tiny.weights.pt\n".encode(),            # a wrong digest
                        f"{digest}  resnet50.weights.pt\n".encode(),                    # a wrong file name
                        f"{digest}  convnext_tiny.weights.pt\r\n".encode(),             # CRLF
                        f"{digest}  convnext_tiny.weights.pt\n{digest}  x\n".encode(),  # an extra line
                        f"{digest} convnext_tiny.weights.pt\n".encode()):               # one space
        with pytest.raises(terms.RehearsalRefusal, match="^sidecar_invalid:"):
            _outputs(sidecar_raw=sidecar_raw)
    with pytest.raises(terms.RehearsalRefusal, match="^outputs_invalid:"):
        _outputs(weights_raw=WEIGHTS[:-1] + b"X")
    with pytest.raises(terms.RehearsalRefusal, match="^outputs_invalid:"):
        _outputs(header_raw=_verify(good_weight_frame()).header_raw + b"\n")
    with pytest.raises(terms.RehearsalRefusal, match="^outputs_invalid:"):
        _outputs(weights_raw=bytearray(WEIGHTS))
    with pytest.raises(terms.RehearsalRefusal, match="^outputs_invalid:"):
        frame.verify_outputs(fit=FIT, verified=_verify(good_refusal_frame()), weights_raw=b"x", header_raw=b"x",
                             sidecar_raw=b"x")


# ---- the marker ----

def test_marker_lines_parse_exactly_and_refuse_otherwise():
    line = frame.marker_line(marker())
    assert line.startswith(frame.MARKER_PREFIX)
    assert frame.parse_marker_line(line, run_id=RUN, fit=FIT) == marker()
    assert frame.make_marker(run_id=RUN, fit=FIT, task_id="ta-1", input_id=None, function_call_id=None,
                             container_utc="2026-10-24T12:00:05.123456Z", nonce="a" * 32)["input_id"] is None
    for bad in (line.replace(frame.MARKER_PREFIX, "CXR_OTHER "), line + " ", frame.MARKER_PREFIX + "{}",
                frame.MARKER_PREFIX + "x" * 5000, None, frame.MARKER_PREFIX + "\ud800"):
        with pytest.raises(terms.RehearsalRefusal):
            frame.parse_marker_line(bad, run_id=RUN, fit=FIT)
    with pytest.raises(terms.RehearsalRefusal, match="^marker_identity:"):
        frame.parse_marker_line(frame.marker_line(marker(run_id="reh-other")), run_id=RUN, fit=FIT)
    for change in ({"nonce": "A" * 32}, {"task_id": ""}, {"task_id": "a b"}, {"container_utc": "2026-02-30T00:00:00Z"},
                   {"container_utc": "2026-10-24 12:00:05"}, {"input_id": 7}):
        with pytest.raises(terms.RehearsalRefusal, match="^marker_invalid:"):
            frame.check_marker({**marker(), **change}, run_id=RUN, fit=FIT)


# ---- the exact generated weight length per architecture against F_cap ----

@pytest.mark.parametrize("fit", terms.FITS)
def test_the_exact_generated_weight_length_is_admitted_at_two_starts_and_refused_at_three(fit):
    state = frame.generated_state_dict(fit)
    length = frame.saved_length(state)
    assert length == len(frame.saved_bytes(state)) > 80 * 2**20
    del state
    assert frame.generated_weights_length(fit) == length
    life = terms.lifecycle(read_terms(), weights_length=length)
    assert terms.FRAME_PREFIX + terms.HEADER_MAX + length <= life.f_cap
    with pytest.raises(terms.RehearsalRefusal, match="^frame_cap_too_small:"):
        terms.lifecycle(read_terms(n_w=3, p_s="0", l_s="0"), weights_length=length)
