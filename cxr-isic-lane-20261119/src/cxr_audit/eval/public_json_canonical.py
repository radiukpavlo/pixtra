"""PI2338 codec B: standalone canonical JSON bytes, AUTHORED_NOT_RUN.

The caller owns an already typed/validated projection. This primitive checks
native JSON shape, depth, cycles and finite floats; it does not validate a public
schema, privacy, parent binding or authority and never publishes or reparses.
Output is bounded after encoding. Encoding can allocate its complete result;
no streaming or hostile-allocation bound is claimed. Objects must remain stable
through the shape check and encoding; no atomic snapshot is claimed.
"""

from __future__ import annotations

import json
import math

from cxr_audit.eval.public_json import (
    PUBLIC_MAX_BYTES,
    PUBLIC_MAX_DEPTH,
    PUBLIC_RULEBOOK_FIELD_TYPE,
    PUBLIC_RULEBOOK_TOO_DEEP,
    PUBLIC_RULEBOOK_TOO_LARGE,
    PublicJsonError,
)


def _check_json(value: object, depth: int, active: set[int]) -> None:
    """Visit exact native JSON types only, so custom mapping hooks never run."""

    kind = type(value)
    if kind is type(None) or kind is bool or kind is int or kind is str:
        return
    if kind is float:
        if not math.isfinite(value):
            raise PublicJsonError(PUBLIC_RULEBOOK_FIELD_TYPE)
        return
    if kind is not dict and kind is not list:
        raise PublicJsonError(PUBLIC_RULEBOOK_FIELD_TYPE)
    identity = id(value)
    if identity in active:
        raise PublicJsonError(PUBLIC_RULEBOOK_FIELD_TYPE)
    if depth >= PUBLIC_MAX_DEPTH:
        raise PublicJsonError(PUBLIC_RULEBOOK_TOO_DEEP)
    active.add(identity)
    try:
        if kind is dict:
            for key, child in value.items():
                if type(key) is not str:
                    raise PublicJsonError(PUBLIC_RULEBOOK_FIELD_TYPE)
                _check_json(child, depth + 1, active)
        else:
            for child in value:
                _check_json(child, depth + 1, active)
    finally:
        active.remove(identity)


def public_json_bytes(doc: object) -> bytes:
    """Sorted/indent-two/ASCII/finite JSON in UTF-8 with exactly one final LF.

    Strict scalar types and list order are retained. Repeated acyclic container
    references are allowed; active-path cycles and non-native types are refused.
    Only declared encoding/value/recursion failures are adapted. Memory and
    unrelated programmer/process failures propagate, with no fallback output.
    """

    try:
        _check_json(doc, 0, set())
        encoded = (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True,
                              allow_nan=False) + "\n").encode("utf-8")
    except PublicJsonError:
        raise
    except RecursionError:
        raise PublicJsonError(PUBLIC_RULEBOOK_TOO_DEEP) from None
    except (TypeError, ValueError, OverflowError):
        raise PublicJsonError(PUBLIC_RULEBOOK_FIELD_TYPE) from None
    if len(encoded) > PUBLIC_MAX_BYTES:
        raise PublicJsonError(PUBLIC_RULEBOOK_TOO_LARGE)
    return encoded
