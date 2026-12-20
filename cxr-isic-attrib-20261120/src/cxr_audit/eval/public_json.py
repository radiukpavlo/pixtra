"""PI2338 codec A: bounded strict JSON parsing, AUTHORED_NOT_RUN.

No public schema, privacy, projection, authentication or publication decision is
made here. The caller supplies owned bytes and a trusted diagnostic source label.
The semantic decoder is the existing expected_scope.strict_json, imported only
at the explicit call port after the byte-size and nesting checks. This avoids a
module-level RR/ES import cycle; callers must not invoke the port during partial
initialization of those modules. Import/programmer failures have no fallback.
"""

from __future__ import annotations

from typing import Any

PUBLIC_MAX_BYTES = 1048576
PUBLIC_MAX_DEPTH = 10
PUBLIC_RULEBOOK_TOO_LARGE = "PUBLIC_RULEBOOK_TOO_LARGE"
PUBLIC_RULEBOOK_TOO_DEEP = "PUBLIC_RULEBOOK_TOO_DEEP"
PUBLIC_RULEBOOK_PARSE = "PUBLIC_RULEBOOK_PARSE"
PUBLIC_RULEBOOK_FIELD_TYPE = "PUBLIC_RULEBOOK_FIELD_TYPE"
_CODES = frozenset((PUBLIC_RULEBOOK_TOO_LARGE, PUBLIC_RULEBOOK_TOO_DEEP,
                    PUBLIC_RULEBOOK_PARSE, PUBLIC_RULEBOOK_FIELD_TYPE))


class PublicJsonError(ValueError):
    """Fixed, bounded outer refusal without JSON values, keys or source text."""

    def __init__(self, code: str) -> None:
        if type(code) is not str or code not in _CODES:
            raise ValueError("unknown public JSON refusal code")
        self._code = code
        super().__init__(f"{code}: public JSON refused")

    @property
    def code(self) -> str:
        return self._code


def _check_depth(raw: bytes) -> None:
    """Bound aggregate container nesting before decoding, without parsing JSON.

    Backslash state is consumed one byte at a time inside strings, so odd/even
    escape parity determines whether a quote ends the string. Invalid grammar
    is still the strict decoder's responsibility; this scan never admits it.
    """

    depth, in_string, escaped = 0, False, False
    for byte in raw:
        if in_string:
            if escaped:
                escaped = False
            elif byte == 92:  # backslash
                escaped = True
            elif byte == 34:  # quote
                in_string = False
        elif byte == 34:
            in_string = True
        elif byte in (91, 123):  # [ {
            depth += 1
            if depth > PUBLIC_MAX_DEPTH:
                raise PublicJsonError(PUBLIC_RULEBOOK_TOO_DEEP)
        elif byte in (93, 125) and depth:  # ] }
            depth -= 1


def _strict_json(raw: bytes, source: str) -> Any:
    """Late-call port to the supplied ES semantic parser, with explicit adaptation."""

    from cxr_audit.eval import expected_scope

    try:
        return expected_scope.strict_json(raw, source)
    except expected_scope.ScopeError:
        raise PublicJsonError(PUBLIC_RULEBOOK_PARSE) from None


def parse_public_json(raw: bytes, source: str) -> Any:
    """Return any valid strict JSON value; size/depth bounds precede the decoder.

    Exact bytes only; equality at 1 MiB and aggregate depth ten is permitted.
    No canonical spelling, root schema or scalar-type normalization is imposed.
    A strict-parser RecursionError is a depth refusal; unrelated failures escape.
    The suppressed inner ScopeError may retain context in Python's exception
    object; only this fixed outer message is suitable for caller diagnostics.
    """

    if type(raw) is not bytes:
        raise PublicJsonError(PUBLIC_RULEBOOK_PARSE)
    if len(raw) > PUBLIC_MAX_BYTES:
        raise PublicJsonError(PUBLIC_RULEBOOK_TOO_LARGE)
    _check_depth(raw)
    try:
        return _strict_json(raw, source)
    except RecursionError:
        raise PublicJsonError(PUBLIC_RULEBOOK_TOO_DEEP) from None
