"""PI2338 helper C: private-key second screen only, AUTHORED_NOT_RUN.

A False result means only that no listed key matched. It is not a privacy,
projection, public-schema, parent-binding or publication decision. Caller-owned
exact native JSON objects must remain stable during traversal. This module has
no project dependency, I/O, context/marker/registry read or A/B codec coupling.

Regexes use Python re.search with default flags exactly as written in V2:
(^|_)ids?_sha256$ and ^ordered_.*sha256$. They are case-sensitive; dot excludes
newline, and dollar also matches before a single final newline. No fullmatch,
case folding, trimming, key normalization or value-content matching is added.
"""

from __future__ import annotations

import math
import re

PUBLIC_MAX_DEPTH = 10
PUBLIC_RULEBOOK_FIELD_TYPE = "PUBLIC_RULEBOOK_FIELD_TYPE"
PUBLIC_RULEBOOK_TOO_DEEP = "PUBLIC_RULEBOOK_TOO_DEEP"
_LITERAL_KEYS = frozenset((
    "decided_ids_sha256", "anchor_ids_sha256", "semantic_support_inputs",
    "certification", "metadata", "sample_id", "sample_ids",
))
_ID_KEY = re.compile(r"(^|_)ids?_sha256$")
_ORDERED_KEY = re.compile(r"^ordered_.*sha256$")


class PublicKeyScreenError(ValueError):
    """Fixed bounded shape/depth refusal without an offending key or value."""

    def __init__(self, code: str) -> None:
        if type(code) is not str or code not in (PUBLIC_RULEBOOK_FIELD_TYPE, PUBLIC_RULEBOOK_TOO_DEEP):
            raise ValueError("unknown public key screen refusal code")
        self._code = code
        super().__init__(f"{code}: public key screen refused")

    @property
    def code(self) -> str:
        return self._code


def _walk(value: object, depth: int, active: set[int]) -> bool:
    kind = type(value)
    if kind is type(None) or kind is bool or kind is int or kind is str:
        return False
    if kind is float:
        if not math.isfinite(value):
            raise PublicKeyScreenError(PUBLIC_RULEBOOK_FIELD_TYPE)
        return False
    if kind is not dict and kind is not list:
        raise PublicKeyScreenError(PUBLIC_RULEBOOK_FIELD_TYPE)
    identity = id(value)
    if identity in active:
        raise PublicKeyScreenError(PUBLIC_RULEBOOK_FIELD_TYPE)
    if depth >= PUBLIC_MAX_DEPTH:
        raise PublicKeyScreenError(PUBLIC_RULEBOOK_TOO_DEEP)
    active.add(identity)
    found = False
    try:
        if kind is dict:
            for key, child in value.items():
                if type(key) is not str:
                    raise PublicKeyScreenError(PUBLIC_RULEBOOK_FIELD_TYPE)
                if key in _LITERAL_KEYS or _ID_KEY.search(key) is not None or _ORDERED_KEY.search(key) is not None:
                    found = True
                child_found = _walk(child, depth + 1, active)
                found = found or child_found
        else:
            for child in value:
                child_found = _walk(child, depth + 1, active)
                found = found or child_found
    finally:
        active.remove(identity)
    return found


def has_private_public_keys(doc: object) -> bool:
    """Screen every native-tree key while validating the whole tree's shape.

    A prior match never skips later shape/cycle/depth checks. Exact native JSON
    scalars, finite floats, string dict keys and acyclic dict/list containers are
    required, with at most ten aggregate container levels. Shared acyclic native
    references are allowed and visited per occurrence; this is not a general
    CPU/memory quota or an atomic snapshot. No caller value is mutated, coerced,
    stringified or reflected, and no key/pointer is returned with the boolean.
    """

    return _walk(doc, 0, set())
