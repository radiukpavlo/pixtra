"""Read-free G2-a equality of comparator train latents to supplied frozen entries.

The caller owns the parsed receipt and supplies trusted context for exactly one
unit. This module authenticates neither context nor consumed bytes. It is not a
receipt validator or an admission boundary: the legacy comparator checks and an
explicit caller adapter remain necessary. No runner, configuration or I/O is
imported here. Source and controls are AUTHORED_NOT_RUN (allocation 20261029-1757).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

# Grammar of nonlinear.input_paths/expected_inputs: LATENT_FITS is full then
# fold0..fold4. Keep each A/logits/sidecar triple adjacent for deterministic errors.
COMPARATOR_LATENT_KEYS = tuple(
    f"latent_{fit}{suffix}"
    for fit in ("full", *(f"fold{k}" for k in range(5)))
    for suffix in ("", "_logits", "_sidecar")
)
COMPARATOR_LATENT_MISSING = "COMPARATOR_LATENT_MISSING"
COMPARATOR_LATENT_WRONG_UNIT = "COMPARATOR_LATENT_WRONG_UNIT"
COMPARATOR_LATENT_UNBOUND = "COMPARATOR_LATENT_UNBOUND"
COMPARATOR_LATENT_DIGEST_DIFFERS = "COMPARATOR_LATENT_DIGEST_DIFFERS"
COMPARATOR_LATENT_REFUSALS = (
    COMPARATOR_LATENT_MISSING,
    COMPARATOR_LATENT_WRONG_UNIT,
    COMPARATOR_LATENT_UNBOUND,
    COMPARATOR_LATENT_DIGEST_DIFFERS,
)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_WINDOWS_DEVICES = frozenset(("CON", "PRN", "AUX", "NUL", *(f"COM{k}" for k in range(1, 10)),
                              *(f"LPT{k}" for k in range(1, 10))))


@dataclass(frozen=True, slots=True)
class BindingProblem:
    """One bounded diagnostic: only a canonical latent key and a fixed code."""

    key: str
    code: str


class ComparatorBindingContextError(ValueError):
    """The caller supplied malformed context; no receipt decision was possible.

    This is deliberately not FreezeError. A caller must explicitly adapt it at
    its own boundary and must not substitute an empty expected scope.
    """


def _digest(value: object) -> bool:
    return type(value) is str and _SHA256.fullmatch(value) is not None


def _relative_path(value: object) -> bool:
    """Canonical relative POSIX spelling, also safe on the workstation host.

    No normalization or filesystem resolution is performed. Reject drive/ADS
    syntax, separators with host-dependent meaning, traversal, controls, Windows
    device names and trailing dot/space aliases rather than changing their text.
    """

    if type(value) is not str or not value:
        return False
    if any(ord(char) < 32 or ord(char) == 127 or char in '\\:<>"|?*' for char in value):
        return False
    parts = value.split("/")
    return all(part not in ("", ".", "..") and not part.endswith((".", " "))
               and part.split(".", 1)[0].upper() not in _WINDOWS_DEVICES for part in parts)


def _check_context(expected_latents: object, frozen_entries: object) -> None:
    if (not isinstance(expected_latents, Mapping)
            or len(expected_latents) != len(COMPARATOR_LATENT_KEYS)
            or any(type(key) is not str for key in expected_latents)
            or set(expected_latents) != set(COMPARATOR_LATENT_KEYS)):
        raise ComparatorBindingContextError("expected_latents must map exactly the 18 comparator latent keys")
    if any(not _relative_path(path) for path in expected_latents.values()):
        raise ComparatorBindingContextError("expected_latents contains an unsafe or malformed relative path")
    if len(set(expected_latents.values())) != len(COMPARATOR_LATENT_KEYS):
        raise ComparatorBindingContextError("expected_latents must name 18 distinct paths")
    if not isinstance(frozen_entries, Mapping):
        raise ComparatorBindingContextError("frozen_entries must be a path-to-SHA-256 mapping")
    if any(not _relative_path(path) or not _digest(digest) for path, digest in frozen_entries.items()):
        raise ComparatorBindingContextError("frozen_entries contains an unsafe path or malformed lowercase SHA-256")


def comparator_latent_problems(
    receipt: object,
    *,
    expected_latents: Mapping[str, str],
    frozen_entries: Mapping[str, str],
) -> tuple[BindingProblem, ...]:
    """Compare the 18 latent entries, collecting at most one problem per key.

    Context is checked first, even for a malformed receipt. ``expected_latents``
    is the exact latent subset of nonlinear.expected_inputs for one trusted
    unit; frozen_entries is the caller's validated FROZEN_RULES entry map. An
    empty frozen map is valid and yields UNBOUND for every well-formed expected
    entry. A malformed expected map never becomes an empty scope.

    Per-key precedence is MISSING (including malformed path/digest), WRONG_UNIT,
    UNBOUND, then DIGEST_DIFFERS. Extra receipt fields and non-latent inputs are
    left to the legacy validator. Caller-owned objects must stay stable during
    this call; they are never mutated. The output contains no receipt values.
    """

    _check_context(expected_latents, frozen_entries)
    inputs = receipt.get("inputs") if isinstance(receipt, Mapping) else None
    problems = []
    for key in COMPARATOR_LATENT_KEYS:
        entry = inputs.get(key) if isinstance(inputs, Mapping) else None
        path = entry.get("path") if isinstance(entry, Mapping) else None
        digest = entry.get("sha256") if isinstance(entry, Mapping) else None
        if not _relative_path(path) or not _digest(digest):
            code = COMPARATOR_LATENT_MISSING
        elif path != expected_latents[key]:
            code = COMPARATOR_LATENT_WRONG_UNIT
        elif path not in frozen_entries:
            code = COMPARATOR_LATENT_UNBOUND
        elif digest != frozen_entries[path]:
            code = COMPARATOR_LATENT_DIGEST_DIFFERS
        else:
            continue
        problems.append(BindingProblem(key=key, code=code))
    return tuple(problems)
