"""Typed target transforms (SPECIFICATION.md §9.1 "Dimensions, fitted coordinates and typed transforms"; E3).

| Transform | Registry dtypes | forward ``g_j(x)`` | inverse | standardize |
|---|---|---|---|---|
| ``identity`` (primary: Booleans, bounded fractions) | bool, fraction | ``x`` | ``x`` | Booleans mu 0, s 1; fractions observed mean/SD |
| ``identity_count`` (primary: counts) | count | ``x`` | ``x`` (zero floor in the decoder) | observed mean/SD |
| ``log1p`` (count sensitivity) | count | ``log(1 + x)`` | ``exp(z) - 1``, floor 0 | yes |
| ``logit_clipped`` (fraction sensitivity) | fraction | ``logit(clip(x, 0.001, 0.999))`` | ``sigmoid(z)`` | yes |

The inverse of ``identity`` and ``identity_count`` never clips: clipping to the declared domain belongs to the
symbolic decoder (§9.5) and never conceals a transition failure.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

LOGIT_CLIP = (0.001, 0.999)


@dataclass(frozen=True)
class Transform:
    name: str
    forward: Callable[[np.ndarray], np.ndarray]
    inverse: Callable[[np.ndarray], np.ndarray]


def _identity(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _log1p_forward(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.asarray(x, dtype=np.float64))


def _log1p_inverse(z: np.ndarray) -> np.ndarray:
    return np.maximum(np.expm1(np.asarray(z, dtype=np.float64)), 0.0)


def _logit_forward(x: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(x, dtype=np.float64), *LOGIT_CLIP)
    return np.log(p) - np.log1p(-p)


def _logit_inverse(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


TRANSFORMS: dict[str, Transform] = {
    "identity": Transform("identity", _identity, _identity),
    "identity_count": Transform("identity_count", _identity, _identity),
    "log1p": Transform("log1p", _log1p_forward, _log1p_inverse),
    "logit_clipped": Transform("logit_clipped", _logit_forward, _logit_inverse),
}

PRIMARY = {"bool": "identity", "fraction": "identity", "count": "identity_count"}
SENSITIVITY = {"count": "log1p", "fraction": "logit_clipped"}


def get(name: str) -> Transform:
    """The transform object ``name`` with ``forward`` and ``inverse``."""

    try:
        return TRANSFORMS[name]
    except KeyError:
        raise KeyError(f"unknown target transform {name!r}; registered: {sorted(TRANSFORMS)}") from None


def primary_for(kind: str) -> str:
    """The primary transform for a target kind (``bool``, ``fraction`` or ``count``; §9.1)."""

    try:
        return PRIMARY[kind]
    except KeyError:
        raise KeyError(f"no primary transform for target kind {kind!r}") from None
