"""Shared constants and helpers of the results pipeline.

The pipeline never imports the producers (``pilot/`` for the CXR preliminary 2x2, ``isic/`` for ISIC 2017). It reads
their aggregate JSON files from verified release folders, by RFC 6901 pointer, against its own versioned contracts
(:mod:`results_pipeline.contracts`), so a producer change shows up as a contract failure, never as a silent misread.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

CXR = "cxr_prelim"
ISIC = "isic2017"
STUDIES = (CXR, ISIC)

CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
GRID_CELLS = ("cnxt_grid", "rn50_grid")
PRIMARY_CELL = "cnxt_grid"
# slot suffix -> producer backbone key (CXR s12 ``h2``; ISIC ``factorial`` contrasts)
BACKBONES = {"cnxt": "convnext_tiny", "rn50": "resnet50"}
BACKBONE_CELLS = {"convnext_tiny": ("cnxt_grid", "cnxt_gap"), "resnet50": ("rn50_grid", "rn50_gap")}

CXR_CORE_HEAD = "Y_pcgr_core"                     # s04 / s12 ``auroc_per_head`` core head
ISIC_HEADS = ("Y_melanoma", "Y_seborrheic_keratosis")
ISIC_VARIANTS = ("full", "ensemble", "full_tta", "ensemble_tta")          # isic/isic2017/infer.py:30
ISIC_PATTERNS = ("pigment_network", "negative_network", "streaks", "milia_like_cysts")   # adapter.py:48-54
ISIC_SUBSETS = ("full_split", "clean_subset")                             # steps/test_opening.py:69
RAND_LAST = "head_last_stage"                     # the end of the cascading randomisation (both producers)

# ISIC target families of B (adapter.py:58-59 and 306-319, analysis.py:33-36 at 6539f1d; config rho_families
# [area, centroid, periphery]). Integrator ruling H4 (20261119-155000Z): the 16 pattern-geometry targets are the
# denominator of rho_ISIC; the 3 lesion targets and the 4 presence targets are reported separately.
ISIC_RHO_FAMILIES = {"area": ("area_in_lesion",), "centroid": ("centroid_x", "centroid_y"),
                     "periphery": ("peripheral_share",)}
ISIC_RHO_TARGETS = tuple(f"{p}_{s}" for p in ISIC_PATTERNS for fam in ISIC_RHO_FAMILIES.values() for s in fam)
ISIC_LESION_TARGETS = ("lesion_area_fraction", "lesion_centroid_x", "lesion_centroid_y")
ISIC_PRESENCE_TARGETS = tuple(f"{p}_present" for p in ISIC_PATTERNS)


ISIC_FAMILY_LABELS = {"area": "area", "centroid": "centroid", "periphery": "peripheral share"}
ISIC_SEPARATE = "separate, not in the aggregate"


def isic_target_family(name: str) -> str | None:
    """The family label of one ISIC target of B (None for a name outside the 23), in Manuscript_2's wording
    (20261120-000500Z section 2): area, centroid, peripheral share; the lesion and presence targets are marked as
    separate (integrator ruling H4: only the 16 pattern-geometry targets form rho_ISIC)."""
    if name in ISIC_LESION_TARGETS:
        return f"lesion ({ISIC_SEPARATE})"
    if name in ISIC_PRESENCE_TARGETS:
        return f"presence ({ISIC_SEPARATE})"
    for fam, suffixes in ISIC_RHO_FAMILIES.items():
        if any(name == f"{p}_{s}" for p in ISIC_PATTERNS for s in suffixes):
            return ISIC_FAMILY_LABELS[fam]
    return None

SYNTHETIC_BANNER = "SYNTHETIC: built from synthetic test inputs; not a result"
# PI FINAL 20261120-1655: every addition is exploratory and post hoc (item 3). PI FINAL 0938: no aggregate
# reviewed after the cut-off enters the paper; created_utc and the pass-note stamp of EVERY results release must
# be no later than it (integrator 151100Z Q2; Claude main 150744Z section 3 and 151043Z section 2)
POST_HOC_LABEL = "Exploratory, post hoc."
AGGREGATE_CUTOFF = "2026-11-25T12:00:00Z"


class RefuseError(RuntimeError):
    """A release or build input is refused; nothing is written for it."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate object key {k!r}")
        out[k] = v
    return out


def _reject_constant(c: str) -> None:
    raise ValueError(f"non-standard JSON constant {c}")


def parse_json_bytes(data: bytes, *, allow_nan: bool = True) -> Any:
    """Strict UTF-8 JSON without duplicate object keys (review L2). With ``allow_nan`` (result files) the non-standard
    constants NaN and +-Infinity (allowed by Python's writer) read as None; without it (RELEASE.json) they are
    refused."""
    return json.loads(data.decode("utf-8"), object_pairs_hook=_no_duplicates,
                      parse_constant=(lambda _c: None) if allow_nan else _reject_constant)


def canonical(obj: Any) -> str:
    """Deterministic compact JSON text (sorted keys, ASCII)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def finite(x: Any) -> float | None:
    """A finite float, or None for null, NaN, infinities and non-numbers."""
    if not is_number(x):
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def unescape(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def split_pointer(pointer: str) -> list[str]:
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise ValueError(f"not an RFC 6901 pointer: {pointer!r}")
    return [unescape(t) for t in pointer[1:].split("/")]


def resolve(doc: Any, pointer: str) -> tuple[bool, Any]:
    """RFC 6901 resolution; returns (found, value)."""
    cur = doc
    for tok in split_pointer(pointer):
        if isinstance(cur, dict):
            if tok not in cur:
                return False, None
            cur = cur[tok]
        elif isinstance(cur, list):
            if not tok.isdigit() or int(tok) >= len(cur):
                return False, None
            cur = cur[int(tok)]
        else:
            return False, None
    return True, cur


def write_text(path: Path, text: str) -> str:
    """Write ASCII text with LF line endings only; returns the SHA-256 of the bytes."""
    if not text.isascii():
        bad = sorted({c for c in text if not c.isascii()})
        raise ValueError(f"{path.name}: non-ASCII characters {bad!r}")
    if "\r" in text:
        raise ValueError(f"{path.name}: carriage return in output")
    data = text.encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha256_bytes(data)
