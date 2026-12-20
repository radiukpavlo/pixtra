"""CXR s09 eligible-only primary aggregate (PI FINAL 20261120-0736 decision 4; integrator 054000Z / 054310Z).

Source: the c3agg release's per-cell s15 reported copy of s09, ``results/<cell>/review_checks.json``, pointer
``/data/eligible_only_primary`` (pilot/steps/s09_review_checks.py:27-47 at 63d22e6). Only this block of
review_checks.json is read. Two forms exist:

* computed: ``{eligible_in_all_folds, families: [...], rho, ci: [lo, hi], per_family: {family: value}}``;
* empty (no family has a target eligible in all five folds): ``families: [], rho: null, ci: null, per_family: {}``.

The form decides the text, never the cell name: the computed form prints rho with its interval; the empty form prints
the fixed sentence :data:`NOT_COMPUTED`. The counts are read from ``eligible_in_all_folds`` (folds of 5 in which each
target was eligible; not metric values). A block that is neither form, or whose families disagree with the producer's
rule (a family enters only if at least one of its targets is eligible in all five folds), refuses the build.
"""

from __future__ import annotations

import math
from typing import Any

from .common import CELLS, RefuseError, canonical, finite, resolve
from .ledger import OK, Ledger, Ref, Resolved, Slot

N_FOLDS = 5                                               # prelim01 folds.n_outer; the PI wording says "five folds"
FAMILIES = {"union_area": ("box_union_fraction",),        # s09_review_checks.py:101-102 at 63d22e6 (producer order)
            "centroid": ("box_centroid_x", "box_centroid_y"),
            "bands": ("box_band_top_fraction", "box_band_middle_fraction", "box_band_bottom_fraction")}
TARGETS = tuple(t for tg in FAMILIES.values() for t in tg)
NOT_COMPUTED = "not computed: no box-geometry family was eligible in all five folds"   # PI FINAL 0736 decision 4
BLOCK = "/data/eligible_only_primary"
SLOT_KEYS = tuple(f"cxr-eligible-rho-oof-{c}" for c in CELLS)


def src(cell: str) -> str:
    return f"cxr:results/{cell}/review_checks.json"


def _refuse(cell: str, why: str) -> RefuseError:
    return RefuseError(f"{src(cell)}{BLOCK}: {why}")


def check_block(cell: str, block: Any) -> bool:
    """Validate one block; True for the computed form, False for the empty form; RefuseError otherwise."""
    if not isinstance(block, dict) or set(block) != {"eligible_in_all_folds", "families", "rho", "ci", "per_family"}:
        raise _refuse(cell, "not the s09 eligible-only block (keys differ)")
    counts = block["eligible_in_all_folds"]
    if not isinstance(counts, dict) or set(counts) != set(TARGETS):
        raise _refuse(cell, "eligible_in_all_folds does not list exactly the 6 primary targets")
    for t, n in counts.items():
        if type(n) is not int or not 0 <= n <= N_FOLDS:
            raise _refuse(cell, f"eligible_in_all_folds/{t} is not an integer count 0-{N_FOLDS}")
    expected = [f for f, tg in FAMILIES.items() if any(counts[t] == N_FOLDS for t in tg)]
    fams, rho, ci, per = block["families"], block["rho"], block["ci"], block["per_family"]
    if fams == [] and rho is None and ci is None and per == {}:
        if expected:
            raise _refuse(cell, f"empty form although {expected} have a target eligible in all {N_FOLDS} folds")
        return False
    if not isinstance(fams, list) or not fams:
        raise _refuse(cell, "neither the empty form nor a computed form (families)")
    if fams != expected:
        raise _refuse(cell, f"families {fams} disagree with the counts (expected {expected})")
    if not isinstance(per, dict) or set(per) != set(fams) or any(finite(v) is None for v in per.values()):
        raise _refuse(cell, "per_family does not give one finite value per family")       # object key order is free
    if finite(rho) is None:
        raise _refuse(cell, "rho is not a finite number")
    if not math.isclose(rho, sum(per.values()) / len(per), rel_tol=1e-9, abs_tol=1e-12):
        raise _refuse(cell, "rho is not the mean of per_family")
    if not isinstance(ci, list) or len(ci) != 2 or any(finite(x) is None for x in ci) or ci[0] > ci[1]:
        raise _refuse(cell, "ci is not two finite numbers lo <= hi")
    return True


def block(led: Ledger, cell: str) -> tuple[bool, Any]:
    """(present, block) for one cell; a released file without the block refuses (never imputed)."""
    doc = led.docs.get(src(cell))
    if doc is None:
        return False, None
    found, val = resolve(doc, BLOCK)
    if not found:
        raise _refuse(cell, "block absent")
    return True, val


def rho_text(led: Ledger, cell: str, asset: str, place: str) -> Resolved:
    """The eligible-only rho of one cell, or the fixed sentence for the empty form; MISSING without a c3agg release."""
    key = f"cxr-eligible-rho-oof-{cell}"
    s = Slot(key, "est", (Ref(src(cell), f"{BLOCK}/rho"),), Ref(src(cell), f"{BLOCK}/ci"), kind="rho")
    present, b = block(led, cell)
    if not present or check_block(cell, b):
        return led.resolve(s, asset, place)
    raw = {k: b[k] for k in ("families", "rho", "ci", "per_family")}
    led.rows.append({"asset": asset, "place": place or key, "slot": key, "how": "text", "status": OK,
                     "printed": NOT_COMPUTED, "source": src(cell), "pointer": BLOCK, "raw": canonical(raw),
                     "sha256": led.shas.get(src(cell))})
    return Resolved(key, OK, NOT_COMPUTED, "empty form: no family eligible in all folds")


def slots(led: Ledger) -> dict[str, Resolved]:
    return {f"cxr-eligible-rho-oof-{c}": rho_text(led, c, "results_values.tex", "") for c in CELLS}
