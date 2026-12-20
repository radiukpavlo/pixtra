"""``fig_cxr_rulebook_card``: the primary cell's preliminary rulebook card (Manuscript_2 175428Z section 3; integrator
210331Z GO; the figure name agreed in the lane's 173407Z).

Content, as chosen by Manuscript_2: the primary cell (``cnxt_grid``) only; one line per rule in first-match order,
ending with the default rule; per line the rank, the antecedent (the frozen predicates with their printed cut-points;
the default rule prints "otherwise"), the consequent, the tier (selection half only), the rule's route coverage
under first match and the rule's fidelity, both on the selection half; a footer with rulebook coverage, fidelity
and certified coverage on the selection half (the slots of main.tex:552: ``rb-coverage-valsel-``,
``rb-fidelity-valsel-`` and ``certcov-valsel-<cell>``); no Wilson bound; no c5_ensemble line. Label "Preliminary,
single seed, development-stage."; a value that is not OK prints its status word, never a number.

Sources, both in the one c5_primary release (lane 153818Z; producer code read at 6a0dbec):

* the frozen rulebook ``<cell>/g3/PRELIM_FROZEN_RULES_<cell>.json`` (s16_prelim_rule_freeze.py l.299-304:
  ``/rulebook`` is ``production_rules.Rulebook.to_dict``, l.449-461): ``/rulebook/rules/<i>`` with ``names``,
  ``consequent``, ``is_default`` and ``formal``, in first-match order, the default rule last; ``/rulebook/
  class_labels`` maps a consequent code to its label;
* the certification ``results/g3/rules_valsel_<cell>.json`` (prelim_certify.py l.224-232, l.266-277): ``/rules/<i>``
  (non-default, in the same order) and ``/default_rule``, each with ``position``, ``formal``, ``consequent``,
  ``tier`` and ``valsel`` (``share_decided`` = first-match matched / N, ``precision`` = correct / matched, null with
  ``ne_reason`` ZERO_SUPPORT when nothing matched).

The two lists are paired by position; the release verifier already binds the certification's
``frozen_rules_sha256`` to the copied frozen file. A certification whose rules do not match the frozen rulebook
(count, position, default last, formal text or consequent) refuses the build: a card must never pair a rule with
another rule's numbers. The default rule's tier column prints "default route" (its rows are the default route of
``/routes/default``; it is not a tiered rule). Every printed cell is logged in the provenance under this asset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import slots_cxr as SC
from .common import PRIMARY_CELL, RefuseError
from .ledger import OK, Ledger, Ref, Resolved, Slot

ASSET = "fig_cxr_rulebook_card"
CARD_CELL = PRIMARY_CELL
CARD_LABEL = "Preliminary, single seed, development-stage."
CARD_NOTE = "Primary cell {cell}; tiers, route coverage and fidelity on the selection half only."
# Figure 6b (PI FINAL 2121): the header "Route coverage" ran into "Fidelity" at 7 pt; CARD_NOTE keeps "route coverage"
COLUMNS = ("Rank", "Antecedent", "Consequent", "Tier", "Coverage", "Fidelity")
DEFAULT_ANTECEDENT = "otherwise"
DEFAULT_TIER = "default route"
FOOTER = (
    ("Rulebook coverage", "rb-coverage-valsel-"),
    ("Fidelity", "rb-fidelity-valsel-"),
    ("Certified coverage", "certcov-valsel-"),
)


@dataclass
class Card:
    cell: str
    rows: list[list[str]] = field(default_factory=list)
    footer: list[tuple[str, str]] = field(default_factory=list)


def _plain(r: Resolved, fmt: dict[str, Any]) -> str:
    """The printed text of a resolved value for a figure (no LaTeX): its status word when it is not OK."""
    if r.status != OK or r.text is None:
        return r.status
    text = r.text.replace(fmt["minus"], "-")
    if "$" in text or "\\" in text:
        raise ValueError(f"{r.key}: a figure cell must be plain text, got {text!r}")
    return text


def _pairs(
    frozen: Any, cert: Any, fr_src: str, ce_src: str
) -> list[tuple[int, dict, str, dict]]:
    """(index, frozen rule, certification pointer, certification record) in first-match order; refuses on any
    mismatch between the two lists."""
    rb = frozen.get("rulebook") if isinstance(frozen, dict) else None
    rules = rb.get("rules") if isinstance(rb, dict) else None
    c_rules, c_default = (
        (cert.get("rules"), cert.get("default_rule"))
        if isinstance(cert, dict)
        else (None, None)
    )
    if (
        not isinstance(rules, list)
        or not rules
        or not isinstance(c_rules, list)
        or not isinstance(c_default, dict)
    ):
        raise RefuseError(
            f"{ASSET}: {fr_src} needs /rulebook/rules and {ce_src} /rules and /default_rule"
        )
    records = [(f"/rules/{i}", r) for i, r in enumerate(c_rules)] + [
        ("/default_rule", c_default)
    ]
    if len(records) != len(rules):
        raise RefuseError(
            f"{ASSET}: {ce_src} has {len(records)} rules, the frozen rulebook {len(rules)}"
        )
    out = []
    for i, (fr, (ptr, ce)) in enumerate(zip(rules, records, strict=True)):
        last = i == len(rules) - 1
        if (
            not isinstance(fr, dict)
            or not isinstance(ce, dict)
            or bool(fr.get("is_default")) != last
        ):
            raise RefuseError(
                f"{ASSET}: rule {i + 1}: the default rule must be last, and only the last"
            )
        if (
            ce.get("position") != i + 1
            or ce.get("formal") != fr.get("formal")
            or ce.get("consequent") != fr.get("consequent")
        ):
            raise RefuseError(
                f"{ASSET}: rule {i + 1}: {ce_src}{ptr} does not match the frozen rule (position, "
                "formal text or consequent)"
            )
        if not last and (
            not isinstance(fr.get("names"), list)
            or not fr["names"]
            or not all(isinstance(n, str) and n for n in fr["names"])
        ):
            raise RefuseError(
                f"{ASSET}: rule {i + 1}: a non-default rule needs its predicate names"
            )
        out.append((i, fr, ptr, ce))
    return out


def card(led: Ledger, fmt: dict[str, Any], cell: str = CARD_CELL) -> Card | None:
    """The card of ``cell``, or None when its frozen rulebook or its certification is in no release."""
    fr_src, ce_src = SC.frozen(cell), SC.cert(cell)
    if fr_src not in led.docs or ce_src not in led.docs:
        return None
    frozen, cert = led.docs[fr_src], led.docs[ce_src]
    # card review 212425Z NIT-1 (integrator 213545Z section 2 item 3): a non-object top level is a named refusal
    if not isinstance(frozen, dict) or not isinstance(cert, dict):
        raise RefuseError(f"{ASSET}: {fr_src} and {ce_src} must each be a JSON object")
    labels = (
        frozen["rulebook"].get("class_labels")
        if isinstance(frozen.get("rulebook"), dict)
        else None
    )
    labels = labels if isinstance(labels, dict) else {}
    out = Card(cell)
    for i, fr, ptr, ce in _pairs(frozen, cert, fr_src, ce_src):
        n = i + 1
        place = f"rule{n:02d}"
        last = ptr == "/default_rule"
        rank = str(n)
        led.record_text(
            ASSET, f"{place}/rank", ce_src, f"{ptr}/position", ce["position"], rank
        )
        ante = DEFAULT_ANTECEDENT if last else " AND ".join(fr["names"])
        led.record_text(
            ASSET,
            f"{place}/antecedent",
            fr_src,
            f"/rulebook/rules/{i}/names",
            fr.get("names"),
            ante,
        )
        code = str(fr["consequent"])
        if code in labels and isinstance(labels[code], str) and labels[code]:
            cons = labels[code]
            led.record_text(
                ASSET,
                f"{place}/consequent",
                fr_src,
                f"/rulebook/class_labels/{code}",
                cons,
                cons,
            )
        else:
            cons = code
            led.record_text(
                ASSET,
                f"{place}/consequent",
                fr_src,
                f"/rulebook/rules/{i}/consequent",
                fr["consequent"],
                cons,
            )
        if last:
            tier = DEFAULT_TIER
            led.record_text(
                ASSET,
                f"{place}/tier",
                ce_src,
                f"{ptr}/tier",
                ce.get("tier"),
                tier,
                how="declared",
            )
        else:
            if not isinstance(ce.get("tier"), str) or not ce["tier"]:
                raise RefuseError(
                    f"{ASSET}: rule {n}: {ce_src}{ptr}/tier must be a tier word"
                )
            tier = ce["tier"]
            led.record_text(ASSET, f"{place}/tier", ce_src, f"{ptr}/tier", tier, tier)
        cov = led.resolve(
            Slot(
                f"{ASSET}:{place}:coverage",
                "est",
                (Ref(ce_src, f"{ptr}/valsel/share_decided"),),
                kind="share",
                interval=False,
            ),
            ASSET,
            f"{place}/coverage",
        )
        fid = led.resolve(
            Slot(
                f"{ASSET}:{place}:fidelity",
                "est",
                (Ref(ce_src, f"{ptr}/valsel/precision"),),
                kind="share",
                interval=False,
            ),
            ASSET,
            f"{place}/fidelity",
        )
        out.rows.append([rank, ante, cons, tier, _plain(cov, fmt), _plain(fid, fmt)])
    by_key = {s.key: s for s in SC.slots()}
    for label, prefix in FOOTER:
        r = led.resolve(by_key[prefix + cell], ASSET, f"footer/{prefix}{cell}")
        out.footer.append((label, _plain(r, fmt)))
    return out
