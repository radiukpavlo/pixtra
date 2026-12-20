"""The S19 results freeze record as S20 reads it (SPECIFICATION.md §14.2, §15 S19/S20, §16; SOP-07 §3, §10, §11).

Schema ``cxr_audit.results_record/1``, drafted by stream 3 in the coordination request of 18 October 2026, 23:55
("S19 results-record schema"), pending Codex's and the PI's acceptance; S19 itself (``provenance.manifest``) is not
written here. Every number S20 prints is fetched by an RFC 6901 JSON pointer into the record; a pointer that does not
resolve prints ``[MISSING: <pointer>]`` and a ``null`` value prints its status (``NE``, ``BLOCKED_DATA_ACCESS``, ...),
never a number (SOP-07 §3).

* :func:`validate` checks the structure and the internal consistency (Codex review of 8eb71c6, finding 6): status
  versus value; typed ``source`` (a listed artifact, the producing stage and a pointer) and ``n`` objects; intervals at
  the frozen bootstrap identity (``eval.bootstrap``: seed, replicates, confidence, and the valid-replicate criterion,
  so a failed bootstrap stays ``NE``); H1, H2 and estimand 9 bound to their prespecified estimand, cell or contrast,
  seed, partition and exposure, with decisions from their intervals and the fixed sequence; Benjamini-Hochberg
  families with the prescribed q (F3 within each of its sub-families F3-RSNA and F3-MIMIC: :func:`bh_family`, a
  member outside both refused), adjusted p-values recomputed (``NE`` counted as p = 1 and never rejected) and
  Boolean decisions, a planned MIMIC comparison blocked by data access counted in m with a public ``null`` adjusted
  p-value and decision (:func:`bh_publication`, PI decision A7-SCI-20261020-1521), every prespecified family present and each holding exactly its required members once (Codex
  review of c37f994, finding 5: :func:`required_members`), with no estimate omitted from or reassigned across
  families; F1-F5 members bound to seed 17, the family's partition, a factorial cell and, per feature, a target the
  reconstruction gate made eligible (``eligible_targets``), and a p-value only on a family member or a fixed-sequence
  test (stream-2 review of 435d1c6, finding 5); every estimate of a registered estimand whose value and interval lie in
  its permissible domain, with a registered interval method (Codex review of 435d1c6, finding 6:
  :data:`ESTIMAND_DOMAINS`, :data:`CI_METHODS`); rulebooks bound to their id, the primary book to cnxt_grid / Y_pcgr_core /
  seed 17 / d_model, ordered with one final default rule, each tier and CERTIFIED-minority label recomputed from the
  recorded validation counts (E29, E34), precision and Wilson bounds consistent with those counts, the summary counts
  derived from the rules, and every rule, route, adequacy and baseline reference bound to an estimate of the same
  cell, head, seed, partition and metric; each rule's structured predicates canonical and its ``boolean_form`` their
  joined names, and, in a book of a role S16 certifies, its plain §11.8 semantic-support diagnostic structurally and
  arithmetically consistent in its explicit context (C23 P7; :func:`_check_rule_support`); artifact paths relative,
  POSIX, without drive, stream or parent parts.
* With the S19 expected scope (``eval.expected_scope``) bound by ``run.expected_scope_sha256``, listed as an artifact
  and derived under the protocol tag marker the record binds, every family holds exactly the planned identities: a missing, repeated, extraneous or status-mismatched
  member is refused, a planned family is never absent as a whole (each planned hypothesis keeps an OK estimate or a
  typed non-OK row), and the F3-F5 hold is lifted. Without it, an executed F3-F5 stays ``PENDING_EXPECTED_SCOPE`` and
  only a synthetic record checks F1 and F2 against ``eligible_targets``; a real one waits for decision D-F12.
* :func:`resolve` and :func:`display` fetch and print one number; :func:`record_sha256` is the canonical hash that the
  number-provenance map and ``RESULTS_FREEZE.json`` carry.
* :func:`synthetic_record` builds a complete, clearly synthetic record (``"synthetic": true``) for tests of S20; its
  values are random draws, never results, and :func:`validate` refuses it unless ``allow_synthetic=True``.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from cxr_audit.provenance.hashing import is_sha256, sha256_json

SCHEMA = "cxr_audit.results_record/1"
STATUSES = ("OK", "NE", "BLOCKED_DATA_ACCESS", "BLOCKED_COMPUTE", "DEFERRED", "NOT_APPLICABLE")
EXPOSURES = ("confirmatory", "key_secondary", "secondary", "descriptive", "exploratory", "post_hoc")
PARTITIONS = ("train", "validation_select", "pooled_validation", "test", "external_rsna", "external_mimic")
TIERS = ("CERTIFIED", "PROVISIONAL", "UNCERTIFIED")
ROUTES = ("certified", "provisional", "uncertified", "default", "overall")
ROLES = ("primary", "comparator", "reference", "auxiliary", "companion_label", "oracle", "sensitivity", "stability")
DECISIONS = ("accepted", "not_accepted", "NE", "not_tested")
MARKERS = ("PROTOCOL_TAG.json", "FROZEN_ENCODERS.json", "FROZEN_RULES.json", "FROZEN.json")
# O15 (INC-2): the outcome-(ii) marker set, NONRULE_PREFREEZE.json in FROZEN_RULES.json's place. The name equals
# stageio.freeze.NONRULE_PREFREEZE (tested); it is repeated here so this module keeps its imports.
NONRULE_PREFREEZE = "NONRULE_PREFREEZE.json"
MARKERS_OUTCOME_II = ("PROTOCOL_TAG.json", "FROZEN_ENCODERS.json", NONRULE_PREFREEZE, "FROZEN.json")
FAMILIES = tuple(f"F{k}" for k in range(1, 9))
ID_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")
TOP_LEVEL = ("schema", "synthetic", "run", "estimates", "tests", "multiplicity", "rulebooks", "cohort_flow",
             "components", "failures", "artifacts", "post_hoc", "eligible_targets")
H1_THRESHOLD, H2_THRESHOLD, ESTIMAND9_THRESHOLD = 0.10, 0.0, 0.0
BH_Q = 0.05                                     # SPEC §3.3 (alpha = 0.05) and §13.3: BH within prespecified families
NE_RULE = "counted_as_p_1_never_rejected"       # eval.multiplicity.benjamini_hochberg
# PI decision of 20 October 2026 (A7-SCI-20261020-1521; SPEC §13.3 F3): a planned MIMIC comparison that data access
# blocks keeps its F3 identity and status and counts in the planned family size m. An internal never-reject placeholder
# p = 1 serves only the adjustment arithmetic of the available members and is never published: the blocked member's
# effect, interval, p-value, adjusted p-value and rejection decision are all null. No other member is covered, so a
# blocked member anywhere else is refused, and the typed NE handling (:data:`NE_RULE`) stays as it is.
BLOCKED = "BLOCKED_DATA_ACCESS"
BLOCKED_RULE = "counted_in_m_internal_p_1_public_null"
BLOCKED_SCOPE = {"F3": ("external_mimic",)}
BLOCKED_DECISION = "A7-SCI-20261020-1521"
# The texts that say MIMIC is blocked, never the reason of an NE MIMIC estimate after an accepted S18 (PROPOSED, S18
# Q7): BLOCKED itself and every text naming it (the D46 refusals of stageio.mimic P4 name it), the typed D46 failure
# labels (D46_REASONS), any text citing D46 (since the 20 October reversal of D55, D46 alone decides whether MIMIC is
# in this paper or moves to the follow-up paper: SPEC §4.6 and the D46 row), and the follow-up-paper reasons citing D55
# or D46 (BLOCKED_REASON_TEXTS, synthetic_record's D55 texts, are examples only: the rule of is_blocked_reason also
# catches their variants).
BLOCKED_REASON_TEXTS = ("MIMIC moved to the follow-up paper (D55)", "moved to the follow-up paper (D55)")
# The two D46 conditions (SPEC §4.6 inclusion cut-off), each typed by what failed (a332837 secondary review, S18: "D46
# failure reasons must preserve typed access/applicability distinctions"): the access archived after the cut-off, and
# S18 not finishing before the results freeze. The labels and their access/applicability tags are PROPOSED (S18
# contract Q8 proposes the labels only; the tags are Stream 3's reading of the review's "access/applicability
# distinctions"); either label is a blocked reason, never an estimability NE.
D46_ACCESS_AFTER_CUTOFF = "D46_ACCESS_AFTER_CUTOFF"
D46_S18_NOT_FINISHED_BEFORE_S19 = "D46_S18_NOT_FINISHED_BEFORE_S19"
D46_REASONS = {D46_ACCESS_AFTER_CUTOFF: "access", D46_S18_NOT_FINISHED_BEFORE_S19: "applicability"}
D55_RE = re.compile(r" (?:d|decision) ?55 ")                 # D55, D 55, D-55, decision 55, on the spaced words
D46_RE = re.compile(r" (?:d|decision) ?46 ")                 # D46, D 46, D-46, decision 46, on the spaced words


def is_blocked_reason(reason: Any) -> bool:
    """True for a reason that says MIMIC is blocked, matched on its case-folded words (every run of other characters
    is one separator) and on those words run together: it names ``blocked data access`` or ``data access blocked``
    (:data:`BLOCKED` in any case or punctuation, ``blocked-data-access`` and ``BlockedDataAccess`` included), a typed
    D46 label of :data:`D46_REASONS` the same way, D46 itself (``d46``, ``d 46``, ``d-46`` or ``decision 46``:
    :data:`D46_RE`; D46 decides nothing but MIMIC's inclusion, so a reason citing it says MIMIC is out), or the
    ``follow-up paper`` (``followup paper``) together with D55 (:data:`D55_RE`; Gemini review of a332837, finding 1).
    The word ``blocked`` alone is no blocked reason (a verify-on-mount block of one feature is a legitimate NE
    reason), nor is D55 without the follow-up paper. Run-together matching may over-refuse (``unblocked data
    access``). Free text cannot be matched exhaustively: a blocked reason worded in none of these forms is not
    recognized, and structured reason codes would close that (integrator's choice)."""

    if not isinstance(reason, str):
        return False
    words = "".join(ch if ch.isalnum() else " " for ch in reason.casefold()).split()
    joined, text = "".join(words), f" {' '.join(words)} "
    named = [BLOCKED, "DATA_ACCESS_BLOCKED", *D46_REASONS]
    if any("".join(ch for ch in label.casefold() if ch.isalnum()) in joined for label in named):
        return True
    return bool(D46_RE.search(text)) or ("followuppaper" in joined and bool(D55_RE.search(text)))


PRIMARY_TESTS = {                               # SPEC D28 and estimand 9 (D55): the estimate each test must read
    "H1": {"estimand": "rho", "cell": "cnxt_grid", "seed": 17, "partition": "test", "exposure": "confirmatory"},
    "H2": {"estimand": "delta_rho", "cell": "cnxt_grid-cnxt_gap", "seed": 17, "partition": "test",
           "exposure": "confirmatory"},
    "estimand9": {"estimand": "rho", "cell": "cnxt_grid", "seed": 17, "partition": "test", "family": "F6"},
}
PRIMARY_BOOK = {"cell": "cnxt_grid", "head": "Y_pcgr_core", "seed": 17, "kind": "d_model"}
SUPPORT_ROLES = ("primary", "comparator", "reference", "auxiliary", "companion_label", "oracle")   # C23 P7: the
# seed-17 roles S16 certifies, whose rules must carry the §11.8 diagnostic; the other roles carry none (out of scope)
ORACLE_KINDS = ("oracle_d_model", "oracle_label")  # root 0750 K: the measured-B oracle books (role oracle)
STABILITY_SEEDS = (23, 42, 101, 202)
BASELINES = ("cart", "one_r", "majority")
RATE_TOLERANCE = 5e-4                           # recorded rates may be rounded to four decimals
FACTORIAL = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")       # SPEC §13.5.1
# PI decision Q18 (coordination record 20261023-1343): the §9.4(d) nonlinear comparator, and so the H4 criterion and
# F2, covers exactly the four factorial cells at fine-tuning seed 17; seeds 23, 42, 101 and 202 and the v3 reference
# cell have none. configs/v4/nonlinear_comparator.yaml records the same units (checked by transition.nonlinear).
NONLINEAR_COMPARATOR_UNITS = tuple((cell, 17) for cell in FACTORIAL)
_AT17 = {"seed": 17, "partition": "test"}
FAMILY_SCOPE = {                                # SPEC §13.3: the fixed memberships, each bound to its coordinates
    "F6": {"delta_rho.cnxt_grid-rn50_grid.s17.all.test": {"estimand": "delta_rho", "cell": "cnxt_grid-rn50_grid"},
           "delta_rho.cnxt_gap-rn50_gap.s17.all.test": {"estimand": "delta_rho", "cell": "cnxt_gap-rn50_gap"},
           "delta_rho.rn50_grid-rn50_gap.s17.all.test": {"estimand": "delta_rho", "cell": "rn50_grid-rn50_gap"},
           "interaction_rho.factorial.s17.all.test": {"estimand": "interaction_rho", "cell": "factorial"},
           "rho.cnxt_grid.s17.all.test": {"estimand": "rho", "cell": "cnxt_grid"}},
    "F7": {f"crossfit_optimism.{c}.s17.all.test": {"estimand": "crossfit_optimism", "cell": c} for c in FACTORIAL},
    "F8": {f"decision_span_r2.{c}.s17.Y_pcgr_core.test": {"estimand": "decision_span_r2", "cell": c,
                                                          "head": "Y_pcgr_core"} for c in FACTORIAL},
}
DERIVED_FAMILIES = {                            # SPEC §13.3: memberships given by the producers' estimates
    "F1": "per_feature.ridge_vs_mean", "F2": "per_feature.ridge_vs_nonlinear", "F3": "per_feature.external_transport",
    "F4": "discretizer_comparison", "F5": "rule_policy_sensitivity",
}
# SPEC §13.1 and §13.3 (stream-2 review of 435d1c6, finding 5): F1, F2, F4 and F5 are internal-test comparisons and F3
# the external transport, all of the seed-17 bundles of the factorial cells; seed, pretraining and v3-reference
# variants are descriptive and never enter a family. F1-F3 compare one target per row, a target the reconstruction gate
# made eligible in that cell (§3.3 "every eligible target"; ``eligible_targets``).
DERIVED_PARTITIONS = {"F1": ("test",), "F2": ("test",), "F3": ("external_rsna", "external_mimic"), "F4": ("test",),
                      "F5": ("test",)}
# SPEC §13.3 (F3): "two separate sub-families, F3-RSNA and F3-MIMIC, each with its own Benjamini-Hochberg control at
# q = 0.05, so that MIMIC cannot revise RSNA conclusions"; a blocked MIMIC member counts in F3-MIMIC's m only. F3 has
# exactly these two sub-families, which partition its external partitions; nothing is adjusted outside them.
SUBFAMILIES = {"F3": {"F3-RSNA": ("external_rsna",), "F3-MIMIC": ("external_mimic",)}}
PER_FEATURE_FAMILIES = ("F1", "F2", "F3")
# Codex reviews of e766f86 (finding 4) and 4ce663c (finding 4): the comparisons a family must account for. F1 and F2
# expect every eligible target of every factorial cell on internal test. The expected comparisons of F3-F5 (external
# transport, discretizers, rule policies) must come from the bound S19 expected scope (``eval.expected_scope``), so
# without one an executed F3-F5 family is refused (PENDING_EXPECTED_SCOPE); a self-declared list could not show an
# omission. A real scope waits for the PI's family-scope definition (PENDING_A7_FAMILY_SCOPE).
EXPECTED_FROM_ELIGIBLE = ("F1", "F2")
PENDING_EXPECTED_SCOPE = "PENDING_EXPECTED_SCOPE"
_INF = math.inf
# Codex review of 435d1c6, finding 6: the permissible range (closed bounds) of every estimand the record may carry;
# an unregistered estimand is refused. Skill scores 1 - loss / baseline loss (rho_j, rho, E21; R^2_span, E31) are at
# most 1 and unbounded below; their differences (contrasts, interaction, cross-fit optimism E26) are signed and
# unbounded; rates (E18-E20, E30) and AUROC lie in [0, 1]; errors and dispersions are non-negative. The F1-F5
# comparison statistics are not yet defined by an S19 producer, so only finiteness is required of them until it is.
ESTIMAND_DOMAINS: dict[str, tuple[float, float] | str] = {
    "rho": (-_INF, 1.0), "rho_family": (-_INF, 1.0), "rho_rmse": (-_INF, 1.0), "decision_span_r2": (-_INF, 1.0),
    "null_quantile": (-_INF, 1.0), "rho_seed_mean": (-_INF, 1.0), "rho_family_seed_mean": (-_INF, 1.0),
    "rho_seed_sd": (0.0, _INF), "rho_seed_range": (0.0, _INF), "rho_family_seed_sd": (0.0, _INF),
    "rho_family_seed_range": (0.0, _INF),
    "delta_rho": (-_INF, _INF), "interaction_rho": (-_INF, _INF), "crossfit_optimism": (-_INF, _INF),
    "auroc": (0.0, 1.0), "coverage": (0.0, 1.0), "fidelity": (0.0, 1.0), "balanced_fidelity": (0.0, 1.0),
    "faithful_coverage": (0.0, 1.0), "accuracy": (0.0, 1.0),
    "per_feature.mae": (0.0, _INF), "per_feature.rmse": (0.0, _INF), "per_feature.nrmse": (0.0, _INF),
    "count": "count",
    # PI FINAL 1426 (option A): the descriptive presence reference of S17 (eval.presence_reference); its reductions are
    # skill scores like rho, its loss components scaled errors (:func:`_check_presence_reference`)
    "presence_reference.rho": (-_INF, 1.0), "presence_reference.rho_family": (-_INF, 1.0),
    "presence_reference.mae_ridge": (0.0, _INF), "presence_reference.mae_reference": (0.0, _INF),
    **{estimand: (-_INF, _INF) for estimand in DERIVED_FAMILIES.values()},
}
# Codex review of 435d1c6, finding 6: the interval methods a producer may name, each tied to the prespecified
# procedure and to the frozen bootstrap identity (``run.bootstrap``) that :func:`_check_ci` already binds.
CI_METHODS = {
    "patient_cluster_percentile": "eval.bootstrap.patient_cluster_bootstrap + eval.bootstrap.percentile_interval "
                                  "(SPEC §13.1: 2,000 patient-cluster replicates, seed 20260906, percentile 95 %)",
}


class RecordError(ValueError):
    """The record breaks the schema or is internally inconsistent."""


class _Missing:
    def __repr__(self) -> str:
        return "MISSING"


MISSING = _Missing()


# --- pointers and display ------------------------------------------------------------------------------------------

def _unescape(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def pointer(*tokens: Any) -> str:
    """RFC 6901 pointer from path tokens (``pointer("estimates", id, "value")``)."""

    return "".join("/" + str(t).replace("~", "~0").replace("/", "~1") for t in tokens)


def resolve(record: Mapping[str, Any], ptr: str) -> Any:
    """The value at ``ptr``, or :data:`MISSING` when the pointer does not resolve."""

    if ptr == "":
        return record
    if not ptr.startswith("/"):
        return MISSING
    node: Any = record
    for raw in ptr[1:].split("/"):
        token = _unescape(raw)
        if isinstance(node, Mapping):
            if token not in node:
                return MISSING
            node = node[token]
        elif isinstance(node, list):
            if not token.isdigit() or int(token) >= len(node):
                return MISSING
            node = node[int(token)]
        else:
            return MISSING
    return node


def _status_for(record: Mapping[str, Any], ptr: str) -> str | None:
    """The status of the nearest enclosing object that has one (an estimate, a component, a test)."""

    parts = ptr[1:].split("/")
    if len(parts) == 4 and parts[0] == "multiplicity" and parts[2] in ("adjusted", "rejected"):
        est = resolve(record, pointer("estimates", _unescape(parts[3])))      # a member's q and decision: its status
        if isinstance(est, Mapping) and isinstance(est.get("status"), str):
            return est["status"]
    for k in range(len(parts) - 1, 0, -1):
        node = resolve(record, "/" + "/".join(parts[:k]))
        if isinstance(node, Mapping) and isinstance(node.get("status"), str):
            return node["status"]
    return None


def display(record: Mapping[str, Any], ptr: str, fmt: str = "{:.3f}") -> str:
    """The printed form of one number: formatted, its status when ``null``, or ``[MISSING: ptr]``."""

    value = resolve(record, ptr)
    if value is MISSING:
        return f"[MISSING: {ptr}]"
    if value is None:
        return _status_for(record, ptr) or "NE"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return fmt.format(value)
    return str(value)


def display_p(record: Mapping[str, Any], estimate_id: str) -> str:
    """A bootstrap p-value; 0 prints as ``p < 1/B`` with B the valid replicates (A7 record §4.2). A non-OK estimate
    prints its status and never a numerical threshold."""

    est = resolve(record, pointer("estimates", estimate_id))
    if est is MISSING:
        return f"[MISSING: {pointer('estimates', estimate_id, 'p_value')}]"
    if est.get("status") != "OK":
        return str(est.get("status") or "NE")
    p = est.get("p_value")
    if p is None:
        return "—"
    if p == 0:
        n_valid = (est.get("ci") or {}).get("n_valid") if isinstance(est.get("ci"), Mapping) else None
        return f"p < 1/{n_valid}" if _count(n_valid) and n_valid > 0 else "NE"
    return f"p = {p:.3g}"


def record_sha256(record: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of the record (the hash in ``RESULTS_FREEZE.json`` and the provenance map)."""

    return sha256_json(record)


def load(path: str | os.PathLike[str], *, allow_synthetic: bool = False,
         run_root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """The validated record at ``path``. With ``run_root``, a record that binds an S19 expected scope
    (``run.expected_scope_sha256``) is validated against ``<run_root>/results/EXPECTED_SCOPE.json``, read strictly
    (``eval.expected_scope.read_expected_scope``)."""

    record = json.loads(Path(path).read_text(encoding="utf-8"))
    run = record.get("run") if isinstance(record, Mapping) else None
    scope = None
    if run_root is not None and isinstance(run, Mapping) and run.get("expected_scope_sha256") is not None:
        from cxr_audit.eval.expected_scope import SCOPE_PATH, read_expected_scope

        scope = read_expected_scope(contained(run_root, SCOPE_PATH))
    validate(record, allow_synthetic=allow_synthetic, scope=scope)
    return record


# --- validation ----------------------------------------------------------------------------------------------------

def artifact_path_ok(path: Any) -> bool:
    """A relative POSIX path with no drive, UNC, alternate-data-stream, parent or empty part."""

    if not isinstance(path, str) or not path or "\\" in path or ":" in path or path.startswith("/"):
        return False
    parts = path.split("/")
    return all(part not in ("", ".", "..") for part in parts) and not PurePosixPath(path).is_absolute()


def contained(root: str | os.PathLike[str], rel: Any) -> Path:
    """The path ``rel`` under ``root``: lexically clean, no symbolic link or junction on the way, and resolving inside
    the resolved root. Checked before the file itself is opened, hashed or copied."""

    if not artifact_path_ok(rel):
        raise RecordError(f"{rel!r}: not a relative POSIX path inside the run root")
    base = Path(root).resolve(strict=True)
    path = base
    for part in PurePosixPath(rel).parts:
        path = path / part
        if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
            raise RecordError(f"{rel}: a symbolic link or junction on the path is never followed")
    if not path.resolve(strict=False).is_relative_to(base):
        raise RecordError(f"{rel}: resolves outside the run root")
    return path


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _count(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def frozen_bootstrap() -> dict[str, Any]:
    from cxr_audit.eval import bootstrap

    return {"seed": bootstrap.SEED, "replicates": bootstrap.REPLICATES, "confidence": bootstrap.CONFIDENCE,
            "min_valid_fraction": bootstrap.MIN_VALID_FRACTION}


def _check_ci(where: str, ci: Mapping[str, Any], boot: Mapping[str, Any], bad: list[str]) -> None:
    lo, n_valid, reps = ci["lower"], ci["n_valid"], ci["replicates"]
    if ci["level"] != boot["confidence"]:
        bad.append(f"{where}: ci level {ci['level']!r} is not the frozen {boot['confidence']}")
    if ci["method"] not in CI_METHODS:
        bad.append(f"{where}: ci method {ci['method']!r} is not a registered interval method {sorted(CI_METHODS)}")
    if not (_count(n_valid) and _count(reps)) or reps != boot["replicates"] or n_valid > reps:
        bad.append(f"{where}: ci needs counts 0 <= n_valid <= replicates = {boot['replicates']} (frozen bootstrap)")
    elif lo is not None and n_valid < boot["min_valid_fraction"] * reps:
        bad.append(f"{where}: finite bounds need at least {boot['min_valid_fraction']:.0%} valid replicates (else NE)")


def _in_domain(estimand: Any, x: Any) -> bool:
    domain = ESTIMAND_DOMAINS.get(estimand)
    if domain == "count":
        return _count(x)
    return isinstance(domain, tuple) and _finite(x) and domain[0] <= x <= domain[1]


def _check_estimate(eid: str, est: Any, artifacts: Mapping[str, Any], boot: Mapping[str, Any],
                    bad: list[str]) -> None:
    where = f"estimates/{eid}"
    if not ID_RE.match(eid):
        bad.append(f"{where}: id must match {ID_RE.pattern}")
    if not isinstance(est, Mapping):
        bad.append(f"{where}: not an object")
        return
    for key in ("estimand", "value", "ci", "status", "exposure", "source", "n"):
        if key not in est:
            bad.append(f"{where}: missing {key!r}")
    status, value, estimand = est.get("status"), est.get("value"), est.get("estimand")
    if estimand not in ESTIMAND_DOMAINS:
        bad.append(f"{where}: estimand {estimand!r} has no registered domain (ESTIMAND_DOMAINS)")
    if status not in STATUSES:
        bad.append(f"{where}: status {status!r} not in {STATUSES}")
    elif status == "OK" and not _finite(value):
        bad.append(f"{where}: status OK needs a finite value")
    elif status == "OK" and estimand in ESTIMAND_DOMAINS and not _in_domain(estimand, value):
        bad.append(f"{where}: value {value!r} lies outside the domain {ESTIMAND_DOMAINS[estimand]} of {estimand}")
    elif status != "OK":
        if value is not None:
            bad.append(f"{where}: status {status} must have a null value")
        if not est.get("reason"):
            bad.append(f"{where}: status {status} needs a reason")
        if status == BLOCKED and any(est.get(k) is not None for k in ("ci", "p_value", "p_value_status")):
            bad.append(f"{where}: a {BLOCKED} estimate carries no interval, p-value or p-value status, only nulls "
                       f"({BLOCKED_DECISION})")
    if est.get("exposure") not in EXPOSURES:
        bad.append(f"{where}: exposure {est.get('exposure')!r} not in {EXPOSURES}")
    if est.get("partition") not in (None, *PARTITIONS):
        bad.append(f"{where}: partition {est.get('partition')!r} not in {PARTITIONS}")
    if est.get("family") not in (None, *FAMILIES):
        bad.append(f"{where}: family {est.get('family')!r} not in F1-F8")
    ci = est.get("ci")
    if ci is not None:
        if not isinstance(ci, Mapping) or any(k not in ci for k in ("lower", "upper", "level", "method", "n_valid",
                                                                    "replicates")):
            bad.append(f"{where}: ci needs lower, upper, level, method, n_valid and replicates")
        else:
            lo, hi = ci["lower"], ci["upper"]
            if (lo is None) != (hi is None) or (lo is not None and not (_finite(lo) and _finite(hi) and lo <= hi)):
                bad.append(f"{where}: ci bounds must both be null or finite with lower <= upper")
            if status == "OK" and lo is None and est.get("estimand") not in ("count",):
                bad.append(f"{where}: an OK estimate with an interval needs finite bounds (else status NE)")
            domain = ESTIMAND_DOMAINS.get(estimand)
            if lo is not None and isinstance(domain, tuple) and _finite(lo) and _finite(hi) \
                    and not domain[0] <= lo <= hi <= domain[1]:
                bad.append(f"{where}: interval [{lo}, {hi}] leaves the domain {domain} of {estimand}")
            _check_ci(where, ci, boot, bad)
    p = est.get("p_value")
    if p is not None and (not _finite(p) or not 0 <= p <= 1 or status != "OK"):
        bad.append(f"{where}: p_value must be in [0, 1] and only on an OK estimate")
    if p is not None and est.get("p_value_status") not in ("PROPOSED", "PRESPEC"):
        bad.append(f"{where}: p_value_status must be PROPOSED or PRESPEC")
    if p is not None and not (isinstance(ci, Mapping) and _finite(ci.get("lower"))):
        bad.append(f"{where}: a p-value needs the valid bootstrap interval it comes from")
    src = est.get("source")
    if not isinstance(src, Mapping):
        bad.append(f"{where}: source must be an object with stage, artifact and pointer")
    else:
        if src.get("artifact") not in artifacts:
            bad.append(f"{where}: source artifact {src.get('artifact')!r} not listed in artifacts")
        if not (isinstance(src.get("stage"), str) and src["stage"]):
            bad.append(f"{where}: source needs the producing stage")
        if not (isinstance(src.get("pointer"), str) and src["pointer"].startswith("/")):
            bad.append(f"{where}: source needs a JSON pointer into its artifact")
    n = est.get("n")
    if not isinstance(n, Mapping) or not n or any(not isinstance(k, str) or (v is not None and not _count(v))
                                                  for k, v in n.items()):
        bad.append(f"{where}: n must be a non-empty object of non-negative integer counts")


def _ref(record: Mapping[str, Any], eid: Any, where: str, bad: list[str]) -> Mapping[str, Any] | None:
    est = record.get("estimates", {}).get(eid) if isinstance(eid, str) else None
    if est is None:
        bad.append(f"{where}: estimate {eid!r} not in estimates")
    return est if isinstance(est, Mapping) else None


def _bound_ref(record: Mapping[str, Any], eid: Any, where: str, bad: list[str], **expected: Any) -> None:
    """A reference to an estimate whose coordinates are the ones the referring entry declares."""

    est = _ref(record, eid, where, bad)
    if est is not None:
        wrong = {k: v for k, v in expected.items() if est.get(k) != v}
        if wrong:
            bad.append(f"{where}: estimate {eid!r} is not the declared {wrong}")


def _decision(est: Mapping[str, Any] | None, threshold: float) -> str:
    if est is None or est.get("status") != "OK" or not est.get("ci") or est["ci"].get("lower") is None:
        return "NE"
    return "accepted" if est["ci"]["lower"] > threshold else "not_accepted"


def _check_tests(record: Mapping[str, Any], bad: list[str]) -> None:
    tests = record.get("tests", {})
    for name in ("H1", "H2", "estimand9"):
        if name not in tests:
            bad.append(f"tests: missing {name}")
    if bad:
        return
    h1, h2, e9 = tests["H1"], tests["H2"], tests["estimand9"]
    for name, spec in PRIMARY_TESTS.items():
        _bound_ref(record, tests[name].get("estimate"), f"tests/{name} (prespecified)", bad, **spec)
    est1 = _ref(record, h1.get("estimate"), "tests/H1", bad)
    if h1.get("threshold") != H1_THRESHOLD or h1.get("decision") != _decision(est1, H1_THRESHOLD):
        bad.append(f"tests/H1: decision {h1.get('decision')!r} disagrees with the interval and threshold 0.10")
    est2 = _ref(record, h2.get("estimate"), "tests/H2", bad)
    should_test = h1.get("decision") == "accepted"
    if bool(h2.get("tested")) != should_test:
        bad.append("tests/H2: H2 is tested only, and always, when H1 is accepted (fixed sequence)")
    expected = _decision(est2, H2_THRESHOLD) if should_test else "not_tested"
    if h2.get("threshold") != H2_THRESHOLD or h2.get("decision") != expected:
        bad.append(f"tests/H2: decision {h2.get('decision')!r}, expected {expected!r}")
    _ref(record, e9.get("estimate"), "tests/estimand9", bad)
    if e9.get("threshold") != ESTIMAND9_THRESHOLD or e9.get("family") != "F6":
        bad.append("tests/estimand9: threshold 0 in family F6")
    for name, test in tests.items():
        if test.get("decision", "NE") not in DECISIONS:
            bad.append(f"tests/{name}: decision not in {DECISIONS}")


def _close(got: Any, want: float | None) -> bool:
    return got is None if want is None else _finite(got) and abs(got - want) <= RATE_TOLERANCE


def _check_stats(rw: str, stats: Any, bad: list[str]) -> bool:
    """Counts with ``correct <= matched`` and the precision and Wilson bounds those counts give; ``True`` when the
    counts are usable."""

    from cxr_audit.semtra.production_rules import wilson_interval

    if not isinstance(stats, Mapping) or not _count(stats.get("matched")) or not _count(stats.get("correct")) \
            or stats["correct"] > stats["matched"]:
        bad.append(f"{rw}: needs counts with correct <= matched")
        return False
    m, c = stats["matched"], stats["correct"]
    lb, ub = wilson_interval(c, m)
    ok = _close(stats.get("precision"), c / m if m else None) and \
        (_close(stats.get("wilson_lb"), lb) or (m == 0 and stats.get("wilson_lb") is None)) and \
        (_close(stats.get("wilson_ub"), ub) or (m == 0 and stats.get("wilson_ub") is None))
    if not ok:
        bad.append(f"{rw}: precision and Wilson bounds disagree with {c} correct of {m} matched")
    return True                                 # the counts themselves are usable for the tier and E34 checks


def support_context(book: Mapping[str, Any], rule: Mapping[str, Any]) -> str:
    """The explicit context of one rule's §11.8 diagnostic, fixed by the book contract (never inferred from the
    presence of validation evidence): ``out_of_scope`` outside :data:`SUPPORT_ROLES`, else ``default`` for the default
    rule, ``oracle`` for an oracle kind and ``rule`` otherwise."""

    if book.get("role") not in SUPPORT_ROLES:
        return "out_of_scope"
    if rule.get("is_default"):
        return "default"
    return "oracle" if book.get("kind") in ORACLE_KINDS else "rule"


def _check_rule_support(rw: str, rule: Mapping[str, Any], book: Mapping[str, Any], bad: list[str]) -> None:
    """C23 P7. The rule's ``predicates`` (canonical ``Predicate.to_dict()`` records, unique and in the rule's name
    order, none only for the default rule) are its structured authority, and ``boolean_form`` is their names joined by
    ``" & "`` (``TRUE`` for the default; root 0750 B-F), never parsed back. Its ``semantic_support`` (the plain copy of
    the certified ``semantic_support_by_feature``) must pass the pure structural and arithmetic validator in the
    context :func:`support_context` fixes, against those predicates and the validation ``matched`` count, under the
    ``plain`` serializer; an out-of-scope book carries none. This record check binds no frozen cut record and reads no
    data: frozen binding and the independent recomputation are Freeze 3's (``stageio.freeze``), never claimed here."""

    from cxr_audit.semtra.production_rules import (
        Predicate,
        SemanticSupportError,
        check_semantic_support,
    )

    preds = rule.get("predicates")
    if not isinstance(preds, list) or not all(isinstance(p, Mapping) for p in preds):
        bad.append(f"{rw}: needs its structured predicates (a list of Predicate.to_dict() records)")
        return
    try:
        canonical = [Predicate.from_dict(p).to_dict() for p in preds]
    except (KeyError, TypeError, ValueError):
        bad.append(f"{rw}/predicates: a predicate is malformed")
        return
    names = [p["name"] for p in canonical]
    if canonical != [dict(p) for p in preds] or names != sorted(set(names)):
        bad.append(f"{rw}/predicates: not canonical, unique and in the rule's name order")
        return
    if bool(rule.get("is_default")) == bool(canonical):
        bad.append(f"{rw}/predicates: only the default rule has no predicates")
    want = " & ".join(names) if names else "TRUE"
    if rule.get("boolean_form") != want:
        bad.append(f"{rw}: boolean_form {rule.get('boolean_form')!r} is not its predicates' names joined ({want!r})")
    val = rule.get("validation")
    try:
        check_semantic_support(rule.get("semantic_support"), predicates=canonical,
                               matched=val.get("matched") if isinstance(val, Mapping) else None,
                               context=support_context(book, rule), serializer="plain")
    except SemanticSupportError as exc:
        bad.append(f"{rw}/semantic_support: {exc}")


def _check_rulebook(record: Mapping[str, Any], rid: str, book: Any, bad: list[str]) -> None:
    from collections import Counter

    from cxr_audit.config import load_v4
    from cxr_audit.semtra.production_rules import (
        RulePolicy,
        assign_tier,
        is_certified_minority,
    )

    where = f"rulebooks/{rid}"
    if not ID_RE.match(rid) or not isinstance(book, Mapping):
        bad.append(f"{where}: bad id or not an object")
        return
    ident = {k: book.get(k) for k in ("cell", "head", "seed", "kind")}
    if rid != "{cell}.{head}.s{seed}.{kind}".format(**ident):
        bad.append(f"{where}: the id must be <cell>.<head>.s<seed>.<kind> of the book")
    if book.get("role") not in ROLES:
        bad.append(f"{where}: role {book.get('role')!r} not in {ROLES}")
    if book.get("role") == "primary" and ident != PRIMARY_BOOK:
        bad.append(f"{where}: the primary rulebook is {PRIMARY_BOOK}, not {ident}")
    if (book.get("role") == "oracle") != (ident["kind"] in ORACLE_KINDS):
        bad.append(f"{where}: role {book.get('role')!r} and kind {ident['kind']!r} disagree (an oracle book is one of "
                   f"the kinds {ORACLE_KINDS})")
    if ident["seed"] not in (STABILITY_SEEDS if book.get("role") == "stability" else (17,)):
        bad.append(f"{where}: seed {ident['seed']!r} does not fit role {book.get('role')!r}")
    if book.get("public_file") not in record.get("artifacts", {}):
        bad.append(f"{where}: public_file not listed in artifacts")
    rules = book.get("rules")
    if not isinstance(rules, list) or not rules or not all(isinstance(r, Mapping) for r in rules):
        bad.append(f"{where}: needs an ordered, non-empty rule list")
        return
    policy = RulePolicy.from_config(load_v4("rules"))
    coords = {"cell": ident["cell"], "head": ident["head"], "seed": ident["seed"]}
    for k, rule in enumerate(rules):
        rw = f"{where}/rules/{k}"
        if rule.get("position") != k + 1:
            bad.append(f"{rw}: position must be {k + 1}")
        if bool(rule.get("is_default")) != (k == len(rules) - 1):
            bad.append(f"{rw}: exactly the last rule is the default rule")
        if rule.get("tier") not in TIERS:
            bad.append(f"{rw}: tier {rule.get('tier')!r} not in {TIERS}")
        if rule.get("consequent") not in (0, 1) or isinstance(rule.get("consequent"), bool):
            bad.append(f"{rw}: consequent must be 0 or 1")
        if rule.get("certified_minority") and (rule.get("tier") == "CERTIFIED" or rule.get("consequent") != 1):
            bad.append(f"{rw}: CERTIFIED-minority is for positive rules that are not CERTIFIED (E34)")
        _check_stats(f"{rw}/discovery", rule.get("discovery"), bad)
        val = rule.get("validation")
        if _check_stats(f"{rw}/validation", val, bad):
            tier = assign_tier(val["matched"], val["correct"], policy)
            if rule.get("tier") != tier:
                bad.append(f"{rw}: tier {rule.get('tier')!r} disagrees with its validation evidence ({tier}, E29)")
            minority = is_certified_minority(rule.get("consequent"), {**val, "tier": tier}, policy)
            if bool(rule.get("certified_minority")) != minority:
                bad.append(f"{rw}: the CERTIFIED-minority label disagrees with its validation evidence (E34)")
        _check_rule_support(rw, rule, book, bad)
        for metric, eid in (rule.get("test") or {}).items():
            _bound_ref(record, eid, f"{rw}/test", bad, estimand=metric, partition="test", **coords)
    for part, tiers in (book.get("routes") or {}).items():
        for tier, metrics in tiers.items():
            if tier not in ROUTES:
                bad.append(f"{where}/routes/{part}: route {tier!r} not in {ROUTES}")
            for metric, eid in metrics.items():
                _bound_ref(record, eid, f"{where}/routes/{part}/{tier}", bad, estimand=metric, partition=part,
                           tier=tier, **coords)
    adequacy = book.get("adequacy") or {}
    for crit in ("criterion_1", "criterion_2", "criterion_3"):
        if crit not in adequacy:
            bad.append(f"{where}/adequacy: missing {crit}")
    for crit, entry in adequacy.items():
        if "estimate" in entry:
            _bound_ref(record, entry["estimate"], f"{where}/adequacy/{crit}", bad, **coords)
    for name, metrics in (book.get("baselines") or {}).items():
        if name not in BASELINES:
            bad.append(f"{where}/baselines: {name!r} not in {BASELINES}")
        for metric, eid in metrics.items():
            _bound_ref(record, eid, f"{where}/baselines/{name}", bad, estimand=metric, feature=name, **coords)
    counts = book.get("counts")
    body = [r for r in rules if not r.get("is_default")]
    derived = {"n_rules": len(body), "tiers": dict(Counter(r.get("tier") for r in rules)),
               "levels": dict(Counter(r["ladder_level"] for r in rules if r.get("ladder_level"))),
               "n_conditions_max": max((len(str(r.get("boolean_form", "")).split(" & ")) for r in body), default=0)}
    if not isinstance(counts, Mapping):
        bad.append(f"{where}: needs its summary counts")
    else:
        for key, value in derived.items():
            if counts.get(key) != value:
                bad.append(f"{where}/counts: {key} {counts.get(key)!r} disagrees with the rules ({value!r})")


def _eligible(record: Mapping[str, Any]) -> Mapping[str, Any]:
    by_cell = record.get("eligible_targets", {}).get("by_cell") if isinstance(record.get("eligible_targets"),
                                                                                Mapping) else None
    return by_cell if isinstance(by_cell, Mapping) else {}


def _planned(scope: Mapping[str, Any], fam: str) -> dict[tuple[Any, ...], str]:
    """The planned identities of ``fam`` in a bound expected scope, each with its planned status."""

    from cxr_audit.eval.expected_scope import identity

    return {identity(m): m["planned_status"] for m in scope["families"][fam]}


def in_family_scope(record: Mapping[str, Any], fam: str, est: Mapping[str, Any],
                    scope: Mapping[str, Any] | None = None) -> bool:
    """An F1-F5 estimate at a planned identity of the bound expected scope or, without one, at the family's
    prespecified coordinates (:data:`DERIVED_PARTITIONS`): its partition, its units (for F2 exactly the nonlinear
    comparator's units of PI decision Q18, :data:`NONLINEAR_COMPARATOR_UNITS`; otherwise a factorial cell at seed 17)
    and, for F1-F3, a target eligible in that cell; anything else is descriptive."""

    if scope is not None:
        from cxr_audit.eval.expected_scope import estimate_identity

        try:
            return estimate_identity(fam, est) in _planned(scope, fam)
        except TypeError:                       # an unhashable coordinate is reported by _check_estimate
            return False
    try:
        unit = (est.get("cell"), est.get("seed")) in NONLINEAR_COMPARATOR_UNITS if fam == "F2" \
            else est.get("seed") == 17 and est.get("cell") in FACTORIAL
    except TypeError:                           # an unhashable coordinate is reported by _check_estimate
        return False
    if est.get("estimand") != DERIVED_FAMILIES[fam] or not unit or est.get("partition") not in DERIVED_PARTITIONS[fam]:
        return False
    return fam not in PER_FEATURE_FAMILIES or est.get("feature") in (_eligible(record).get(est["cell"]) or ())


def expected_comparisons(record: Mapping[str, Any], fam: str) -> list[tuple[str, str, str]]:
    """The (cell, target, partition) comparisons F1 or F2 expects: every target ``eligible_targets`` lists for each
    factorial cell, at the family's partition."""

    return sorted((cell, target, part) for cell in FACTORIAL for target in (_eligible(record).get(cell) or ())
                  for part in DERIVED_PARTITIONS[fam])


def required_members(record: Mapping[str, Any], scope: Mapping[str, Any] | None = None) -> dict[str, list[str]]:
    """The members each prespecified family must hold exactly once: the fixed SPEC §13.3 memberships of F6-F8 and,
    for F1-F5, every estimate at one of the family's planned identities or coordinates (:func:`in_family_scope`;
    whatever its status, so NE members stay)."""

    out = {fam: sorted(ids) for fam, ids in FAMILY_SCOPE.items()}
    for fam in DERIVED_FAMILIES:
        out[fam] = sorted(eid for eid, est in record["estimates"].items()
                          if isinstance(est, Mapping) and in_family_scope(record, fam, est, scope))
    return out


def _check_scope_binding(record: Mapping[str, Any], scope: Any, bad: list[str]) -> Mapping[str, Any] | None:
    """The S19 expected scope this record binds: ``run.expected_scope_sha256`` is the scope's SHA-256, the scope is
    listed once as an aggregate S19 artifact at its path (so ``RESULTS_FREEZE.json`` inventories it), a synthetic
    scope binds only a synthetic record, and the protocol tag marker the scope was derived under is the one the record
    binds in ``run.markers`` (Codex early review of e988c23, finding F4). Returns the scope when it is usable for the
    membership checks."""

    from cxr_audit.eval.expected_scope import (
        PROTOCOL_TAG,
        SCOPE_PATH,
        check_expected_scope,
        scope_sha256,
    )

    bound = record["run"].get("expected_scope_sha256")
    if scope is None:
        if bound is not None:
            bad.append("run/expected_scope_sha256: the record binds an S19 expected scope, so it is validated only "
                       "with that scope")
        return None
    try:
        scope = check_expected_scope(scope)
    except RecordError as exc:
        bad.append(f"expected scope: {exc}")
        return None
    sha = scope_sha256(scope)
    if bound != sha:
        bad.append(f"run/expected_scope_sha256: {bound!r} is not the SHA-256 {sha} of the expected scope")
    if scope["synthetic"] is not record["synthetic"]:
        bad.append("expected scope: a synthetic scope binds only a synthetic record, and a real scope a real one")
    listed = [art for art in record["artifacts"].values() if isinstance(art, Mapping) and art.get("path") == SCOPE_PATH]
    if len(listed) != 1 or listed[0].get("sha256") != sha or listed[0].get("class") != "aggregate" \
            or listed[0].get("stage") != "S19":
        bad.append(f"artifacts: the expected scope must be listed once at {SCOPE_PATH} with its SHA-256, class "
                   "aggregate and stage S19, so the results freeze inventories it")
    protocol = scope["inputs"]["protocol"]["sha256"]
    markers = record["run"].get("markers")
    if not isinstance(markers, Mapping) or markers.get(PROTOCOL_TAG) != protocol:
        bad.append(f"run/markers/{PROTOCOL_TAG}: the expected scope was derived under the protocol tag marker "
                   f"{protocol}, which the record must bind; a scope from another protocol never binds it")
    return scope


def _check_eligible_targets(record: Mapping[str, Any], bad: list[str], scope: Mapping[str, Any] | None = None) -> None:
    """``eligible_targets``: the targets the seed-17 reconstruction gate made eligible in each factorial cell, with the
    gate artifact they come from (stream-2 review of 435d1c6, finding 5). With a bound expected scope, repeated
    comparisons are refused by identity instead (:func:`_check_against_scope`)."""

    entry = record["eligible_targets"]
    by_cell = entry.get("by_cell") if isinstance(entry, Mapping) else None
    if not isinstance(by_cell, Mapping) or sorted(by_cell) != sorted(FACTORIAL) or not all(
            isinstance(v, list) and len(set(v)) == len(v) and all(isinstance(f, str) and f for f in v)
            for v in by_cell.values()):
        bad.append(f"eligible_targets: by_cell needs a list of distinct target names for each of {FACTORIAL}")
    src = entry.get("source") if isinstance(entry, Mapping) else None
    if not isinstance(src, Mapping) or src.get("artifact") not in record["artifacts"] \
            or not (isinstance(src.get("pointer"), str) and src["pointer"].startswith("/")) or not src.get("stage"):
        bad.append("eligible_targets: source needs the gate's stage, a listed artifact and a JSON pointer")
    if scope is not None:
        return
    for fam in PER_FEATURE_FAMILIES:
        seen: dict[tuple[Any, ...], str] = {}
        for eid in required_members(record)[fam]:
            est = record["estimates"][eid]
            key = (est.get("cell"), est.get("feature"), est.get("partition"))
            if key in seen:
                bad.append(f"multiplicity/{fam}: {seen[key]} and {eid} compare the same cell, target and partition")
            seen[key] = eid


def _check_against_scope(record: Mapping[str, Any], fam: str, members: Sequence[str], scope: Mapping[str, Any],
                         where: str, bad: list[str]) -> None:
    """An executed family against its planned identities: no planned identity without an estimate (missing), no
    identity held by two estimates (repeated), and each member published as blocked exactly when it is planned as
    blocked (status). An estimate outside the scope is refused where it declares the family (extraneous)."""

    from cxr_audit.eval.expected_scope import estimate_identity

    planned = _planned(scope, fam)
    seen: dict[tuple[Any, ...], str] = {}
    for eid in members:
        est = record["estimates"][eid]
        key = estimate_identity(fam, est)
        if key in seen:
            bad.append(f"{where}: {seen[key]} and {eid} hold the same planned identity (repeated)")
        seen[key] = eid
        if (planned[key] == BLOCKED) != (est.get("status") == BLOCKED):
            bad.append(f"{where}: {eid} is planned {planned[key]} but published {est.get('status')!r} (status): a "
                       f"planned {BLOCKED} member is published {BLOCKED} and only it ({BLOCKED_DECISION})")
    missing = sorted((k for k in planned if k not in seen), key=lambda k: tuple("" if v is None else str(v) for v in k))
    if missing:
        n = len(missing)
        bad.append(f"{where}: {n} planned identit{'y' if n == 1 else 'ies'} of the bound expected scope "
                   f"{'has' if n == 1 else 'have'} no estimate and no typed row (missing), e.g. {missing[:2]}; " + (
                       "a partly executed family never drops a planned hypothesis" if members else
                       "a planned family is never absent as a whole: each planned hypothesis keeps an OK estimate or "
                       f"a typed non-OK row ({NE_RULE}; {BLOCKED_RULE}), never a typed family absence"))


def _check_expected(record: Mapping[str, Any], fam: str, entry: Mapping[str, Any], members: Sequence[str],
                    where: str, bad: list[str], scope: Mapping[str, Any] | None = None) -> None:
    """A family holding any member accounts for every expected comparison by exactly one in-scope estimate: OK, or a
    typed non-OK status with its reason, which stays a member under :data:`NE_RULE` (Codex review of e766f86, finding
    4). Without a bound expected scope, a wholly unimplemented family keeps its typed absence. With one, every family
    expects all its planned identities, a family with no estimate at all included (:func:`_check_against_scope`;
    Codex review of 73d153a, finding F3): binding the scope claims completeness. Without one, an executed F3-F5 family, or one that declares
    its own expected list, is refused (Codex review of 4ce663c, finding 4: ``PENDING_EXPECTED_SCOPE``), and F1 and
    F2 expect :func:`expected_comparisons` only in a synthetic record: a real F1 or F2 needs the bound scope, whose
    real derivation waits for decision D-F12 (data-support or reconstruction-gate eligibility)."""

    declared = entry.get("expected")
    if scope is not None:
        if declared is not None:
            bad.append(f"{where}: the expected comparisons of {fam} come from the bound expected scope, not from a "
                       "declared list")
        _check_against_scope(record, fam, members, scope, where, bad)
        return
    if fam in EXPECTED_FROM_ELIGIBLE:
        if declared is not None:
            bad.append(f"{where}: the expected comparisons of {fam} come from eligible_targets, not from a declared list")
        if members and record["synthetic"] is not True:
            bad.append(f"{where}: {PENDING_EXPECTED_SCOPE}: a real {fam} is checked only against the bound S19 expected "
                       "scope, whose real derivation waits for decision D-F12 (data-support or reconstruction-gate "
                       "eligibility); eligible_targets serves the synthetic path only")
            return
        have = {(record["estimates"][e].get("cell"), record["estimates"][e].get("feature"),
                 record["estimates"][e].get("partition")) for e in members}
        missing = [c for c in expected_comparisons(record, fam) if c not in have] if members else []
        if missing:
            bad.append(f"{where}: the eligible comparisons {missing[:4]}{' ...' if len(missing) > 4 else ''} "
                       f"({len(missing)} in all) have no estimate and no typed NE/absence row; a partly executed family "
                       "never drops an eligible hypothesis")
        return
    if members or declared is not None:
        bad.append(f"{where}: {PENDING_EXPECTED_SCOPE}: the expected comparisons of {fam} must be bound to the S19 "
                   f"expected scope, which this record does not bind, so an executed {fam} is refused (a self-declared "
                   f"list cannot show an omission); until then {fam} keeps its typed absence")


def _check_p_values(record: Mapping[str, Any], bad: list[str]) -> None:
    """A p-value only on a member of a prespecified family or on a fixed-sequence test (H1, H2): any other one would
    invite a test outside the multiplicity plan (stream-2 review of 435d1c6, finding 5)."""

    tests = record.get("tests", {})
    sequence = {(tests.get(name) or {}).get("estimate") for name in ("H1", "H2")}
    for eid, est in record["estimates"].items():
        if isinstance(est, Mapping) and est.get("p_value") is not None and est.get("family") not in FAMILIES \
                and eid not in sequence:
            bad.append(f"estimates/{eid}: a p-value outside every prespecified family and the fixed sequence")


def bh_publication(record: Mapping[str, Any], members: Sequence[str]
                   ) -> tuple[dict[str, float | None], dict[str, bool | None]]:
    """The published adjusted p-values and decisions of one family. Every member counts in m. An OK member enters
    with its p-value; every other member enters with the internal never-reject placeholder p = 1
    (``eval.multiplicity.benjamini_hochberg`` reads it from NaN), which is never published. An NE or other non-OK
    member is published as adjusted ``null`` and rejected ``false`` (:data:`NE_RULE`); a blocked member as adjusted
    ``null`` and rejected ``null`` (:data:`BLOCKED_RULE`), with no decision at all."""

    from cxr_audit.eval.multiplicity import benjamini_hochberg

    found = [record["estimates"].get(eid) for eid in members]
    ests = [est if isinstance(est, Mapping) else {} for est in found]
    raw = [float(est["p_value"]) if est.get("status") == "OK" and _finite(est.get("p_value"))
           and 0 <= est["p_value"] <= 1 else float("nan") for est in ests]
    res = benjamini_hochberg(raw, BH_Q, members)
    adjusted = {eid: float(adj) if math.isfinite(adj) else None
                for eid, adj in zip(members, res.adjusted, strict=True)}
    rejected = {eid: None if est.get("status") == BLOCKED else bool(rej)
                for eid, est, rej in zip(members, ests, res.rejected, strict=True)}
    return adjusted, rejected


def bh_family(record: Mapping[str, Any], fam: str, members: Sequence[str]
              ) -> tuple[dict[str, float | None], dict[str, bool | None]]:
    """The published adjusted p-values and decisions of family ``fam``: :func:`bh_publication` over all its members
    or, for a family with sub-families (:data:`SUBFAMILIES`: F3), once within each sub-family, so every member counts
    in its own sub-family's m only and one sub-family cannot change another's result (SPEC §13.3). A member whose
    estimate is missing or whose partition lies in no sub-family has no family to be adjusted in: it is refused with
    :class:`RecordError`, never adjusted alone or pooled with other such members."""

    subs = SUBFAMILIES.get(fam)
    if subs is None:
        return bh_publication(record, members)
    owner = {part: sub for sub, parts in subs.items() for part in parts}
    groups: dict[str, list[str]] = {sub: [] for sub in subs}
    stray = []
    for eid in members:
        est = record["estimates"].get(eid)
        part = est.get("partition") if isinstance(est, Mapping) else None
        sub = owner.get(part) if isinstance(part, str) else None
        if sub is None:
            stray.append(f"{eid} (partition {part!r})")
        else:
            groups[sub].append(eid)
    if stray:
        raise RecordError(f"{fam} is adjusted only within its sub-families {', '.join(subs)} (SPEC §13.3), and "
                          f"{'; '.join(stray)} lies in none of them, so it has no family to be adjusted in")
    adjusted: dict[str, float | None] = {}
    rejected: dict[str, bool | None] = {}
    for group in groups.values():
        sub_adjusted, sub_rejected = bh_publication(record, group)
        adjusted.update(sub_adjusted)
        rejected.update(sub_rejected)
    return {eid: adjusted[eid] for eid in members}, {eid: rejected[eid] for eid in members}


PRESENCE_ESTIMANDS = ("presence_reference.rho", "presence_reference.rho_family", "presence_reference.mae_ridge",
                      "presence_reference.mae_reference")


def _descriptive_only(record: Mapping[str, Any], eid: Any) -> bool:
    """Whether ``eid`` names a descriptive-only analysis (``eval.multiplicity.DESCRIPTIVE_ONLY``) or a
    presence-reference estimate, neither of which may enter a test or a Benjamini-Hochberg family."""

    from cxr_audit.eval.multiplicity import DESCRIPTIVE_ONLY

    est = record.get("estimates", {}).get(eid) if isinstance(eid, str) else None
    return any(token in str(eid).lower() for token in DESCRIPTIVE_ONLY) or (
        isinstance(est, Mapping) and est.get("estimand") in PRESENCE_ESTIMANDS)


def _check_presence_reference(record: Mapping[str, Any], bad: list[str]) -> None:
    """PI FINAL 1426 (option A; contract clause 3): every presence-reference estimate is descriptive, with no family,
    p-value or p-value status, and bound to the rho of its own cell, seed and partition (``reference_for``); no test
    names one."""

    for eid, est in record["estimates"].items():
        if not (isinstance(est, Mapping) and est.get("estimand") in PRESENCE_ESTIMANDS):
            continue
        where = f"estimates/{eid}"
        if est.get("exposure") != "descriptive" or any(est.get(k) is not None for k in ("family", "p_value",
                                                                                       "p_value_status")):
            bad.append(f"{where}: a presence-reference estimate is descriptive, with no family, p-value or p-value "
                       "status")
        _bound_ref(record, est.get("reference_for"), f"{where} (reference_for)", bad, estimand="rho",
                   cell=est.get("cell"), seed=est.get("seed"), partition=est.get("partition"))
    for name, test in record["tests"].items():
        if isinstance(test, Mapping) and _descriptive_only(record, test.get("estimate")):
            bad.append(f"tests/{name}: the descriptive estimate {test.get('estimate')!r} is never tested")


def _check_multiplicity(record: Mapping[str, Any], bad: list[str], scope: Mapping[str, Any] | None = None) -> None:
    """Every prespecified BH family with exactly its required members, at the prescribed q, with adjusted p-values and
    decisions recomputed (:func:`bh_family`: F3 within each of its sub-families, a member outside both refused); a
    family with no producer output is a typed absence, which a bound expected scope accepts only for a family it plans
    no member of (:func:`_check_expected`); no estimate is omitted or reassigned; a blocked member only where
    :data:`BLOCKED_SCOPE` puts it."""

    required = required_members(record, scope)
    mult = record["multiplicity"]
    for fam in FAMILIES:
        if not isinstance(mult.get(fam), Mapping):
            bad.append(f"multiplicity: the prespecified family {fam} is missing")
    for eid, est in record["estimates"].items():
        fam = est.get("family") if isinstance(est, Mapping) else None
        if fam in FAMILIES and eid not in ((mult.get(fam) or {}).get("members") or ()):
            bad.append(f"estimates/{eid}: declares family {fam} but is not one of its members")
        if fam in DERIVED_FAMILIES and not in_family_scope(record, fam, est, scope):
            bad.append(f"estimates/{eid}: declares family {fam} outside " + (
                "the planned identities of the bound expected scope (extraneous)" if scope is not None else
                f"its prespecified coordinates (seed 17, partition {DERIVED_PARTITIONS[fam]}, a factorial cell, an "
                "eligible target)"))
    for fam, entry in mult.items():
        where = f"multiplicity/{fam}"
        members = entry.get("members") if isinstance(entry, Mapping) else None
        if fam not in FAMILIES or not isinstance(members, list) or len(set(members)) != len(members):
            bad.append(f"{where}: a family F1-F8 with distinct members")
            continue
        descriptive = [eid for eid in members if _descriptive_only(record, eid)]
        if descriptive:                         # refused before bh_publication, whose BH call would raise on them
            bad.append(f"{where}: the descriptive estimate(s) {descriptive} never enter a Benjamini-Hochberg family")
            continue
        want = required[fam]
        if fam in DERIVED_FAMILIES:
            _check_expected(record, fam, entry, want, where, bad, scope)
        if not want:                            # F1-F5 without producer output: a typed absence, never silence
            if members or entry.get("status") in (None, "OK") or entry.get("status") not in STATUSES \
                    or not entry.get("reason"):
                bad.append(f"{where}: no estimate of {DERIVED_FAMILIES[fam]!r} lies in the family's scope, so the "
                           "family needs a non-OK status, a reason and no members")
            continue
        if sorted(members) != want:
            bad.append(f"{where}: members must be exactly the required {len(want)} (missing "
                       f"{sorted(set(want) - set(members))}, not in scope {sorted(set(members) - set(want))})")
        for eid, spec in FAMILY_SCOPE.get(fam, {}).items():
            if eid in members:
                _bound_ref(record, eid, f"{where} (prespecified)", bad, **spec, **_AT17)
        if entry.get("q") != BH_Q or entry.get("ne_rule") != NE_RULE or entry.get("blocked_rule") != BLOCKED_RULE:
            bad.append(f"{where}: q must be the prescribed {BH_Q}, ne_rule {NE_RULE!r} and blocked_rule "
                       f"{BLOCKED_RULE!r}")
        adjusted, rejected = entry.get("adjusted") or {}, entry.get("rejected") or {}
        if set(adjusted) != set(members) or set(rejected) != set(members):
            bad.append(f"{where}: adjusted and rejected cover exactly the members")
            continue
        try:
            want_adjusted, want_rejected = bh_family(record, fam, members)
        except RecordError as exc:              # a member outside every sub-family: refused, never adjusted
            bad.append(f"{where}: {exc}")
            want_adjusted = want_rejected = None
        for eid in members:
            est = _ref(record, eid, where, bad) or {}
            if est.get("family") != fam:
                bad.append(f"{where}: member {eid} belongs to family {est.get('family')!r}")
            ok = est.get("status") == "OK"
            if ok and not _finite(est.get("p_value")):
                bad.append(f"{where}: the OK member {eid} needs its p-value")
            if not ok and rejected.get(eid):
                bad.append(f"{where}: the non-OK member {eid} cannot be rejected")
            if est.get("status") == BLOCKED and est.get("partition") not in BLOCKED_SCOPE.get(fam, ()):
                bad.append(f"{where}: the {BLOCKED} member {eid} is not a planned MIMIC comparison of F3, the only "
                           f"blocked member {BLOCKED_DECISION} gives a multiplicity rule")
            if want_adjusted is None or want_rejected is None:
                continue
            adj, got = want_adjusted[eid], adjusted[eid]
            if not (got is None if adj is None else _finite(got) and 0 <= got <= 1 and abs(got - adj) <= 1e-9):
                bad.append(f"{where}: adjusted p-value of {eid} must be {adj} (every member counts in m)")
            if want_rejected[eid] is None:
                if rejected[eid] is not None:
                    bad.append(f"{where}: the {BLOCKED} member {eid} has no rejection decision: null, never "
                               f"{rejected[eid]!r} ({BLOCKED_DECISION})")
            elif not isinstance(rejected[eid], bool) or rejected[eid] != want_rejected[eid]:
                bad.append(f"{where}: the decision on {eid} must be the Boolean {want_rejected[eid]}")


def validate(record: Any, *, allow_synthetic: bool = False, scope: Mapping[str, Any] | None = None,
             nonrule_record_sha256: str | None = None) -> None:
    """Raise :class:`RecordError` listing every problem found; return ``None`` when the record is valid. ``scope`` is
    the S19 expected scope the record binds (``run.expected_scope_sha256``), if it binds one.

    O15: ``run.markers`` holds exactly one marker set. Without ``NONRULE_PREFREEZE.json`` it is :data:`MARKERS`,
    checked exactly as at 482db2d (so a set with neither chain marker refuses there). With it, a set that also names
    ``FROZEN_RULES.json`` refuses (both sets), the set is :data:`MARKERS_OUTCOME_II`, and the record's digest must
    equal ``nonrule_record_sha256``, the admitted digest (section 5.2), which is then required."""

    bad: list[str] = []
    if not isinstance(record, Mapping):
        raise RecordError("the record is not a JSON object")
    for key in TOP_LEVEL:
        if key not in record:
            bad.append(f"missing top-level {key!r}")
    if bad:
        raise RecordError("; ".join(bad))
    if record["schema"] != SCHEMA:
        bad.append(f"schema {record['schema']!r} is not {SCHEMA}")
    if not isinstance(record["synthetic"], bool):
        bad.append("synthetic must be a Boolean")
    elif record["synthetic"] and not allow_synthetic:
        bad.append("a synthetic record is refused outside tests (allow_synthetic=False)")
    run = record["run"]
    markers = run.get("markers", {})
    outcome_ii = isinstance(markers, Mapping) and NONRULE_PREFREEZE in markers
    if outcome_ii and "FROZEN_RULES.json" in markers:
        bad.append(f"run/markers: names both FROZEN_RULES.json and {NONRULE_PREFREEZE}; exactly one marker set")
    for name in MARKERS_OUTCOME_II if outcome_ii else MARKERS:
        if not is_sha256(markers.get(name)):
            bad.append(f"run/markers: {name} needs its SHA-256")
    if outcome_ii and markers.get(NONRULE_PREFREEZE) != nonrule_record_sha256:
        bad.append(f"run/markers: {NONRULE_PREFREEZE} must carry the admitted digest of the record "
                   f"({'none was given' if nonrule_record_sha256 is None else nonrule_record_sha256})")
    boot = frozen_bootstrap()
    if run.get("bootstrap") != boot:
        bad.append(f"run/bootstrap: must be the frozen bootstrap identity {boot}")
    artifacts = record["artifacts"]
    for aid, art in artifacts.items():
        if not ID_RE.match(aid) or not isinstance(art, Mapping) or not artifact_path_ok(art.get("path")):
            bad.append(f"artifacts/{aid}: needs a relative POSIX path inside the run root (no drive, stream or ..)")
            continue
        if not is_sha256(art.get("sha256")) or art.get("class") not in ("aggregate", "restricted"):
            bad.append(f"artifacts/{aid}: needs a SHA-256 and class aggregate or restricted")
    for eid, est in record["estimates"].items():
        _check_estimate(eid, est, artifacts, boot, bad)
    _check_tests(record, bad)
    _check_presence_reference(record, bad)
    scope = _check_scope_binding(record, scope, bad)
    _check_eligible_targets(record, bad, scope)
    _check_multiplicity(record, bad, scope)
    _check_p_values(record, bad)
    primaries = [rid for rid, book in record["rulebooks"].items()
                 if isinstance(book, Mapping) and book.get("role") == "primary"]
    if len(primaries) != 1:
        bad.append(f"rulebooks: exactly one primary rulebook, not {len(primaries)}")
    for rid, book in record["rulebooks"].items():
        _check_rulebook(record, rid, book, bad)
    for name, comp in record["components"].items():
        if comp.get("status") not in STATUSES or (comp.get("status") != "OK" and not comp.get("reason")):
            bad.append(f"components/{name}: needs a status from the vocabulary (and a reason unless OK)")
        for eid in comp.get("estimates", []):
            _ref(record, eid, f"components/{name}", bad)
    mimic = record["components"].get("mimic")
    if isinstance(mimic, Mapping) and mimic.get("status") == BLOCKED:   # no data: never an NE or a measured estimate
        for eid, est in record["estimates"].items():
            if isinstance(est, Mapping) and est.get("partition") == "external_mimic" and est.get("status") != BLOCKED:
                bad.append(f"estimates/{eid}: MIMIC is {BLOCKED}, so its estimate must be {BLOCKED}, never "
                           f"{est.get('status')!r} ({BLOCKED_DECISION})")
    # PROPOSED (S18 contract Q7, the mirror of the check above): after an accepted S18 (SPEC §4.6 L570) each MIMIC
    # estimate is OK or NE with its own reason, never a blocked status and never an NE for a blocked reason.
    if isinstance(mimic, Mapping) and mimic.get("status") == "OK":
        for eid, est in record["estimates"].items():
            if not (isinstance(est, Mapping) and est.get("partition") == "external_mimic"):
                continue
            if est.get("status") not in ("OK", "NE"):
                bad.append(f"estimates/{eid}: MIMIC is OK after an accepted S18, so each MIMIC estimate is OK or NE "
                           f"with its own reason, never {est.get('status')!r} (no {BLOCKED} placeholder)")
            elif est.get("status") == "NE" and is_blocked_reason(est.get("reason")):
                bad.append(f"estimates/{eid}: MIMIC is OK after an accepted S18, so an NE MIMIC estimate has its own "
                           f"reason, never the blocked reason {est.get('reason')!r}")
    for k, row in enumerate(record["cohort_flow"]):
        counts = [row.get(c) for c in ("patients", "studies", "images")] + list((row.get("excluded") or {}).values())
        if not all(_count(c) for c in counts):
            bad.append(f"cohort_flow/{k}: counts must be non-negative integers")
    try:
        record_sha256(record)
    except ValueError as exc:                 # canonical JSON refuses NaN and infinity
        bad.append(f"record: {exc}")
    if bad:
        raise RecordError(f"{len(bad)} problem(s): " + "; ".join(bad[:25]))


# --- synthetic fixture (tests only) --------------------------------------------------------------------------------

CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
PRIMARY_TARGETS = ("box_union_fraction", "box_centroid_x", "box_centroid_y", "box_band_top_fraction",
                   "box_band_middle_fraction", "box_band_bottom_fraction")


def _synthetic_support(predicates: Sequence[Mapping[str, Any]], matched: int) -> dict[str, Any]:
    """A coherent plain §11.8 diagnostic of one ordinary synthetic rule (fixture values, no data): per feature, every
    decided row has an observed reference but a tenth ``NOT_APPLICABLE``, and each one-sided bin antecedent (``<= t``
    or ``> t``, its frozen symbol the bin of the single cut ``t``) is compared on every observed row with four in five
    agreeing; availability, agreement, the Wilson interval and the strict flags follow from those counts exactly as
    ``check_semantic_support`` recomputes them."""

    from cxr_audit.semtra.production_rules import _plain, support_flags, wilson_interval

    out: dict[str, Any] = {}
    for feature in sorted({p["feature"] for p in predicates}):
        missing = matched // 10
        n_obs = matched - missing
        antecedents = {}
        for p in (p for p in predicates if p["feature"] == feature):
            cut, upper = float(p["value"]), p["op"] == ">"
            k = n_obs * 4 // 5
            agreement, (lb, ub) = (k / n_obs, wilson_interval(k, n_obs)) if n_obs else (None, (None, None))
            below_70, below_50 = support_flags(agreement, lb)
            antecedents[p["name"]] = {
                "predicate": dict(p), "frozen_symbol": {"bin": int(upper), "lower_open": cut if upper else None,
                                                        "upper_closed": None if upper else cut, "snapped_cuts": [cut]},
                "n_observed_unusable": 0, "observed_unusable_reasons": {}, "n_comparable": n_obs, "k_agree": k,
                "agreement": agreement, "wilson_lb": lb, "wilson_ub": ub, "flag_agreement_below_0_70": below_70,
                "flag_wilson_lb_below_0_50": below_50, "status": "OK" if n_obs else "NE",
                "reason": "" if n_obs else "NO_COMPARABLE_REFERENCE"}
        out[feature] = {
            "reference_kind": "frozen_bins_identity", "record_kind": "fraction", "dtype": "float64", "unit": "fraction",
            "n_decided": matched, "n_reference_not_observed": missing,
            "reference_states_not_observed": {"NOT_APPLICABLE": missing} if missing else {},
            "n_observed_reference": n_obs, "reference_availability": n_obs / matched if matched else None,
            "reference_availability_status": "OK" if matched else "NE",
            "reference_availability_reason": "" if matched else "EMPTY_DENOMINATOR", "antecedents": antecedents}
    return _plain(out)


def synthetic_record(seed: int = 20260924) -> dict[str, Any]:
    """A complete record of random synthetic values (``"synthetic": true``) for S20 tests; never a result."""

    import hashlib

    import numpy as np

    rng = np.random.default_rng(seed)

    def fake_hash(label: str) -> str:
        return hashlib.sha256(f"synthetic|{seed}|{label}".encode()).hexdigest()

    artifacts = {"s17_test": {"path": "results/artifacts/s17_test.json", "sha256": fake_hash("s17_test"),
                              "class": "aggregate", "stage": "S17"},
                 "s13_gate": {"path": "results/artifacts/s13_gate.json", "sha256": fake_hash("s13_gate"),
                              "class": "aggregate", "stage": "S13"},
                 "primary_rulebook_public": {"path": "rules/cnxt_grid/Y_pcgr_core/s17/rulebook.public.json",
                                             "sha256": fake_hash("rulebook"), "class": "aggregate", "stage": "S14"},
                 "route_log_test": {"path": "rules/cnxt_grid/Y_pcgr_core/s17/routes_test.parquet",
                                    "sha256": fake_hash("routes"), "class": "restricted", "stage": "S17"}}
    estimates: dict[str, Any] = {}

    def add(eid, estimand, value, *, lo=None, hi=None, exposure="secondary", status="OK", reason="", **coords):
        ci = None if lo is None else {"lower": lo, "upper": hi, "level": 0.95, "method": "patient_cluster_percentile",
                                      "n_valid": 2000, "replicates": 2000}
        estimates[eid] = {"estimand": estimand, "value": value if status == "OK" else None, "ci": ci,
                          "units": coords.pop("units", None), "n": {"patients": 400, "rows": 455},
                          "status": status, "reason": reason, "exposure": exposure, "family": coords.pop("family", None),
                          "p_value": coords.pop("p_value", None), "p_value_status": coords.pop("p_value_status", None),
                          "source": {"stage": "S17", "artifact": "s17_test", "pointer": f"/{eid}"},
                          "cell": None, "seed": None, "head": None, "partition": None, "feature": None, "tier": None,
                          **coords}

    def interval(centre, half):
        return round(float(centre), 4), round(float(centre - half), 4), round(float(centre + half), 4)

    for cell in CELLS:
        v, lo, hi = interval(rng.uniform(0.05, 0.3), 0.05)
        add(f"rho.{cell}.s17.all.test", "rho", v, lo=lo, hi=hi, cell=cell, seed=17, partition="test",
            exposure="confirmatory" if cell == "cnxt_grid" else "key_secondary",
            **({"family": "F6", "p_value": 0.0, "p_value_status": "PROPOSED"} if cell == "cnxt_grid" else {}))
        for fam in ("union", "centroid", "band"):
            v, lo, hi = interval(rng.uniform(0.0, 0.4), 0.08)
            add(f"rho_family.{cell}.s17.all.test.{fam}", "rho_family", v, lo=lo, hi=hi, cell=cell, seed=17,
                partition="test", feature=fam)
        v, lo, hi = interval(rng.uniform(0.7, 0.9), 0.03)
        add(f"auroc.{cell}.s17.Y_pcgr_core.test", "auroc", v, lo=lo, hi=hi, cell=cell, seed=17, head="Y_pcgr_core",
            partition="test")
        v, lo, hi = interval(rng.uniform(0.2, 0.6), 0.1)
        add(f"decision_span_r2.{cell}.s17.Y_pcgr_core.test", "decision_span_r2", v, lo=lo, hi=hi, cell=cell, seed=17,
            head="Y_pcgr_core", partition="test", exposure="key_secondary", family="F8",
            p_value=round(float(rng.uniform(0.0, 0.2)), 4), p_value_status="PROPOSED")
    v, lo, hi = interval(rng.uniform(0.0, 0.1), 0.04)
    add("delta_rho.cnxt_grid-cnxt_gap.s17.all.test", "delta_rho", v, lo=lo, hi=hi, cell="cnxt_grid-cnxt_gap", seed=17,
        partition="test", exposure="confirmatory")
    for t in PRIMARY_TARGETS:
        v, lo, hi = interval(rng.uniform(0.01, 0.1), 0.01)
        add(f"per_feature.mae.cnxt_grid.s17.all.test.{t}", "per_feature.mae", v, lo=lo, hi=hi, cell="cnxt_grid",
            seed=17, partition="test", feature=t, units="fraction" if "fraction" in t else "canvas units")
    prng = np.random.default_rng([seed, 1426])     # its own stream, so the values above and below are unchanged
    for cell in CELLS:
        tail = f"{cell}.s17.all.test"
        ref = {"cell": cell, "seed": 17, "partition": "test", "exposure": "descriptive", "reference_for": f"rho.{tail}"}
        v, lo, hi = interval(prng.uniform(0.0, 0.3), 0.06)
        add(f"presence_reference.rho.{tail}", "presence_reference.rho", v, lo=lo, hi=hi, **ref)
        for fam in ("union", "centroid", "band"):
            v, lo, hi = interval(prng.uniform(-0.1, 0.4), 0.08)
            add(f"presence_reference.rho_family.{tail}.{fam}", "presence_reference.rho_family", v, lo=lo, hi=hi,
                feature=fam, **ref)
        if cell == "cnxt_grid":
            for t in PRIMARY_TARGETS:
                for estimand, centre in (("mae_ridge", 0.6), ("mae_reference", 0.8)):
                    v, lo, hi = interval(prng.uniform(centre - 0.1, centre + 0.1), 0.05)
                    add(f"presence_reference.{estimand}.{tail}.{t}", f"presence_reference.{estimand}", v, lo=lo,
                        hi=hi, feature=t, **ref)
    add("rho.cnxt_grid.s17.all.external_mimic", "rho", None, status="BLOCKED_DATA_ACCESS",
        reason="MIMIC moved to the follow-up paper (D55)", cell="cnxt_grid", seed=17, partition="external_mimic",
        exposure="secondary")
    add("rho.cnxt_grid.s17.all.external_rsna", "rho", None, status="NE",
        reason="fewer_than_two_estimable_families_or_targets", cell="cnxt_grid", seed=17, partition="external_rsna")
    for tier in ROUTES:
        for metric in ("coverage", "fidelity", "balanced_fidelity"):
            v, lo, hi = interval(rng.uniform(0.3, 0.95), 0.05)
            add(f"{metric}.cnxt_grid.s17.Y_pcgr_core.test.{tier}", metric, v, lo=lo, hi=hi, cell="cnxt_grid", seed=17,
                head="Y_pcgr_core", partition="test", tier=tier)
    for base in ("cart", "one_r", "majority"):
        v, lo, hi = interval(rng.uniform(0.5, 0.9), 0.05)
        add(f"fidelity.{base}.s17.Y_pcgr_core.test", "fidelity", v, lo=lo, hi=hi, cell="cnxt_grid", seed=17,
            head="Y_pcgr_core", partition="test", feature=base)

    rho1 = estimates["rho.cnxt_grid.s17.all.test"]
    h1 = _decision(rho1, H1_THRESHOLD)
    tests = {"H1": {"estimate": "rho.cnxt_grid.s17.all.test", "threshold": H1_THRESHOLD, "decision": h1},
             "H2": {"estimate": "delta_rho.cnxt_grid-cnxt_gap.s17.all.test", "threshold": H2_THRESHOLD,
                    "tested": h1 == "accepted",
                    "decision": _decision(estimates["delta_rho.cnxt_grid-cnxt_gap.s17.all.test"], H2_THRESHOLD)
                    if h1 == "accepted" else "not_tested"},
             "estimand9": {"estimate": "rho.cnxt_grid.s17.all.test", "threshold": ESTIMAND9_THRESHOLD, "family": "F6",
                           "status": "OK"}}
    from cxr_audit.semtra.production_rules import wilson_interval

    def family(ids):
        adjusted, rejected = bh_publication({"estimates": estimates}, ids)
        return {"q": BH_Q, "members": list(ids), "ne_rule": NE_RULE, "blocked_rule": BLOCKED_RULE,
                "adjusted": adjusted, "rejected": rejected}

    for fam in ("F6", "F7"):
        for eid, spec in FAMILY_SCOPE[fam].items():
            if eid not in estimates:
                v, lo, hi = interval(rng.uniform(-0.05, 0.1), 0.04)
                add(eid, spec["estimand"], v, lo=lo, hi=hi, cell=spec["cell"], seed=17, partition="test",
                    exposure="key_secondary", family=fam, p_value=round(float(rng.uniform(0.0, 0.5)), 4),
                    p_value_status="PROPOSED")
    multiplicity: dict[str, Any] = {fam: family(sorted(FAMILY_SCOPE[fam])) for fam in ("F6", "F7", "F8")}
    multiplicity.update({fam: {"status": "DEFERRED", "reason": "synthetic fixture: no producer output", "members": []}
                         for fam in DERIVED_FAMILIES})

    def stats(matched, correct):
        lb, ub = wilson_interval(correct, matched)
        return {"matched": matched, "correct": correct, "precision": round(correct / matched, 4) if matched else None,
                "wilson_lb": round(lb, 4), "wilson_ub": round(ub, 4)}

    from cxr_audit.semtra.production_rules import Predicate

    rules = [
        {"sentence": "IF opacity extent is at most 0.12 AND lower band share is 0 THEN negative", "consequent": 0,
         "consequent_label": "negative", "tier": "CERTIFIED", "ladder_level": "L1", "certified_minority": False},
        {"sentence": "IF opacity extent is above 0.12 THEN positive", "consequent": 1, "consequent_label": "positive",
         "tier": "PROVISIONAL", "ladder_level": "L3", "certified_minority": True},
        {"sentence": "OTHERWISE negative", "consequent": 0, "consequent_label": "negative", "tier": "UNCERTIFIED",
         "ladder_level": None, "certified_minority": False},
    ]
    predicates = [[Predicate("box_union_fraction", "<=", 0.12), Predicate("box_band_bottom_fraction", "<=", 0)],
                  [Predicate("box_union_fraction", ">", 0.12)], []]
    # (discovery, validation) counts consistent with each tier (E29) and minority label (E34)
    evidence = [((150, 138), (120, 114)), ((60, 50), (24, 20)), ((90, 54), (40, 22))]
    for k, (rule, preds, (disc, val)) in enumerate(zip(rules, predicates, evidence, strict=True)):
        canonical = [p.to_dict() for p in sorted(preds, key=lambda p: p.name)]      # root 0750 B-F
        rule.update({"predicates": canonical,
                     "boolean_form": " & ".join(p["name"] for p in canonical) if canonical else "TRUE",
                     "semantic_support": _synthetic_support(canonical, val[0]) if canonical else {}})
        rule.update({"position": k + 1, "is_default": k == len(rules) - 1, "certified_minority_status": "PENDING_A7",
                     "discovery": stats(*disc), "validation": stats(*val),
                     "test": {"coverage": f"coverage.cnxt_grid.s17.Y_pcgr_core.test.{ROUTES[min(k, 3)]}",
                              "fidelity": f"fidelity.cnxt_grid.s17.Y_pcgr_core.test.{ROUTES[min(k, 3)]}"}})
    unmet = "cnxt_grid.Y_pcgr_core.s17.d_model:criterion_1"
    bf_overall = "balanced_fidelity.cnxt_grid.s17.Y_pcgr_core.test.overall"
    book = {"cell": "cnxt_grid", "head": "Y_pcgr_core", "seed": 17, "kind": "d_model", "role": "primary",
            "public_file": "primary_rulebook_public", "rules": rules,
            "routes": {"test": {t: {m: f"{m}.cnxt_grid.s17.Y_pcgr_core.test.{t}"
                                    for m in ("coverage", "fidelity", "balanced_fidelity")} for t in ROUTES}},
            "adequacy": {"criterion_1": {"met": False},
                         "criterion_1_minority": {"met": True, "status": "PENDING_A7"},
                         "criterion_2": {"met": True, "estimate": bf_overall},
                         "criterion_3": {"estimate": "coverage.cnxt_grid.s17.Y_pcgr_core.test.certified"}},
            "baselines": {b: {"fidelity": f"fidelity.{b}.s17.Y_pcgr_core.test"} for b in ("cart", "one_r", "majority")},
            "counts": {"n_rules": len(rules) - 1, "n_conditions_max": 2, "tiers": {"CERTIFIED": 1, "PROVISIONAL": 1,
                                                                                    "UNCERTIFIED": 1},
                       "levels": {"L1": 1, "L3": 1}, "conflict_encounters": 0, "reason_codes": {"MATCH_NONE": 3}}}
    record = {
        "schema": SCHEMA, "synthetic": True,
        "run": {"run_id": f"synthetic-{seed}", "created_utc": "2026-10-18T00:00:00Z", "code_commit": "0" * 40,
                "image_id": "synthetic", "uv_lock_sha256": fake_hash("uv.lock"), "protocol_tag": "protocol-v4.0.0",
                "tag_commit": "0" * 40, "osf_registration_id": "synthetic",
                "markers": {m: fake_hash(m) for m in MARKERS},
                "bootstrap": {"seed": 20260906, "replicates": 2000, "confidence": 0.95, "min_valid_fraction": 0.95}},
        "estimates": estimates, "tests": tests, "multiplicity": multiplicity,
        "rulebooks": {"cnxt_grid.Y_pcgr_core.s17.d_model": book},
        "cohort_flow": [{"dataset": "padchest_gr", "partition": p, "patients": int(n * 0.9), "studies": n, "images": n,
                         "excluded": {"decode_failure": int(rng.integers(0, 5))}}
                        for p, n in (("train", 3000), ("validation_select", 230), ("validation_gate", 225),
                                     ("test", 455))],
        "components": {"mimic": {"status": "BLOCKED_DATA_ACCESS", "reason": "moved to the follow-up paper (D55)",
                                 "estimates": ["rho.cnxt_grid.s17.all.external_mimic"]},
                       "w2b": {"status": "OK", "reason": "", "estimates": []}},
        "failures": {"ineligible_features": ["box_band_count"], "ineligible_classes": [], "default_only_rulebooks": [],
                     "class_coverage_unattainable": [], "unmet_adequacy": [unmet],
                     "thresholds_within_error": []},
        "artifacts": artifacts, "post_hoc": [],
        "eligible_targets": {"source": {"stage": "S13", "artifact": "s13_gate", "pointer": "/eligible"},
                             "by_cell": {cell: list(PRIMARY_TARGETS) for cell in CELLS}},
    }
    return record
