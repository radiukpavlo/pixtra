"""Separate post-S17 pre-MIMIC RSNA conclusions record: producer and admitting reader (initial increment).

Contract: ``cxr.s17-conclusions-source-contract/1`` (Codex integrator, 2 Nov 2026), corrected under the root R1-R5
disposition of the required source review (see ``docs/protocols/S17_CONCLUSIONS_CONTRACT.md``). This module computes no
scientific metric. It takes already-computed, aggregate, parameterized results for the rows of an independently
root-bound approved scope, checks that scope against an independently bound complete expansion descriptor, checks every
typed NE against the exact truth of its source-bound case condition in its exact metric/estimand context, and writes or
admits the record ``cxr.rsna-conclusions/1``.

It is not the S19 results record (``results_record/1``), changes no ``evaluation.json`` and is not wired into S17, S18,
the CLI or any stage. The actual binding is ``None`` in this increment: every actual (non-generated) call refuses with
``UNBOUND_ACTUAL_RUNTIME`` before it opens any file. Only generated fixtures under a marked fixture root can be
admitted, and only as a ``GENERATED_ONLY`` object that is never MIMIC-ready, adopted or completed.

The 99 NE cases come from the packaged root-selected policy ``s17_conclusions_ne_cases.json``. Its organisation labels
only pick the shared predicate helper; each case is evaluated with the row's approved metric, estimand, denominator,
state and member context and with bound aggregate witness facts, and the expansion limits which case keys each metric
may use, so a label never widens a permission. Missing, held or not-run input, an absent producer, code, witness or
authority, and an unimplemented exact condition are refused and never become NE.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from statistics import NormalDist
from typing import Any

RECORD_SCHEMA = "cxr.rsna-conclusions/1"
SCOPE_SCHEMA = "cxr.rsna-approved-scope/1"
EXPANSION_SCHEMA = "cxr.rsna-scope-expansion/1"
ADOPTION_SCHEMA = "cxr.rsna-conclusions-adoption/1"
CASE_POLICY_SCHEMA = "cxr.s17-conclusions-ne-policy/1"
PARTITION = "external_rsna"
GENERATED = "GENERATED_ONLY"
RECORD_NAME = "rsna_conclusions.json"
MARKER_NAME = "GENERATED_ONLY"
MARKER_BYTES = b"cxr.rsna-conclusions generated fixture only\n"
WITNESS_DIR = "witnesses"

# Actual runtime binding of this increment (contract: actual_binding = null). Nothing can switch it on.
ACTUAL_BINDING = None

# Active basis: the accepted PI1822 D successor (catalogue 228869f2..., table bbf2a7b5..., seal 39f024e5...; root
# 1901/1924), whose parent is the corrected complete basis (seal 42c25703...). Expansion, scope and record use it.
BASIS = {
    "catalogue_sha256": "228869f259475c1fc3e317078f54ff0257417475eba12789b3649581cbfe39a8",
    "completion_table_sha256": "bbf2a7b59b987bfb364e94b93eaf20a3582185930d4803e1657b1e8305154f00",
    "seal_sha256": "39f024e5c7bcf220ef1daf1f24acf1eb936b4ca5c9dad9360a4192f2821d32a1",
}
CASE_POLICY_NAME = "s17_conclusions_ne_cases.json"
# The asset was supplied with CRLF line ends (SHA-256 0db9a35b...); the repository stores text with LF
# (.gitattributes ``eol=lf``), so the pin is taken over the LF form and CRLF is normalised before hashing.
CASE_POLICY_SUPPLIED_SHA256 = "0db9a35bbbbb4798f3347cc543e5689a2c6cc99b53da0619cbb8e5946cb39f22"
CASE_POLICY_LF_SHA256 = "55f71a1700136f6806b01783098b76c1f3ae1a1232b6611bd1a073d029baba99"
# Honest origin of the unchanged asset: it was built on the parent completion table 97daa85a... (seal 42c25703...).
# The PI1822 D table carries exactly the same 99 permitted cases (root 1901/1924), so the asset keeps this origin pin
# while the active BASIS advances; it is not a second active basis and has no fallback.
CASE_POLICY_TABLE_SHA256 = "97daa85adc31eec9df2e5498559807c6f4867ea311ab929564da0140f9ce11cd"
CASE_COUNT = 99

RECORD_FIELDS = ("schema", "partition", "source_mode", "binding", "approved_scope_ref", "catalogue_ref", "rows",
                 "aliases", "attachments", "outside_predicate", "exclusions", "failed_feature_manifest")
ROW_FIELDS = ("row_id", "catalogue_id", "component", "axes", "exposure", "metric_id", "outcome", "provenance",
              "conditions")
AXES_FIELDS = ("cell", "seed", "head", "target", "tier", "stratum")
OUTCOME_TAGS = ("RESULT", "NE")
FORBIDDEN_OUTCOME_TAGS = ("MISSING", "HELD", "NOT_RUN", "BLOCKED_AS_NE")
RESULT_FIELDS = ("tag", "value", "interval", "support", "rate", "supplement", "test")
NE_FIELDS = ("tag", "case_key", "reason_code", "witness", "facts", "descriptive_auroc")
TEST_FIELDS = ("p", "q", "decision", "inference")
INFERENCE_FIELDS = ("statistic", "null", "direction", "valid_replicates", "n_le_null", "n_ge_null")
SUPPLEMENT_FIELDS = ("method", "lower", "upper", "anchor_sample", "numerator", "denominator")
MANIFEST_FIELDS = ("row_id", "case_key", "linked_to")
SCOPE_FIELDS = ("schema", "source_mode", "partition", "catalogue_ref", "case_policy_sha256", "expansion_sha256",
                "bootstrap", "conditional_not_applicable", "rows")
SCOPE_ROW_FIELDS = ("row_id", "catalogue_id", "component", "axes", "exposure", "metric_id", "role", "value_domain",
                    "interval_required", "allowed_case_keys", "reference_free", "population", "estimand", "link")
SPEC_FIELDS = ("exposure", "role", "value_domain", "interval_required", "allowed_case_keys", "reference_free",
               "population", "estimand")
EXPANSION_FIELDS = ("schema", "source_mode", "partition", "catalogue_ref", "case_policy_sha256", "frozen_axes", "f3",
                    "conditional_not_applicable", "metrics")
FROZEN_AXES_FIELDS = ("core_head", "auxiliary_heads", "target_sets", "route_tiers", "rho_families", "rho_subsets",
                      "reason_codes")
F3_FIELDS = ("definition_sha256", "approval_sha256", "members")
MEMBER_FIELDS = ("target", "metric_id", "role", "value_domain", "null", "direction", "population", "estimand",
                 "allowed_case_keys")
METRIC_FIELDS = ("catalogue_id", "component", "metric_id", "role", "value_domain", "interval_required",
                 "reference_free", "population", "exposure", "expand", "estimand", "allowed_case_keys", "link")
EXPAND_FIELDS = ("head", "target_set", "tier", "strata")
ESTIMAND_FIELDS = ("denominator_kind", "state_kind", "normalized", "family_reduction", "paired", "rate_required",
                   "frame", "anchor_sample")
LINK_FIELDS = ("catalogue_id", "metric_id")
BINDING_FIELDS = ("protocol", "config", "registry", "crosswalk", "frozen", "bundles", "f3_family_record",
                  "witnesses")
CONTRACT_FIELDS = ("mode", "fixture_root", "scope", "expansion", "binding_sha256", "source_identity", "adoption")
SOURCE_IDENTITY_FIELDS = ("source_contract_sha256", "source_vector_sha256")
ADOPTION_FIELDS = ("schema", "source_mode", "record_sha256", "scope_sha256", "expansion_sha256", "binding_sha256",
                   "case_policy_sha256", "source_contract_sha256", "source_vector_sha256")

# Frozen uncertainty (configs/bootstrap.yaml:21-27; SPEC1570; catalogue R55).
BOOTSTRAP = {"replicates": 2000, "seed": 20260906, "confidence": 0.95, "unit": "patient", "min_valid_fraction": 0.95}
BH_Q = 0.05                                   # cxr_audit.eval.multiplicity.Q (SPEC §13.3)
H6_ALPHA = 0.05                               # two-sided level of the 95% percentile interval (SPEC §13.3, K12)
H6_RULE = {"statistic": "mae_rho", "null": 0.0, "direction": "two_sided"}   # SPEC420: lower bound of rho > 0
TOLERANCE = 1e-12
WILSON_TOLERANCE = 1e-9
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
SEEDS = (17, 23, 42, 101, 202)
PRIMARY_SEED = 17
MAIN_CELL = "cnxt_grid"
GRID_CELLS = ("cnxt_grid", "rn50_grid")
ROUTE_TIERS = ("certified", "provisional", "uncertified", "default")   # v4 first-match route partition (R27)
OVERALL = "overall"
TIER_MODES = ("none", "tiers", "tiers_and_overall")
HEAD_MODES = ("none", "core", "auxiliary")
OPACITY = "opacity_core"

# The 73 administrative labels by boundary role (reconciled catalogue b3fe5e05...). Only the result-bearing groups
# below may carry rows; the others are attachments, aliases, outside-predicate or exclusion entries, never rows.
PROFILE = {
    **dict.fromkeys(("R03", "R04", "R05", "R06", "R07", "R08", "R09", "R10", "R44", "R49"), "cohort"),
    **dict.fromkeys(("R11", "R12", "R13", "R14", "R15", "R16", "R22", "R38", "R40", "R42"), "per_feature"),
    **dict.fromkeys(("R17", "R19", "R20", "R23", "R24", "R37", "R39", "R46", "R47", "R48", "R72", "R73"), "four17"),
    **dict.fromkeys(("R25", "R26", "R27", "R29", "R33", "R41", "R43"), "core"),
    **dict.fromkeys(("R18", "R31", "R35"), "main"),
    "R34": "aux",
    "R45": "grid",
}
CONDITIONAL = ("R14", "R15", "R22", "R42", "R49")
COMMON_CONDITIONS = {"R01": "approved_scope_ref", "R02": "binding", "R54": "rows[].conditions.sharing",
                     "R55": "rows[].conditions.weighting/bootstrap", "R56": "failed_feature_manifest"}
ALIASES = {"R30": "R08"}
ATTACHMENT_GROUPS = ("R52", "R70")
OUTSIDE_PREDICATE = ("R53",)
EXCLUDED_GROUPS = ("R21", "R28", "R32", "R36", "R50", "R51", "R57", "R58", "R59", "R60", "R61", "R62", "R63", "R64",
                   "R65", "R66", "R67", "R68", "R69", "R71")
EXCLUDED_COMPONENTS = (("R35", "measured_B_oracle"),)
FORBIDDEN_COMPONENTS = ("measured_B_oracle", "presence_reference", "co_primary", "baselines",
                        "reconstructed_device_proxy")
GROUP_COMPONENTS = {"R35": ("label_companion",), "R43": ("mask_QC_enrichment", "support_devices_any")}
SPREAD_COMPONENTS = {"R17": "aggregate_mae_rho_bundle", "R19": "f3_member_statistic_bundle"}
H6 = ("R18", "h6")
F3_INFERENTIAL = ("R19", "f3_inferential")
CASE_COMPONENT = {"R43.c1": "mask_QC_enrichment", "R43.c2": "mask_QC_enrichment", "R43.c3": "support_devices_any"}
SUPPLEMENT_ROWS = (("R35", "label_companion"), ("R43", "mask_QC_enrichment"), ("R43", "support_devices_any"))
VALUE_DOMAINS = ("proportion", "auroc", "average_precision", "count", "real", "nonnegative", "correlation")
WEIGHTINGS = ("patient", "study")
SHARING = "AGGREGATE_ONLY"
LINKS = {"R72": "R14"}                       # R72 displays the shared seed-17 R14 measurement; never counted twice
LINKED_CASES = {"R14.c1": "R72.c1", "R14.c2": "R72.c2", "R14.c3": "R72.c3", "R14.c4": "R72.c4"}
RHO_FULL = ("R17", "R18", "R19")             # frozen three families / six targets; R20/R73 use their own subset
RHO_SUBSET_GROUPS = ("R20", "R73")
FRAME_GROUPS = ("R45", "R46", "R47", "R48")
FORBIDDEN_ROOT_PARTS = ("data", "artifacts", "ckpt", "archive", "sealed")

# Estimand context vocabulary (closed). Denominators are always explicit facts, never inferred from a row count.
DENOMINATOR_KINDS = ("observed_reference", "matched_target", "valid_a_n", "route_occupancy", "localization_energy",
                     "stratum", "complement", "class_support", "pairs", "cohort_class", "families_targets", "none")
OBSERVED_KINDS = ("observed_reference", "matched_target", "stratum", "complement", "class_support", "pairs",
                  "cohort_class")
ROUTE_KINDS = ("route_occupancy", "valid_a_n", "observed_reference", "matched_target")
NO_EMPTY_KINDS = ("families_targets", "none")
STATE_KINDS = ("continuous", "reconstructed_boolean_state", "raw_score", "count_ordinal", "route", "rho_reduction",
               "localization", "cohort", "accounting")
REFERENCE_KINDS = ("observed_reference", "matched_target", "stratum", "complement", "class_support", "pairs")

# Settled metric identities encoded literally from the reconciled catalogue/completion table (b3fe5e05/97daa85a).
# role -> (value domain, required estimand fields)
ROLE_RULES: dict[str, tuple[str, dict[str, Any]]] = {
    "mae": ("nonnegative", {}), "rmse": ("nonnegative", {}), "median_absolute_error": ("nonnegative", {}),
    "signed_bias": ("real", {}),
    "normalized_mae": ("nonnegative", {"normalized": True}), "normalized_rmse": ("nonnegative", {"normalized": True}),
    "pearson": ("correlation", {}), "spearman": ("correlation", {}), "lin_ccc": ("correlation", {}),
    "bland_altman_bias": ("real", {}), "bland_altman_lower_limit": ("real", {}),
    "bland_altman_upper_limit": ("real", {}),
    "brier": ("proportion", {"rate_required": False}), "prevalence": ("proportion", {"rate_required": True}),
    "auroc": ("auroc", {}), "average_precision": ("average_precision", {}),
    "coverage": ("proportion", {"rate_required": True}), "fidelity": ("proportion", {"rate_required": True}),
    "balanced_fidelity": ("proportion", {"rate_required": False}),
    "faithful_coverage": ("proportion", {"rate_required": True}),
    "conflict_encounter_rate": ("proportion", {"rate_required": True}),
    "route_count": ("count", {"rate_required": False}),
    "acc_tau_target": ("proportion", {"rate_required": True, "denominator_kind": "matched_target"}),
    "audit_tax_same_case": ("real", {"paired": True, "denominator_kind": "pairs"}),
    "audit_tax_coverage": ("proportion", {"rate_required": True}),
    "stratum_proportion": ("proportion", {"rate_required": True, "denominator_kind": "stratum"}),
    "complement_proportion": ("proportion", {"rate_required": True, "denominator_kind": "complement"}),
    "mae_rho": ("real", {"family_reduction": True, "state_kind": "rho_reduction"}),
    "rmse_rho": ("real", {"family_reduction": True, "state_kind": "rho_reduction"}),
    "gated_rho": ("real", {"family_reduction": True, "state_kind": "rho_reduction"}),
    "k49_oof_auroc": ("auroc", {"denominator_kind": "cohort_class"}),
    # C1: the rest of the settled R14/R15/R23 reconstruction outputs (SPEC1576-1579; catalogue R14/R15/R23)
    "confusion_count": ("count", {"rate_required": False}),             # per CONFUSION_CELLS at the frozen threshold
    "calibration_intercept": ("real", {}), "calibration_slope": ("real", {}),
    "ece_10_equal_mass": ("proportion", {"rate_required": False}),
    "ece_realized_bins": ("count", {"rate_required": False}),
    "count_level_mae": ("nonnegative", {"state_kind": "count_ordinal"}),
    "count_level_spearman": ("correlation", {"state_kind": "count_ordinal"}),
    # C1: R34 per-head accounting and the K40 unprojected-symbolic route sensitivity (SPEC1110, 1385-1425)
    "near_miss_count": ("count", {"rate_required": False}),
    "reason_code_count": ("count", {"rate_required": False}),          # per frozen reason code
    "unprojected_route_count": ("count", {"rate_required": False}),    # per route tier, from unprojected values
    # C1: E33 pointing and energy, centre/uniform nulls and paired differences (SPEC1577, 1678-1684)
    "map_energy": ("proportion", {"denominator_kind": "localization_energy", "state_kind": "localization",
                                  "rate_required": False}),
    "null_energy": ("proportion", {"denominator_kind": "localization_energy", "state_kind": "localization",
                                   "rate_required": False}),
    "map_pointing": ("proportion", {"denominator_kind": "observed_reference", "state_kind": "localization",
                                    "rate_required": True}),
    "null_pointing": ("proportion", {"denominator_kind": "observed_reference", "state_kind": "localization",
                                     "rate_required": True}),
    "energy_difference": ("real", {"denominator_kind": "localization_energy", "state_kind": "localization",
                                   "paired": True}),
    "pointing_difference": ("real", {"denominator_kind": "observed_reference", "state_kind": "localization",
                                     "paired": True}),
}
CONFUSION_CELLS = ("true_positive", "false_positive", "false_negative", "true_negative")
ROLE_STRATA = {"confusion_count": CONFUSION_CELLS}
# F2/K40 (SPEC1110): route accounting AND decision frames recomputed from unprojected values, a named descriptive
# sensitivity outside BH. Route counts are rows; the decision frames are bound aggregate identities (witness seam).
K40_KIND = "decision_frame_sensitivity"
K40_SENSITIVITY = "K40_unprojected_symbolic_decision_frames"
K40_ROLES = ("projected", "unprojected")
# F1a: each counted confusion matrix is joined to the frozen threshold it was computed at (catalogue R14/R23).
THRESHOLD_KIND = "frozen_threshold"
THRESHOLD_ROLES = {"R14": "frozen_calibrated", "R72": "frozen_calibrated",       # R72 shows the R14 matrix
                   "R23": "frozen_development", "R48": "frozen_development"}     # R48 shows the R23 matrix
# PI1822 D (PI FINAL 3f1ae28c; root review 1901): G1 is resolved, so no unresolved definition remains. Null pointing
# keeps only the centre null, under the existing row-major-first reading (POINTING_TIE_RULE, descriptive only: this
# reader computes no hit). Uniform-null pointing and every pointing-minus-uniform difference are excluded by that
# explicit scope decision: not NE, not held, not a missing input and not silently omitted. The exclusion identity is
# catalogue + role + stratum, never a bare stratum name: the same *_minus_uniform strata stay REQUIRED for
# energy_difference, and every centre and uniform null energy stays required.
UNRESOLVED_DEFINITIONS: dict[tuple[str, str], str] = {}
PI1822_FINAL_SHA256 = "3f1ae28cd2786b7c78498b201ecc85e3c4a81f32a5d9f2d39fb8b0ed1926a165"
POINTING_TIE_RULE = ("argmax ties take the first maximum in row-major order, zero-based: the grid_4x4 centre is (1,1) "
                     "and the full_canvas centre is (255,255); the canvas centre null is the Gaussian SD 64")
PI1822_EXCLUDED_POINTING = frozenset({
    ("R45", "pointing_difference", "exact_grid_minus_uniform"),
    ("R47", "null_pointing", "uniform_grid_4x4"), ("R47", "null_pointing", "uniform_full_canvas"),
    ("R47", "pointing_difference", "gradcam_grid_4x4_minus_uniform"),
    ("R47", "pointing_difference", "gradcam_full_canvas_minus_uniform")})
MAP_RESOLUTIONS = ("grid_4x4", "full_canvas")
NULL_MAPS = ("centre_grid_4x4", "uniform_grid_4x4", "centre_full_canvas", "uniform_full_canvas")
CENTRE_NULL_MAPS = ("centre_grid_4x4", "centre_full_canvas")
EXACT_GRID_CONTRASTS = ("exact_grid_minus_centre", "exact_grid_minus_uniform", "exact_grid_minus_gradcam_grid_4x4")
EXACT_GRID_POINTING_CONTRASTS = ("exact_grid_minus_centre", "exact_grid_minus_gradcam_grid_4x4")
GRADCAM_NULL_CONTRASTS = ("gradcam_grid_4x4_minus_centre", "gradcam_grid_4x4_minus_uniform",
                          "gradcam_full_canvas_minus_centre", "gradcam_full_canvas_minus_uniform")
GRADCAM_CENTRE_CONTRASTS = ("gradcam_grid_4x4_minus_centre", "gradcam_full_canvas_minus_centre")
# R45-R47 exact role -> exact strata (map resolution, null map or paired contrast); no other localization role.
LOCALIZATION_ROLES = {
    "R45": {"map_energy": ("grid_4x4",), "map_pointing": ("grid_4x4",),                 # grid cells, 4x4 only
            "energy_difference": EXACT_GRID_CONTRASTS, "pointing_difference": EXACT_GRID_POINTING_CONTRASTS},
    "R46": {"map_energy": MAP_RESOLUTIONS, "map_pointing": MAP_RESOLUTIONS},              # Grad-CAM, all cells
    "R47": {"null_energy": NULL_MAPS, "null_pointing": CENTRE_NULL_MAPS,
            "energy_difference": GRADCAM_NULL_CONTRASTS, "pointing_difference": GRADCAM_CENTRE_CONTRASTS},
}
EXACT_ROLES = {
    "R11": {"mae", "rmse", "median_absolute_error", "signed_bias"},
    "R12": {"normalized_mae", "normalized_rmse"},
    "R35": {"route_count", "coverage", "conflict_encounter_rate", "acc_tau_target", "audit_tax_same_case",
            "audit_tax_coverage"},
}
REQUIRED_ROLES = {
    "R13": {"pearson", "spearman", "lin_ccc", "bland_altman_bias", "bland_altman_lower_limit",
            "bland_altman_upper_limit"},
    "R14": {"brier", "auroc", "average_precision", "confusion_count", "calibration_intercept", "calibration_slope",
            "ece_10_equal_mass", "ece_realized_bins"},
    "R15": {"count_level_mae", "count_level_spearman"},
    "R17": {"mae_rho"},
    "R18": {"mae_rho"},
    "R20": {"rmse_rho"},
    "R23": {"brier", "prevalence", "auroc", "confusion_count"},
    "R24": {"prevalence", "auroc", "average_precision"},
    "R27": {"coverage", "fidelity", "balanced_fidelity", "faithful_coverage"},
    "R34": {"coverage", "fidelity", "balanced_fidelity", "faithful_coverage", "route_count",
            "conflict_encounter_rate", "near_miss_count", "reason_code_count", "unprojected_route_count"},
    "R37": {"k49_oof_auroc"},
    "R73": {"gated_rho"},
}
TIERED_ROLES = {"coverage", "fidelity", "balanced_fidelity", "faithful_coverage"}   # R27/R34 overall and per tier
# R35: role -> (tier mode or None = free, reference_free, allowed denominator kinds)
R35_SPEC = {
    "route_count": ("tiers", True, ("none", "valid_a_n")),
    "coverage": (None, True, ("valid_a_n",)),
    "conflict_encounter_rate": (None, True, ("valid_a_n",)),        # E20 (SPEC1604-1606): CE = events / full valid-A N
    "acc_tau_target": ("tiers_and_overall", False, ("matched_target",)),
    "audit_tax_same_case": ("tiers_and_overall", False, ("pairs",)),
    "audit_tax_coverage": ("tiers_and_overall", False, ("valid_a_n", "route_occupancy", "matched_target")),
}
R43_STRATA = {"mask_QC_enrichment": ("default_route", "uncertified_route", "unfaithful_decision"),
              "support_devices_any": ("support_devices_any",)}
R43_ROLES = ("stratum_proportion", "complement_proportion")
R48_POPULATION = "spec1678_seed17_complete_nonempty_box"
R48_FRAME = "original_canvas"
R48_LINKS = {"linked_r11": "R11", "linked_r22": "R22", "linked_r23": "R23"}
K49_ROLE = "k49_oof_auroc"

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:\-]{0,127}")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{0,95}")
_SHA = re.compile(r"[0-9a-f]{64}")
_REL = re.compile(r"[A-Za-z0-9_\-][A-Za-z0-9_.\-]*(?:/[A-Za-z0-9_\-][A-Za-z0-9_.\-]*)*")


class ConclusionsError(ValueError):
    """A refused build, write or admission. ``code`` names the failed check; nothing here is ever an NE outcome."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class NotAdmitted(ConclusionsError):
    """The record is valid but has no detached root adoption; it is not admitted and MIMIC may not use it."""


@dataclass(frozen=True)
class AdmittedConclusions:
    kind: str                     # always GENERATED_ONLY in this increment
    record_sha256: str
    scope_sha256: str
    adoption_sha256: str
    rows: int
    ne_rows: int
    ne_measurements: int          # NE rows counted once: a linked R72 display repeats its R14 measurement
    mimic_ready: bool = False     # never True: actual integration and gate binding are later root actions


# --------------------------------------------------------------------------------------------------- small helpers


def _fail(code: str, message: str) -> None:
    raise ConclusionsError(code, message)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, ensure_ascii=True, indent=1, allow_nan=False) + "\n").encode("ascii")


def _binding_sha256(binding: Any) -> str:
    return _sha(json.dumps(binding, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
                           allow_nan=False).encode("ascii"))


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            _fail("SCHEMA", f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _nonfinite(token: str) -> Any:
    _fail("SCHEMA", f"non-finite JSON number {token}")


def strict_json(raw: bytes, what: str) -> Any:
    """Parse UTF-8 JSON, refusing duplicate keys and NaN/Infinity."""

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as err:
        raise ConclusionsError("SCHEMA", f"{what} is not UTF-8") from err
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_nonfinite)
    except json.JSONDecodeError as err:
        raise ConclusionsError("SCHEMA", f"{what} is not JSON: {err}") from err


def _closed(obj: Any, fields: tuple[str, ...], where: str) -> Mapping[str, Any]:
    if not isinstance(obj, dict):
        _fail("SCHEMA", f"{where} must be an object")
    if set(obj) != set(fields):
        _fail("SCHEMA", f"{where} fields {sorted(obj)} != {sorted(fields)}")
    return obj


def _count(x: Any, where: str) -> int:
    if type(x) is not int or x < 0:
        _fail("SCHEMA", f"{where} must be a nonnegative integer count")
    return x


def _finite(x: Any, where: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        _fail("SCHEMA", f"{where} must be a finite number")
    return float(x)


def _token(x: Any, where: str, pattern: re.Pattern[str] = _TOKEN) -> str:
    if not isinstance(x, str) or not pattern.fullmatch(x):
        _fail("SCHEMA", f"{where} must be a short identifier token")
    return x


def _opt_token(x: Any, where: str) -> str | None:
    return None if x is None else _token(x, where)


def _sha_field(x: Any, where: str) -> str:
    if not isinstance(x, str) or not _SHA.fullmatch(x):
        _fail("SCHEMA", f"{where} must be a lowercase SHA-256")
    return x


def _flag(x: Any, where: str) -> bool:
    if type(x) is not bool:
        _fail("SCHEMA", f"{where} must be true or false")
    return x


def _tokens(x: Any, where: str, *, allow_empty: bool = False) -> list[str]:
    if not isinstance(x, list) or (not x and not allow_empty):
        _fail("SCHEMA", f"{where} must be a {'' if allow_empty else 'nonempty '}list of tokens")
    out = [_token(v, f"{where}[]") for v in x]
    if len(set(out)) != len(out):
        _fail("SCHEMA", f"{where} repeats a token")
    return out


def _pair(x: Any, where: str) -> dict[str, int]:
    _closed(x, ("rows", "patients"), where)
    rows, patients = _count(x["rows"], f"{where}.rows"), _count(x["patients"], f"{where}.patients")
    if patients > rows or (rows == 0) != (patients == 0):
        _fail("SCHEMA", f"{where}: patients must not exceed rows and are zero exactly when rows are zero")
    return {"rows": rows, "patients": patients}


def _support(x: Any, where: str) -> dict[str, dict[str, int]]:
    _closed(x, ("selected", "eligible", "observed"), where)
    s = {k: _pair(x[k], f"{where}.{k}") for k in ("selected", "eligible", "observed")}
    for unit in ("rows", "patients"):
        if not s["observed"][unit] <= s["eligible"][unit] <= s["selected"][unit]:
            _fail("SCHEMA", f"{where}: observed <= eligible <= selected fails for {unit}")
    return s


def _support_denominator(kind: str, s: Mapping[str, Mapping[str, int]]) -> int | None:
    """The denominator a kind must equal on its displayed support; None where it is bounded but not fixed."""

    if kind in OBSERVED_KINDS:
        return s["observed"]["rows"]
    if kind == "valid_a_n":
        return s["eligible"]["rows"]
    return None


# ------------------------------------------------------------------------------------------- authority and paths


def _authorize(contract: Any) -> Path:
    """Refuse actual mode before any file access; return the marked generated fixture root."""

    mode = contract.get("mode") if isinstance(contract, dict) else None
    if mode != GENERATED:                     # ACTUAL_BINDING is None: no actual mode exists in this increment
        _fail("UNBOUND_ACTUAL_RUNTIME", "actual_binding is null in this increment; only GENERATED_ONLY fixtures "
                                        "can be built, written or admitted")
    _closed(contract, CONTRACT_FIELDS, "contract")
    root_text = contract["fixture_root"]
    if not isinstance(root_text, str) or not Path(root_text).is_absolute():
        _fail("AUTHORITY", "fixture_root must be an absolute path")
    root = Path(root_text).resolve()
    if any(part.lower() in FORBIDDEN_ROOT_PARTS for part in root.parts):
        _fail("AUTHORITY", f"fixture_root {root} lies under a data/artifact/checkpoint/archive/sealed directory")
    for k in ("scope", "expansion"):
        _closed(contract[k], ("path", "sha256"), f"contract.{k}")
        _sha_field(contract[k]["sha256"], f"contract.{k}.sha256")
    _sha_field(contract["binding_sha256"], "contract.binding_sha256")
    ident = _closed(contract["source_identity"], SOURCE_IDENTITY_FIELDS, "contract.source_identity")
    for k in SOURCE_IDENTITY_FIELDS:
        _sha_field(ident[k], f"contract.source_identity.{k}")
    pins = [contract["scope"]["sha256"], contract["expansion"]["sha256"], contract["binding_sha256"],
            *(ident[k] for k in SOURCE_IDENTITY_FIELDS)]
    if len(set(pins)) != len(pins):
        _fail("AUTHORITY", "scope, expansion, binding, source contract and source vector are distinct independent "
                           "predecessors")
    if contract["adoption"] is not None:
        _closed(contract["adoption"], ("path", "sha256"), "contract.adoption")
        _sha_field(contract["adoption"]["sha256"], "contract.adoption.sha256")
        if contract["adoption"]["sha256"] in pins:
            _fail("ADOPTION", "the adoption sidecar cannot be one of its own predecessors")
    marker = root / MARKER_NAME
    if not marker.is_file() or marker.read_bytes() != MARKER_BYTES:
        _fail("AUTHORITY", f"{root} is not a marked GENERATED_ONLY fixture root")
    return root


def _inside(root: Path, rel: Any, where: str) -> Path:
    if not isinstance(rel, str) or not _REL.fullmatch(rel) or ".." in PurePosixPath(rel).parts:
        _fail("PATH_OUTSIDE_ROOT", f"{where} must be a plain relative path inside the fixture root")
    path = (root / rel).resolve()
    if not path.is_relative_to(root):
        _fail("PATH_OUTSIDE_ROOT", f"{where} resolves outside the fixture root")
    return path


def _within(root: Path, path: Any, where: str) -> Path:
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(root):
        _fail("PATH_OUTSIDE_ROOT", f"{where} {resolved} lies outside the fixture root {root}")
    return resolved


def _read_pinned(path: Path, sha256: str, what: str) -> bytes:
    if not path.is_file():
        _fail("WITNESS", f"{what} is missing")
    raw = path.read_bytes()
    if _sha(raw) != sha256:
        _fail("SEAL_MISMATCH", f"{what} SHA-256 differs from its root-bound pin")
    return raw


# ---------------------------------------------------------------------------------------------------- case policy


@lru_cache(maxsize=1)
def case_policy() -> dict[str, Mapping[str, Any]]:
    """The 99 root-selected cases keyed by case_key, after checking every pin they carry."""

    raw = Path(__file__).with_name(CASE_POLICY_NAME).read_bytes().replace(b"\r\n", b"\n")
    if _sha(raw) != CASE_POLICY_LF_SHA256:
        _fail("SEAL_MISMATCH", f"{CASE_POLICY_NAME} differs from the root-selected policy")
    doc = strict_json(raw, CASE_POLICY_NAME)
    if doc.get("schema") != CASE_POLICY_SCHEMA or doc.get("case_count") != CASE_COUNT:
        _fail("SCHEMA", "unexpected case-policy schema or count")
    if doc.get("basis_table_sha256") != CASE_POLICY_TABLE_SHA256:
        _fail("SEAL_MISMATCH", "case policy is not built on its pinned origin completion table")
    cases: dict[str, Mapping[str, Any]] = {}
    for case in doc["cases"]:
        key = case["case_key"]
        if key in cases or case["reason_code"] != key or case["condition_must_be_evaluated_true"] is not True:
            _fail("SCHEMA", f"case {key}: duplicate key, reason_code != case_key or condition not evaluated")
        if _sha(case["condition"].encode("utf-8")) != case["condition_sha256"] or \
                _sha(case["consequence_and_limits"].encode("utf-8")) != case["consequence_sha256"]:
            _fail("SEAL_MISMATCH", f"case {key}: condition or consequence text differs from its pin")
        if not key.startswith(case["catalogue_id"] + ".c") or case["catalogue_id"] not in PROFILE:
            _fail("SCHEMA", f"case {key} is not attached to a result-bearing group")
        if case["organization_label_not_permission"] not in PREDICATES:
            _fail("MISSING_IMPLEMENTATION", f"case {key}: no predicate for "
                                            f"{case['organization_label_not_permission']}")
        cases[key] = case
    if len(cases) != CASE_COUNT:
        _fail("SCHEMA", "case policy does not hold 99 cases")
    return cases


# ------------------------------------------------------------------------------------ independent expansion (R1)


def _xfail(message: str) -> None:
    _fail("EXPANSION", message)


def _estimand(x: Any, where: str) -> dict[str, Any]:
    _closed(x, ESTIMAND_FIELDS, where)
    if x["denominator_kind"] not in DENOMINATOR_KINDS:
        _xfail(f"{where}.denominator_kind must be one of {DENOMINATOR_KINDS}")
    if x["state_kind"] not in STATE_KINDS:
        _xfail(f"{where}.state_kind must be one of {STATE_KINDS}")
    for k in ("normalized", "family_reduction", "paired", "rate_required"):
        _flag(x[k], f"{where}.{k}")
    for k in ("frame", "anchor_sample"):
        _opt_token(x[k], f"{where}.{k}")
    return dict(x)


def _family_map(x: Any, where: str, *, allow_empty: bool) -> dict[str, list[str]]:
    if not isinstance(x, dict) or (not x and not allow_empty):
        _xfail(f"{where} must map frozen families to their targets")
    out = {}
    for fam, targets in x.items():
        out[_token(fam, f"{where} family")] = _tokens(targets, f"{where}.{fam}", allow_empty=allow_empty)
    return out


def _check_frozen_axes(x: Any) -> dict[str, Any]:
    _closed(x, FROZEN_AXES_FIELDS, "expansion.frozen_axes")
    core = _token(x["core_head"], "expansion.frozen_axes.core_head")
    aux = _tokens(x["auxiliary_heads"], "expansion.frozen_axes.auxiliary_heads")
    if core in aux:
        _xfail("the core head is not a frozen auxiliary head")
    sets = x["target_sets"]
    if not isinstance(sets, dict) or not sets:
        _xfail("expansion.frozen_axes.target_sets must name the frozen target sets")
    for name, targets in sets.items():
        _token(name, "target set name")
        _tokens(targets, f"expansion.frozen_axes.target_sets.{name}")
    if x["route_tiers"] != list(ROUTE_TIERS):
        _xfail(f"the frozen route tiers are exactly {ROUTE_TIERS}")
    _tokens(x["reason_codes"], "expansion.frozen_axes.reason_codes")      # frozen registry codes (SPEC1409)
    fams = _family_map(x["rho_families"], "expansion.frozen_axes.rho_families", allow_empty=False)
    all_targets = [t for targets in fams.values() for t in targets]
    if len(fams) != 3 or len(all_targets) != 6 or len(set(all_targets)) != 6:
        _xfail("rho, H6 and F3 use the frozen three-family six-target membership")
    subsets = x["rho_subsets"]
    if not isinstance(subsets, dict) or set(subsets) != set(RHO_SUBSET_GROUPS):
        _xfail("rho_subsets names exactly the R20 and R73 prescribed subsets")
    for gid in RHO_SUBSET_GROUPS:
        sub = _family_map(subsets[gid], f"expansion.frozen_axes.rho_subsets.{gid}", allow_empty=True)
        for fam, targets in sub.items():
            if fam not in fams or not set(targets) <= set(fams[fam]):
                _xfail(f"{gid} subset must lie inside the frozen rho families")
    return x


def _targets(axes: Mapping[str, Any], name: Any) -> list[str | None]:
    if name is None:
        return [None]
    if not isinstance(name, str) or name not in axes["target_sets"]:
        _xfail(f"target set {name!r} is not a frozen target set")
    return list(axes["target_sets"][name])


def _check_expand(x: Any, axes: Mapping[str, Any], where: str) -> None:
    _closed(x, EXPAND_FIELDS, where)
    if x["head"] not in HEAD_MODES or x["tier"] not in TIER_MODES:
        _xfail(f"{where}: head must be one of {HEAD_MODES} and tier one of {TIER_MODES}")
    _targets(axes, x["target_set"])
    if x["strata"] is not None:
        _tokens(x["strata"], f"{where}.strata")


def _coordinates(m: Mapping[str, Any], axes: Mapping[str, Any]) -> list[tuple[Any, Any, Any, Any]]:
    e = m["expand"]
    heads = {"none": [None], "core": [axes["core_head"]], "auxiliary": list(axes["auxiliary_heads"])}[e["head"]]
    tiers = {"none": [None], "tiers": list(ROUTE_TIERS), "tiers_and_overall": [*ROUTE_TIERS, OVERALL]}[e["tier"]]
    strata = [None] if e["strata"] is None else list(e["strata"])
    return [(h, t, ti, st) for h in heads for t in _targets(axes, e["target_set"]) for ti in tiers for st in strata]


def _cells(gid: str, comp: str) -> list[tuple[str | None, int | None]]:
    profile = PROFILE[gid]
    if profile == "per_feature" or SPREAD_COMPONENTS.get(gid) == comp:
        return [(c, s) for c in CELLS for s in SEEDS]
    if profile in ("four17", "core"):
        return [(c, PRIMARY_SEED) for c in CELLS]
    if profile in ("main", "aux"):
        return [(MAIN_CELL, PRIMARY_SEED)]
    if profile == "grid":
        return [(c, PRIMARY_SEED) for c in GRID_CELLS]
    return [(None, None)]


PERMISSIONS: dict[str, Callable[[str, str, bool, Mapping[str, Any], str], bool]] = {}


def _check_case_keys(keys: Any, gid: str, comp: str, role: str, domain: str, interval: bool,
                     est: Mapping[str, Any], where: str) -> list[str]:
    policy = case_policy()
    if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys) or len(set(keys)) != len(keys):
        _xfail(f"{where}: allowed_case_keys must be a list of distinct case keys")
    for key in keys:
        case = policy.get(key)
        if case is None or case["catalogue_id"] != gid:
            _xfail(f"{where}: case {key!r} does not belong to {gid}")
        if CASE_COMPONENT.get(key, comp) != comp:
            _xfail(f"{where}: case {key} applies only to component {CASE_COMPONENT[key]}")
        label = case["organization_label_not_permission"]
        if not PERMISSIONS[label](role, domain, interval, est, comp):
            _xfail(f"{where}: case {key} ({label}) does not apply to this metric/estimand context")
        if case["descriptive_point_permitted"] and (domain != "auroc" or role != K49_ROLE):
            _xfail(f"{where}: {key} keeps only a labelled descriptive K49 AUROC point")
    return keys


def _check_metric(m: Any, where: str, axes: Mapping[str, Any], na: Mapping[str, Any]) -> None:
    _closed(m, METRIC_FIELDS, where)
    gid = m["catalogue_id"]
    if not isinstance(gid, str) or gid not in PROFILE:
        _xfail(f"{where}: {gid!r} is not a result-bearing group (attachments, aliases, R53 and exclusions never "
               "become rows)")
    if gid == F3_INFERENTIAL[0]:
        _xfail(f"{where}: R19 rows come only from the independently approved F3 definition")
    if gid in na:
        _xfail(f"{where}: {gid} is declared not applicable")
    comp = _token(m["component"], f"{where}.component")
    if comp in FORBIDDEN_COMPONENTS or (gid in GROUP_COMPONENTS and comp not in GROUP_COMPONENTS[gid]) or \
            (comp in SPREAD_COMPONENTS.values() and SPREAD_COMPONENTS.get(gid) != comp) or \
            (comp == H6[1]) != (gid == H6[0]) or comp == F3_INFERENTIAL[1]:
        _xfail(f"{where}: component {comp!r} is forbidden for {gid}")
    _token(m["metric_id"], f"{where}.metric_id")
    role = _token(m["role"], f"{where}.role")
    domain = m["value_domain"]
    if domain not in VALUE_DOMAINS:
        _xfail(f"{where}: value_domain must be one of {VALUE_DOMAINS}")
    interval = _flag(m["interval_required"], f"{where}.interval_required")
    ref_free = _flag(m["reference_free"], f"{where}.reference_free")
    _token(m["population"], f"{where}.population")
    if m["exposure"] not in ("inferential", "descriptive", "accounting") or \
            (m["exposure"] == "inferential") != ((gid, comp) == H6):
        _xfail(f"{where}: only H6 and F3-RSNA seed-17 members are inferential")
    if SPREAD_COMPONENTS.get(gid) == comp and not interval:
        _xfail(f"{where}: per-bundle values carry their within-bundle 95% interval (SPEC1116/1570)")
    est = _estimand(m["estimand"], f"{where}.estimand")
    _check_expand(m["expand"], axes, f"{where}.expand")
    _check_role(role, domain, est, where)
    if role in ROLE_STRATA and m["expand"]["strata"] != list(ROLE_STRATA[role]):
        _xfail(f"{where}: {role} is reported for exactly {ROLE_STRATA[role]}")
    if role not in ROLE_STRATA and gid != "R48" and set(m["expand"]["strata"] or ()) & set(CONFUSION_CELLS):
        _xfail(f"{where}: confusion cells are strata of a confusion_count matrix only")
    if est["rate_required"] and domain != "proportion":
        _xfail(f"{where}: only proportions carry a numerator/denominator rate")
    if ref_free and est["denominator_kind"] in REFERENCE_KINDS:
        _xfail(f"{where}: a reference-free rate never uses a reference denominator")
    if (gid in FRAME_GROUPS) != (est["frame"] is not None):
        _xfail(f"{where}: only localization groups R45-R48 name their canvas/frame")
    if est["anchor_sample"] is not None and ((gid, comp) not in SUPPLEMENT_ROWS or not est["rate_required"]):
        _xfail(f"{where}: an independent anchor sample exists only for R35/R43 rate rows")
    _check_case_keys(m["allowed_case_keys"], gid, comp, role, domain, interval, est, where)
    link = m["link"]
    if gid in LINKS or gid == "R48":
        _closed(link, LINK_FIELDS, f"{where}.link")
        want = LINKS[gid] if gid in LINKS else R48_LINKS.get(role)
        if link["catalogue_id"] != want:
            _xfail(f"{where}: {gid} {role} links only to {want}")
        _token(link["metric_id"], f"{where}.link.metric_id")
    elif link is not None:
        _xfail(f"{where}: only R72 and R48 rows link to an existing measurement")


def _check_role(role: str, domain: str, est: Mapping[str, Any], where: str) -> None:
    rule = ROLE_RULES.get(role)
    if rule is None:
        return
    want_domain, fixed = rule
    if domain != want_domain or any(est[k] != v for k, v in fixed.items()):
        _xfail(f"{where}: role {role} is a {want_domain} with {fixed}")


def _check_f3(f3: Any, axes: Mapping[str, Any]) -> dict[tuple[Any, str], Mapping[str, Any]]:
    _closed(f3, F3_FIELDS, "expansion.f3")
    a = _sha_field(f3["definition_sha256"], "expansion.f3.definition_sha256")
    if _sha_field(f3["approval_sha256"], "expansion.f3.approval_sha256") == a:
        _xfail("the F3 definition cannot approve itself")
    members = f3["members"]
    if not isinstance(members, list) or not members:
        _xfail("the F3-RSNA family needs its inferential seed-17 members")
    out: dict[tuple[Any, str], Mapping[str, Any]] = {}
    for i, mem in enumerate(members):
        where = f"expansion.f3.members[{i}]"
        _closed(mem, MEMBER_FIELDS, where)
        target = _opt_token(mem["target"], f"{where}.target")
        metric = _token(mem["metric_id"], f"{where}.metric_id")
        role = _token(mem["role"], f"{where}.role")
        if mem["value_domain"] not in VALUE_DOMAINS:
            _xfail(f"{where}: value_domain must be one of {VALUE_DOMAINS}")
        null = _finite(mem["null"], f"{where}.null")
        if mem["direction"] != "two_sided":
            _xfail(f"{where}: F3 members mirror the two-sided internal tests (SPEC1618)")
        if mem["value_domain"] == "auroc" and null != 0.5:
            _xfail(f"{where}: the Boolean AUROC member uses null 0.5 (SPEC1620)")
        _token(mem["population"], f"{where}.population")
        est = _estimand(mem["estimand"], f"{where}.estimand")
        _check_role(role, mem["value_domain"], est, where)
        if est["frame"] is not None or est["anchor_sample"] is not None:
            _xfail(f"{where}: F3 members name no frame or anchor sample")
        _check_case_keys(mem["allowed_case_keys"], F3_INFERENTIAL[0], F3_INFERENTIAL[1], role, mem["value_domain"],
                         True, est, where)
        if (target, metric) in out:
            _xfail(f"{where}: duplicate F3 member")
        out[(target, metric)] = mem
    return out


def _one(metrics: list[Mapping[str, Any]], gid: str, metric_id: str) -> Mapping[str, Any]:
    found = [m for m in metrics if m["catalogue_id"] == gid and m["metric_id"] == metric_id]
    if len(found) != 1:
        _xfail(f"linked metric {gid}/{metric_id} must exist exactly once")
    return found[0]


def _check_groups(metrics: list[Mapping[str, Any]], axes: Mapping[str, Any], na: Mapping[str, Any]) -> None:
    by_group: dict[str, list[Mapping[str, Any]]] = {}
    for m in metrics:
        by_group.setdefault(m["catalogue_id"], []).append(m)
    for gid in PROFILE:
        if gid == F3_INFERENTIAL[0]:
            continue
        if gid in CONDITIONAL:
            if (gid in by_group) == (gid in na):
                _xfail(f"conditional group {gid} needs metrics or a not-applicable entry, not both")
        elif gid not in by_group:
            _xfail(f"required group {gid} has no expanded metric: a minimal expansion is never approved")
    roles = {gid: [m["role"] for m in ms] for gid, ms in by_group.items()}
    for gid, need in EXACT_ROLES.items():
        if gid in roles and (set(roles[gid]) != need or len(roles[gid]) != len(need)):
            _xfail(f"{gid} has exactly the settled metrics {sorted(need)}, each once")
    for gid, need in REQUIRED_ROLES.items():
        if gid in roles and not need <= set(roles[gid]):
            _xfail(f"{gid} misses settled metrics {sorted(need - set(roles[gid]))}")
    if len({m["expand"]["target_set"] for m in by_group.get("R11", [])}) > 1:
        _xfail("R11 reports every prescribed error metric for the same supported continuous targets")
    if not any(m["component"] == SPREAD_COMPONENTS["R17"] for m in by_group.get("R17", [])):
        _xfail("R17 needs its PI1035 per-bundle descriptive rows")
    h6 = [m for m in by_group.get("R18", []) if m["component"] == H6[1]]
    if len(h6) != 1 or h6[0]["role"] != H6_RULE["statistic"] or not h6[0]["interval_required"] or \
            h6[0]["expand"] != {"head": "none", "target_set": None, "tier": "none", "strata": None}:
        _xfail("exactly one H6 MAE-rho row (R18, cnxt_grid seed 17)")
    _check_r14_r72(by_group, axes)
    for m in by_group.get("R27", []) + by_group.get("R34", []):
        if m["role"] in TIERED_ROLES and m["expand"]["tier"] != "tiers_and_overall":
            _xfail(f"{m['catalogue_id']} {m['role']} is reported overall and per route tier")
        if m["role"] == "route_count" and m["expand"]["tier"] != "tiers":
            _xfail(f"{m['catalogue_id']} route counts are per route tier")
    if any(m["expand"]["head"] != "auxiliary" for m in by_group.get("R34", [])):
        _xfail("R34 expands every metric over each frozen auxiliary head")
    for m in by_group.get("R34", []):
        want = {"near_miss_count": ("none", None), "reason_code_count": ("none", axes["reason_codes"]),
                "unprojected_route_count": ("tiers", None)}.get(m["role"])
        if want is not None and (m["expand"]["tier"], m["expand"]["strata"]) != want:
            _xfail(f"R34 {m['role']}: per head{', per route tier' if want[0] == 'tiers' else ''}"
                   f"{', per frozen reason code' if want[1] else ''}")
    _check_localization(by_group)
    for m in by_group.get("R35", []):
        tier, ref_free, kinds = R35_SPEC[m["role"]]
        if (tier is not None and m["expand"]["tier"] != tier) or m["reference_free"] != ref_free or \
                m["estimand"]["denominator_kind"] not in kinds:
            _xfail(f"R35 {m['role']}: settled tier/reference/denominator requirements are not met")
    _check_r43(by_group.get("R43", []))
    _check_r48(by_group.get("R48", []), metrics, axes, na)


def _check_r14_r72(by_group: Mapping[str, list[Mapping[str, Any]]], axes: Mapping[str, Any]) -> None:
    r14 = by_group.get("R14", [])
    for role in REQUIRED_ROLES["R14"]:
        if r14 and not any(m["role"] == role and OPACITY in _targets(axes, m["expand"]["target_set"]) for m in r14):
            _xfail(f"R14 {role} includes the frozen Boolean target {OPACITY}")
    r72 = by_group.get("R72", [])
    if not REQUIRED_ROLES["R14"] <= {m["role"] for m in r72}:
        _xfail("R72 displays the opacity_core Boolean compatibility metrics")
    for m in r72:
        lm = _one(r14, "R14", m["link"]["metric_id"])
        if _targets(axes, m["expand"]["target_set"]) != [OPACITY] or OPACITY not in \
                _targets(axes, lm["expand"]["target_set"]):
            _xfail("R72 rows display only the opacity_core R14 measurement")
        if any(m[k] != lm[k] for k in ("role", "value_domain", "interval_required", "reference_free", "population",
                                       "estimand", "exposure")) or \
                any(m["expand"][k] != lm["expand"][k] for k in ("head", "tier", "strata")):
            _xfail(f"R72 {m['metric_id']} must be the same scientific measurement as its R14 source")
        mapped = sorted(LINKED_CASES[k] for k in lm["allowed_case_keys"])
        if sorted(m["allowed_case_keys"]) != mapped:
            _xfail(f"R72 {m['metric_id']}: approved cases must correspond exactly to its R14 source cases")


def _check_localization(by_group: Mapping[str, list[Mapping[str, Any]]]) -> None:
    """C1 under PI1822 D: R45-R47 report E33 energy with both nulls and its paired differences, and pointing with the
    centre null only; an excluded pointing slot refuses by its own catalogue/role/stratum identity."""

    for gid, spec in LOCALIZATION_ROLES.items():
        ms = by_group.get(gid, [])
        for m in ms:
            named = [s for s in m["expand"]["strata"] or [] if (gid, m["role"], s) in PI1822_EXCLUDED_POINTING]
            if named:
                _xfail(f"{gid} {m['role']}: {named} excluded by PI1822 D (PI FINAL {PI1822_FINAL_SHA256[:8]}); "
                       "an explicit scope decision, not NE, held or missing")
        if sorted(m["role"] for m in ms) != sorted(spec):
            _xfail(f"{gid} reports exactly {sorted(spec)}, each once (SPEC1577/1678-1684)")
        if len({m["population"] for m in ms}) != 1:
            _xfail(f"{gid}: one complete nonempty core-box population")
        for m in ms:
            if m["expand"] != {"head": "none", "target_set": None, "tier": "none", "strata": list(spec[m["role"]])}:
                _xfail(f"{gid} {m['role']}: exactly {spec[m['role']]}")


def _check_r43(r43: list[Mapping[str, Any]]) -> None:
    for comp, strata in R43_STRATA.items():
        ms = [m for m in r43 if m["component"] == comp]
        if sorted(m["role"] for m in ms) != sorted(R43_ROLES):
            _xfail(f"R43 {comp}: exactly the named-stratum and same-cohort complement proportions (no ratio)")
        if len({m["population"] for m in ms}) != 1:
            _xfail(f"R43 {comp}: stratum and complement use the same valid-A cohort")
        for m in ms:
            e = m["expand"]
            if e["strata"] != list(strata) or e["tier"] != "none" or e["target_set"] is not None or \
                    not m["interval_required"] or m["reference_free"]:
                _xfail(f"R43 {comp} {m['role']}: per named stratum {strata}, with its patient interval")


def _check_r48(r48: list[Mapping[str, Any]], metrics: list[Mapping[str, Any]], axes: Mapping[str, Any],
               na: Mapping[str, Any]) -> None:
    need = {role for role, gid in R48_LINKS.items() if gid not in na}
    if {m["role"] for m in r48} != need:
        _xfail(f"R48 links exactly the existing {sorted(need)} metrics; no new metric expansion")
    for role in sorted(need):                   # C2: a group token names the complete linked set, never one metric
        gid, ms = R48_LINKS[role], [m for m in r48 if m["role"] == role]
        source = sorted(x["metric_id"] for x in metrics if x["catalogue_id"] == gid)
        if sorted(m["link"]["metric_id"] for m in ms) != source:
            _xfail(f"R48 {role} displays every existing {gid} metric exactly once: {source}")
        subset: dict[Any, Any] = {}
        for m in ms:
            lm = _one(metrics, gid, m["link"]["metric_id"])
            if subset.setdefault(lm["expand"]["target_set"], m["expand"]["target_set"]) != m["expand"]["target_set"]:
                _xfail(f"R48 {role}: every linked {gid} metric shows the same supported target subset")
    for m in r48:
        lm = _one(metrics, m["link"]["catalogue_id"], m["link"]["metric_id"])
        if m["population"] != R48_POPULATION or m["estimand"] != {**lm["estimand"], "frame": R48_FRAME}:
            _xfail("R48 is its linked metric's own estimand on the exact SPEC1678 seed-17 complete-nonempty-box "
                   "population on the original canvas")
        if any(m[k] != lm[k] for k in ("value_domain", "interval_required", "reference_free", "exposure")) or \
                any(m["expand"][k] != lm["expand"][k] for k in ("head", "tier", "strata")) or \
                not set(_targets(axes, m["expand"]["target_set"])) <= set(_targets(axes, lm["expand"]["target_set"])):
            _xfail(f"R48 {m['metric_id']}: pointer must match the linked metric definition and target")


def check_expansion(expansion: Any) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Validate the independently bound complete expansion descriptor; return its exact expected rows."""

    _closed(expansion, EXPANSION_FIELDS, "expansion")
    if expansion["schema"] != EXPANSION_SCHEMA or expansion["source_mode"] != GENERATED or \
            expansion["partition"] != PARTITION:
        _xfail("expansion must be a GENERATED_ONLY cxr.rsna-scope-expansion/1 for external_rsna")
    if expansion["catalogue_ref"] != BASIS or expansion["case_policy_sha256"] != CASE_POLICY_LF_SHA256:
        _xfail("expansion is not bound to the selected catalogue/table/seal and case policy")
    axes = _check_frozen_axes(expansion["frozen_axes"])
    na = expansion["conditional_not_applicable"]
    if not isinstance(na, dict) or any(k not in CONDITIONAL for k in na):
        _xfail("only conditional groups R14/R15/R22/R42/R49 may be declared not applicable")
    for k, v in na.items():
        _token(v, f"conditional_not_applicable.{k}")
    metrics = expansion["metrics"]
    if not isinstance(metrics, list) or not metrics:
        _xfail("an empty expansion can never be approved")
    for i, m in enumerate(metrics):
        _check_metric(m, f"expansion.metrics[{i}]", axes, na)
    ids = [(m["catalogue_id"], m["metric_id"]) for m in metrics]
    if len(set(ids)) != len(ids):
        _xfail("each metric identity appears once per group")
    _check_f3(expansion["f3"], axes)
    _check_groups(metrics, axes, na)
    return _expected(expansion)


def _expected(expansion: Mapping[str, Any]) -> dict[tuple[Any, ...], dict[str, Any]]:
    axes, metrics = expansion["frozen_axes"], expansion["metrics"]
    out: dict[tuple[Any, ...], dict[str, Any]] = {}

    def add(key: tuple[Any, ...], spec: dict[str, Any]) -> None:
        if key in out:
            _xfail(f"two metrics expand to the same coordinate {key}")
        out[key] = spec

    for m in metrics:
        gid, comp, link = m["catalogue_id"], m["component"], m["link"]
        lm = _one(metrics, link["catalogue_id"], link["metric_id"]) if link is not None else None
        for cell, seed in _cells(gid, comp):
            for head, target, tier, stratum in _coordinates(m, axes):
                lk = None if lm is None else (lm["catalogue_id"], lm["component"], lm["metric_id"], head, target,
                                              tier, stratum, cell, PRIMARY_SEED)
                add((gid, comp, m["metric_id"], head, target, tier, stratum, cell, seed),
                    {**{k: m[k] for k in SPEC_FIELDS}, "link_key": lk})
    for mem in expansion["f3"]["members"]:
        for comp in (F3_INFERENTIAL[1], SPREAD_COMPONENTS["R19"]):
            for cell, seed in _cells("R19", comp):
                add(("R19", comp, mem["metric_id"], None, mem["target"], None, None, cell, seed),
                    {"exposure": "inferential" if comp == F3_INFERENTIAL[1] else "descriptive", "role": mem["role"],
                     "value_domain": mem["value_domain"], "interval_required": True,
                     "allowed_case_keys": mem["allowed_case_keys"], "reference_free": False,
                     "population": mem["population"], "estimand": mem["estimand"], "link_key": None})
    for key, spec in out.items():
        if spec["link_key"] is not None and spec["link_key"] not in out:
            _xfail(f"{key}: its linked seed-17 measurement {spec['link_key']} is not expanded")
    return out


def _load_expansion(root: Path, contract: Mapping[str, Any]) -> tuple[dict[str, Any], dict[tuple[Any, ...], Any]]:
    pin = contract["expansion"]["sha256"]
    raw = _read_pinned(_inside(root, contract["expansion"]["path"], "contract.expansion.path"), pin,
                       "expansion descriptor")
    expansion = strict_json(raw, "expansion descriptor")
    return expansion, check_expansion(expansion)


# ------------------------------------------------------------------------------------------------ approved scope


def _axes(x: Any, where: str) -> dict[str, Any]:
    _closed(x, AXES_FIELDS, where)
    out: dict[str, Any] = {}
    for k in AXES_FIELDS:
        v = x[k]
        if k == "seed":
            if v is not None and (type(v) is not int or v not in SEEDS):
                _fail("AXES", f"{where}.seed must be null or one of {SEEDS}")
        elif v is not None:
            _token(v, f"{where}.{k}")
        out[k] = v
    return out


def check_scope(scope: Any, expansion: Mapping[str, Any], expansion_sha256: str,
                want: Mapping[tuple[Any, ...], Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """Validate an approved scope against the exact complete expansion; return its rows keyed by row_id."""

    _closed(scope, SCOPE_FIELDS, "scope")
    if scope["schema"] != SCOPE_SCHEMA or scope["source_mode"] != GENERATED or scope["partition"] != PARTITION:
        _fail("SCOPE", "scope must be a GENERATED_ONLY cxr.rsna-approved-scope/1 for external_rsna")
    if scope["catalogue_ref"] != BASIS or scope["case_policy_sha256"] != CASE_POLICY_LF_SHA256:
        _fail("SCOPE", "scope is not bound to the selected catalogue/table/seal and case policy")
    if scope["expansion_sha256"] != expansion_sha256:
        _fail("SCOPE", "scope is not built on the independently bound expansion descriptor")
    if scope["bootstrap"] != BOOTSTRAP:
        _fail("SCOPE", "scope bootstrap differs from the frozen uncertainty settings")
    if scope["conditional_not_applicable"] != expansion["conditional_not_applicable"]:
        _fail("SCOPE", "scope and expansion disagree on the not-applicable conditional groups")
    if not isinstance(scope["rows"], list) or not scope["rows"]:
        _fail("SCOPE", "an empty scope can never be approved")
    rows: dict[str, Mapping[str, Any]] = {}
    by_key: dict[tuple[Any, ...], str] = {}
    for i, srow in enumerate(scope["rows"]):
        where = f"scope.rows[{i}]"
        _closed(srow, SCOPE_ROW_FIELDS, where)
        rid = _token(srow["row_id"], f"{where}.row_id")
        if rid in rows:
            _fail("SCOPE", f"duplicate scope row {rid}")
        gid = srow["catalogue_id"]
        if not isinstance(gid, str) or gid not in PROFILE:
            _fail("SCOPE", f"{where}: {gid!r} is not a result-bearing group (attachments, aliases, R53 and "
                           "exclusions never become rows)")
        a = _axes(srow["axes"], f"{where}.axes")
        key = (gid, _token(srow["component"], f"{where}.component"), _token(srow["metric_id"], f"{where}.metric_id"),
               a["head"], a["target"], a["tier"], a["stratum"], a["cell"], a["seed"])
        spec = want.get(key)
        if spec is None:
            _fail("SCOPE", f"{where}: {key} is not a coordinate of the complete approved expansion")
        if key in by_key:
            _fail("SCOPE", f"{where}: duplicate expanded coordinate {key}")
        keys = srow["allowed_case_keys"]
        if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys) or \
                sorted(keys) != sorted(spec["allowed_case_keys"]):
            _fail("SCOPE", f"{where}: allowed case keys differ from the approved expansion")
        for k in SPEC_FIELDS:
            if k != "allowed_case_keys" and srow[k] != spec[k]:
                _fail("SCOPE", f"{where}.{k} differs from the approved expansion")
        by_key[key] = rid
        rows[rid] = srow
    missing = [k for k in want if k not in by_key]
    if missing:
        _fail("SCOPE", f"{len(missing)} expanded rows are missing (e.g. {missing[0]}): a partial scope is never "
                       "approved")
    for key, rid in by_key.items():
        lk = want[key]["link_key"]
        link = rows[rid]["link"]
        if (link is None) != (lk is None) or (lk is not None and link != by_key[lk]):
            _fail("SCOPE", f"scope row {rid}: link must name its exact linked seed-17 measurement row")
    return rows


def _load_scope(root: Path, contract: Mapping[str, Any]
                ) -> tuple[dict[str, Any], str, dict[str, Mapping[str, Any]], dict[str, Any]]:
    expansion, want = _load_expansion(root, contract)
    pin = contract["scope"]["sha256"]
    raw = _read_pinned(_inside(root, contract["scope"]["path"], "contract.scope.path"), pin, "approved scope")
    scope = strict_json(raw, "approved scope")
    return scope, pin, check_scope(scope, expansion, contract["expansion"]["sha256"], want), expansion


# ------------------------------------------------------------------------------------------------------ binding


def _identity(x: Any, where: str) -> None:
    _closed(x, ("id", "sha256"), where)
    _token(x["id"], f"{where}.id")
    _sha_field(x["sha256"], f"{where}.sha256")


def check_binding(binding: Any, contract: Mapping[str, Any], scope_sha256: str, expansion: Mapping[str, Any]) -> None:
    _closed(binding, BINDING_FIELDS, "binding")
    for k in ("protocol", "config", "registry", "crosswalk", "frozen"):
        _identity(binding[k], f"binding.{k}")
    bundles = binding["bundles"]
    if not isinstance(bundles, list):
        _fail("BINDING", "binding.bundles must list the frozen bundles")
    seen = set()
    for i, b in enumerate(bundles):
        _closed(b, ("cell", "seed", "sha256"), f"binding.bundles[{i}]")
        _sha_field(b["sha256"], f"binding.bundles[{i}].sha256")
        seen.add((b["cell"], b["seed"]))
    if seen != {(c, s) for c in CELLS for s in SEEDS} or len(bundles) != len(seen):
        _fail("BINDING", "binding.bundles must name each of the 20 frozen bundles once (absent bundles are missing, "
                         "never NE)")
    f3 = binding["f3_family_record"]
    if f3 is None:
        _fail("BINDING", "the independently approved F3 family-definition/D-F12 record is absent")
    _closed(f3, ("id", "sha256", "approval_sha256"), "binding.f3_family_record")
    _token(f3["id"], "binding.f3_family_record.id")
    _sha_field(f3["sha256"], "binding.f3_family_record.sha256")
    _sha_field(f3["approval_sha256"], "binding.f3_family_record.approval_sha256")
    if f3["approval_sha256"] in (f3["sha256"], scope_sha256):
        _fail("BINDING", "the F3 family record cannot approve itself or be approved by the checked scope")
    if (f3["sha256"], f3["approval_sha256"]) != (expansion["f3"]["definition_sha256"],
                                                expansion["f3"]["approval_sha256"]):
        _fail("BINDING", "the expanded F3 membership is not the bound approved F3 definition")
    witnesses = binding["witnesses"]
    if not isinstance(witnesses, dict):
        _fail("BINDING", "binding.witnesses must map witness ids to SHA-256 pins")
    for wid, pin in witnesses.items():
        _token(wid, "binding.witnesses id", _ID)
        _sha_field(pin, f"binding.witnesses.{wid}")
    if _binding_sha256(binding) != contract["binding_sha256"]:
        _fail("BINDING", "binding differs from the root-bound binding of the contract")


@dataclass(frozen=True)
class _Ctx:
    root: Path
    binding: Mapping[str, Any]
    axes: Mapping[str, Any]
    members: Mapping[tuple[Any, str], Mapping[str, Any]]
    bundles: Mapping[tuple[Any, Any], str]


def _make_ctx(root: Path, binding: Mapping[str, Any], expansion: Mapping[str, Any]) -> _Ctx:
    members = {(m["target"], m["metric_id"]): m for m in expansion["f3"]["members"]}
    bundles = {(b["cell"], b["seed"]): b["sha256"] for b in binding["bundles"]}
    return _Ctx(root, binding, expansion["frozen_axes"], members, bundles)


def _row_context(srow: Mapping[str, Any], ctx: _Ctx) -> dict[str, Any]:
    """The frozen row context every NE fact set and context witness must name exactly."""

    a = srow["axes"]
    return {"catalogue_id": srow["catalogue_id"], "cell": a["cell"], "seed": a["seed"], "head": a["head"],
            "target": a["target"], "population": srow["population"],
            "bundle_sha256": ctx.bundles.get((a["cell"], a["seed"]))}


def _witness(ctx: _Ctx, wid: Any, kind: str) -> Mapping[str, Any]:
    if wid is None:
        _fail("WITNESS", f"no {kind} witness is given; a missing witness, input or authority is never NE")
    _token(wid, "witness id", _ID)
    pin = ctx.binding["witnesses"].get(wid)
    if pin is None:
        _fail("WITNESS", f"witness {wid!r} is not bound; a missing witness is never NE")
    raw = _read_pinned(_inside(ctx.root, f"{WITNESS_DIR}/{wid}.json", "witness"), pin, f"witness {wid}")
    doc = strict_json(raw, f"witness {wid}")
    if not isinstance(doc, dict) or doc.get("kind") != kind:
        _fail("WITNESS", f"witness {wid} is not a {kind} witness")
    return doc


def _context_witness(ctx: _Ctx, wid: Any, kind: str, fields: tuple[str, ...],
                     srow: Mapping[str, Any]) -> Mapping[str, Any]:
    doc = _witness(ctx, wid, kind)
    _closed(doc, ("kind", "context", *fields), f"witness {wid}")
    if doc["context"] != _row_context(srow, ctx):
        _fail("WITNESS", f"witness {wid} belongs to another frozen feature/bundle/cohort context")
    return doc


# ---------------------------------------------------------------------------------------- NE case predicates (R2)


EMPTY = "ESTIMAND_EMPTY_DENOMINATOR_OR_UNSUPPORTED_REFERENCE"
BOOT = "INTERVAL_OR_QUANTITY_NE_BOOTSTRAP_VALID_LT_95"
ONE_CLASS = "ONE_OBSERVED_CLASS"
K38 = "K38_CALIBRATOR_SLOPE_ZERO"
TRAIN_SD = "TRAIN_SD_ZERO"
RHO_LT2 = "RHO_FAMILIES_OR_TARGETS_LT_2"
ROUTE = "ROUTE_OR_RATE_DENOMINATOR_EMPTY"
BF = "BF_CONSEQUENT_CLASS_ABSENT"
PAIRED = "PAIRED_NO_ELIGIBLE_PAIRS"
K49 = "K49_COHORT_CLASS_EMPTY"
DEVICE = "DEVICE_REFERENCE_UNSUPPORTED_WITNESSED"

# Which metric/estimand context each case family can apply to (checked on the expansion before any result).
PERMISSIONS.update({
    EMPTY: lambda role, domain, interval, est, comp: est["denominator_kind"] not in NO_EMPTY_KINDS,
    BOOT: lambda role, domain, interval, est, comp: interval,
    ONE_CLASS: lambda role, domain, interval, est, comp: domain in ("auroc", "average_precision"),
    K38: lambda role, domain, interval, est, comp: est["state_kind"] == "reconstructed_boolean_state",
    TRAIN_SD: lambda role, domain, interval, est, comp: est["normalized"],
    RHO_LT2: lambda role, domain, interval, est, comp: est["family_reduction"] and domain != "auroc",   # R19.c2
    ROUTE: lambda role, domain, interval, est, comp: est["denominator_kind"] in ROUTE_KINDS and est["rate_required"],
    BF: lambda role, domain, interval, est, comp: role == "balanced_fidelity",
    PAIRED: lambda role, domain, interval, est, comp: est["paired"],
    K49: lambda role, domain, interval, est, comp: role == K49_ROLE,
    DEVICE: lambda role, domain, interval, est, comp: comp == "support_devices_any",
})


def _inconsistent(message: str) -> None:
    _fail("INCONSISTENT", message)


def _inventory(ctx: _Ctx, wid: Any, srow: Mapping[str, Any]) -> int:
    doc = _context_witness(ctx, wid, "reference_inventory", ("source_kind", "supported_reference_rows"), srow)
    if doc["source_kind"] != "reference":
        _fail("WITNESS", f"witness {wid} is not the authorized reference-only inventory")
    return _count(doc["supported_reference_rows"], f"witness {wid}.supported_reference_rows")


def _p_empty(f: Mapping[str, Any], srow: Mapping[str, Any], ctx: _Ctx) -> bool:
    _closed(f, ("context", "support", "denominator", "reference_supported", "reference_inventory_witness",
                "map_energy_witness"), "facts")
    s = _support(f["support"], "facts.support")
    kind = srow["estimand"]["denominator_kind"]
    den = _closed(f["denominator"], ("kind", "value"), "facts.denominator")
    if den["kind"] != kind:
        _fail("NE_CASE_NOT_ALLOWED", f"denominator {den['kind']!r} is not the row's approved {kind} denominator")
    supported = _flag(f["reference_supported"], "facts.reference_supported")
    if kind == "localization_energy":                 # E33: sum(M+) over a nonempty complete localization support
        value = _finite(den["value"], "facts.denominator.value")
        if value < 0 or not supported or f["reference_inventory_witness"] is not None:
            _fail("SCHEMA", "a map-energy denominator is a nonnegative sum on supported localization rows")
        if s["observed"]["rows"] == 0:
            _fail("NE_CONDITION_FALSE", "the zero map-energy case needs a nonempty complete localization support")
        doc = _context_witness(ctx, f["map_energy_witness"], "map_energy", ("observed_rows", "sum_m_plus"), srow)
        if _count(doc["observed_rows"], "map_energy.observed_rows") != s["observed"]["rows"] or \
                _finite(doc["sum_m_plus"], "map_energy.sum_m_plus") != value:
            _fail("WITNESS", "the map-energy witness does not authenticate this support and sum(M+)")
        return value == 0.0
    if f["map_energy_witness"] is not None:
        _fail("SCHEMA", "only a map-energy denominator carries a map-energy witness")
    value = _count(den["value"], "facts.denominator.value")
    want = _support_denominator(kind, s)
    if (want is not None and value != want) or value > s["eligible"]["rows"]:
        _inconsistent(f"the {kind} denominator {value} contradicts the displayed support")
    if supported:
        if f["reference_inventory_witness"] is not None:
            _fail("SCHEMA", "a supported reference carries no unsupported-reference witness")
        return value == 0
    if srow["reference_free"]:
        _fail("NE_CASE_NOT_ALLOWED", "an unsupported reference cannot make a defined reference-free rate NE")
    if kind not in REFERENCE_KINDS:
        _fail("NE_CASE_NOT_ALLOWED", f"a {kind} denominator does not depend on a source reference")
    if s["observed"]["rows"] != 0 or value != 0:
        _fail("NE_CONDITION_FALSE", "observed reference rows contradict an unsupported reference")
    if _inventory(ctx, f["reference_inventory_witness"], srow) != 0:
        _fail("NE_CONDITION_FALSE", "the reference inventory shows supported reference rows")
    return True


def _p_boot(f: Mapping[str, Any], srow: Mapping[str, Any], ctx: _Ctx) -> bool:
    _closed(f, ("context", "statistic", "replicates", "seed", "confidence", "unit", "valid", "support"), "facts")
    if f["statistic"] != srow["metric_id"]:
        _inconsistent("bootstrap facts name another statistic")
    if (f["replicates"], f["seed"], f["confidence"], f["unit"]) != \
            (BOOTSTRAP["replicates"], BOOTSTRAP["seed"], BOOTSTRAP["confidence"], BOOTSTRAP["unit"]) or \
            type(f["replicates"]) is not int or type(f["seed"]) is not int:
        _fail("BOOTSTRAP", "replicate count/seed/confidence/unit differ from the prescribed bootstrap")
    valid = _count(f["valid"], "facts.valid")
    if valid > f["replicates"]:
        _fail("BOOTSTRAP", "more valid replicates than drawn")
    _support(f["support"], "facts.support")
    return valid * 20 < f["replicates"] * 19            # fewer than 95% valid


def _p_one_class(f: Mapping[str, Any], srow: Mapping[str, Any], ctx: _Ctx) -> bool:
    _closed(f, ("context", "support", "positive", "negative", "masked_rows"), "facts")
    s = _support(f["support"], "facts.support")
    pos, neg = _pair(f["positive"], "facts.positive"), _pair(f["negative"], "facts.negative")
    masked = _count(f["masked_rows"], "facts.masked_rows")
    if pos["rows"] + neg["rows"] != s["observed"]["rows"] or s["observed"]["rows"] + masked > s["eligible"]["rows"]:
        _inconsistent("class totals and masked rows contradict the displayed support")
    return pos["rows"] == 0 or neg["rows"] == 0


def _p_k38(f: Mapping[str, Any], srow: Mapping[str, Any], ctx: _Ctx) -> bool:
    _closed(f, ("context", "calibrator_witness", "slope"), "facts")
    if srow["estimand"]["state_kind"] != "reconstructed_boolean_state":
        _fail("NE_CASE_NOT_ALLOWED", "K38 applies only to reconstructed Boolean state metrics, never raw scores")
    slope = _finite(f["slope"], "facts.slope")
    doc = _context_witness(ctx, f["calibrator_witness"], "frozen_calibrator", ("feature_state", "slope"), srow)
    if doc["feature_state"] != "reconstructed_boolean" or _finite(doc["slope"], "calibrator slope") != slope:
        _fail("WITNESS", "calibrator witness does not authenticate this bundle feature's recorded slope")
    return slope == 0.0


def _p_train_sd(f: Mapping[str, Any], srow: Mapping[str, Any], ctx: _Ctx) -> bool:
    _closed(f, ("context", "train_n", "train_sd"), "facts")
    if not srow["estimand"]["normalized"] or srow["axes"]["target"] is None and srow["estimand"]["state_kind"] != \
            "rho_reduction":
        _fail("NE_CASE_NOT_ALLOWED", "training-SD facts apply to a normalized target error")
    if _count(f["train_n"], "facts.train_n") < 1:
        _fail("NE_CONDITION_FALSE", "no frozen training moments: a missing input, never NE")
    sd = _finite(f["train_sd"], "facts.train_sd")
    if sd < 0:
        _fail("SCHEMA", "a standard deviation is nonnegative")
    return sd == 0.0


def _p_rho(f: Mapping[str, Any], srow: Mapping[str, Any], ctx: _Ctx) -> bool:
    _closed(f, ("context", "eligible", "estimable", "inventory_witness"), "facts")
    if not srow["estimand"]["family_reduction"] or srow["value_domain"] == "auroc":
        _fail("NE_CASE_NOT_ALLOWED", "fewer-than-two families/targets applies only to a family-reduction statistic, "
                                     "never to an AUROC member")
    gid = srow["catalogue_id"]
    frozen = ctx.axes["rho_families"] if gid in RHO_FULL else ctx.axes["rho_subsets"][gid]
    eligible = _family_map(f["eligible"], "facts.eligible", allow_empty=True)
    estimable = _family_map(f["estimable"], "facts.estimable", allow_empty=True)
    if eligible != frozen:
        _inconsistent(f"{gid} eligible families/targets are not its frozen membership or prescribed subset")
    for fam, targets in estimable.items():
        if fam not in eligible or not set(targets) <= set(eligible[fam]):
            _inconsistent("estimable families/targets exceed the frozen eligible ones")
    doc = _context_witness(ctx, f["inventory_witness"], "rho_inventory", ("eligible", "estimable"), srow)
    if doc["eligible"] != f["eligible"] or doc["estimable"] != f["estimable"]:
        _fail("WITNESS", "the rho inventory witness does not authenticate these families/targets")
    families = sum(1 for targets in estimable.values() if targets)
    targets = sum(len(t) for t in estimable.values())
    return families < 2 or targets < 2


def _p_route(f: Mapping[str, Any], srow: Mapping[str, Any], ctx: _Ctx) -> bool:
    _closed(f, ("context", "denominator_kind", "numerator", "denominator", "valid_a_n"), "facts")
    kind = srow["estimand"]["denominator_kind"]
    if f["denominator_kind"] != kind:
        _fail("NE_CASE_NOT_ALLOWED", f"rate denominator {f['denominator_kind']!r} is not the row's {kind}")
    num, den = _count(f["numerator"], "facts.numerator"), _count(f["denominator"], "facts.denominator")
    n = _count(f["valid_a_n"], "facts.valid_a_n")
    if num > den or den > n or (kind == "valid_a_n" and den != n):
        _inconsistent("numerator <= denominator <= valid-A N fails, or coverage does not use the full valid-A N")
    return den == 0             # an empty route with valid-A N > 0 gives coverage 0, a RESULT, not NE


def _p_bf(f: Mapping[str, Any], srow: Mapping[str, Any], ctx: _Ctx) -> bool:
    _closed(f, ("context", "level", "route", "positive", "negative", "support"), "facts")
    tier = srow["axes"]["tier"]
    level, route = ("overall", None) if tier in (None, OVERALL) else ("route", tier)
    if (f["level"], f["route"]) != (level, route):
        _inconsistent("BF facts name another level or route than this row")
    s = _support(f["support"], "facts.support")
    pos, neg = _count(f["positive"], "facts.positive"), _count(f["negative"], "facts.negative")
    if pos + neg != s["observed"]["rows"]:
        _inconsistent("consequent class counts contradict the displayed support")
    return pos == 0 or neg == 0


def _p_paired(f: Mapping[str, Any], srow: Mapping[str, Any], ctx: _Ctx) -> bool:
    _closed(f, ("context", "eligible_pairs", "rule_side_observed", "base_side_observed", "support"), "facts")
    s = _support(f["support"], "facts.support")
    pairs = _count(f["eligible_pairs"], "facts.eligible_pairs")
    rule = _count(f["rule_side_observed"], "facts.rule_side_observed")
    base = _count(f["base_side_observed"], "facts.base_side_observed")
    if pairs != s["observed"]["rows"] or pairs > min(rule, base) or max(rule, base) > s["eligible"]["rows"]:
        _inconsistent("pair and side counts contradict the same-case support")
    return pairs == 0


def _p_k49(f: Mapping[str, Any], srow: Mapping[str, Any], ctx: _Ctx) -> bool:
    _closed(f, ("context", "internal_patients", "external_patients", "folds", "support"), "facts")
    if f["folds"] != 5 or type(f["folds"]) is not int:
        _fail("SCHEMA", "K49 uses its five fixed patient folds")
    s = _support(f["support"], "facts.support")
    internal = _count(f["internal_patients"], "facts.internal_patients")
    external = _count(f["external_patients"], "facts.external_patients")
    if internal + external != s["observed"]["patients"]:
        _inconsistent("cohort-class patient counts contradict the displayed support")
    return internal == 0 or external == 0


def _p_device(f: Mapping[str, Any], srow: Mapping[str, Any], ctx: _Ctx) -> bool:
    _closed(f, ("context", "support", "reference_inventory_witness", "source_kind", "supported_reference_rows"),
            "facts")
    if f["source_kind"] != "reference":
        _fail("NE_CASE_NOT_ALLOWED", "device NE needs the reference-only source; predictions or reconstructed proxies "
                                     "never qualify")
    s = _support(f["support"], "facts.support")
    rows = _count(f["supported_reference_rows"], "facts.supported_reference_rows")
    if _inventory(ctx, f["reference_inventory_witness"], srow) != rows:
        _fail("WITNESS", "the reference inventory witness does not authenticate these supported rows")
    return rows == 0 and s["observed"]["rows"] == 0


PREDICATES: dict[str, Callable[[Mapping[str, Any], Mapping[str, Any], _Ctx], bool]] = {
    EMPTY: _p_empty, BOOT: _p_boot, ONE_CLASS: _p_one_class, K38: _p_k38, TRAIN_SD: _p_train_sd, RHO_LT2: _p_rho,
    ROUTE: _p_route, BF: _p_bf, PAIRED: _p_paired, K49: _p_k49, DEVICE: _p_device,
}


# ------------------------------------------------------------------------------------------------ outcomes (R4)


def _in_domain(x: float, domain: str) -> bool:
    if domain in ("proportion", "auroc", "average_precision"):
        return 0.0 <= x <= 1.0
    if domain == "correlation":
        return -1.0 <= x <= 1.0
    if domain == "nonnegative":
        return x >= 0.0
    return True


def _wilson_edge(k: int, n: int) -> tuple[float, float]:
    """The 95% Wilson interval at zero or all events (closed form)."""

    z2 = NormalDist().inv_cdf(0.5 + BOOTSTRAP["confidence"] / 2) ** 2
    return (0.0, z2 / (n + z2)) if k == 0 else (n / (n + z2), 1.0)


def _check_rate(o: Mapping[str, Any], srow: Mapping[str, Any], s: Mapping[str, Mapping[str, int]], value: float,
                where: str) -> Mapping[str, int] | None:
    est, rate = srow["estimand"], o["rate"]
    if not est["rate_required"]:
        if rate is not None:
            _fail("OUTCOME", f"{where}: this row prescribes no numerator/denominator rate")
        return None
    if rate is None:
        _fail("OUTCOME", f"{where}: a proportion displays its numerator and denominator")
    _closed(rate, ("numerator", "denominator"), f"{where}.rate")
    num, den = _count(rate["numerator"], f"{where}.rate.numerator"), _count(rate["denominator"],
                                                                             f"{where}.rate.denominator")
    if num > den or den == 0:
        _fail("OUTCOME", f"{where}: an empty rate denominator is NE, not a RESULT")
    want = _support_denominator(est["denominator_kind"], s)
    if (want is not None and den != want) or den > s["eligible"]["rows"]:
        _inconsistent(f"{where}: rate denominator {den} contradicts the {est['denominator_kind']} support")
    if abs(value - num / den) > TOLERANCE:
        _inconsistent(f"{where}: proportion {value} is not its numerator/denominator {num}/{den}")
    return rate


def _check_supplement(o: Mapping[str, Any], srow: Mapping[str, Any], rate: Mapping[str, int] | None,
                      iv: Any, where: str) -> None:
    sup = o["supplement"]
    if sup is None:
        return
    _closed(sup, SUPPLEMENT_FIELDS, f"{where}.supplement")
    anchor = srow["estimand"]["anchor_sample"]
    if (srow["catalogue_id"], srow["component"]) not in SUPPLEMENT_ROWS or sup["method"] != "wilson" or \
            rate is None or iv is None or anchor is None:
        _fail("OUTCOME", f"{where}: a Wilson supplement only accompanies the patient interval of an R35/R43 rate")
    if sup["anchor_sample"] != anchor or (sup["numerator"], sup["denominator"]) != \
            (rate["numerator"], rate["denominator"]):
        _inconsistent(f"{where}: the Wilson supplement belongs to another independent anchor sample")
    if rate["numerator"] not in (0, rate["denominator"]):
        _fail("OUTCOME", f"{where}: a Wilson supplement is used only at zero or all events")
    lo, hi = _finite(sup["lower"], f"{where}.supplement.lower"), _finite(sup["upper"], f"{where}.supplement.upper")
    want = _wilson_edge(rate["numerator"], rate["denominator"])
    if abs(lo - want[0]) > WILSON_TOLERANCE or abs(hi - want[1]) > WILSON_TOLERANCE:
        _inconsistent(f"{where}: Wilson bounds are not those of {rate['numerator']}/{rate['denominator']}")


def _check_test(o: Mapping[str, Any], srow: Mapping[str, Any], iv: Any, ctx: _Ctx, where: str) -> None:
    test = o["test"]
    if srow["exposure"] != "inferential":
        if test is not None:
            _fail("K13", f"{where}: a descriptive or accounting row carries no p, q, BH or test decision")
        return
    _closed(test, TEST_FIELDS, f"{where}.test")
    p = _finite(test["p"], f"{where}.test.p")
    if not 0.0 <= p <= 1.0 or test["decision"] not in ("reject", "not_reject"):
        _fail("OUTCOME", f"{where}: test p in [0, 1] with a reject/not_reject decision")
    h6 = (srow["catalogue_id"], srow["component"]) == H6
    if h6:
        rule = H6_RULE
    else:
        mem = ctx.members[(srow["axes"]["target"], srow["metric_id"])]
        rule = {"statistic": mem["metric_id"], "null": mem["null"], "direction": mem["direction"]}
    inf = _closed(test["inference"], INFERENCE_FIELDS, f"{where}.test.inference")
    if (inf["statistic"], inf["direction"]) != (rule["statistic"], rule["direction"]) or \
            _finite(inf["null"], f"{where}.test.inference.null") != rule["null"]:
        _inconsistent(f"{where}: statistic/null/direction drift from the prescribed test")
    valid = _count(inf["valid_replicates"], f"{where}.test.inference.valid_replicates")
    le = _count(inf["n_le_null"], f"{where}.test.inference.n_le_null")
    ge = _count(inf["n_ge_null"], f"{where}.test.inference.n_ge_null")
    if valid != iv["valid_replicates"] or le > valid or ge > valid or le + ge < valid:
        _inconsistent(f"{where}: valid/tail counts contradict the interval's valid replicates")
    if abs(p - min(1.0, 2.0 * min(le, ge) / valid)) > TOLERANCE:
        _inconsistent(f"{where}: p is not the K12 bootstrap p of its valid/tail counts")
    if h6:
        if test["q"] is not None:
            _fail("K13", f"{where}: H6 is a standalone named test with no BH membership")
        reject = iv["lower"] > rule["null"]
        if (test["decision"] == "reject") != reject or (reject and p > H6_ALPHA + 2.0 / valid):
            _inconsistent(f"{where}: the H6 conclusion contradicts its lower-bound rule and p")
    elif not 0.0 <= _finite(test["q"], f"{where}.test.q") <= 1.0:
        _fail("OUTCOME", f"{where}: F3 member q in [0, 1]")


def _check_result(o: Mapping[str, Any], srow: Mapping[str, Any], ctx: _Ctx, where: str) -> None:
    _closed(o, RESULT_FIELDS, where)
    domain = srow["value_domain"]
    if domain == "count":
        value = float(_count(o["value"], f"{where}.value"))
    else:
        value = _finite(o["value"], f"{where}.value")
        if not _in_domain(value, domain):
            _fail("OUTCOME", f"{where}: value outside the {domain} domain")
    s = _support(o["support"], f"{where}.support")
    iv = o["interval"]
    if srow["interval_required"]:
        _closed(iv, ("lower", "upper", "valid_replicates"), f"{where}.interval")
        lo, hi = _finite(iv["lower"], f"{where}.interval.lower"), _finite(iv["upper"], f"{where}.interval.upper")
        if lo > hi or not (_in_domain(lo, domain) and _in_domain(hi, domain)):
            _fail("OUTCOME", f"{where}: interval bounds out of order or out of domain")
        valid = _count(iv["valid_replicates"], f"{where}.interval.valid_replicates")
        if valid > BOOTSTRAP["replicates"] or valid * 20 < BOOTSTRAP["replicates"] * 19:
            _fail("BOOTSTRAP", f"{where}: fewer than 95% valid replicates is the prescribed NE, not a RESULT")
    elif iv is not None:
        _fail("OUTCOME", f"{where}: this row prescribes no interval")
    rate = _check_rate(o, srow, s, value, where)
    _check_supplement(o, srow, rate, iv, where)
    _check_test(o, srow, iv, ctx, where)


def _check_ne(o: Mapping[str, Any], row: Mapping[str, Any], srow: Mapping[str, Any], ctx: _Ctx, where: str) -> None:
    _closed(o, NE_FIELDS, where)
    key = o["case_key"]
    if not isinstance(key, str) or key not in srow["allowed_case_keys"]:
        _fail("NE_CASE_NOT_ALLOWED", f"{where}: case {key!r} is not approved for this row")
    if o["reason_code"] != key:
        _fail("NE_CASE_NOT_ALLOWED", f"{where}: reason_code must equal the exact case_key")
    case = case_policy()[key]
    point = o["descriptive_auroc"]
    if point is not None:
        if not case["descriptive_point_permitted"]:
            _fail("OUTCOME", f"{where}: {key} retains no point; interval/quantity NE only")
        if not 0.0 <= _finite(point, f"{where}.descriptive_auroc") <= 1.0:
            _fail("OUTCOME", f"{where}: descriptive_auroc outside [0, 1]")
    witness = _witness(ctx, o["witness"], "ne_facts")
    expect = {"kind": "ne_facts", "row_id": row["row_id"], "case_key": key, "facts": o["facts"]}
    if witness != expect:
        _fail("WITNESS", f"{where}: NE facts differ from their independently bound row witness")
    if not isinstance(o["facts"], dict) or o["facts"].get("context") != _row_context(srow, ctx):
        _inconsistent(f"{where}: NE facts belong to another frozen row context")
    label = case["organization_label_not_permission"]
    if PREDICATES[label](o["facts"], srow, ctx) is not True:
        _fail("NE_CONDITION_FALSE", f"{where}: the exact condition of {key} is false for these facts")


def _check_row(row: Any, srow: Mapping[str, Any], ctx: _Ctx, i: int) -> None:
    where = f"rows[{i}]"
    _closed(row, ROW_FIELDS, where)
    for k in ("catalogue_id", "component", "axes", "exposure", "metric_id"):
        if row[k] != srow[k]:
            _fail("ROW_SET", f"{where}.{k} differs from the approved scope row {srow['row_id']}")
    _closed(row["provenance"], ("artifact", "sha256", "population"), f"{where}.provenance")
    _token(row["provenance"]["artifact"], f"{where}.provenance.artifact")
    _sha_field(row["provenance"]["sha256"], f"{where}.provenance.sha256")
    if row["provenance"]["population"] != srow["population"]:
        _fail("ROW_SET", f"{where}: a pointer to a different population cannot complete this row")
    _closed(row["conditions"], ("sharing", "weighting", "bootstrap"), f"{where}.conditions")
    if row["conditions"]["sharing"] != SHARING or row["conditions"]["weighting"] not in WEIGHTINGS or \
            row["conditions"]["bootstrap"] != BOOTSTRAP:
        _fail("SCHEMA", f"{where}.conditions: aggregate-only sharing, patient/study weighting, frozen bootstrap")
    o = row["outcome"]
    tag = o.get("tag") if isinstance(o, dict) else None
    if tag in FORBIDDEN_OUTCOME_TAGS or tag not in OUTCOME_TAGS:
        _fail("OUTCOME", f"{where}: outcome must be RESULT or a permitted NE; missing/held/not_run is refused")
    if tag == "RESULT":
        _check_result(o, srow, ctx, f"{where}.outcome")
    else:
        _check_ne(o, row, srow, ctx, f"{where}.outcome")


def _check_linked(row: Mapping[str, Any], src: Mapping[str, Any]) -> None:
    """R3: an R72 display repeats its seed-17 R14 measurement; administration (row, case, witness) stays its own."""

    o, s = row["outcome"], src["outcome"]
    if row["provenance"] != src["provenance"] or o.get("tag") != s.get("tag"):
        _fail("ROW_SET", f"row {row['row_id']} must show the shared R14 measurement unchanged (counted once)")
    if o["tag"] == "RESULT":
        if o != s:
            _fail("ROW_SET", f"row {row['row_id']} must show the shared R14 result unchanged (counted once)")
        return
    if LINKED_CASES.get(s["case_key"]) != o["case_key"]:
        _fail("ROW_SET", f"row {row['row_id']}: {o['case_key']} is not the source-approved correspondent of "
                         f"{s['case_key']}")
    def science(facts: Mapping[str, Any]) -> dict[str, Any]:       # witness ids are row-bound administration
        return {k: v for k, v in facts.items() if k != "context" and not k.endswith("_witness")}

    if science(o["facts"]) != science(s["facts"]) or \
            o["descriptive_auroc"] != s["descriptive_auroc"] or \
            {k: v for k, v in o["facts"]["context"].items() if k != "catalogue_id"} != \
            {k: v for k, v in s["facts"]["context"].items() if k != "catalogue_id"}:
        _fail("ROW_SET", f"row {row['row_id']}: the linked NE facts differ from its R14 measurement")


VIEW_KIND = "localization_view"


def view_witness_id(row_id: str) -> str:
    """Binding id of the root-bound SPEC1678 population-qualified view that an R48 row displays (C2)."""

    return "r48-view-" + hashlib.sha256(row_id.encode("utf-8")).hexdigest()[:40]


def _artifact_id(row: Any) -> tuple[Any, Any] | None:
    p = row.get("provenance") if isinstance(row, dict) else None
    return (p.get("artifact"), p.get("sha256")) if isinstance(p, dict) else None


def _outcome_support(o: Mapping[str, Any]) -> Any:
    return o.get("support") if o.get("tag") == "RESULT" else (o.get("facts") or {}).get("support")


def _ne_science(facts: Mapping[str, Any]) -> dict[str, Any]:
    """NE facts without row administration (row-bound context and witness ids)."""

    return {k: v for k, v in facts.items() if k != "context" and not k.endswith("_witness")}


def _same_ne_science(o: Mapping[str, Any], s: Mapping[str, Any]) -> bool:
    """One NE measurement shown twice: same case family, scientific facts and point (row administration aside)."""

    label = {k: case_policy()[k]["organization_label_not_permission"] for k in (o["case_key"], s["case_key"])}
    return label[o["case_key"]] == label[s["case_key"]] and _ne_science(o["facts"]) == _ne_science(s["facts"]) and \
        o["descriptive_auroc"] == s["descriptive_auroc"]


def _check_view(row: Mapping[str, Any], srow: Mapping[str, Any], src: Mapping[str, Any], ctx: _Ctx) -> None:
    """C2/F3: an R48 row is the bound seed-17 SPEC1678 view of its linked metric; the same measurement is reused
    only when the bound view proves it already qualifies for that population, frame, target and support."""

    rid = row["row_id"]
    doc = _context_witness(ctx, view_witness_id(rid), VIEW_KIND,
                           ("source_row_id", "frame", "provenance", "outcome", "source_qualification"),
                           srow)              # context: catalogue, cell, seed 17, head, target, SPEC1678 population
    if doc["source_row_id"] != srow["link"] or doc["frame"] != R48_FRAME:
        _fail("WITNESS", f"row {rid}: the bound view is not the original-canvas view of {srow['link']}")
    if doc["provenance"] != row["provenance"] or doc["outcome"] != row["outcome"]:
        _fail("WITNESS", f"row {rid}: support, payload or provenance differ from the bound SPEC1678 view")
    o, s, q = row["outcome"], src["outcome"], doc["source_qualification"]
    if _artifact_id(row) == _artifact_id(src):           # F3: identity alone neither proves nor refutes qualification
        if q is None:
            _fail("ROW_SET", f"row {rid} points at {srow['link']} without bound proof that it is the SPEC1678 "
                             "measurement (a full-cohort pointer)")
        _closed(q, ("provenance", "population", "frame", "target", "support"), f"view {rid}.source_qualification")
        if q["provenance"] != src["provenance"] or q["population"] != R48_POPULATION or q["frame"] != R48_FRAME or \
                q["target"] != srow["axes"]["target"] or q["support"] != _outcome_support(o) or \
                _outcome_support(o) != _outcome_support(s):
            _fail("ROW_SET", f"row {rid}: the reused measurement is not proven qualified for the SPEC1678 "
                             "population, frame, target and support")
        if o["tag"] != s["tag"] or (o["tag"] == "RESULT" and o != s) or \
                (o["tag"] == "NE" and not _same_ne_science(o, s)):
            _fail("ROW_SET", f"row {rid}: a reused measurement must be the identical scientific result")
        if row["conditions"] != src["conditions"]:       # no independent equivalence is bound: conditions must agree
            _fail("ROW_SET", f"row {rid}: a reused measurement keeps its source's scientific conditions (weighting)")
        return                                           # counted once (manifest linked_to)
    if q is not None:
        _fail("WITNESS", f"row {rid}: only a reused identical measurement carries a source qualification")
    if o["tag"] == "RESULT" and s["tag"] == "RESULT" and \
            any(o["support"][k][u] > s["support"][k][u] for k in ("selected", "eligible", "observed")
                for u in ("rows", "patients")):
        _fail("ROW_SET", f"row {rid}: the SPEC1678 support exceeds its linked full-cohort support")


def matrix_key(srow: Mapping[str, Any]) -> tuple[Any, ...]:
    """Scientific identity of the confusion matrix a cell belongs to (every axis but the cell stratum)."""

    a = srow["axes"]
    return (srow["catalogue_id"], srow["component"], srow["metric_id"], a["head"], a["target"], a["tier"], a["cell"],
            a["seed"], srow["population"])


def threshold_witness_id(key: tuple[Any, ...]) -> str:
    """Binding id of the bound frozen-threshold relationship of one counted confusion matrix (F1a)."""

    return "cm-threshold-" + hashlib.sha256(json.dumps(list(key)).encode("utf-8")).hexdigest()[:40]


def _check_confusion(rows: list[Mapping[str, Any]], scope_rows: Mapping[str, Mapping[str, Any]], ctx: _Ctx) -> None:
    """F1: the four cells of one confusion matrix are one joined aggregate over its observed rows, computed at the
    bound frozen threshold; a permitted NE covers all four cells under one set of scientific conditions."""

    matrices: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for r in rows:
        srow = scope_rows[r["row_id"]]
        if srow["value_domain"] == "count" and srow["axes"]["stratum"] in CONFUSION_CELLS:
            matrices.setdefault(matrix_key(srow), []).append(r)
    for key, cells in matrices.items():
        if sorted(scope_rows[r["row_id"]]["axes"]["stratum"] for r in cells) != sorted(CONFUSION_CELLS):
            _inconsistent(f"{key}: a confusion matrix has exactly its four cells")
        tags = {r["outcome"]["tag"] for r in cells}
        if len(tags) != 1:
            _inconsistent(f"{key}: a confusion matrix is four counted cells or one permitted NE, never mixed")
        first = cells[0]
        if any(r["provenance"] != first["provenance"] or r["conditions"] != first["conditions"] for r in cells):
            _inconsistent(f"{key}: the four cells share one matrix artifact and one set of scientific conditions")
        if tags == {"NE"}:                               # F1b: same case and NE science; no numeric sum is demanded
            o = first["outcome"]
            if any(r["outcome"]["case_key"] != o["case_key"] or r["outcome"]["descriptive_auroc"] is not None or
                   _ne_science(r["outcome"]["facts"]) != _ne_science(o["facts"]) for r in cells):
                _inconsistent(f"{key}: the four NE cells carry one case with the same scientific facts")
            continue
        if any(r["outcome"]["support"] != first["outcome"]["support"] for r in cells):
            _inconsistent(f"{key}: the four cells share one observed support")
        if sum(int(r["outcome"]["value"]) for r in cells) != first["outcome"]["support"]["observed"]["rows"]:
            _inconsistent(f"{key}: TP+FP+FN+TN must equal the observed rows")
        srow = scope_rows[first["row_id"]]                # F1a: the bound frozen-threshold relationship
        doc = _context_witness(ctx, threshold_witness_id(key), THRESHOLD_KIND,
                               ("threshold_role", "frozen", "threshold_definition_sha256", "matrix_provenance"), srow)
        if doc["threshold_role"] != THRESHOLD_ROLES.get(key[0]) or doc["frozen"] != ctx.binding["frozen"] or \
                doc["matrix_provenance"] != first["provenance"]:
            _fail("WITNESS", f"{key}: the matrix is not bound to its {THRESHOLD_ROLES.get(key[0])} threshold "
                             "definition of the selected frozen identity")
        _sha_field(doc["threshold_definition_sha256"], f"{key}.threshold_definition_sha256")


def k40_witness_id(head: str) -> str:
    """Binding id of one auxiliary head's bound K40 decision-frame sensitivity (F2)."""

    return "k40-frames-" + hashlib.sha256(str(head).encode("utf-8")).hexdigest()[:40]


def _check_k40(rows: list[Mapping[str, Any]], scope_rows: Mapping[str, Mapping[str, Any]], ctx: _Ctx) -> None:
    """F2: per auxiliary head, the projected and unprojected route accounting are drawn from the decision frames of
    their bound role-specific computations (named descriptive sensitivity, outside BH; no per-image frame payload).
    The two frames may have equal content: the bound role and procedure references, not unequal hashes, prove that
    both computations were made."""

    heads: dict[Any, dict[str, Any]] = {}
    for r in rows:
        srow = scope_rows[r["row_id"]]
        if srow["catalogue_id"] == "R34" and srow["role"] in ("route_count", "unprojected_route_count"):
            h = heads.setdefault(srow["axes"]["head"], {"srow": srow, "route_count": set(),
                                                        "unprojected_route_count": set()})
            h[srow["role"]].add(r["provenance"]["sha256"])
    for head, h in heads.items():
        doc = _context_witness(ctx, k40_witness_id(head), K40_KIND, ("sensitivity", *K40_ROLES), h["srow"])
        if doc["sensitivity"] != K40_SENSITIVITY:
            _fail("WITNESS", f"R34 {head}: not the named K40 decision-frame sensitivity")
        frames = {}
        for role in K40_ROLES:
            ref = doc[role]
            if not isinstance(ref, dict) or set(ref) != {"role", "frames_sha256", "procedure_sha256"} or \
                    ref["role"] != role or not all(isinstance(ref[k], str) and _SHA.fullmatch(ref[k])
                                                   for k in ("frames_sha256", "procedure_sha256")):
                _fail("WITNESS", f"R34 {head}: K40 needs the bound {role} frames and their {role} procedure "
                                 "reference (an upstream input; missing is never NE)")
            frames[role] = ref["frames_sha256"]
        if h["route_count"] != {frames["projected"]} or h["unprojected_route_count"] != {frames["unprojected"]}:
            _inconsistent(f"R34 {head}: route accounting is not drawn from its bound projected/unprojected frames")


def _bh(p: list[float]) -> tuple[list[float], list[bool]]:
    """Benjamini-Hochberg step-up as in :func:`cxr_audit.eval.multiplicity.benjamini_hochberg`."""

    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adj = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * m / rank)
        adj[i] = min(1.0, running)
    passing = [rank for rank in range(1, m + 1) if p[order[rank - 1]] <= BH_Q * rank / m]
    rejected = [False] * m
    for rank in range(1, (max(passing) if passing else 0) + 1):
        rejected[order[rank - 1]] = True
    return adj, rejected


def _check_k13(rows: list[Mapping[str, Any]]) -> None:
    members = [r for r in rows if (r["catalogue_id"], r["component"]) == F3_INFERENTIAL]
    # an NE member stays in m, enters the ranking internally as p = 1 and is never rejected (K13)
    p = [r["outcome"]["test"]["p"] if r["outcome"]["tag"] == "RESULT" else 1.0 for r in members]
    adj, rejected = _bh(p)
    for r, q, rej in zip(members, adj, rejected, strict=True):
        if r["outcome"]["tag"] != "RESULT":
            if rej:
                _fail("K13", f"F3 member {r['row_id']}: an NE member is never rejected")
            continue
        test = r["outcome"]["test"]
        if abs(test["q"] - q) > TOLERANCE or (test["decision"] == "reject") != rej:
            _fail("K13", f"F3 member {r['row_id']}: q/decision differ from BH over all {len(members)} members")


def _exclusions() -> list[dict[str, Any]]:
    return [{"catalogue_id": g, "component": None} for g in EXCLUDED_GROUPS] + \
        [{"catalogue_id": g, "component": c} for g, c in EXCLUDED_COMPONENTS]


def _manifest(rows: list[Mapping[str, Any]], scope_rows: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    by_id = {r.get("row_id"): r for r in rows if isinstance(r, dict)}
    for r in rows:
        if isinstance(r, dict) and isinstance(r.get("outcome"), dict) and r["outcome"].get("tag") == "NE":
            srow = scope_rows.get(r.get("row_id"))
            linked = srow["link"] if srow is not None and srow["catalogue_id"] in LINKS else None
            if srow is not None and srow["catalogue_id"] == "R48" and \
                    _artifact_id(r) == _artifact_id(by_id.get(srow["link"])):
                linked = srow["link"]                   # F3: a reused identical measurement is counted once
            out.append({"row_id": r["row_id"], "case_key": r["outcome"]["case_key"], "linked_to": linked})
    return sorted(out, key=lambda x: x["row_id"])


def _check_attachments(att: Any) -> None:
    _closed(att, ATTACHMENT_GROUPS, "attachments")
    _closed(att["R52"], ("template_provenance_sha256", "validation_coverage_sha256", "coverage_cohort"),
            "attachments.R52")
    _sha_field(att["R52"]["template_provenance_sha256"], "attachments.R52.template_provenance_sha256")
    _sha_field(att["R52"]["validation_coverage_sha256"], "attachments.R52.validation_coverage_sha256")
    if att["R52"]["coverage_cohort"] != "frozen_validation":
        _fail("SCHEMA", "R52 template coverage is frozen-validation provenance only (PI1019 Q4)")
    _closed(att["R70"], ("qc_generation_status", "generated_count", "pending_review_count"), "attachments.R70")
    _token(att["R70"]["qc_generation_status"], "attachments.R70.qc_generation_status")
    _count(att["R70"]["generated_count"], "attachments.R70.generated_count")
    _count(att["R70"]["pending_review_count"], "attachments.R70.pending_review_count")


def check_record(record: Any, scope_sha256: str, scope_rows: Mapping[str, Mapping[str, Any]],
                 contract: Mapping[str, Any], root: Path, expansion: Mapping[str, Any]) -> None:
    """Full content, completion and provenance check of a record against its approved scope."""

    _closed(record, RECORD_FIELDS, "record")
    if record["schema"] != RECORD_SCHEMA or record["partition"] != PARTITION or record["source_mode"] != GENERATED:
        _fail("SCHEMA", "record must be a GENERATED_ONLY cxr.rsna-conclusions/1 for external_rsna")
    if record["approved_scope_ref"] != {"sha256": scope_sha256}:
        _fail("SCOPE", "record is not built on the root-bound approved scope")
    if record["catalogue_ref"] != BASIS:
        _fail("SCOPE", "record is not bound to the selected catalogue/table/seal")
    check_binding(record["binding"], contract, scope_sha256, expansion)
    if record["aliases"] != ALIASES or record["outside_predicate"] != list(OUTSIDE_PREDICATE) or \
            record["exclusions"] != _exclusions():
        _fail("SCHEMA", "aliases (R30 -> R08), outside_predicate (R53) and the 20 exclusions are fixed")
    _check_attachments(record["attachments"])
    rows = record["rows"]
    if not isinstance(rows, list):
        _fail("ROW_SET", "rows must be a list")
    ids = [r.get("row_id") if isinstance(r, dict) else None for r in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(scope_rows):
        _fail("ROW_SET", "rows must match the approved scope exactly: no missing, extra or duplicate row")
    ctx = _make_ctx(root, record["binding"], expansion)
    for i, row in enumerate(rows):
        _check_row(row, scope_rows[row["row_id"]], ctx, i)
    by_id = {r["row_id"]: r for r in rows}
    for r in rows:
        srow = scope_rows[r["row_id"]]
        if srow["catalogue_id"] in LINKS:
            _check_linked(r, by_id[srow["link"]])
        elif srow["catalogue_id"] == "R48":
            _check_view(r, srow, by_id[srow["link"]], ctx)
    _check_confusion(rows, scope_rows, ctx)
    _check_k40(rows, scope_rows, ctx)
    _check_k13(rows)
    manifest = record["failed_feature_manifest"]
    if not isinstance(manifest, list) or not all(isinstance(e, dict) and set(e) == set(MANIFEST_FIELDS)
                                                 for e in manifest) or manifest != _manifest(rows, scope_rows):
        _fail("SCHEMA", "failed_feature_manifest must list exactly the NE rows with their case keys and links")


# --------------------------------------------------------------------------------------------- public functions


def build_conclusions(binding: Any, approved_scope: Any, results: Any, attachments: Any, *,
                      contract: Any) -> dict[str, Any]:
    """Assemble and fully check a record; ``results`` maps each scope row_id to its outcome/provenance/conditions."""

    root = _authorize(contract)
    scope, scope_sha, scope_rows, expansion = _load_scope(root, contract)
    if approved_scope != scope:
        _fail("SCOPE", "approved_scope must be the root-bound scope loaded through the contract, not a caller list")
    if not isinstance(results, dict) or set(results) != set(scope_rows):
        _fail("ROW_SET", "results must cover exactly the approved scope rows")
    rows = []
    for srow in scope["rows"]:
        given = _closed(results[srow["row_id"]], ("outcome", "provenance", "conditions"),
                        f"results[{srow['row_id']}]")
        rows.append({"row_id": srow["row_id"], "catalogue_id": srow["catalogue_id"], "component": srow["component"],
                     "axes": srow["axes"], "exposure": srow["exposure"], "metric_id": srow["metric_id"],
                     "outcome": given["outcome"], "provenance": given["provenance"],
                     "conditions": given["conditions"]})
    record = {"schema": RECORD_SCHEMA, "partition": PARTITION, "source_mode": GENERATED, "binding": binding,
              "approved_scope_ref": {"sha256": scope_sha}, "catalogue_ref": dict(BASIS), "rows": rows,
              "aliases": dict(ALIASES), "attachments": attachments, "outside_predicate": list(OUTSIDE_PREDICATE),
              "exclusions": _exclusions(), "failed_feature_manifest": _manifest(rows, scope_rows)}
    check_record(record, scope_sha, scope_rows, contract, root, expansion)
    return record


def write_conclusions(layout: Any, record: Any, *, contract: Any) -> tuple[Path, str]:
    """Write the record once under ``layout.metrics('external_rsna')``; never overwrite a different existing record."""

    root = _authorize(contract)
    _, scope_sha, scope_rows, expansion = _load_scope(root, contract)
    check_record(record, scope_sha, scope_rows, contract, root, expansion)
    target = _within(root, Path(layout.metrics(PARTITION)) / RECORD_NAME, "record target")
    data = _canonical(record)
    if target.exists():
        if target.read_bytes() != data:
            _fail("OVERWRITE", f"{target} already holds a different record; it is preserved and nothing is written")
        return target, _sha(data)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "xb") as fh:
        fh.write(data)
    return target, _sha(data)


def admit_conclusions(record_path: Any, *, contract: Any) -> AdmittedConclusions:
    """Admit a record only with its complete approved scope and a detached root adoption bound to its exact bytes,
    its scope, expansion, scientific binding, case policy, source contract and reviewed source vector (R5)."""

    root = _authorize(contract)
    path = _within(root, record_path, "record_path")
    _, scope_sha, scope_rows, expansion = _load_scope(root, contract)
    if not path.is_file():
        _fail("WITNESS", "record file is missing")
    raw = path.read_bytes()
    record = strict_json(raw, "record")
    check_record(record, scope_sha, scope_rows, contract, root, expansion)
    record_sha = _sha(raw)
    pin = contract["adoption"]
    if pin is None:
        raise NotAdmitted("NOT_ADOPTED", "no detached root adoption is bound; the record is not admitted")
    adoption_path = _inside(root, pin["path"], "contract.adoption.path")
    if adoption_path in (path, _inside(root, contract["scope"]["path"], "contract.scope.path"),
                         _inside(root, contract["expansion"]["path"], "contract.expansion.path")) or \
            pin["sha256"] in (record_sha, scope_sha):
        _fail("ADOPTION", "a record, scope or expansion cannot adopt itself; the adoption is a detached root sidecar")
    adoption_raw = _read_pinned(adoption_path, pin["sha256"], "adoption")
    adoption = strict_json(adoption_raw, "adoption")
    _closed(adoption, ADOPTION_FIELDS, "adoption")
    if adoption["schema"] != ADOPTION_SCHEMA or adoption["source_mode"] != GENERATED:
        _fail("ADOPTION", "adoption must be a GENERATED_ONLY cxr.rsna-conclusions-adoption/1 sidecar")
    ident = contract["source_identity"]
    expect = {"record_sha256": record_sha, "scope_sha256": scope_sha,
              "expansion_sha256": contract["expansion"]["sha256"], "binding_sha256": contract["binding_sha256"],
              "case_policy_sha256": CASE_POLICY_LF_SHA256,
              "source_contract_sha256": ident["source_contract_sha256"],
              "source_vector_sha256": ident["source_vector_sha256"]}
    if {k: adoption[k] for k in expect} != expect:
        _fail("ADOPTION", "adoption does not bind these exact record bytes, scope, expansion, binding, case policy, "
                          "source contract and source vector")
    manifest = record["failed_feature_manifest"]
    return AdmittedConclusions(kind=GENERATED, record_sha256=record_sha, scope_sha256=scope_sha,
                               adoption_sha256=_sha(adoption_raw), rows=len(record["rows"]), ne_rows=len(manifest),
                               ne_measurements=sum(1 for e in manifest if e["linked_to"] is None))
