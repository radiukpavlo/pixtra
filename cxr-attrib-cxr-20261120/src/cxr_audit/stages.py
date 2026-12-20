"""The v4 stage graph S00-S20 and its freezes (ADR-0004 annex "Stage graph"; decisions 14, 18-19 and 36).

Readiness-gated: a stage starts as soon as its predecessors' acceptance checks pass; there are no dated
milestones. ``after`` lists predecessor stages, ``freeze`` the freeze whose marker must exist first, and
``human_gate`` any human precondition. Freezes are nodes of the same graph: a freeze follows its ``after`` stages
and precedes every stage that names it. Entrypoints are ``"module:function"`` strings, imported only on dispatch,
so listing the graph needs the standard library only.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from cxr_audit.provenance.gating import (
    FROZEN,
    FROZEN_ENCODERS,
    FROZEN_RULES,
    PROTOCOL_TAG,
    S05_RECIPE_LOCK,
)

WHERE = ("workstation", "modal", "colab")


@dataclass(frozen=True)
class Option:
    """A stage-specific CLI option (``--name``)."""

    name: str
    type: str = "str"                    # str | int | float | path | flag
    help: str = ""
    default: Any = None
    choices: tuple[Any, ...] | None = None
    multiple: bool = False


@dataclass(frozen=True)
class Stage:
    id: str
    name: str
    summary: str
    where: tuple[str, ...]
    after: tuple[str, ...]
    entrypoint: str
    spec_section: str
    freeze: str | None = None
    human_gate: str | None = None
    writes_marker: str | None = None
    options: tuple[Option, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Freeze:
    id: str
    label: str
    marker: str
    kind: str                            # human | automatic
    after: tuple[str, ...]
    summary: str


_CELL = Option("cell", help="cell id", choices=("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap", "rn50_gap_v3ref"))
_SEED = Option("seed", "int", "seed", choices=(17, 23, 42, 101, 202))
_CELL_SEED = (_CELL, _SEED)
_PLAN = (Option("plan", "flag", "write the wave spec JSON (fits run only in the Modal app)"),
         Option("inputs", "path", "fine-tuning inputs document (cxr_audit.finetune_inputs/1)"),
         Option("out", "path", "output file (S08: directory)"))
_SELECTION = Option("selection", "path", "S06 learning-rate selection JSON (else finetune.yaml selected_lr)")

FREEZES: tuple[Freeze, ...] = (
    Freeze("L5", "S05 recipe lock", S05_RECIPE_LOCK, "human", ("S02", "S04"),
           "PI approval of the S05 recipe (HG-8a) and the hashes it runs under; may precede Freeze 1 (decision 36)"),
    Freeze("F1", "Freeze 1", PROTOCOL_TAG, "human", ("S00", "S01", "S02", "S03", "S04"),
           "signed annotated tag protocol-v4.0.0 + embargoed OSF registration"),
    Freeze("F2", "Freeze 2", FROZEN_ENCODERS, "automatic", ("S10",), "checkpoint hashes of all fine-tuned encoders"),
    Freeze("FR", "Rules freeze", FROZEN_RULES, "automatic", ("S14",),
           "encoders, transitions, cut-points, ordered rulebooks and tier criteria; before validation_gate opens"),
    Freeze("F3", "Freeze 3", FROZEN, "automatic", ("S12", "S13", "S14", "S15", "S16"),
           "audit bundle: thresholds and certification outcomes on top of the earlier markers"),
)

# O9 (non-rule pre-freeze schema R13 ad5f68cd; INC-1). Outcome (ii) only: FN takes FR's place in the chain
# PROTOCOL_TAG -> FROZEN_ENCODERS -> NONRULE_PREFREEZE -> FROZEN, and S15 depends on it. It is kept out of FREEZES,
# whose graph is outcome (i)'s and unchanged. The name equals stageio.freeze.NONRULE_PREFREEZE (tested); it is repeated
# here so that listing the graph needs the standard library only.
NONRULE_PREFREEZE = "NONRULE_PREFREEZE.json"
OUTCOME_II_FREEZES: tuple[Freeze, ...] = (
    Freeze("FN", "Non-rule pre-freeze (outcome (ii))", NONRULE_PREFREEZE, "automatic", ("S12", "S13"),
           "outcome (ii) only, never with FROZEN_RULES.json: the non-rule products, ETM inputs and execution identity "
           "before any validation_select reference-geometry read (rule-discovery --freeze-nonrule)"),
)
OUTCOME_II_STAGE_FREEZES: dict[str, str] = {"S15": "FN"}    # the outcome-(ii) S15 dependency on the record


def outcome_ii_freeze(key: str) -> Freeze | None:
    """The outcome-(ii) freeze a stage (id or name) depends on, or ``None``."""

    fid = OUTCOME_II_STAGE_FREEZES.get(get_stage(key).id)
    return next(f for f in OUTCOME_II_FREEZES if f.id == fid) if fid else None

STAGES: tuple[Stage, ...] = (
    Stage("S00", "env-verify", "environment verification per device", ("workstation", "modal", "colab"), (),
          "cxr_audit.models.determinism:env_verify", "§14.2 Provenance requirements"),
    Stage("S01", "cohort-build", "PadChest-GR cohort, splits, B tables; sealed values replaced by sentinels",
          ("workstation",), (), "cxr_audit.data.padchest_gr:cohort_build",
          "§7 Exact schemas, adapters and construction contract",
          options=(Option("schema-only", "flag", "write schemas without opening sources"),
                   Option("inspect-source-identity", "str", "generated identity/split projection; production refuses before I/O",
                          choices=("synthetic_fixture", "production")),
                   Option("identity-case", "str", "internally generated label-free identity fixture; no caller source",
                          choices=("repeated_rows", "opaque_identity", "conflicting_identity", "missing_strata")),
                   Option("inspect-identity-projection", "str", "four-column private capture and same-call verification; never admission",
                          choices=("synthetic_fixture", "local_metadata")),
                   Option("projection-case", "str", "internally generated private capture fixture; no caller source",
                          choices=("unbound_repeat", "unbound_many", "opaque_text", "bound_train",
                                   "bound_multi", "bound_patient_conflict", "bound_unknown_split")),
                   Option("inspect-release-contract", "str", "internally constructed generated release candidate; never original input or admission",
                          choices=("synthetic_fixture",)),
                   Option("release-contract-case", "str", "fixed generated release recipe; no caller data or context",
                          choices=("complete_three_strata", "unbound_semantics", "declared_multi_image", "ambiguous_join")),
                   Option("private-out", "path", "new owned private capture directory outside source, repositories and coordination"),
                   Option("inspect-release-structure", "str", "local hash-bound header, lexical/literal or opt-in M18 text diagnostics; never admission",
                          choices=("header", "census", "literal-census", "normal-token-census")),
                   Option("source-receipt", "path", "selected original inventory file pin; metadata only, never membership authority"),
                   Option("source-receipt-sha256", "str", "exact SHA-256 of the selected source receipt"),
                   Option("structure-binding", "path", "exact measured header/column roles for aggregate lexical census only"),
                   Option("structure-binding-sha256", "str", "exact SHA-256 of the census structural binding"),
                   Option("inspect-zip-header", "str", "generated bounded-header component; production refuses before I/O",
                          choices=("synthetic_fixture", "production")),
                   Option("header-case", "str", "internally generated ZIP/header fixture; never caller source bytes",
                          choices=("stored_lf", "deflated_lf", "deflated_bom_lf", "deflated_bom_crlf")),
                   Option("membership-witness", "str", "N4 generated component; production always refuses before I/O",
                          choices=("synthetic_fixture", "production")),
                   Option("witness-case", "str", "internally generated N4 fixture; no caller input file",
                          choices=("ordered_pair", "opaque_unicode")),
                   Option("unit-cache", "path", "local reusable S01 study batches; same run, sources, configuration and code only"),
                   Option("unit-size", "int", "studies per atomic computation batch (operational only)", default=32),
                   Option("recover-publication", "flag", "verify and publish a complete S01 pending candidate; never rebuild partial work"),
                   Option("render-qc", "flag", "render selected training QC panels locally; adjudication stays pending"),
                   Option("verify-folds", "flag", "compare candidate allocations with a hash-pinned saved v3 artifact"),
                   Option("inspect-heads", "flag", "write non-admitting candidate-head inventory; never freeze heads"),
                   Option("inspect-source-join", "path", "inspect captured synthetic source-token joins; never release acceptance"),
                   Option("inspect-qc-components", "path", "inspect captured local training QC mechanics; never acceptance or adjudication"),
                   Option("category-relationship", "path", "declared exact category/label relationship JSON; interpretation unauthenticated"),
                   Option("taxonomy-source", "path", "exact document bytes named by the declared category relationship"),
                   Option("candidate-manifest", "path", "S01 candidate manifest for fold comparison or head inspection"),
                   Option("comparison-receipt", "path", "with --verify-folds, recompute and verify an existing comparison component"),
                   Option("saved-folds-receipt", "path", "local saved-v3 receipt; --data-root resolves its source"),
                   Option("binding", "path", "frozen source-binding JSON"),
                   Option("data-root", "path", "local restricted source root"),
                   Option("out", "path", "new local training artifact directory"))),
    Stage("S02", "canvas-cache", "512 px PadChest-GR canvases for all partitions; 384 px CheXpert canvases",
          ("workstation",), ("S01",), "cxr_audit.data.cache_verification:canvas_cache",
          "§8.2 Preprocessing and projection policy",
          human_gate="CheXpert agreement accepted; CheXpert canvases stay on the workstation",
          options=(Option("dataset", choices=("padchest_gr", "chexpert")),
                   Option("source-manifest", "path", "training-only S01 candidate manifest for PadChest"),
                   Option("verify-cache", "path", "reverify an existing train cache; --out is a new numeric receipt"),
                   Option("data-root", "path", "local restricted PadChest image root"),
                   Option("partition", default="train", choices=("train", "validation_select", "validation_gate", "test")),
                   Option("workers", "int", "decode processes", default=7),
                   Option("shard-size", "int", "canvases per resumable shard", default=512),
                   Option("out", "path", "cache folder (default /cache/canvases/chexpert384)"),
                   Option("receipt", "path", "full-mode release receipt of scripts/data/verify_chexpert_release.py"),
                   Option("max-shards", "int", "build only the first shards (throughput test; leaves the cache unsealed)"))),
    Stage("S03", "cloud-stage", "upload CPE-CXR-1 canvases and labels; ledger", ("workstation", "modal"),
          ("S02",), "cxr_audit.cloud.staging:cloud_stage", "§14.5 Data-sharing policy (CPE-CXR-1)",
          human_gate="CPE-CXR-1 amendment row in protocol/amendments.md",
          options=(Option("inspect-components", "path", "local training-only component DAG; emits no acceptance or upload"),
                   Option("inspect-training-copy", "path", "versioned local actual-file copy inspection; never admission"),
                   Option("hmac-key", "path", "local HMAC key; never included in output"),
                   Option("canvas-descriptor-out", "path", "new canonical descriptor component; never admission"),
                   Option("inspect-copy-source", "path", "captured S01/fold/S02 source inventory; never acceptance"),
                   Option("numeric-receipt", "path", "optional S02 numeric evidence binding; no authentication"),
                   Option("manifest", "path", "upload manifest (JSON)"),
                   Option("destination", choices=("modal",)),
                   Option("dry-run", "flag", "local HG-9 package only; no upload"),
                   Option("upload-report", "path", "HG-9-approved dry-run report; upload refused without its FINAL"),
                   Option("hg9-final", "path", "approving PI FINAL naming the exact dry-run report SHA-256"),
                   Option("hg9-final-sha256", "str", "exact SHA-256 of that PI FINAL"),
                   Option("storage-days", "float", "storage projection horizon", default=30.0),
                   Option("out", "path", "new local dry-run evidence or upload receipt path"))),
    Stage("S04", "qualify", "synthetic determinism and throughput checks per device", ("modal", "workstation", "colab"),
          (), "cxr_audit.models.qualify:qualify_stage", "§14.3 Replay boundary",
          options=(Option("device", default="cuda", choices=("cpu", "cuda")), Option("cells", multiple=True),
                   Option("canvas", "int", default=512), Option("batch", "int", default=8),
                   Option("steps", "int", default=2), Option("bench-steps", "int", default=10),
                   Option("seed", "int", default=17),
                   Option("pretraining", "flag", "measure the 384-pixel S05 path, largest fitting divisor of 64"),
                   Option("gpu-isolation-checked", "flag", "scripts/host/gpu_isolation_check.ps1 exited 0"),
                   Option("out", "path", "write the JSON report here"))),
    Stage("S05", "pretrain-chexpert",
          "CheXpert pretraining, 4 runs, FP32 on the workstation GPU: S05a (seed-17 trunks) then S05b (ConvNeXt 23, 42)",
          ("workstation",), ("S02",),
          "cxr_audit.train.pretrain:pretrain_chexpert", "§8.1 Image-only multi-label predictor (pretraining, D25)",
          human_gate="HG-10 standing grant: any hour with power unless the MRI project needs the GPU (decision 36)",
          freeze="L5", options=(Option("backbone", choices=("resnet50", "convnext_tiny")),
                                Option("seed", "int", choices=(17, 23, 42)),
                                Option("precision", default="fp32", choices=("fp32",)),
                                Option("status-only", "flag", "read fit/checkpoint status without CUDA or data access"),
                                Option("isolation-report", "path", "saved output of the passing host isolation check"),
                                Option("gpu-isolation-checked", "flag", "scripts/host/gpu_isolation_check.ps1 exited 0"),
                                Option("canvases", "path"), Option("labels", "path"), Option("out", "path"),
                                Option("resume", "flag"))),
    Stage("S06", "lr-select", "4 cells x 3 learning rates, seed 17, validation_select", ("modal",), ("S05",),
          "cxr_audit.train.lr_select:lr_select", "§8.1 Image-only multi-label predictor (D26)", freeze="F1",
          options=(_CELL, Option("lr", "float", choices=(3.0e-5, 1.0e-4, 3.0e-4)), *_PLAN,
                   Option("results", "path", "wave results JSON: apply the selection rule to the completed S06 fits"))),
    Stage("S07", "finetune-full", "4 cells x 5 seeds on the full train split; hardware bridge removed",
          ("modal",), ("S06",), "cxr_audit.train.finetune:finetune_full",
          "§8.1 Image-only multi-label predictor (D26-D27, D53)",
          options=(*_CELL_SEED, Option("bridge", "flag", "legacy flag; bridge removed by the late-18-Oct PI decision; must refuse"), *_PLAN,
                   _SELECTION, Option("sensitivity", "flag", "plan W2b, the pretraining-sensitivity fits (after S05b)"))),
    Stage("S08", "finetune-crossfit", "4 cells x 5 seeds x 5 folds on Modal L40S", ("modal",), ("S06",),
          "cxr_audit.train.crossfit:finetune_crossfit", "§9.3 Leakage-controlled nested fitting algorithm (D27, D37)", options=(*_CELL_SEED, Option("fold", "int", choices=(0, 1, 2, 3, 4)), *_PLAN, _SELECTION)),
    Stage("S09", "detector-train", "Faster R-CNN, seed 17", ("modal",), (), "cxr_audit.train.detector:detector_train",
          "§8.4 Localization baseline: required separate detector", freeze="F1",
          options=_PLAN),
    Stage("S10", "checkpoint-pull", "verify pulled checkpoints and hashes, cross-hardware check; writes "
          "FROZEN_ENCODERS.json (the Modal pull and deletions stay with the cloud owner)",
          ("workstation",), ("S07", "S08", "S09"), "cxr_audit.stageio.checkpoints:checkpoint_pull",
          "§8.3 cross-hardware check (D32); §14.2 Provenance requirements", writes_marker=FROZEN_ENCODERS,
          human_gate="HG-10 standing grant for the GTX 1080 cross-hardware recompute; isolation check first",
          options=(Option("step", help="verify (no write), xhw (units) or freeze (inventory, then the marker)",
                          choices=("verify", "xhw", "freeze")),
                   Option("xhw-settings", "path", "synthetic runs only: cross-hardware tolerance settings JSON "
                                                  "(a real run reads configs/v4/xhw_tolerance.yaml)"),
                   Option("xhw-evidence", "path", "synthetic runs only: per-fit workstation and Modal core-head "
                                                  "outputs JSON"))),
    Stage("S11", "extract-latents", "A for every encoder and every row; sealed outcomes stay sealed", ("workstation",),
          ("S10",), "cxr_audit.extract.latents:extract_latents_stage", "§8.3 Definition and extraction of matrix A",
          freeze="F2", options=(*_CELL_SEED, Option("partition"))),
    Stage("S12", "transition-fit", "full-train T and cross-fit T_k per cell and seed; out-of-fold Bhat for train",
          ("workstation",), ("S11",), "cxr_audit.transition.ridge:transition_fit",
          "§9 Transition-matrix mathematics and algorithms",
          options=(*_CELL_SEED, Option("nonlinear-comparator", "flag", "§9.4(d) nonlinear comparator and its frozen "
                                       "full-train mapper on the S12 train rows (a separate invocation after S12; "
                                       "the four seed-17 factorial units only, PI decisions Q17 and Q18)"),
                   Option("nonlinear-settings", "path", "synthetic runs only: comparator settings JSON"),
                   Option("full-train-only", "flag", "the full-train-only S12 path (PI FINAL 20261111-1923 items 1-2): "
                                                     "T from the full-train encoder's train latents only, no fold "
                                                     "table read; chosen only explicitly, never as a fallback"))),
    Stage("S13", "semantic-gate", "reconstruction gate on the cross-fitted out-of-fold train rows (D37)",
          ("workstation",), ("S12",), "cxr_audit.transition.metrics:semantic_gate",
          "§11.2 Eligibility before and after discretization",
          options=(*_CELL_SEED, Option("data-support-only", "flag", "the data-support-only S13 (PI FINAL 20261111-1951 "
                                                                    "item 2) for a full-train-only S12 unit: the "
                                                                    "data-support gates only, no train_oof read; "
                                                                    "chosen only explicitly"))),
    Stage("S14", "rule-discovery", "WEDD on out-of-fold rows, ladder L1-L3, ordered production rulebooks, "
          "cross-validated certification; writes FROZEN_RULES.json", ("workstation",), ("S13",),
          "cxr_audit.semtra.rules:rule_discovery", "§11 WEDD, rough sets, rules (production rulebooks, D36-D39)", writes_marker=FROZEN_RULES,
          options=(*_CELL_SEED,
                   Option("freeze", "flag", "write FROZEN_RULES.json after every planned cell and seed"),
                   Option("seed-stability", "flag", "write the SPEC §11.7 seed-stability comparison of --cell (after "
                                                    "S14 of every stability seed)"),
                   Option("refit-bootstrap", "flag", "run the SPEC §11.7 200-replicate refit bootstrap of the primary "
                                                     "core rulebook (resumable)"),
                   Option("workers", "int", "parallel worker processes for --refit-bootstrap", default=1),
                   Option("freeze-nonrule", "flag", "outcome (ii) only: write NONRULE_PREFREEZE.json (FN) instead of "
                                                    "FROZEN_RULES.json; needs --run-id"),
                   Option("nonrule-outcome", "path", "--freeze-nonrule: the outcome input file (determination, "
                                                     "w1_w4_acceptance, crossfit_track, scope_records)"),
                   Option("nonrule-outcome-sha256", "str", "--freeze-nonrule: the SHA-256 of --nonrule-outcome"),
                   Option("image-evidence", "path", "--freeze-nonrule: the host's docker-inspect evidence file of "
                                                    "this container"),
                   Option("image-evidence-sha256", "str", "--freeze-nonrule: the SHA-256 of --image-evidence"))),
    Stage("S15", "etm", "ETM for seed 17 of each cell", ("workstation",), ("S11",), "cxr_audit.etm.core:etm_stage",
          "§10 ETM branch and transformation policy",
          options=(_CELL,
                   Option("nonrule-record-sha256", "str", "outcome (ii) only: the admitted digest of "
                                                          "NONRULE_PREFREEZE.json, copied from the admission record "
                                                          "(R18); needs --run-id"),
                   Option("nonrule-admission", "str", "outcome (ii) only: the admission record's reference"),
                   Option("nonrule-admission-sha256", "str", "outcome (ii) only: the admission record's SHA-256"),
                   Option("image-evidence", "path", "outcome (ii) only: this container's evidence file, the run-root "
                                                    "relative execution_evidence/<container_id>.json"),
                   Option("image-evidence-sha256", "str", "outcome (ii) only: the SHA-256 of --image-evidence"))),
    Stage("S16", "rule-certify", "certification tiers on the pooled validation split with the seed-17 bundle",
          ("workstation",), ("S14",), "cxr_audit.semtra.rules:rule_certify",
          "§11.6 Independent rule eligibility and provenance (certification tiers, D36)", freeze="FR",
          options=(_CELL, Option("freeze", "flag", "write FROZEN.json (Freeze 3) after S12-S16 of every "
                                                    "planned cell and the §9.4(d) comparator with its frozen "
                                                    "full-train mapper of every comparator unit (PI decisions Q17 "
                                                    "and Q18)"),
                   Option("crosswalk-snapshot", "flag", "write the run root's MIMIC crosswalk snapshot once "
                                                        "(stageio.mimic_crosswalk.write_snapshot), the explicit step "
                                                        "before --freeze (kit K46, Q-XW-14)"),
                   Option("nonrule-record-sha256", "str", "outcome (ii) --freeze only: the admitted digest of "
                                                          "NONRULE_PREFREEZE.json, the parent of FROZEN.json (O8, "
                                                          "R18); needs --run-id"))),
    Stage("S17", "evaluate", "unblind test and RSNA; H1 then H2; rulebook adequacy and route metrics; secondary "
          "estimands; decision-span, attribution, controls", ("workstation",), (), "cxr_audit.eval.estimands:evaluate",
          "§13 Metrics, statistical tests, confidence intervals, and ablations", freeze="F3",
          options=(Option("split", choices=("test", "external_rsna")),
                   Option("nonrule-record-sha256", "str", "outcome (ii) only: the admitted digest of "
                                                          "NONRULE_PREFREEZE.json (O14, R18); needs --run-id"))),
    Stage("S18", "mimic", "frozen bundles on the MIMIC sample", ("workstation",), (), "cxr_audit.data.mimic:mimic_stage",
          "§4.6 Deferred external cohort B (MIMIC family)", freeze="F3",
          human_gate="MIMIC credentialing and agreements by 2026-11-06; S18 before S19, else deferred"),
    Stage("S19", "results-freeze", "results freeze record (needs S18 or MIMIC recorded as BLOCKED)", ("workstation",),
          ("S17",), "cxr_audit.provenance.manifest:results_freeze", "§14.2 Provenance requirements"),
    Stage("S20", "manuscript-bundle", "tables, figures, CLAIM and STARD-AI crosswalks, MDPI submission bundle",
          ("workstation",), ("S19",), "cxr_audit.eval.manuscript:manuscript_bundle",
          "§16 Expected tables, figures, supplementary artifacts"),
)

STAGE_BY_KEY: dict[str, Stage] = {**{s.id: s for s in STAGES}, **{s.name: s for s in STAGES}}
FREEZE_BY_ID: dict[str, Freeze] = {f.id: f for f in FREEZES}


def get_stage(key: str) -> Stage:
    """A stage by id (``S07``) or name (``finetune-full``)."""

    try:
        return STAGE_BY_KEY[key]
    except KeyError:
        raise KeyError(f"unknown stage {key!r}") from None


def graph_edges() -> list[tuple[str, str]]:
    """Directed edges between stage and freeze node ids."""

    edges = [(p, s.id) for s in STAGES for p in s.after]
    edges += [(s.freeze, s.id) for s in STAGES if s.freeze]
    edges += [(p, f.id) for f in FREEZES for p in f.after]
    return edges


def topological_order(nodes: Iterable[str] | None = None) -> list[str]:
    """Kahn order of all stage and freeze nodes (ties by id); raises ``ValueError`` on a cycle."""

    all_nodes = sorted(set(nodes) if nodes is not None else {s.id for s in STAGES} | {f.id for f in FREEZES})
    edges = graph_edges()
    unknown = {n for e in edges for n in e} - set(all_nodes)
    if unknown:
        raise ValueError(f"edges name unknown nodes {sorted(unknown)}")
    indegree = {n: 0 for n in all_nodes}
    for _, b in edges:
        indegree[b] += 1
    ready = sorted(n for n, d in indegree.items() if d == 0)
    order: list[str] = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for a, b in edges:
            if a == node:
                indegree[b] -= 1
                if indegree[b] == 0:
                    ready.append(b)
                    ready.sort()
    if len(order) != len(all_nodes):
        raise ValueError(f"the stage graph has a cycle among {sorted(set(all_nodes) - set(order))}")
    return order


def ancestors(node: str) -> set[str]:
    parents: dict[str, set[str]] = {}
    for a, b in graph_edges():
        parents.setdefault(b, set()).add(a)
    seen: set[str] = set()
    stack = [node]
    while stack:
        for p in parents.get(stack.pop(), ()):
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return seen


def required_freezes(key: str) -> tuple[str, ...]:
    """Every freeze (direct or inherited through predecessors) that must exist before ``key`` runs."""

    stage = get_stage(key)
    return tuple(f.id for f in FREEZES if f.id in ancestors(stage.id))


def format_graph() -> str:
    """Human-readable listing in ADR order, with each freeze printed before the first stage that needs it."""

    lines = [("CXR-TRANS-AUDIT v4 stage graph (ADR-0004 annex). A stage starts when its predecessors' acceptance "
              "checks pass."), ""]
    printed: set[str] = set()
    for stage in STAGES:
        if stage.freeze and stage.freeze not in printed:
            f = FREEZE_BY_ID[stage.freeze]
            lines.append(f"  -- {f.label} [{f.id}] ({f.kind}) marker {f.marker}: {f.summary}; after {', '.join(f.after)}")
            printed.add(f.id)
        gate = []
        if stage.freeze:
            gate.append(f"{FREEZE_BY_ID[stage.freeze].label} ({FREEZE_BY_ID[stage.freeze].marker})")
        if stage.human_gate:
            gate.append(f"human: {stage.human_gate}")
        writes = f"; writes {stage.writes_marker}" if stage.writes_marker else ""
        lines.append(f"{stage.id}  {stage.name:<18} {'/'.join(stage.where):<26} after: {', '.join(stage.after) or '-':<14}"
                     f" gate: {'; '.join(gate) or '-'}{writes}")
        lines.append(f"      {stage.summary}")
    for f in FREEZES:
        if f.id not in printed:
            lines.append(f"  -- {f.label} [{f.id}] ({f.kind}) marker {f.marker}: {f.summary}; after {', '.join(f.after)}")
    return "\n".join(lines)


def as_dict() -> dict[str, Any]:
    return {"stages": [{"id": s.id, "name": s.name, "summary": s.summary, "where": list(s.where), "after": list(s.after),
                        "freeze": s.freeze, "human_gate": s.human_gate, "writes_marker": s.writes_marker,
                        "entrypoint": s.entrypoint, "spec_section": s.spec_section} for s in STAGES],
            "freezes": [{"id": f.id, "label": f.label, "marker": f.marker, "kind": f.kind, "after": list(f.after),
                         "summary": f.summary} for f in FREEZES]}
