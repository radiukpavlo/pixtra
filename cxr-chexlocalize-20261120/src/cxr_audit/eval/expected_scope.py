"""S19 expected scope (SPECIFICATION.md §13.3, §15 S19): the members every Benjamini-Hochberg family F1-F8 must account
for, derived from frozen, hash-bound inputs and never from a result.

Contract: stream 3's request of 21 October 2026, 10:40 ("S19 expected-scope producer and consumer contract"), accepted
by Codex for an independent synthetic implementation only. Schema ``cxr_audit.expected_scope/1`` at
``<run_root>/results/EXPECTED_SCOPE.json``; ``eval.results_record`` and S20 consume it.

* Inputs, each read once, hashed as read, parsed from those bytes and rechecked on disk after the document is written
  and immediately before it becomes visible (:class:`Capture`; contract §2, Codex review of 73d153a, finding F2):
  the family-scope definition ``configs/v4/family_scope.yaml`` (:data:`DEFINITION_SCHEMA`); the protocol tag and its
  commit (the run root's ``PROTOCOL_TAG.json``) and ``SPECIFICATION.md``; the configuration closure; the semantic and
  estimator-partition registries; the frozen heads (a synthetic run's ``SYNTHETIC_RUN.json``, otherwise
  ``configs/base_model/heads.frozen.yaml``); the seed-17 S13 gate report of each factorial cell, read as the
  data-support or the reconstruction-gate eligibility (decision D-F12 chooses; nothing here does); and the MIMIC access
  status ``results/MIMIC_ACCESS_STATUS.json`` (:data:`ACCESS_SCHEMA`, proposed with this module). The recheck is a
  bounded observation, not an atomic snapshot of the inputs (Codex early review of e988c23, N1): each input is re-read
  and compared with the hash captured when it was first read, so a change restored between two observations, or one
  made after the last recheck, is not seen.
* The configuration closure (:func:`_closure`): ``study_v4.yaml``, every base and overlay file it names, every other
  ``configs/v4/*.yaml`` (the directory listing is captured too) and, transitively, every file a closure YAML file
  names by a path-valued scalar under ``configs/`` or ``registry/`` (``reason_codes_file: registry/reason_codes.yaml``
  is a reference; a comment, or free text that only mentions a path, is not). A referenced file that does not exist
  is listed as absent and must still be absent at publication. References outside ``configs/`` and ``registry/``
  (``docs/``, ``protocol/``) are not configuration and are not followed; the protocol itself is bound by its tag
  marker and ``SPECIFICATION.md``.
* Members are typed identities (:data:`IDENTITY`). ``planned_status`` is not part of the identity, so one identity
  appears once whatever its status and a changed status never makes a member look new. F6-F8 are the fixed SPEC §13.3
  memberships (``results_record.FAMILY_SCOPE``) and a definition may not mention them. F1-F5 are the product of the
  definition's axes inside the SPEC §13.1 coordinates (seed 17, a factorial cell, the family's partition); F2's cells
  are exactly the four seed-17 units of the nonlinear comparator (PI decision Q18). A planned
  MIMIC comparison of F3 is ``BLOCKED_DATA_ACCESS`` while access is blocked (A7-SCI-20261020-1521).
* Authority: synthetic truth comes from the inputs themselves (the definition, the access status and the run root's
  ``SYNTHETIC_RUN.json`` must agree), never from a caller flag. A definition that is not synthetic needs its SHA-256 in
  :data:`APPROVED_DEFINITIONS` and the D-F12 disposition in :data:`ELIGIBILITY_DECISION`. Both are empty until a PI
  decision and a reviewed amendment fill them, so real F3-F5 stop at :data:`PENDING_A7_FAMILY_SCOPE` and real F1-F2 at
  :data:`PENDING_D_F12`, at the producer and at every reader. No field of any document can declare its own authority.
* The document is published once in its canonical encoding (sorted keys, compact separators, members in identity order,
  one final LF): fsynced partial bytes become visible by an atomic no-overwrite hard link (Codex review of 73d153a,
  finding F1), so a different existing one, even one created during publication, is preserved, never replaced, and
  the partial is kept beside it as evidence. :func:`read_expected_scope`
  refuses any other encoding, unknown or missing fields, repeated keys, non-finite numbers, invalid enum, null or type
  combinations and repeated identities.
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from itertools import product
from pathlib import Path, PurePosixPath
from typing import Any

from cxr_audit.eval.results_record import (
    BH_Q,
    BLOCKED,
    BLOCKED_DECISION,
    BLOCKED_RULE,
    BLOCKED_SCOPE,
    DERIVED_FAMILIES,
    DERIVED_PARTITIONS,
    FACTORIAL,
    FAMILIES,
    FAMILY_SCOPE,
    ID_RE,
    NE_RULE,
    NONLINEAR_COMPARATOR_UNITS,
    PER_FEATURE_FAMILIES,
    RecordError,
    artifact_path_ok,
    contained,
)
from cxr_audit.provenance.hashing import canonical_json, is_sha256, sha256_bytes

SCOPE_SCHEMA = "cxr_audit.expected_scope/1"
DEFINITION_SCHEMA = "cxr_audit.family_scope_definition/1"
ACCESS_SCHEMA = "cxr_audit.mimic_access_status/1"
SCOPE_PATH = "results/EXPECTED_SCOPE.json"
DEFINITION_PATH = "configs/v4/family_scope.yaml"
ACCESS_PATH = "results/MIMIC_ACCESS_STATUS.json"
STUDY_CONFIG = "configs/v4/study_v4.yaml"
CLOSURE_SECTIONS = ("base_configs", "overlay")              # the inheritance study_v4.yaml declares
V4_CONFIGS = ("configs/v4", "*.yaml")                       # contract §2: configs/v4/*.yaml
REFERENCE_ROOTS = ("configs/", "registry/")                 # where a path-valued scalar is a configuration reference
REFERENCE_SUFFIXES = (".yaml", ".yml", ".csv", ".json", ".env")
REGISTRIES = ("registry/estimator_partition_registry.csv", "registry/semantic_registry.yaml")
SPECIFICATION = "SPECIFICATION.md"
PROTOCOL_TAG = "PROTOCOL_TAG.json"                          # provenance.gating.PROTOCOL_TAG (Freeze 1)
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")                    # provenance.gating's tag_commit form
GATE_PATH = "crossfit/{cell}/seed{seed}/semantic_gate.json"   # stageio S13 (Layout.crossfit / semantic_gate.json)
DATA_SUPPORT_ONLY_PRODUCER = "semantic_gate_data_support_only"   # stageio.fitting.DATA_SUPPORT_ONLY_PRODUCER
NOT_OBTAINED = "NOT_OBTAINED"                                    # stageio.fitting.NOT_OBTAINED
S13_RECONSTRUCTION_ITEMS = ("reconstruction", "not_fitted", "eligible_ranked")   # stageio.fitting, same name
SYNTHETIC_MARKER = "SYNTHETIC_RUN.json"                       # stageio.synthetic.MARKER
MARKER_SCHEMA = "cxr_audit.synthetic_run/1"
MARKER_HEADS = "heads_frozen"                                 # stageio.synthetic.HEADS_KEY
HEADS_FROZEN = "configs/base_model/heads.frozen.yaml"         # stageio.freeze.HEADS_FROZEN
HEADS_SCHEMA = "cxr_audit.heads_frozen/1"
HEADS_STATUS_FROZEN = "FROZEN"
CORE_HEAD = "Y_pcgr_core"
SEED = 17                                                     # SPEC §13.1: families use the seed-17 bundles only
IDENTITY = ("family", "estimand", "cell", "seed", "partition", "head", "target", "alternative", "metric")
MEMBER_FIELDS = (*IDENTITY, "planned_status")
PLANNED = "PLANNED"
PLANNED_STATUSES = (PLANNED, BLOCKED)
ACCESS_STATUSES = (BLOCKED, "AVAILABLE")
ELIGIBILITY_SOURCES = ("data_support", "reconstruction_gate")    # the two candidates of decision D-F12
ELIGIBLE = "eligible"
FIXED_FAMILIES = ("F6", "F7", "F8")
DEFINITION_FIELDS = ("schema", "synthetic", "eligibility_source", "families")
FAMILY_FIELDS = ("estimand", "cells", "seeds", "partitions", "heads", "targets", "alternatives", "metrics")
ACCESS_FIELDS = ("schema", "synthetic", "status", "decision")
SCOPE_FIELDS = ("schema", "synthetic", "eligibility_source", "rules", "inputs", "families")
INPUT_FIELDS = ("definition", "protocol", "specification", "config", "registry", "absent_references", "heads",
                "eligibility", "access")
REF_FIELDS = ("root", "path", "sha256")
PROTOCOL_FIELDS = (*REF_FIELDS, "tag", "tag_commit")
ROOTS = ("repo", "run")
RULES = {"q": BH_Q, "ne_rule": NE_RULE, "blocked_rule": BLOCKED_RULE, "blocked_decision": BLOCKED_DECISION}
PENDING_A7_FAMILY_SCOPE = "PENDING_A7_FAMILY_SCOPE"
PENDING_D_F12 = "PENDING_D_F12"
# The SHA-256 of each PI-approved family-scope definition, mapped to its amendment row, and the D-F12 disposition as
# (eligibility source, decision record). Neither exists: they change only through a PI decision and a reviewed
# amendment, never at run time and never from a document's own fields.
APPROVED_DEFINITIONS: Mapping[str, str] = {}
ELIGIBILITY_DECISION: tuple[str, str] | None = None


class ScopeError(RecordError):
    """An expected-scope input or document is missing, malformed, unbound or held."""


# --- strict parsing ------------------------------------------------------------------------------------------------

def _unique(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ScopeError(f"repeated key {key!r}")
        obj[key] = value
    return obj


def _nonfinite(token: str) -> Any:
    raise ScopeError(f"non-finite number {token}")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ScopeError(f"non-finite number {text}")
    return value


def strict_json(raw: bytes, source: str) -> Any:
    """UTF-8 JSON with no repeated key and no NaN or infinity (also none overflowing to infinity)."""

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_nonfinite,
                          parse_float=_finite_float)
    except ScopeError as exc:
        raise ScopeError(f"{source}: {exc}") from None
    except (UnicodeDecodeError, ValueError) as exc:
        raise ScopeError(f"{source}: not strict UTF-8 JSON ({type(exc).__name__})") from None


@functools.cache
def _yaml_loader() -> type:
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    def mapping(loader: Any, node: Any) -> dict[Any, Any]:
        seen: list[Any] = []
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":      # a merge key (<<): explicit keys may override merged
                continue                                        # ones; the merged mapping is checked as itself
            key = loader.construct_object(key_node, deep=True)
            if key in seen:
                raise ScopeError(f"repeated key {key!r}")
            seen.append(key)
        return loader.construct_mapping(node, deep=True)

    Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    return Loader


def _plain(value: Any, source: str) -> Any:
    """JSON-typed YAML only: string keys, finite numbers, no dates, sets or other implicit types."""

    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ScopeError(f"{source}: the key {key!r} is not a string")
            _plain(item, source)
    elif isinstance(value, list):
        for item in value:
            _plain(item, source)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ScopeError(f"{source}: non-finite number {value}")
    elif value is not None and not isinstance(value, (str, int, float)):
        raise ScopeError(f"{source}: the value {value!r} is not a JSON type")
    return value


def strict_yaml(raw: bytes, source: str) -> Any:
    import yaml

    try:
        data = yaml.load(raw.decode("utf-8"), Loader=_yaml_loader())        # a SafeLoader subclass
    except ScopeError as exc:
        raise ScopeError(f"{source}: {exc}") from None
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ScopeError(f"{source}: not strict UTF-8 YAML ({type(exc).__name__})") from None
    return _plain(data, source)


def _exact(data: Any, fields: Sequence[str], where: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping) or sorted(data) != sorted(fields):
        got = sorted(data) if isinstance(data, Mapping) else type(data).__name__
        raise ScopeError(f"{where}: the fields {got} are not exactly {sorted(fields)}")
    return data


def _name(value: Any) -> bool:
    return isinstance(value, str) and bool(ID_RE.match(value))


def _names(value: Any) -> bool:
    """A non-empty list of distinct identifier strings."""

    return isinstance(value, list) and bool(value) and all(_name(v) for v in value) and len(set(value)) == len(value)


# --- captured inputs -----------------------------------------------------------------------------------------------

class Capture:
    """Every input read once from inside its root (no symbolic link, junction or escape): the bytes are hashed as
    read, parsed from those bytes and kept; :meth:`recheck` re-reads every file, and confirms every file that was
    absent is still absent and every directory listing is unchanged, before anything is published. Each recheck is an
    observation at one moment, not an atomic snapshot: it cannot see a change restored before it, or one after it."""

    def __init__(self, roots: Mapping[str, Path]) -> None:
        self.roots = dict(roots)
        self.files: dict[tuple[str, str], tuple[bytes, str]] = {}
        self.absent: set[tuple[str, str]] = set()
        self.listings: dict[tuple[str, str, str], tuple[str, ...]] = {}

    def _list(self, root: str, rel: str, pattern: str) -> tuple[str, ...]:
        directory = contained(self.roots[root], rel)
        if not directory.is_dir():
            raise ScopeError(f"{root}:{rel} is not a directory")
        return tuple(sorted(f"{rel}/{p.name}" for p in directory.glob(pattern)))

    def listing(self, root: str, rel: str, pattern: str) -> tuple[str, ...]:
        """The paths matching ``pattern`` directly inside the directory ``rel``, sorted; the listing is rechecked."""

        if (root, rel, pattern) not in self.listings:
            self.listings[(root, rel, pattern)] = self._list(root, rel, pattern)
        return self.listings[(root, rel, pattern)]

    def exists(self, root: str, rel: str) -> bool:
        path = contained(self.roots[root], rel)
        if path.exists():
            return True
        self.absent.add((root, rel))
        return False

    def read(self, root: str, rel: str) -> tuple[bytes, dict[str, str]]:
        if (root, rel) not in self.files:
            path = contained(self.roots[root], rel)
            if not path.is_file():
                raise ScopeError(f"{root}:{rel} is missing")
            raw = path.read_bytes()
            self.files[(root, rel)] = (raw, sha256_bytes(raw))
        raw, digest = self.files[(root, rel)]
        return raw, {"root": root, "path": rel, "sha256": digest}

    def recheck(self) -> None:
        changed = []
        for (root, rel), (_, digest) in sorted(self.files.items()):
            try:
                path = contained(self.roots[root], rel)
                same = path.is_file() and sha256_bytes(path.read_bytes()) == digest
            except (OSError, RecordError):
                same = False
            if not same:
                changed.append(f"{root}:{rel}")
        for root, rel in sorted(self.absent):
            try:
                appeared = contained(self.roots[root], rel).exists()
            except (OSError, RecordError):
                appeared = True
            if appeared:
                changed.append(f"{root}:{rel} (appeared)")
        for (root, rel, pattern), names in sorted(self.listings.items()):
            try:
                same = self._list(root, rel, pattern) == names
            except (OSError, RecordError):
                same = False
            if not same:
                changed.append(f"{root}:{rel}/{pattern} (listing)")
        if changed:
            raise ScopeError(f"inputs changed after they were read, so nothing is published: {changed}")


# --- members -------------------------------------------------------------------------------------------------------

def member(family: str, estimand: str, cell: str, seed: int, partition: str, *, head: str | None = None,
           target: str | None = None, alternative: str | None = None, metric: str | None = None,
           planned_status: str = PLANNED) -> dict[str, Any]:
    return {"family": family, "estimand": estimand, "cell": cell, "seed": seed, "partition": partition, "head": head,
            "target": target, "alternative": alternative, "metric": metric, "planned_status": planned_status}


def identity(m: Mapping[str, Any]) -> tuple[Any, ...]:
    """A member's identity: every field but ``planned_status``."""

    return tuple(m.get(f) for f in IDENTITY)


def estimate_identity(family: str, est: Mapping[str, Any]) -> tuple[Any, ...]:
    """The identity a record estimate takes as a member of ``family`` (its ``feature`` is the member's target)."""

    return (family, est.get("estimand"), est.get("cell"), est.get("seed"), est.get("partition"), est.get("head"),
            est.get("feature"), est.get("alternative"), est.get("metric"))


def _order(m: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple("" if v is None else str(v) for v in identity(m))


def sort_members(members: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(m) for m in sorted(members, key=_order)]


def fixed_members() -> dict[str, list[dict[str, Any]]]:
    """F6-F8: the SPEC §13.3 memberships, all planned, at seed 17 on internal test."""

    return {fam: sort_members([member(fam, spec["estimand"], spec["cell"], SEED, "test", head=spec.get("head"))
                               for spec in FAMILY_SCOPE[fam].values()]) for fam in FIXED_FAMILIES}


# --- inputs --------------------------------------------------------------------------------------------------------

def _definition(data: Any) -> Mapping[str, Any]:
    """The family-scope definition: exactly its fields, F1-F5 only, each axis typed and inside the SPEC §13.1
    coordinates. F1 and F2 take their targets from the eligibility source and F1-F3 compare one target per member."""

    where = DEFINITION_PATH
    _exact(data, DEFINITION_FIELDS, where)
    if data["schema"] != DEFINITION_SCHEMA:
        raise ScopeError(f"{where}: schema {data['schema']!r} is not {DEFINITION_SCHEMA}")
    if not isinstance(data["synthetic"], bool):
        raise ScopeError(f"{where}: synthetic must be a Boolean")
    if data["eligibility_source"] not in ELIGIBILITY_SOURCES:
        raise ScopeError(f"{where}: eligibility_source {data['eligibility_source']!r} is not one of "
                         f"{ELIGIBILITY_SOURCES} (decision D-F12)")
    families = data["families"]
    if not isinstance(families, Mapping) or sorted(families) != sorted(DERIVED_FAMILIES):
        got = sorted(families) if isinstance(families, Mapping) else families
        raise ScopeError(f"{where}: families must be exactly {sorted(DERIVED_FAMILIES)}, not {got}; F6-F8 are the "
                         "fixed SPEC §13.3 memberships, never a definition's")
    for fam, spec in families.items():
        at = f"{where}: families/{fam}"
        _exact(spec, FAMILY_FIELDS, at)
        if spec["estimand"] != DERIVED_FAMILIES[fam]:
            raise ScopeError(f"{at}: estimand {spec['estimand']!r} is not {DERIVED_FAMILIES[fam]!r}")
        if not _names(spec["cells"]) or not set(spec["cells"]) <= set(FACTORIAL):
            raise ScopeError(f"{at}: cells must be distinct factorial cells {FACTORIAL}")
        units = sorted(cell for cell, seed in NONLINEAR_COMPARATOR_UNITS if seed == SEED)
        if fam == "F2" and sorted(spec["cells"]) != units:
            raise ScopeError(f"{at}: cells must be exactly the nonlinear comparator's units {units} at seed {SEED} "
                             "(PI decision Q18, record 20261023-1343)")
        if spec["seeds"] != [SEED] or type(spec["seeds"][0]) is not int:
            raise ScopeError(f"{at}: seeds must be [{SEED}] (SPEC §13.1: other seeds are descriptive, never a member)")
        if not _names(spec["partitions"]) or not set(spec["partitions"]) <= set(DERIVED_PARTITIONS[fam]):
            raise ScopeError(f"{at}: partitions must be distinct partitions of {DERIVED_PARTITIONS[fam]}")
        for axis in ("heads", "alternatives", "metrics"):
            if spec[axis] is not None and not _names(spec[axis]):
                raise ScopeError(f"{at}: {axis} must be null or a non-empty list of distinct names")
        targets = spec["targets"]
        if not (targets == ELIGIBLE or targets is None or _names(targets)):
            raise ScopeError(f"{at}: targets must be {ELIGIBLE!r}, null or a non-empty list of distinct names")
        if fam in ("F1", "F2") and targets != ELIGIBLE:
            raise ScopeError(f"{at}: targets must be {ELIGIBLE!r}: F1 and F2 compare every eligible target "
                             "(SPEC §3.3), from the eligibility source")
        if fam in PER_FEATURE_FAMILIES and targets is None:
            raise ScopeError(f"{at}: targets cannot be null: {fam} compares one target per member")
    return data


def _run_truth(cap: Capture) -> bool:
    """A run root holding ``SYNTHETIC_RUN.json`` is synthetic, one without it is real."""

    if not cap.exists("run", SYNTHETIC_MARKER):
        return False
    raw, _ = cap.read("run", SYNTHETIC_MARKER)
    data = strict_json(raw, SYNTHETIC_MARKER)
    if not isinstance(data, Mapping) or data.get("schema") != MARKER_SCHEMA or data.get("synthetic") is not True:
        raise ScopeError(f"{SYNTHETIC_MARKER} is not a {MARKER_SCHEMA} marker with synthetic true")
    return True


def check_authority(definition_sha256: Any, eligibility_source: Any) -> None:
    """The holds on a scope that is not synthetic: a definition is real only when its SHA-256 is in
    :data:`APPROVED_DEFINITIONS` and its eligibility source is the D-F12 disposition."""

    held = []
    if definition_sha256 not in APPROVED_DEFINITIONS:
        held.append(f"{PENDING_A7_FAMILY_SCOPE}: no PI-approved family-scope definition exists (SPEC §13.3 names F3, "
                    f"F4 and F5 but defines no members), and the definition {definition_sha256} is in no amendment")
    if ELIGIBILITY_DECISION is None or ELIGIBILITY_DECISION[0] != eligibility_source:
        held.append(f"{PENDING_D_F12}: the eligibility source of F1 and F2 (data-support or reconstruction gate) "
                    "awaits decision D-F12")
    if held:
        raise ScopeError("; ".join(held))


def _references(data: Any) -> set[str]:
    """The path-valued scalars of a parsed YAML document: a whole string naming a file under ``configs/`` or
    ``registry/`` (a clean relative path, no whitespace, a configuration suffix). Comments never reach the parsed
    document, and free text that only mentions a path is not a reference."""

    if isinstance(data, Mapping):
        return set().union(*(_references(v) for v in data.values()))
    if isinstance(data, list):
        return set().union(*(_references(v) for v in data))
    if isinstance(data, str) and data.startswith(REFERENCE_ROOTS) and artifact_path_ok(data) \
            and not any(c.isspace() for c in data) and PurePosixPath(data).suffix in REFERENCE_SUFFIXES:
        return {data}
    return set()


def _closure(cap: Capture) -> tuple[list[dict[str, str]], list[dict[str, str]], list[str]]:
    """The configuration closure (module docstring) by bytes, as its ``configs/`` files, its ``registry/`` files and
    the referenced paths that do not exist. ``study_v4.yaml``, the files it names, every other ``configs/v4/*.yaml``
    and both registries must exist; ``study_v4.yaml``'s factorial cells and primary seed must be the ones the families
    are defined on."""

    raw, _ = cap.read("repo", STUDY_CONFIG)
    study = strict_yaml(raw, STUDY_CONFIG)
    if not isinstance(study, Mapping):
        raise ScopeError(f"{STUDY_CONFIG} is not a mapping")
    required = {STUDY_CONFIG, *REGISTRIES, *(p for p in cap.listing("repo", *V4_CONFIGS) if p != DEFINITION_PATH)}
    for section in CLOSURE_SECTIONS:
        entries = study.get(section)
        if not isinstance(entries, Mapping) or not entries or not all(
                isinstance(v, str) and artifact_path_ok(v) and v.startswith("configs/") for v in entries.values()):
            raise ScopeError(f"{STUDY_CONFIG}: {section} must name configuration files under configs/")
        required |= set(entries.values())
    cells = study.get("cells")
    ids = [c.get("id") for c in cells] if isinstance(cells, list) and all(isinstance(c, Mapping) for c in cells) \
        else None
    if ids != list(FACTORIAL):
        raise ScopeError(f"{STUDY_CONFIG}: the factorial cells {ids} are not {list(FACTORIAL)}")
    seeds = study.get("seeds")
    primary = seeds.get("primary_bundle") if isinstance(seeds, Mapping) else None
    if type(primary) is not int or primary != SEED:
        raise ScopeError(f"{STUDY_CONFIG}: seeds.primary_bundle {primary!r} is not {SEED}")
    refs: dict[str, dict[str, str]] = {}
    absent: set[str] = set()
    pending = sorted(required)
    while pending:
        rel = pending.pop()
        if rel in refs or rel in absent or rel == DEFINITION_PATH:      # the definition is bound as itself
            continue
        if not cap.exists("repo", rel):
            if rel in required:
                raise ScopeError(f"repo:{rel} is missing")
            absent.add(rel)
            continue
        raw, refs[rel] = cap.read("repo", rel)
        if PurePosixPath(rel).suffix in (".yaml", ".yml"):
            pending.extend(sorted(_references(strict_yaml(raw, rel))))
    return ([refs[p] for p in sorted(refs) if p.startswith("configs/")],
            [refs[p] for p in sorted(refs) if p.startswith("registry/")], sorted(absent))


def _protocol(cap: Capture) -> dict[str, Any]:
    """The run root's Freeze 1 marker, read as :class:`provenance.gating.ProtocolTagMarker` (exactly its fields, the
    protocol tag and a 40-hex commit): its bytes are bound, with the tag and commit they record."""

    from cxr_audit.provenance import gating

    raw, ref = cap.read("run", PROTOCOL_TAG)
    data = strict_json(raw, PROTOCOL_TAG)
    try:
        if not isinstance(data, dict) or data.get("marker") != PROTOCOL_TAG:
            raise TypeError("wrong or missing marker kind")
        marker = gating.ProtocolTagMarker(**{k: v for k, v in data.items() if k != "marker"})
        marker.validate()
    except (TypeError, gating.MarkerInvalid) as exc:
        raise ScopeError(f"{PROTOCOL_TAG}: not a protocol tag marker ({exc})") from None
    return {**ref, "tag": marker.tag, "tag_commit": marker.tag_commit}


def _heads(cap: Capture, synthetic: bool) -> tuple[tuple[str, ...], dict[str, str]]:
    """The frozen head order (the whole document is bound; stream 1's reader checks the rest at S14)."""

    if synthetic:
        raw, ref = cap.read("run", SYNTHETIC_MARKER)
        source, data = f"{SYNTHETIC_MARKER} ({MARKER_HEADS})", strict_json(raw, SYNTHETIC_MARKER).get(MARKER_HEADS)
    else:
        raw, ref = cap.read("repo", HEADS_FROZEN)
        source, data = HEADS_FROZEN, strict_yaml(raw, HEADS_FROZEN)
    if not isinstance(data, Mapping) or data.get("schema") != HEADS_SCHEMA \
            or data.get("heads_status") != HEADS_STATUS_FROZEN:
        raise ScopeError(f"{source}: not a {HEADS_SCHEMA} document with heads_status {HEADS_STATUS_FROZEN}")
    order = data.get("head_order")
    if not _names(order) or order[0] != CORE_HEAD:
        raise ScopeError(f"{source}: head_order must list distinct heads starting with {CORE_HEAD}")
    return tuple(order), ref


def _data_support_only(gate: Mapping[str, Any], rel: str) -> None:
    """A report that names a producer must be the data-support-only S13 report (PI FINAL 20261111-1951 item 2) with
    all three reconstruction-gate items NOT_OBTAINED; otherwise it is refused, never read as a joint report
    (stageio.fitting.is_data_support_only, restated here without the import)."""

    if gate["producer"] != DATA_SUPPORT_ONLY_PRODUCER:
        raise ScopeError(f"{rel}: the S13 report names an unknown producer {gate['producer']!r}")
    filled = [k for k in S13_RECONSTRUCTION_ITEMS if gate.get(k) != NOT_OBTAINED]
    if filled:
        raise ScopeError(f"{rel}: a {DATA_SUPPORT_ONLY_PRODUCER} report fills {filled}, which stay NOT_OBTAINED")


def _eligibility(cap: Capture, source: str, *, producer_aware: bool = False) -> tuple[dict[str, tuple[str, ...]],
                                                                                        dict[str, dict[str, str]]]:
    """Each factorial cell's seed-17 S13 gate report: ``data_support`` reads the targets that passed the data-support
    gates, ``reconstruction_gate`` its ``eligible_ranked`` (those that also passed the reconstruction gate).

    The default reads every report as at main 482db2d; F2 (``stageio.nonlinear.f2_eligible_targets``) uses it, so F2's
    reader is unchanged (PI FINAL 20261111-2027 item 2). ``producer_aware`` is S19's own reading (the producer only):
    a report that names a producer is discriminated first and checked by :func:`_data_support_only`, refused if
    malformed or of an unknown producer, and never falls back to the joint reader. A valid data-support-only report
    is admitted only under ``data_support``, where the cell's members come from its ``support``. Under
    ``reconstruction_gate`` it is refused with the message of main (PI FINAL 20261111-2027 item 3, Q8 = (d)).
    Producer-absent joint reports are read as at main in both modes."""

    eligible, refs = {}, {}
    for cell in FACTORIAL:
        rel = GATE_PATH.format(cell=cell, seed=SEED)
        raw, refs[cell] = cap.read("run", rel)
        gate = strict_json(raw, rel)
        if not isinstance(gate, Mapping) or gate.get("stage") != "S13" or gate.get("cell") != cell \
                or type(gate.get("seed")) is not int or gate["seed"] != SEED:
            raise ScopeError(f"{rel}: not the S13 gate report of {cell} at seed {SEED}")
        support = gate.get("support")
        if not isinstance(support, list) or not all(
                isinstance(s, Mapping) and _name(s.get("target")) and isinstance(s.get("passed"), bool)
                for s in support) or len({s["target"] for s in support}) != len(support):
            raise ScopeError(f"{rel}: support must list distinct targets, each with a Boolean passed")
        passed = tuple(s["target"] for s in support if s["passed"])
        unranked = f"{rel}: eligible_ranked must list distinct targets that passed the data-support gates"
        if producer_aware and "producer" in gate:          # S19 only: the producer first, never the joint reader
            _data_support_only(gate, rel)
            if source != "data_support":
                raise ScopeError(unranked)
            eligible[cell] = passed
            continue
        ranked = gate.get("eligible_ranked")
        if not isinstance(ranked, list) or not all(_name(t) for t in ranked) or len(set(ranked)) != len(ranked) \
                or not set(ranked) <= set(passed):
            raise ScopeError(unranked)
        eligible[cell] = passed if source == "data_support" else tuple(ranked)
    return eligible, refs


def _access(cap: Capture, synthetic: bool) -> tuple[str, dict[str, str]]:
    raw, ref = cap.read("run", ACCESS_PATH)
    data = _exact(strict_json(raw, ACCESS_PATH), ACCESS_FIELDS, ACCESS_PATH)
    if data["schema"] != ACCESS_SCHEMA or data["synthetic"] is not synthetic or data["status"] not in ACCESS_STATUSES \
            or not (isinstance(data["decision"], str) and data["decision"].strip()):
        raise ScopeError(f"{ACCESS_PATH}: needs schema {ACCESS_SCHEMA}, synthetic {synthetic}, a status of "
                         f"{ACCESS_STATUSES} and the decision it records")
    return data["status"], ref


def _derived(fam: str, spec: Mapping[str, Any], eligible: Mapping[str, Sequence[str]], heads: Sequence[str],
             access: str) -> list[dict[str, Any]]:
    if spec["heads"] is not None and not set(spec["heads"]) <= set(heads):
        raise ScopeError(f"{DEFINITION_PATH}: families/{fam}: heads {spec['heads']} are not all frozen heads {heads}")
    out = []
    for cell, seed, part in product(spec["cells"], spec["seeds"], spec["partitions"]):
        targets = eligible[cell] if spec["targets"] == ELIGIBLE else spec["targets"] or [None]
        status = BLOCKED if part in BLOCKED_SCOPE.get(fam, ()) and access == BLOCKED else PLANNED
        for head, target, alternative, metric in product(spec["heads"] or [None], targets,
                                                         spec["alternatives"] or [None], spec["metrics"] or [None]):
            out.append(member(fam, spec["estimand"], cell, seed, part, head=head, target=target,
                              alternative=alternative, metric=metric, planned_status=status))
    return sort_members(out)


# --- the document --------------------------------------------------------------------------------------------------

def scope_bytes(doc: Mapping[str, Any]) -> bytes:
    """The canonical encoding, the only one a reader accepts."""

    return (canonical_json(doc) + "\n").encode("utf-8")


def scope_sha256(doc: Mapping[str, Any]) -> str:
    """The SHA-256 the record (``run.expected_scope_sha256``) and ``RESULTS_FREEZE.json`` bind."""

    return sha256_bytes(scope_bytes(doc))


def _ref(ref: Any, where: str, bad: list[str], root: str, path: str | None = None,
         fields: Sequence[str] = REF_FIELDS) -> None:
    if not isinstance(ref, Mapping) or sorted(ref) != sorted(fields) or ref["root"] != root \
            or not artifact_path_ok(ref["path"]) or (path is not None and ref["path"] != path) \
            or not is_sha256(ref["sha256"]):
        bad.append(f"{where}: needs exactly the fields {sorted(fields)}, root {root!r}, path "
                   f"{path or '<a clean relative path>'!r} and a SHA-256")


def _check_inputs(inputs: Any, synthetic: Any, bad: list[str]) -> None:
    from cxr_audit.provenance.gating import PROTOCOL_TAG_NAME

    where = f"{SCOPE_PATH}: inputs"
    if not isinstance(inputs, Mapping) or sorted(inputs) != sorted(INPUT_FIELDS):
        bad.append(f"{where}: the fields must be exactly {sorted(INPUT_FIELDS)}")
        return
    _ref(inputs["definition"], f"{where}/definition", bad, "repo", DEFINITION_PATH)
    protocol = inputs["protocol"]
    _ref(protocol, f"{where}/protocol", bad, "run", PROTOCOL_TAG, PROTOCOL_FIELDS)
    commit = protocol.get("tag_commit") if isinstance(protocol, Mapping) else None
    if not isinstance(protocol, Mapping) or protocol.get("tag") != PROTOCOL_TAG_NAME \
            or not (isinstance(commit, str) and COMMIT_RE.match(commit)):
        bad.append(f"{where}/protocol: needs the tag {PROTOCOL_TAG_NAME} and its 40-hex commit")
    _ref(inputs["specification"], f"{where}/specification", bad, "repo", SPECIFICATION)
    bound: set[str] = set()
    for field, prefix, required in (("config", "configs/", (STUDY_CONFIG,)), ("registry", "registry/", REGISTRIES)):
        refs = inputs[field]
        if not isinstance(refs, list) or not refs:
            bad.append(f"{where}/{field}: needs the bound {prefix} files")
            continue
        for k, ref in enumerate(refs):
            _ref(ref, f"{where}/{field}/{k}", bad, "repo")
        paths = [ref.get("path") for ref in refs if isinstance(ref, Mapping)]
        if not all(isinstance(p, str) and p.startswith(prefix) for p in paths) or paths != sorted(set(paths)) \
                or not set(required) <= set(paths):
            bad.append(f"{where}/{field}: distinct {prefix} files in path order, {list(required)} among them")
        bound |= {p for p in paths if isinstance(p, str)}
    absent = inputs["absent_references"]
    if not isinstance(absent, list) or not all(isinstance(p, str) and artifact_path_ok(p)
                                               and p.startswith(REFERENCE_ROOTS) for p in absent) \
            or absent != sorted(set(absent)) or set(absent) & bound:
        bad.append(f"{where}/absent_references: distinct referenced configs/ or registry/ paths in path order, none "
                   "of them bound")
    root, path = ("run", SYNTHETIC_MARKER) if synthetic is True else ("repo", HEADS_FROZEN)
    _ref(inputs["heads"], f"{where}/heads", bad, root, path)
    gates = inputs["eligibility"]
    if not isinstance(gates, Mapping) or sorted(gates) != sorted(FACTORIAL):
        bad.append(f"{where}/eligibility: one gate report for each of {FACTORIAL}")
    else:
        for cell in FACTORIAL:
            _ref(gates[cell], f"{where}/eligibility/{cell}", bad, "run", GATE_PATH.format(cell=cell, seed=SEED))
    _ref(inputs["access"], f"{where}/access", bad, "run", ACCESS_PATH)


def _check_member(fam: str, m: Mapping[str, Any], where: str, bad: list[str]) -> None:
    if m["family"] != fam:
        bad.append(f"{where}: family {m['family']!r} is not {fam}")
    if type(m["seed"]) is not int or m["seed"] != SEED:
        bad.append(f"{where}: seed must be the integer {SEED}")
    for f in ("head", "target", "alternative", "metric"):
        if m[f] is not None and not _name(m[f]):
            bad.append(f"{where}: {f} must be null or a name")
    if m["planned_status"] not in PLANNED_STATUSES:
        bad.append(f"{where}: planned_status {m['planned_status']!r} is not one of {PLANNED_STATUSES}")
    elif m["planned_status"] == BLOCKED and m["partition"] not in BLOCKED_SCOPE.get(fam, ()):
        bad.append(f"{where}: only a planned MIMIC comparison of F3 can be {BLOCKED} ({BLOCKED_DECISION})")
    if fam in DERIVED_FAMILIES:
        if m["estimand"] != DERIVED_FAMILIES[fam] or m["cell"] not in FACTORIAL \
                or m["partition"] not in DERIVED_PARTITIONS[fam]:
            bad.append(f"{where}: needs estimand {DERIVED_FAMILIES[fam]!r}, a factorial cell and a partition of "
                       f"{DERIVED_PARTITIONS[fam]}")
        if fam in PER_FEATURE_FAMILIES and m["target"] is None:
            bad.append(f"{where}: {fam} compares one target per member, so target cannot be null")


def check_expected_scope(doc: Any) -> dict[str, Any]:
    """Every check of a ``cxr_audit.expected_scope/1`` document short of its encoding: exactly its fields at every
    level, typed members inside their family's coordinates, each identity once whatever its planned status, members in
    identity order, F6-F8 exactly the fixed memberships and, unless synthetic, :func:`check_authority`."""

    if not isinstance(doc, Mapping) or sorted(doc) != sorted(SCOPE_FIELDS):
        got = sorted(doc) if isinstance(doc, Mapping) else type(doc).__name__
        raise ScopeError(f"{SCOPE_PATH}: the fields {got} are not exactly {sorted(SCOPE_FIELDS)}")
    bad: list[str] = []
    if doc["schema"] != SCOPE_SCHEMA:
        bad.append(f"{SCOPE_PATH}: schema {doc['schema']!r} is not {SCOPE_SCHEMA}")
    if not isinstance(doc["synthetic"], bool):
        bad.append(f"{SCOPE_PATH}: synthetic must be a Boolean")
    if doc["eligibility_source"] not in ELIGIBILITY_SOURCES:
        bad.append(f"{SCOPE_PATH}: eligibility_source must be one of {ELIGIBILITY_SOURCES}")
    rules = doc["rules"]
    if not isinstance(rules, Mapping) or sorted(rules) != sorted(RULES) or any(
            type(rules[k]) is not type(v) or rules[k] != v for k, v in RULES.items()):
        bad.append(f"{SCOPE_PATH}: rules must be exactly {RULES}")
    _check_inputs(doc["inputs"], doc["synthetic"], bad)
    families = doc["families"]
    if not isinstance(families, Mapping) or sorted(families) != sorted(FAMILIES):
        raise ScopeError("; ".join([*bad, f"{SCOPE_PATH}: families must be exactly {list(FAMILIES)}"]))
    fixed = fixed_members()
    for fam in FAMILIES:
        members = families[fam]
        if not isinstance(members, list):
            bad.append(f"{SCOPE_PATH}: families/{fam} must be a list of members")
            continue
        seen: set[tuple[Any, ...]] = set()
        typed = True
        for k, m in enumerate(members):
            where = f"{SCOPE_PATH}: families/{fam}/{k}"
            if not isinstance(m, Mapping) or sorted(m) != sorted(MEMBER_FIELDS):
                bad.append(f"{where}: the fields must be exactly {sorted(MEMBER_FIELDS)}")
                typed = False
                continue
            _check_member(fam, m, where, bad)
            key = identity(m)
            try:
                repeated = key in seen
            except TypeError:                   # an unhashable field value: already reported by _check_member
                typed = False
                continue
            if repeated:
                bad.append(f"{where}: the identity {key} is listed twice (an identity appears once, whatever its "
                           "planned_status)")
            seen.add(key)
        if typed and members != sort_members(members):
            bad.append(f"{SCOPE_PATH}: families/{fam} is not in identity order")
        if fam in fixed and members != fixed[fam]:
            bad.append(f"{SCOPE_PATH}: families/{fam} must be exactly the fixed SPEC §13.3 membership")
    if bad:
        raise ScopeError(f"{len(bad)} expected-scope problem(s): " + "; ".join(bad[:25]))
    if doc["synthetic"] is False:
        check_authority(doc["inputs"]["definition"]["sha256"], doc["eligibility_source"])
    return dict(doc)


def read_expected_scope(path: str | os.PathLike[str]) -> dict[str, Any]:
    """The expected scope at ``path`` (already contained in its run root): strict JSON, every check of
    :func:`check_expected_scope`, and exactly its canonical encoding."""

    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ScopeError(f"{SCOPE_PATH} is missing: S19 has not bound the expected scope")
    raw = path.read_bytes()
    doc = check_expected_scope(strict_json(raw, SCOPE_PATH))
    if raw != scope_bytes(doc):
        raise ScopeError(f"{SCOPE_PATH} is not in its canonical encoding (sorted keys, compact separators, one LF)")
    return doc


# --- producer ------------------------------------------------------------------------------------------------------

def build_expected_scope(run_root: str | os.PathLike[str], *, repo_root: str | os.PathLike[str] | None = None
                         ) -> tuple[dict[str, Any], Capture]:
    """The expected scope of the run at ``run_root`` and the captured inputs it was derived from (nothing is
    written). ``repo_root`` (default: this checkout) holds the definition, the configuration and the real heads."""

    from cxr_audit.config import repo_root as checkout

    cap = Capture({"repo": Path(repo_root) if repo_root is not None else checkout(), "run": Path(run_root)})
    raw, definition_ref = cap.read("repo", DEFINITION_PATH)
    definition = _definition(strict_yaml(raw, DEFINITION_PATH))
    synthetic = _run_truth(cap)
    if definition["synthetic"] is not synthetic:
        raise ScopeError(f"{DEFINITION_PATH} says synthetic {definition['synthetic']}, but the run root "
                         f"{'holds' if synthetic else 'has no'} {SYNTHETIC_MARKER}: a scope is never promoted or "
                         "demoted across synthetic truth")
    if not synthetic:
        check_authority(definition_ref["sha256"], definition["eligibility_source"])
    config, registry, absent = _closure(cap)
    protocol = _protocol(cap)
    specification = cap.read("repo", SPECIFICATION)[1]
    heads, heads_ref = _heads(cap, synthetic)
    eligible, gates = _eligibility(cap, definition["eligibility_source"], producer_aware=True)
    access, access_ref = _access(cap, synthetic)
    families = {fam: _derived(fam, spec, eligible, heads, access) for fam, spec in definition["families"].items()}
    families.update(fixed_members())
    doc = {"schema": SCOPE_SCHEMA, "synthetic": synthetic, "eligibility_source": definition["eligibility_source"],
           "rules": dict(RULES),
           "inputs": {"definition": definition_ref, "protocol": protocol, "specification": specification,
                      "config": config, "registry": registry, "absent_references": absent, "heads": heads_ref,
                      "eligibility": gates, "access": access_ref},
           "families": {fam: families[fam] for fam in FAMILIES}}
    return check_expected_scope(doc), cap


def _same(out: Path, data: bytes) -> bool:
    return not out.is_symlink() and out.is_file() and out.read_bytes() == data


def publish_expected_scope(run_root: str | os.PathLike[str], doc: Mapping[str, Any], cap: Capture) -> str:
    """Write the canonical document once: ``"published"``, or ``"reused"`` when an identical one is already there.
    The bytes go to a partial file and are fsynced and read back, every captured input is rechecked, and only then
    does an atomic no-overwrite hard link make them visible (Codex review of 73d153a, finding F1). A different
    existing document, one created at any moment of publication included, is preserved and refused, with the partial
    kept beside it as evidence. An input that either recheck finds changed (before the write, and after it immediately
    before the link) publishes nothing; a change restored between two observations, or made between the last recheck
    and the link, is not detected: the rechecks are bounded observations, not an atomic snapshot of the inputs."""

    import tempfile

    from cxr_audit.provenance.status import fsync_dir

    data = scope_bytes(check_expected_scope(doc))
    cap.recheck()                               # before anything is written
    out = contained(run_root, SCOPE_PATH)
    if out.exists() or out.is_symlink():
        if _same(out, data):
            return "reused"
        raise ScopeError(f"{SCOPE_PATH} already holds a different expected scope; it is preserved, never replaced")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{out.name}.partial-", dir=out.parent)
    partial, keep, result = Path(name), False, "published"
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if partial.read_bytes() != data:
            keep = True
            raise ScopeError(f"{partial.name} differs from the document after writing; it is kept as evidence")
        cap.recheck()                           # after the write, immediately before the document becomes visible
        out = contained(run_root, SCOPE_PATH)
        try:
            os.link(partial, out)               # atomic and exclusive: an existing file is never replaced
        except FileExistsError:
            if not _same(out, data):
                keep = True
                raise ScopeError(f"{SCOPE_PATH} was created by another writer during publication; it is preserved, "
                                 f"never replaced, and {partial.name} is kept beside it as evidence") from None
            result = "reused"
    finally:
        if not keep:
            partial.unlink(missing_ok=True)
    fsync_dir(out.parent)
    return result


def write_expected_scope(run_root: str | os.PathLike[str], *, repo_root: str | os.PathLike[str] | None = None
                         ) -> dict[str, Any]:
    """S19 expected scope: build, recheck and publish ``<run_root>/results/EXPECTED_SCOPE.json``."""

    doc, cap = build_expected_scope(run_root, repo_root=repo_root)
    publication = publish_expected_scope(run_root, doc, cap)
    return {"stage": "S19", "path": SCOPE_PATH, "sha256": scope_sha256(doc), "synthetic": doc["synthetic"],
            "eligibility_source": doc["eligibility_source"], "publication": publication,
            "members": {fam: len(doc["families"][fam]) for fam in FAMILIES}}
