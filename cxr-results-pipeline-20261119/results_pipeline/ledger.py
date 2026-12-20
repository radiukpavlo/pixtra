"""Value resolution with full provenance.

Every printed text comes from pointers into verified release files; the only computations are the closed list of
declared derivations in :data:`DERIVATIONS` (each logged as such). Status words: ``NE`` (the producer wrote a null
or an NE object), ``NOT_RUN`` (a receipt or an explicit not-run declaration says so), ``MISSING`` (the source file is
in no release yet, or the pointer is absent; nothing is printed, so the manuscript keeps ``[RESULT: key]``) and
``SOURCE_NEEDED`` (no producer writes the value; integrator ruling X7).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from . import fmt as F
from .common import canonical, finite, is_number, resolve, split_pointer

OK, NE, NOT_RUN, MISSING, SOURCE_NEEDED = "OK", "NE", "NOT_RUN", "MISSING", "SOURCE_NEEDED"

DERIVATIONS = {
    "est": "the value (and its interval) as written",
    "range": "minimum to maximum of the listed values (OK values only; any NE value makes the range NE)",
    "one_minus": "1 minus the value; the interval bounds are 1 minus the bounds, swapped",
    "count_false": "count of the matched entries (over every listed pointer) whose value is false",
    "count_true": "count of the matched entries (over every listed pointer) whose value is true",
    "seed_range": "ISIC seeds 1-3 (sensitivity only): minimum to maximum over the seeds with a value; every other seed "
                  "named with its status (no pooling, no seed selection; seeds_isic.py)",
    "hist_max": "largest key with a positive count in a size histogram",
    "hist_gt1": "sum of the counts of the histogram keys greater than 1",
    "len": "number of entries of the list",
    "len_range": "minimum to maximum of the lengths of the matched lists (the raw logged is each length)",
    "date": "the date part (YYYY-MM-DD) of an ISO UTC time",
    "date_range": "first date to last date",
    "criteria": "ISIC criteria 1-2 as met / not met / NE (an NE criterion-2 bound prints 'not met (NE)') and "
                "criterion 3 as its coverage with interval (no threshold)",
    "null_range": "the permutation null mean with its 2.5-97.5 % range (decision D3)",
    # supp_isic_rulebooks (Manuscript_2 161800Z): the producer's per-rule agreement list (analysis.py:638-660)
    "qualified_nondefault": "count of the non-default rules (rule != 'default') whose "
                            "meets_tier_thresholds_descriptively is true",
    "default_qualified": "yes / no: meets_tier_thresholds_descriptively of the default rule (rule == 'default')",
    "criterion_met": "one ISIC criterion as met / not met; an NE bound prints 'not met (NE)' (test_opening.py:156-168)",
    # the prelim_inputs point (integrator 173654Z): config and cohort facts copied as written
    "config_value": "a number from the bound prelim config as written (an integer as is; a float in its shortest "
                    "round-trip form, a power of ten as a LaTeX product)",
    "n_keys": "number of keys of the object",
    "join": "the list's names joined with ', ' (LaTeX-escaped underscores)",
    # declared by ruling (Claude main 173131Z D2, D3): no producer value is read
    "declared": "the slot's declared text, as ruled (the ruling is the logged source; no producer value is read)",
    "file_sha": "the SHA-256 of a verified release file, its first 12 hex digits in typewriter type (the file must "
                "be in a release; nothing inside it is read)",
}
_NAME = re.compile(r"[A-Za-z0-9 _.()-]+")


def _config_text(v: Any) -> str:
    if type(v) is int:
        return str(v)
    if type(v) is not float or finite(v) is None:
        raise ValueError("config_value needs an integer or a finite float")
    r = repr(v)
    if "e" in r:
        m, e = r.split("e")
        return rf"${m}\times 10^{{{int(e)}}}$"
    return r


@dataclass(frozen=True)
class Ref:
    src: str          # source id: "cxr:<relpath>" or "isic<seed>:<relpath>"
    ptr: str          # RFC 6901 pointer; a "*" token expands over object keys (sorted) or list items


@dataclass(frozen=True)
class Slot:
    key: str
    how: str
    refs: tuple[Ref, ...] = ()
    ci: Ref | None = None
    kind: str = "prob"
    interval: bool = True
    gate: Ref | None = None           # resolves to "NOT_RUN" -> the slot is not run
    reason: str = ""                  # for SOURCE_NEEDED / MISSING by ruling; the ruling of a declared slot
    text: str = ""                    # the printed text of a declared slot
    ne_at: tuple[Ref, ...] = ()       # enclosing objects; one written as NE ({"status": "NE"} / {"ne": true}) -> NE


@dataclass
class Resolved:
    key: str
    status: str
    text: str | None
    reason: str = ""
    used: list[dict[str, Any]] = field(default_factory=list)
    point: float | None = None
    lo: float | None = None
    hi: float | None = None


@dataclass(frozen=True)
class _Num:
    status: str
    point: float | None = None
    lo: float | None = None
    hi: float | None = None
    interval_ne: bool = False
    reason: str = ""


def coerce(raw: Any, ci_raw: Any = None) -> _Num:
    """The producers' value shapes: a number; an ISIC interval object ``{value, ci95, interval_ne, ...}``; an s13
    leaf ``{patient_weighted, ci, ...}``; a CheXlocalize evaluation ``{mean, lower, upper, ...}`` (chexlocalize_eval.py
    at 21cf0433, evaluation() l.626-661; integrator 214236Z ruling 4: point = mean, interval = [lower, upper]); an NE
    object (``ne: true`` or ``status: "NE"``); null. Any other object is refused."""
    if raw is None:
        return _Num(NE, reason="null value")
    if isinstance(raw, dict):
        if raw.get("ne") is True or raw.get("status") == "NE":
            return _Num(NE, reason=str(raw.get("reason", "NE")))
        if "value" in raw:
            point, ci, ine = raw["value"], raw.get("ci95"), bool(raw.get("interval_ne", False))
        elif "patient_weighted" in raw:
            point, ci, ine = raw["patient_weighted"], raw.get("ci"), False
        elif {"mean", "lower", "upper"} <= set(raw):
            point, ci, ine = raw["mean"], [raw["lower"], raw["upper"]], False
        else:
            raise ValueError(f"unrecognised value shape with keys {sorted(raw)}")
        if ci_raw is not None:
            ci = ci_raw
    elif is_number(raw):
        point, ci, ine = raw, ci_raw, False
    else:
        raise ValueError(f"not a numeric value: {type(raw).__name__}")
    p = finite(point)
    if p is None:
        return _Num(NE, reason="non-finite or null point value")
    lo = hi = None
    if isinstance(ci, list) and len(ci) == 2:
        lo, hi = finite(ci[0]), finite(ci[1])
    if lo is None or hi is None:
        lo = hi = None
        ine = ine or ci is not None
    return _Num(OK, p, lo, hi, ine)


class Ledger:
    """Resolves slots against loaded documents and records each use for the provenance map."""

    def __init__(self, docs: dict[str, Any], shas: dict[str, str], fmt: dict[str, Any]):
        self.docs, self.shas, self.fmt = docs, shas, fmt
        self.rows: list[dict[str, Any]] = []

    # -------------------------------------------------------------------- lookup
    def lookup(self, ref: Ref) -> tuple[bool, Any, str]:
        """(found, value, reason)."""
        if ref.src not in self.docs:
            return False, None, f"source {ref.src} is in no release"
        found, val = resolve(self.docs[ref.src], ref.ptr)
        return (True, val, "") if found else (False, None, f"pointer {ref.ptr} absent in {ref.src}")

    def expand(self, ref: Ref) -> tuple[bool, list[tuple[str, Any]], str]:
        """A pointer with ``*`` tokens -> the concrete (pointer, value) pairs, in sorted key order."""
        if ref.src not in self.docs:
            return False, [], f"source {ref.src} is in no release"
        toks = split_pointer(ref.ptr)
        out: list[tuple[str, Any]] = []

        def walk(node: Any, i: int, path: str) -> None:
            if i == len(toks):
                out.append((path, node))
                return
            t = toks[i]
            if t == "*":
                if isinstance(node, dict):
                    for k in sorted(node):
                        if k != "label":
                            walk(node[k], i + 1, f"{path}/{k.replace('~', '~0').replace('/', '~1')}")
                elif isinstance(node, list):
                    for j, v in enumerate(node):
                        walk(v, i + 1, f"{path}/{j}")
                return
            found, val = resolve(node, "/" + t.replace("~", "~0").replace("/", "~1"))
            if found:
                walk(val, i + 1, f"{path}/{t.replace('~', '~0').replace('/', '~1')}")

        walk(self.docs[ref.src], 0, "")
        return (True, out, "") if out else (False, [], f"pointer {ref.ptr} matched nothing in {ref.src}")

    # -------------------------------------------------------------------- resolution
    def resolve(self, slot: Slot, asset: str, place: str = "") -> Resolved:
        try:
            res = self._resolve(slot)
        except ValueError as exc:
            res = Resolved(slot.key, MISSING, None, f"value shape error: {exc}")
        for u in res.used:
            self.rows.append({"asset": asset, "place": place or slot.key, "slot": slot.key, "how": slot.how,
                              "status": res.status, "printed": res.text, **u})
        if not res.used:
            self.rows.append({"asset": asset, "place": place or slot.key, "slot": slot.key, "how": slot.how,
                              "status": res.status, "printed": res.text, "source": None, "pointer": None,
                              "raw": None, "sha256": None})
        if not res.reason and res.status != OK:
            res.reason = res.status
        return res

    def record_text(self, asset: str, place: str, source: str | None, pointer: str | None, raw: Any,
                    printed: str, *, how: str = "text", status: str = OK) -> None:
        """Log a printed cell that is not a slot (copied text, a declared not-run, a derived range)."""
        self.rows.append({"asset": asset, "place": place, "slot": None, "how": how, "status": status,
                          "printed": printed, "source": source, "pointer": pointer,
                          "raw": None if raw is None else canonical(raw),
                          "sha256": self.shas.get(source) if source else None})

    def _use(self, ref: Ref, ptr: str, raw: Any) -> dict[str, Any]:
        return {"source": ref.src, "pointer": ptr, "raw": canonical(raw), "sha256": self.shas.get(ref.src)}

    def _resolve(self, s: Slot) -> Resolved:
        f = self.fmt
        if s.how == "source_needed":
            return Resolved(s.key, SOURCE_NEEDED, f["source_needed"], s.reason or "no producer writes this value")
        if s.how == "declared":
            if not s.text or not s.reason:
                raise ValueError("a declared slot needs its text and its ruling")
            return Resolved(s.key, OK, s.text, s.reason,
                            [{"source": None, "pointer": None, "raw": s.reason, "sha256": None}])
        if s.how == "file_sha":
            ref = s.refs[0]
            sha = self.shas.get(ref.src)
            if ref.src not in self.docs or sha is None:
                return Resolved(s.key, MISSING, None, f"source {ref.src} is in no release")
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ValueError("file_sha needs a SHA-256 hex digest")
            return Resolved(s.key, OK, rf"\texttt{{{sha[:12]}}}", s.reason,
                            [{"source": ref.src, "pointer": None, "raw": sha, "sha256": sha}])
        if s.gate is not None:
            found, val, _ = self.lookup(s.gate)
            if found and val == "NOT_RUN":
                return Resolved(s.key, NOT_RUN, f["not_run"], "receipt status NOT_RUN",
                                [self._use(s.gate, s.gate.ptr, val)])
        for ref in s.ne_at:
            found, val, _ = self.lookup(ref)
            if found and isinstance(val, dict) and (val.get("status") == "NE" or val.get("ne") is True):
                return Resolved(s.key, NE, f["ne"], str(val.get("reason", "NE")),
                                [self._use(ref, ref.ptr, {k: val[k] for k in ("status", "ne", "reason") if k in val})])
        if s.how in ("est", "one_minus", "null_range"):
            ref = s.refs[0]
            found, raw, why = self.lookup(ref)
            if not found:
                return Resolved(s.key, MISSING, None, why)
            used = [self._use(ref, ref.ptr, raw)]
            ci_raw = None
            if s.ci is not None:
                cf, ci_raw, _ = self.lookup(s.ci)
                if cf:
                    used.append(self._use(s.ci, s.ci.ptr, ci_raw))
                else:
                    ci_raw = [None, None]
            n = coerce(raw, ci_raw)
            if n.status != OK:
                return Resolved(s.key, NE, f["ne"], n.reason, used)
            p, lo, hi = n.point, n.lo, n.hi
            if s.how == "one_minus":
                p = 1.0 - p
                lo, hi = (None, None) if lo is None else (1.0 - hi, 1.0 - lo)
            if s.kind == "count":
                text = F.integer(round(p), f)
            else:
                text = F.estimate(p, lo, hi, n.interval_ne, s.kind, f, s.interval)
            return Resolved(s.key, OK, text, "", used, p, lo, hi)
        if s.how == "len_range":
            ref = s.refs[0]
            found, pairs, why = self.expand(ref)
            if not found:
                return Resolved(s.key, MISSING, None, why)
            used = [self._use(ref, p, len(v) if isinstance(v, list) else v) for p, v in pairs]
            if any(not isinstance(v, list) for _, v in pairs):
                raise ValueError("len_range needs lists")
            n = [len(v) for _, v in pairs]
            return Resolved(s.key, OK, F.value_range(min(n), max(n), "count", f), "", used, None, min(n), max(n))
        if s.how == "range":
            vals, used = [], []
            for ref in s.refs:
                if "*" in ref.ptr:
                    found, pairs, why = self.expand(ref)
                else:
                    found, raw, why = self.lookup(ref)
                    pairs = [(ref.ptr, raw)] if found else []
                if not found:
                    return Resolved(s.key, MISSING, None, why, used)
                for ptr, raw in pairs:
                    used.append(self._use(ref, ptr, raw))
                    n = coerce(raw)
                    if n.status != OK:
                        return Resolved(s.key, NE, f["ne"], f"{ptr}: {n.reason}", used)
                    vals.append(n.point)
            lo, hi = min(vals), max(vals)
            return Resolved(s.key, OK, F.value_range(lo, hi, s.kind, f), "", used, None, lo, hi)
        if s.how in ("count_false", "count_true", "len", "hist_max", "hist_gt1"):
            ref = s.refs[0]
            if s.how in ("count_false", "count_true"):
                used, flags = [], []
                for r in s.refs:                     # every listed pointer must resolve (a "*" token expands)
                    found, pairs, why = self.expand(r)
                    if not found:
                        return Resolved(s.key, MISSING, None, why, used)
                    used += [self._use(r, p, v) for p, v in pairs]
                    flags += [v for _, v in pairs]
                if any(not isinstance(v, bool) for v in flags):
                    raise ValueError(f"{s.how} needs booleans")
                n = sum(1 for v in flags if v is (s.how == "count_true"))
                return Resolved(s.key, OK, F.integer(n, f), "", used, float(n))
            found, raw, why = self.lookup(ref)
            if not found:
                return Resolved(s.key, MISSING, None, why)
            used = [self._use(ref, ref.ptr, raw)]
            if s.how == "len":
                if not isinstance(raw, list):
                    raise ValueError("len needs a list")
                n = len(raw)
            else:
                if not isinstance(raw, dict) or not all(k.isdigit() and is_number(v) for k, v in raw.items()):
                    raise ValueError("a size histogram maps integer strings to counts")
                if s.how == "hist_max":
                    sizes = [int(k) for k, v in raw.items() if v > 0]
                    if not sizes:
                        return Resolved(s.key, NE, f["ne"], "empty histogram", used)
                    n = max(sizes)
                else:
                    n = sum(int(v) for k, v in raw.items() if int(k) > 1)
            return Resolved(s.key, OK, F.integer(n, f), "", used, float(n))
        if s.how in ("config_value", "n_keys", "join"):
            ref = s.refs[0]
            found, raw, why = self.lookup(ref)
            if not found:
                return Resolved(s.key, MISSING, None, why)
            used = [self._use(ref, ref.ptr, raw)]
            if s.how == "config_value":
                return Resolved(s.key, OK, _config_text(raw), "", used)
            if s.how == "n_keys":
                if not isinstance(raw, dict):
                    raise ValueError("n_keys needs an object")
                return Resolved(s.key, OK, F.integer(len(raw), f), "", used, float(len(raw)))
            if not isinstance(raw, list) or not raw or not all(isinstance(x, str) and _NAME.fullmatch(x) for x in raw):
                raise ValueError("join needs a non-empty list of plain names")
            return Resolved(s.key, OK, ", ".join(x.replace("_", r"\_") for x in raw), "", used)
        if s.how in ("date", "date_range"):
            texts, used = [], []
            for ref in s.refs:
                found, raw, why = self.lookup(ref)
                if not found:
                    return Resolved(s.key, MISSING, None, why, used)
                used.append(self._use(ref, ref.ptr, raw))
                if not isinstance(raw, str) or len(raw) < 10 or raw[4] != "-" or raw[7] != "-":
                    raise ValueError("an ISO UTC time is expected")
                texts.append(raw[:10])
            text = texts[0] if len(set(texts)) == 1 else f["range"].format(lo=texts[0], hi=texts[-1])
            return Resolved(s.key, OK, text, "", used)
        if s.how == "criteria":
            ref = s.refs[0]
            found, raw, why = self.lookup(ref)
            if not found:
                return Resolved(s.key, MISSING, None, why)
            used = [self._use(ref, ref.ptr, raw)]
            if not isinstance(raw, dict) or "ne" in raw and raw.get("ne") is True:
                return Resolved(s.key, NE, f["ne"], "criteria not estimable", used)
            # print form of integrator ruling E (20261119-134340Z); the keys of isic/steps/test_opening.py:156-168
            c1 = raw.get("1_qualified_rules_for_both_classes", {})
            c2 = raw.get("2_balanced_fidelity_lower_bound_ge_0.70", {})
            c3 = raw.get("3_qualified_coverage", {})
            if not all(isinstance(c, dict) for c in (c1, c2, c3)):
                raise ValueError("criteria 1-3 must be objects")
            if c1.get("ne") is True:
                w1 = f["ne"]
            elif isinstance(c1.get("met"), bool):
                w1 = "met" if c1["met"] else "not met"
            else:
                raise ValueError("criterion 1 needs a boolean met field")
            if not isinstance(c2.get("met"), bool):
                raise ValueError("criterion 2 needs a boolean met field")
            w2 = "met" if c2["met"] else ("not met (NE)" if c2.get("ne") is True else "not met")
            if "reported" not in c3:
                raise ValueError("criterion 3 needs its reported coverage")
            n3 = coerce(c3["reported"])
            w3 = (f["ne"] if n3.status != OK
                  else F.estimate(n3.point, n3.lo, n3.hi, n3.interval_ne, s.kind, f, True))
            text = f"criterion 1: {w1}; criterion 2: {w2}; criterion 3: {w3}"
            return Resolved(s.key, OK, text, "", used)
        if s.how == "criterion_met":
            ref = s.refs[0]
            found, raw, why = self.lookup(ref)
            if not found:
                return Resolved(s.key, MISSING, None, why)
            used = [self._use(ref, ref.ptr, raw)]
            if not isinstance(raw, dict) or not isinstance(raw.get("met"), bool):
                raise ValueError("a criterion needs a boolean met field")
            text = "met" if raw["met"] else ("not met (NE)" if raw.get("ne") is True else "not met")
            return Resolved(s.key, OK, text, "", used)
        if s.how in ("qualified_nondefault", "default_qualified"):
            ref = s.refs[0]
            found, raw, why = self.lookup(ref)
            if not found:
                return Resolved(s.key, MISSING, None, why)
            used = [self._use(ref, ref.ptr, raw)]
            flag = "meets_tier_thresholds_descriptively"
            if not isinstance(raw, list) or not all(
                    isinstance(e, dict) and isinstance(e.get("rule"), str) and isinstance(e.get(flag), bool)
                    for e in raw):
                raise ValueError(f"{s.how} needs a list of rule entries with a string rule and a boolean {flag}")
            defaults = [e for e in raw if e["rule"] == "default"]
            if len(defaults) != 1:
                raise ValueError(f"{s.how} needs exactly one default rule entry")
            if s.how == "default_qualified":
                return Resolved(s.key, OK, "yes" if defaults[0][flag] else "no", "", used)
            n = sum(1 for e in raw if e["rule"] != "default" and e[flag])
            return Resolved(s.key, OK, F.integer(n, f), "", used, float(n))
        raise ValueError(f"unknown derivation {s.how!r}")
