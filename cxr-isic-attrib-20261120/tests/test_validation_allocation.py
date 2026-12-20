"""Synthetic contract tests of the shared validation allocation kernel (G3 design R5 2.1-2.7; PI FINAL
20261118-1409). Every input is synthetic and in memory; no real or restricted data."""
from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cxr_audit.data import validation_allocation as va
from cxr_audit.data import validation_record_scan as scan
from cxr_audit.semantics.registry import load_registry

REPO = Path(__file__).resolve().parents[1]
VECTORS_PATH = REPO / "tests/data/validation_allocation_vectors.json"
VECTORS = json.loads(VECTORS_PATH.read_text(encoding="ascii"))
REGISTRY = load_registry()
TOKEN_MAP = va.core_token_map(REGISTRY)
BINDING_PATH = REPO / "configs/source_bindings/padchest_gr.json"
REGISTRY_PATH = REPO / "registry/semantic_registry.yaml"
MASTER_COLUMNS = ("StudyID", "ImageID", "PatientID", "split", "label_group")
N = "padchest_gr/"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kernel_blobs() -> dict[str, str]:
    return {p: _sha(REPO / p) for p in va.KERNEL_FILES}


def make_ctx(**over) -> va.AllocationContext:
    base = {"binding": json.loads(BINDING_PATH.read_text(encoding="utf-8")), "binding_sha256": _sha(BINDING_PATH),
            "registry": REGISTRY, "registry_sha256": _sha(REGISTRY_PATH), "kernel_sha256": va.kernel_sha256(kernel_blobs())}
    base.update(over)
    return va.AllocationContext(**base)


def policy(**over) -> va.Policy:
    return va.Policy(**{**va.DEFAULT_POLICY.to_dict(), **over})


# ----------------------------------------------------------------------------------------------- synthetic images
def make_image(spec: dict) -> bytes:
    kind = spec["kind"]
    if kind == "junk64":
        return bytes((7 * i + 3) % 256 for i in range(64))
    if kind in ("truncated_before_ihdr", "truncated_after_ihdr"):
        full = make_image({"kind": "png", "mode": "I;16", "w": 8, "h": 6, "fill": "ramp"})
        return full[:8 + 10] if kind == "truncated_before_ihdr" else full[:33 + 12]
    w, h = spec["w"], spec["h"]
    buf = io.BytesIO()
    if kind == "jpeg":
        Image.fromarray((np.arange(w * h).reshape(h, w) * 5 % 256).astype(np.uint8), mode="L").save(buf, "JPEG")
        return buf.getvalue()
    fill, mode = spec["fill"], spec["mode"]
    if fill == "ramp":
        arr = np.arange(w * h, dtype=np.int64).reshape(h, w) * 37 + 11
    elif fill == "const":
        arr = np.full((h, w), 9, dtype=np.int64)
    elif fill == "spike":
        arr = np.zeros((h, w), dtype=np.int64)
        arr[0, 0] = 1000
    else:
        raise ValueError(fill)
    if mode == "I;16":
        img = Image.fromarray(arr.astype(np.uint16))
    elif mode == "L":
        img = Image.fromarray((arr % 256).astype(np.uint8), mode="L")
    elif mode == "RGB":
        a8 = (arr % 256).astype(np.uint8)
        img = Image.fromarray(np.stack([a8, a8, a8], axis=-1), mode="RGB")
    else:
        raise ValueError(mode)
    img.save(buf, "PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------------------------- synthetic readers
class SyntheticReaders:
    def __init__(self, master, records, images, raw_records=None):
        self.master = [tuple(r) for r in master]
        self.release = (raw_records if raw_records is not None
                        else ("[" + ",".join(json.dumps(r) for r in records) + "]").encode("utf-8"))
        self.images = {k: make_image(v) if isinstance(v, dict) else v for k, v in images.items()}
        self.events: list[tuple] = []
        self.fail_at: str | None = None

    def master_rows(self, columns, splits):
        self.events.append(("master", tuple(columns), None if splits is None else tuple(splits)))
        if self.fail_at == ("master1" if splits is None else "master2"):
            raise RuntimeError("SENTINEL_FAILURE_TEXT")
        idx = [MASTER_COLUMNS.index(c) for c in columns]
        return [tuple(r[i] for i in idx) for r in self.master if splits is None or r[3] in splits]

    def record_bytes(self, keep):
        self.events.append(("records",))
        if self.fail_at == "records":
            raise RuntimeError("SENTINEL_FAILURE_TEXT")
        for _sid, raw in scan.scan_records(io.BytesIO(self.release), lambda s: s in keep, chunk=7):
            yield raw

    def image_path(self, image_id):
        self.events.append(("path", image_id))
        if self.fail_at == "path" or image_id not in self.images:
            raise PermissionError("SENTINEL_FAILURE_TEXT")
        return image_id

    def image_bytes(self, path):
        self.events.append(("bytes", path))
        if self.fail_at == "bytes":
            raise OSError("SENTINEL_FAILURE_TEXT")
        return self.images[path]


def run_case(case, pol=None, readers=None):
    readers = readers or SyntheticReaders(case["master"], case["records"], case["images"])
    pol = pol or policy(**case.get("policy", {}))
    n_val = len({r[0] for r in case["master"] if r[3] == "validation"})
    try:
        return va._allocate_core(readers, pol, make_ctx(n_validation_public=n_val)), readers
    except va.AllocationRefusal as exc:
        return exc.code, readers


def check_expect(out, expect, case):
    if "code" in expect:
        assert out == expect["code"]
    else:
        assert isinstance(out, dict), out
        assert out["strata"] == expect["strata"]
        if "image_receipts_sha256" in expect:
            assert out["image_receipts_sha256"] == expect["image_receipts_sha256"]
        assert out["select"] == tuple(sorted(p for p, r in out["assignment"].items() if r == "validation_select"))
    for image_id, marker in expect.get("lines", {}).items():
        line = va.image_receipt_line(image_id, make_image(case["images"][image_id]))
        assert line.split("\t")[3].rstrip("\n") == marker


# ----------------------------------------------------------------------------------------------- reduced vectors
def reduce_case(studies, pol):
    values: dict[str, list] = {}
    for s in studies:
        disp = va.qc_disposition(va.ImageQC(**{"decode_ok": True, **s.get("qc", {})}), pol)
        values.setdefault(s["patient"], [])
        if disp == "excluded":
            continue
        e2l = va.e2l_components(s["e2l_labels"], TOKEN_MAP)
        values[s["patient"]].append(va.study_endpoint(s["present"], e2l, s["normal_only"]) if disp == "eligible" else None)
    return va.allocate_reduced(values, pol.zero_eligible)


@pytest.mark.parametrize("case", VECTORS["reduced"], ids=[c["id"] for c in VECTORS["reduced"]])
def test_reduced_vectors(case):
    pol = policy(**case.get("policy", {}))
    expect = case["expect"]
    if "code" in expect:
        with pytest.raises(va.AllocationRefusal) as exc:
            reduce_case(case["studies"], pol)
        assert exc.value.code == expect["code"]
        return
    strata, assignment = reduce_case(case["studies"], pol)
    assert strata == expect["strata"]
    if "subroles" in expect:
        assert assignment == expect["subroles"]
    for p, role in expect.get("subroles_subset", {}).items():
        assert assignment[p] == role


def test_v12_ranks_recomputed_independently():
    ids = sorted(N + f"Q{i}" for i in range(1, 6))
    ranked = sorted(ids, key=lambda p: (hashlib.sha256(("validation-v3|" + p).encode()).hexdigest(), p))
    case = next(c for c in VECTORS["reduced"] if c["id"] == "V12")
    assert case["expect"]["subroles"] == {p: ("validation_select" if k % 2 == 0 else "validation_gate")
                                          for k, p in enumerate(ranked)}


def test_whitelist_effect_is_positive_to_indeterminate_only():
    """V16: the frozen-whitelist variant differs from the empty one only by positive -> indeterminate."""
    a = next(c for c in VECTORS["reduced"] if c["id"] == "V16a")
    b = next(c for c in VECTORS["reduced"] if c["id"] == "V16b")
    sa, sb = a["expect"]["strata"], b["expect"]["strata"]
    diff = {p for p in sa if sa[p] != sb[p]}
    assert diff and all(sa[p] == "positive" and sb[p] == "indeterminate" for p in diff)


# ----------------------------------------------------------------------------------------------- full vectors
FULL = [(c, None) for c in VECTORS["full"]] + [(c, v) for c in VECTORS["full"] for v in c.get("variants", [])]


@pytest.mark.parametrize(("case", "variant"), FULL,
                         ids=[c["id"] + ("" if v is None else "-" + "-".join(f"{k}={x}" for k, x in v["policy"].items()))
                              for c, v in FULL])
def test_full_vectors(case, variant):
    pol = policy(**(variant or case)["policy"]) if (variant or case).get("policy") else policy()
    if variant is None and case.get("policy", {}).get("qc_failed") == "drop/1":
        with pytest.raises(va.AllocationRefusal) as exc:
            va.check_policy(pol)
        assert exc.value.code == 10
    out, _ = run_case(case, pol)
    check_expect(out, (variant or case)["expect"], case)


@pytest.mark.parametrize("case", VECTORS["classify"], ids=[c["id"] for c in VECTORS["classify"]])
def test_classify_vectors(case):
    data = make_image(case["image"])
    qc = va.classify_image(data, tuple(case["frame"]))
    assert qc.frame_ok is case["expect"]["frame_ok"]
    for variant in case.get("variants", []):
        pol = policy(**variant["policy"])
        if "code" in variant["expect"]:
            with pytest.raises(va.AllocationRefusal) as exc:
                va.qc_disposition(qc, pol)
            assert exc.value.code == variant["expect"]["code"]
        else:
            assert va.qc_disposition(qc, pol) == variant["expect"]["disposition"]


@pytest.mark.parametrize(("id_frame", "expect"), [("refuse/1", 20), ("exclude/1", "negative")])
def test_v22_frame_mismatch_end_to_end(monkeypatch, id_frame, expect):
    """V22 through the whole allocation: a frame receipt that differs from the decoded shape (forced, since a real
    PNG's IHDR is what the decoder reads) refuses under refuse/1 and excludes the study under exclude/1."""
    case = next(c for c in VECTORS["full"] if c["id"] == "V5")
    case = copy.deepcopy(case)
    case["records"][-2]["findings"] = [{"sentence_en": "s", "abnormal": True, "labels": ["consolidation"]}]
    real = va.parse_ihdr
    target = make_image(case["images"]["S1.png"])
    monkeypatch.setattr(va, "parse_ihdr", lambda b: (99, 6) if b == target else real(b))
    case["images"]["S2.png"] = {"kind": "png", "mode": "I;16", "w": 7, "h": 5, "fill": "ramp"}
    case["master"][-1][4] = "cardiomegaly"
    case["records"][-1]["findings"] = []
    out, _ = run_case(case, policy(id_frame=id_frame))
    if expect == 20:
        assert out == 20
    else:
        assert out["strata"] == {N + "P1": "negative"}


# ----------------------------------------------------------------------------------------------- V15, V26, header
def test_v15_digest_bytes_every_combination():
    v15 = VECTORS["V15"]
    assert set(v15["combinations"]) == {"|".join(c) for c in va.allowed_combinations()}
    assert len(v15["combinations"]) == 32
    for key, expect in v15["combinations"].items():
        c, q, z, i, f = key.split("|")
        pol = va.Policy(c, v15["frozen_whitelist"] if c == "reproduce/1" else va.EMPTY_WHITELIST, q, z, i, f)
        strata, assignment = reduce_case(v15["studies"], pol)
        header = va.digest_header(**v15["hashes"], policy=pol,
                                  image_receipts_sha256="none" if f == "skipped/1" else v15["image_receipts_sha256"])
        assert (strata, *va.canonical_digest(header, assignment)) == (
            expect["strata"], expect["allocation_digest"], expect["select_digest"])
    # the readings matter: (a) and (b) change the strata of this case
    s = {k: v["strata"] for k, v in v15["combinations"].items()}
    assert s["reuse/1|remove/1|indeterminate/1|refuse/1|ihdr_digest/1"][N + "A4"] == "indeterminate"
    assert s["reuse/1|remove/1|negative/1|refuse/1|ihdr_digest/1"][N + "A4"] == "negative"
    assert s["reuse/1|remove/1|indeterminate/1|refuse/1|ihdr_digest/1"][N + "A5"] == "indeterminate"
    assert s["reuse/1|src_mask/1|indeterminate/1|refuse/1|ihdr_digest/1"][N + "A5"] == "positive"


DEFAULT_HEADER_LITERAL = (
    "cxr_validation_allocation/3\tsalt=validation-v3|\tsplits_yaml_sha256=" + "1" * 64 + "\tbinding_sha256=" + "2" * 64
    + "\tregistry_sha256=" + "3" * 64 + "\tkernel_sha256=" + "4" * 64 + "\tconfirmatory=reuse/1\twhitelist=empty_unfrozen/1"
    "\tqc_failed=remove/1\tzero_eligible=indeterminate/1\tid_frame=refuse/1\tframe_source=ihdr_digest/1"
    "\timage_receipts_sha256=" + "5" * 64 + "\n")


def test_pi_final_1409_default_header_is_exact():
    """PI FINAL 20261118-1409 (Q-G3-7 A; Q-G3-8 (a)-(d) A) is the shipped default and yields exactly this header."""
    assert va.DEFAULT_POLICY.to_dict() == {"confirmatory": "reuse/1", "whitelist": "empty_unfrozen/1",
                                           "qc_failed": "remove/1", "zero_eligible": "indeterminate/1",
                                           "id_frame": "refuse/1", "frame_source": "ihdr_digest/1"}
    assert VECTORS["default_policy"] == va.DEFAULT_POLICY.to_dict()
    header = va.digest_header(**VECTORS["V15"]["hashes"], policy=va.DEFAULT_POLICY, image_receipts_sha256="5" * 64)
    assert header == DEFAULT_HEADER_LITERAL == VECTORS["V15"]["default_header"]


def test_default_allocation_header_carries_repo_hashes():
    case = next(c for c in VECTORS["full"] if c["id"] == "V1")
    out, _ = run_case(case, va.DEFAULT_POLICY)
    split_sha = _sha(REPO / "configs/splits.yaml")
    expected = (f"cxr_validation_allocation/3\tsalt=validation-v3|\tsplits_yaml_sha256={split_sha}"
                f"\tbinding_sha256={_sha(BINDING_PATH)}\tregistry_sha256={_sha(REGISTRY_PATH)}"
                f"\tkernel_sha256={va.kernel_sha256(kernel_blobs())}\tconfirmatory=reuse/1\twhitelist=empty_unfrozen/1"
                "\tqc_failed=remove/1\tzero_eligible=indeterminate/1\tid_frame=refuse/1\tframe_source=ihdr_digest/1"
                f"\timage_receipts_sha256={out['image_receipts_sha256']}\n")
    assert out["header"] == expected
    lines = [va.image_receipt_line(k, make_image(v)) for k, v in case["images"].items()]
    assert out["image_receipts_sha256"] == hashlib.sha256(b"".join(sorted(x.encode() for x in lines))).hexdigest()
    assignment = out["assignment"]
    body = b"".join(f"{p}\t{assignment[p]}\n".encode() for p in sorted(assignment))
    sel = b"".join(f"{p}\t{assignment[p]}\n".encode() for p in sorted(assignment) if assignment[p] == "validation_select")
    assert out["allocation_digest"] == hashlib.sha256(expected.encode() + body).hexdigest()
    assert out["select_digest"] == hashlib.sha256(expected.encode() + sel).hexdigest()


def test_v26_receipts_and_kernel_hash_bytes():
    v26 = VECTORS["V26"]
    lines = {k: va.image_receipt_line(k, bytes.fromhex(h)) for k, h in v26["images_hex"].items()}
    assert lines == v26["lines"]
    assert va.image_receipts_digest(lines.values()) == v26["image_receipts_sha256"]
    assert va.kernel_sha256(v26["blobs"]) == v26["kernel_sha256"]
    manual = "".join(sorted(f"{p}\t{s}\n" for p, s in v26["blobs"].items()))
    assert v26["kernel_sha256"] == hashlib.sha256(manual.encode()).hexdigest()


def test_kernel_hash_binds_the_vector_file():
    blobs = kernel_blobs()
    assert set(blobs) == set(va.KERNEL_FILES) and blobs[va.KERNEL_FILES[2]] == _sha(VECTORS_PATH)
    changed = {**blobs, va.KERNEL_FILES[2]: "0" * 64}
    assert va.kernel_sha256(changed) != va.kernel_sha256(blobs)


# ----------------------------------------------------------------------------------------------- policy
def test_allowed_combinations_are_32_of_48():
    combos = va.allowed_combinations()
    assert len(combos) == 32 and len(set(combos)) == 32
    total = 0
    for c in va.POLICY_VALUES["confirmatory"]:
        for q in va.POLICY_VALUES["qc_failed"]:
            for z in va.POLICY_VALUES["zero_eligible"]:
                for i in va.POLICY_VALUES["id_frame"]:
                    for f in va.POLICY_VALUES["frame_source"]:
                        total += 1
                        wl = "frozen:" + "a" * 64 if c == "reproduce/1" else va.EMPTY_WHITELIST
                        pol = va.Policy(c, wl, q, z, i, f)
                        if (c, q, z, i, f) in combos:
                            va.check_policy(pol)
                        else:
                            assert f == "skipped/1" and c != "recompute/1"
                            with pytest.raises(va.AllocationRefusal) as exc:
                                va.check_policy(pol)
                            assert exc.value.code == 10
    assert total == 48


@pytest.mark.parametrize("config", [
    {**va.DEFAULT_POLICY.to_dict(), "extra": "x"},
    {k: v for k, v in va.DEFAULT_POLICY.to_dict().items() if k != "frame_source"},
    {**va.DEFAULT_POLICY.to_dict(), "qc_failed": "drop/1"},
    {**va.DEFAULT_POLICY.to_dict(), "whitelist": "frozen:" + "a" * 64},
    {**va.DEFAULT_POLICY.to_dict(), "confirmatory": "reproduce/1"},
    {**va.DEFAULT_POLICY.to_dict(), "frame_source": "skipped/1"},
    {**va.DEFAULT_POLICY.to_dict(), "id_frame": 1},
])
def test_policy_config_refusals(config):
    with pytest.raises(va.AllocationRefusal) as exc:
        va.policy_from_config(config)
    assert exc.value.code == 10


def test_policy_config_default_round_trip():
    assert va.policy_from_config(va.DEFAULT_POLICY.to_dict()) == va.DEFAULT_POLICY


def test_reproduce_refuses_unless_frozen_and_then_stub_refuses():
    tagged = json.loads(BINDING_PATH.read_text(encoding="utf-8"))
    pol = va.Policy("reproduce/1", "frozen:" + "a" * 64, "remove/1", "indeterminate/1", "refuse/1", "ihdr_digest/1")
    with pytest.raises(va.AllocationRefusal) as exc:
        va.check_binding_policy(pol, tagged)
    assert exc.value.code == 10
    frozen = copy.deepcopy(tagged)
    frozen["negative_sentence_whitelist"] = {"status": "frozen", "entries": [{"sentence_en": "no consolidation.",
                                                                              "labels": ["consolidation"]}]}
    pol = va.Policy("reproduce/1", va.binding_whitelist_identifier(frozen), "remove/1", "indeterminate/1", "refuse/1",
                    "ihdr_digest/1")
    with pytest.raises(va.AllocationRefusal) as exc:
        va.check_binding_policy(pol, frozen)
    assert exc.value.code == 10
    with pytest.raises(scan.WhitelistComparisonNotAuthorized):
        scan.decode_minimal(b'{"StudyID":"a","ImageID":"b","findings":[]}', lambda x: frozenset(), whitelist={})


def test_binding_whitelist_state_must_match_policy():
    tagged = json.loads(BINDING_PATH.read_text(encoding="utf-8"))
    assert va.binding_whitelist_identifier(tagged) == va.EMPTY_WHITELIST
    va.check_binding_policy(va.DEFAULT_POLICY, tagged)
    for wl in ({"status": "frozen", "entries": []}, {"status": "to_be_written_at_M2", "entries": [{"x": 1}]},
               {"status": "draft", "entries": []}):
        b = copy.deepcopy(tagged)
        b["negative_sentence_whitelist"] = wl
        with pytest.raises(va.AllocationRefusal) as exc:
            va.check_binding_policy(va.DEFAULT_POLICY, b)
        assert exc.value.code == 10


# ----------------------------------------------------------------------------------------------- token pin
@pytest.mark.parametrize("mutation", ["component_tokens", "union", "duplicate_feature", "runtime_mismatch"])
def test_token_pin_failures_are_code_18(mutation):
    reg = copy.deepcopy(REGISTRY)
    binding = None
    feats = {f["name"]: f for f in reg["features"]}
    if mutation == "component_tokens":
        feats["consolidation"]["pcgr_tokens"] = ["Consolidation"]
    elif mutation == "union":
        feats["opacity_core"]["pcgr_tokens"] = ["alveolar pattern", "consolidation"]
    elif mutation == "duplicate_feature":
        reg["features"].append(copy.deepcopy(feats["infiltrates"]))
    else:
        binding = {"runtime": {"core_label_tokens": ["alveolar pattern", "consolidation"]}}
    with pytest.raises(va.AllocationRefusal) as exc:
        va.core_token_map(reg, binding)
    assert exc.value.code == 18


def test_token_pin_with_matching_runtime_section():
    binding = {"runtime": {"core_label_tokens": ["alveolar pattern", "consolidation", "infiltrates"]}}
    assert va.core_token_map(REGISTRY, binding) == TOKEN_MAP == {
        "alveolar pattern": "alveolar_pattern", "consolidation": "consolidation", "infiltrates": "infiltrates"}


def test_label_reducer_exact_and_casing():
    reduce = va.make_label_reducer(REGISTRY, TOKEN_MAP)
    assert reduce(("consolidation", "pleural effusion", "unknown token")) == frozenset({"consolidation"})
    for bad in ("Consolidation", "alveolar  pattern", "PLEURAL EFFUSION"):
        with pytest.raises(va.AllocationRefusal) as exc:
            reduce((bad,))
        assert exc.value.code == 15


# ----------------------------------------------------------------------------------------------- reference comparisons
def _normalized_record(present, e2l, normal):
    findings = [{"finding_id": f"/0/findings/{k}", "assertion": "present", "labels": [tok],
                 "location_tokens": [], "descriptor_tokens": [], "evidence_tier": "E2_REPORT_REVIEWED",
                 "localization_status": "unlocalized", "boxes": [], "extra_boxes": [], "box_set": "official"}
                for k, tok in enumerate(sorted(t for t, c in TOKEN_MAP.items() if c in present))]
    findings += [{"finding_id": f"/0/findings/n{k}", "assertion": "absent", "labels": [tok], "location_tokens": [],
                  "descriptor_tokens": [], "evidence_tier": "E2L_REPORT_LLM", "localization_status": "not_applicable",
                  "boxes": [], "extra_boxes": [], "box_set": "official"} for k, tok in enumerate(e2l)]
    return {"meta": {"sample_id": "padchest_gr/x.png", "dataset": "padchest_gr", "image_width": 10, "image_height": 10, "qc_decode_ok": True, "qc_finite": True,
                     "qc_nonconstant": True,
                     "source_class": "Normal" if normal else None},
            "supported_features": ["alveolar_pattern", "consolidation", "infiltrates", "opacity_core"],
            "inventory_complete": True, "negative_inventory_tier": "E2N_NORMAL_STUDY" if normal else None,
            "findings": findings, "source_refs": [], "annotation_locator": "/0", "mask_record": None}


def test_endpoint_equals_build_b_extract_on_every_reduced_study():
    from cxr_audit.semantics import build_b

    studies = [s for c in VECTORS["reduced"] for s in c["studies"]] + VECTORS["V15"]["studies"]
    seen = set()
    for s in studies:
        key = (tuple(sorted(s["present"])), tuple(sorted(s["e2l_labels"])), s["normal_only"])
        if key in seen:
            continue
        seen.add(key)
        e2l = va.e2l_components(s["e2l_labels"], TOKEN_MAP)
        ours = va.study_endpoint(s["present"], e2l, s["normal_only"])
        _, _, label = build_b.extract(_normalized_record(set(s["present"]), list(s["e2l_labels"]), s["normal_only"]),
                                      registry=REGISTRY)
        assert label["value"] == ours, key
    assert len(seen) >= 10


def test_critical_qc_against_inspect_image(tmp_path):
    from cxr_audit.data.padchest_gr import BindingError, inspect_image

    specs = {"ok.png": {"kind": "png", "mode": "I;16", "w": 8, "h": 6, "fill": "ramp"},
             "rgb.png": {"kind": "png", "mode": "RGB", "w": 8, "h": 6, "fill": "ramp"},
             "const.png": {"kind": "png", "mode": "L", "w": 8, "h": 6, "fill": "const"},
             "t1.png": {"kind": "truncated_before_ihdr"}, "t2.png": {"kind": "truncated_after_ihdr"},
             "junk.png": {"kind": "junk64"}}
    for name, spec in specs.items():
        data = make_image(spec)
        (tmp_path / name).write_bytes(data)
        ref = {"path": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        receipt = {"width": 8, "height": 6}
        ihdr = va.parse_ihdr(data)
        frame = ihdr if ihdr is not None else va.UNREADABLE_HEADER
        if name == "rgb.png":
            with pytest.raises(BindingError):
                inspect_image(tmp_path, ref, receipt)
            with pytest.raises(va.AllocationRefusal) as exc:
                va.classify_image(data, frame)
            assert exc.value.code == 20
            continue
        info = inspect_image(tmp_path, ref, receipt)
        qc = va.classify_image(data, frame)
        if name in ("t1.png", "t2.png", "junk.png"):          # V27-V29 reference: DECODE_FAILURE
            assert info == {"excluded": "DECODE_FAILURE"} and qc.decode_ok is False
        else:
            assert qc.decode_ok and qc.frame_ok
            assert (qc.finite, qc.ptp_pos) == (info["qc_finite"], info["qc_nonconstant"])


def test_v2_kernel_level_nonfinite_and_v3_percentile_span():
    nan = np.arange(20, dtype=np.float64).reshape(4, 5)
    nan[1, 1] = np.nan
    assert va.classify_pixels(nan) == (False, False, False)
    spike = np.zeros((100, 100))
    spike[0, 0] = 5.0
    assert va.classify_pixels(spike) == (True, True, False)       # ptp > 0 but p99.5 == p0.5
    assert va.qc_disposition(va.ImageQC(True, True, True, True, False), va.DEFAULT_POLICY) == "excluded"
    assert va.qc_disposition(va.ImageQC(True, True, True, True, False), policy(qc_failed="src_mask/1")) == "eligible"
    assert va.qc_disposition(va.ImageQC(True, True, False, False, False), policy(qc_failed="src_mask/1")) == "masked"


def test_header_none_only_with_skipped():
    h = {"splits_yaml_sha256": "1" * 64, "binding_sha256": "2" * 64, "registry_sha256": "3" * 64,
         "kernel_sha256": "4" * 64}
    for pol, receipts in ((va.DEFAULT_POLICY, "none"),
                          (policy(confirmatory="recompute/1", frame_source="skipped/1"), "5" * 64)):
        with pytest.raises(va.AllocationRefusal) as exc:
            va.digest_header(**h, policy=pol, image_receipts_sha256=receipts)
        assert exc.value.code == 10
    hdr = va.digest_header(**h, policy=policy(confirmatory="recompute/1", frame_source="skipped/1"),
                           image_receipts_sha256="none")
    assert hdr.endswith("\tframe_source=skipped/1\timage_receipts_sha256=none\n")


# ----------------------------------------------------------------------------------------------- boundary behaviour
def test_access_order_and_no_sentinel_materialised(monkeypatch):
    decoded: list[str] = []
    real = scan._decode_string

    def spy(raw):
        out = real(raw)
        decoded.append(out)
        return out

    monkeypatch.setattr(scan, "_decode_string", spy)
    case = next(c for c in VECTORS["full"] if c["id"] == "V1")
    out, readers = run_case(case)
    assert isinstance(out, dict)
    kinds = [e[0] for e in readers.events]
    assert kinds[:3] == ["master", "master", "records"]
    assert readers.events[0][1:] == (va.MASTER_PASS1, None)
    assert readers.events[1][1:] == (va.MASTER_PASS2, ("train", "validation"))
    first_path = kinds.index("path")
    assert all(k == "path" for k in kinds[first_path:first_path + 3]) and kinds[first_path + 3] == "bytes"
    assert not any("SENTINEL" in s for s in decoded)
    assert "PX1" not in decoded and "X1.png" not in decoded       # the test record's fields beyond StudyID
    assert set(decoded) >= {"StudyID", "S1", "S1.png"}


@pytest.mark.parametrize(("fail_at", "code"), [("master1", 11), ("master2", 11), ("records", 14), ("path", 16),
                                               ("bytes", 16)])
def test_failure_injection_gives_only_the_code(fail_at, code):
    case = next(c for c in VECTORS["full"] if c["id"] == "V1")
    readers = SyntheticReaders(case["master"], case["records"], case["images"])
    readers.fail_at = fail_at
    with pytest.raises(va.AllocationRefusal) as exc:
        va.allocate(readers, va.DEFAULT_POLICY, make_ctx(n_validation_public=3))
    err = exc.value
    assert err.code == code and err.args == (code,)
    assert err.__cause__ is None and err.__suppress_context__
    if fail_at == "path":
        assert not any(e[0] == "bytes" for e in readers.events)        # no decode after a refused path


def test_public_count_and_overlap_reference():
    case = next(c for c in VECTORS["full"] if c["id"] == "V1")
    readers = SyntheticReaders(case["master"], case["records"], case["images"])
    with pytest.raises(va.AllocationRefusal) as exc:
        va.allocate(readers, va.DEFAULT_POLICY, make_ctx(n_validation_public=4))
    assert exc.value.code == 11 and readers.events == [("master", va.MASTER_PASS1, None)]
    readers = SyntheticReaders(case["master"], case["records"], case["images"])
    with pytest.raises(va.AllocationRefusal) as exc:
        va.allocate(readers, va.DEFAULT_POLICY,
                    make_ctx(n_validation_public=3, train_patients_reference=frozenset({N + "P2"})))
    assert exc.value.code == 12 and not any(e[0] == "records" for e in readers.events)


def test_allocate_returns_only_select_and_digests():
    case = next(c for c in VECTORS["full"] if c["id"] == "V1")
    readers = SyntheticReaders(case["master"], case["records"], case["images"])
    res = va.allocate(readers, va.DEFAULT_POLICY, make_ctx(n_validation_public=3))
    assert set(vars(res)) == {"select_patient_ids", "allocation_digest", "select_digest", "image_receipts_sha256"}
    assert all(p.startswith(N) for p in res.select_patient_ids)


def test_two_images_for_one_study_is_cardinality_refusal():
    case = copy.deepcopy(next(c for c in VECTORS["full"] if c["id"] == "V1"))
    case["master"].append(["S1", "S1b.png", "P1", "validation", "pleural effusion"])
    out, _ = run_case(case)
    assert out == 13
