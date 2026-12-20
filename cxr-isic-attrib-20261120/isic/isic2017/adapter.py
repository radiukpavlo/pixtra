"""ISIC 2017 dataset adapter for the exploratory 2x2 study (PI FINAL 20261119-0911; exploratory, not pre-registered).

Reads the published ISIC 2017 challenge files of one official split (train, validation or test) and turns them into
the inputs of the pilot pipeline:

* an index of the split (one row per image: paths, the Part 3 diagnosis and the two binary heads);
* the 512-pixel RGB letterboxed canvas of each image (the frame of the 4 x 4 grid bottleneck), with its geometry;
* the lesion mask (Part 1) and the four dermoscopic-pattern masks (Part 2 superpixels and features), as float
  coverage on the canvas, for the pixel-attribution comparisons;
* the semantic targets B (the "understandable features") computed at native resolution from Part 1 and Part 2;
* group identifiers (near-duplicate image clusters, plus optional explicit links) and the group-level outer folds
  with fit / select / gate / heldout roles on the official TRAIN split only.

Every documented check, and every decoding or parsing failure of an input file, raises :class:`AdapterError`
(with the file name); nothing is silently dropped or defaulted. Programming errors (wrong argument types) may still
raise other exceptions. The low-level functions here are UNGUARDED utilities: the partition rules (which split may be
opened when) are enforced by the step entrypoints before any file is opened (design plan 10). The published formats
(challenge.isic-archive.com/landing/2017/42, /43, /44, read 2026-11-19):

* image ``ISIC_<7 digits>.jpg`` (RGB JPEG); superpixels ``ISIC_<id>_superpixels.png`` (8-bit RGB, superpixel index
  ``R + (G << 8) + (B << 16)``), both in the Data archive;
* Part 1 mask ``ISIC_<id>_segmentation.png`` (8-bit single channel, 0 background, 255 lesion; the page writes
  ``_Segmentation``, so the case of that suffix is accepted either way);
* Part 2 ``ISIC_<id>.json`` (``ISIC_<id>_features.json`` is also accepted; exactly one per image) with the keys
  ``pigment_network``, ``negative_network``, ``streaks`` and ``milia_like_cyst`` (the archive keys, verified on
  all 2000 train members by the read-only survey of 2026-11-19; the challenge page words them ``network``,
  ``negative network``, ``streaks``, ``milia-like cysts``), each a 0/1 integer array over the superpixels;
* Part 3 CSV: image id, melanoma 0/1, seborrheic keratosis 0/1 (an ``image_id,melanoma,seborrheic_keratosis``
  header row is accepted; nevus is the remaining class).

This module never downloads anything and has no torch dependency.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

SPLITS = ("train", "validation", "test")
IMAGE_ID = re.compile(r"ISIC_\d{7}")
PATTERN_KEYS: dict[str, str] = {                  # archive Part 2 key -> pattern slug (fixed order)
    "pigment_network": "pigment_network",
    "negative_network": "negative_network",
    "streaks": "streaks",
    "milia_like_cyst": "milia_like_cysts",
}
PATTERNS: tuple[str, ...] = tuple(PATTERN_KEYS.values())
DIAGNOSES = ("melanoma", "seborrheic_keratosis", "nevus")
HEADS = ("Y_melanoma", "Y_seborrheic_keratosis")   # head 0 (melanoma) is the audited core head
STRATUM = {"nevus": 0, "seborrheic_keratosis": 1, "melanoma": 2}   # group stratum = most severe diagnosis
LESION_TARGETS = ("lesion_area_fraction", "lesion_centroid_x", "lesion_centroid_y")
PATTERN_TARGET_SUFFIXES = ("present", "area_in_lesion", "centroid_x", "centroid_y", "peripheral_share")

_FILE_RULES = {
    "image": re.compile(r"(ISIC_\d{7})\.jpg"),
    "superpixels": re.compile(r"(ISIC_\d{7})_superpixels\.png"),
    "mask": re.compile(r"(ISIC_\d{7})_[Ss]egmentation\.png"),
    "features": re.compile(r"(ISIC_\d{7})(?:_features)?\.json"),
}


class AdapterError(ValueError):
    """A published input does not have the expected form; the adapter stops instead of guessing."""


# ----------------------------------------------------------------------------------------------- Part 3 labels
def _binary(value: str, where: str) -> int:
    try:
        v = float(value)
    except ValueError as exc:
        raise AdapterError(f"{where}: {value!r} is not 0 or 1") from exc
    if v not in (0.0, 1.0):
        raise AdapterError(f"{where}: {value!r} is not 0 or 1")
    return int(v)


def read_part3(path: str | Path) -> pd.DataFrame:
    """Part 3 ground truth -> columns image_id, diagnosis, Y_melanoma, Y_seborrheic_keratosis (CSV order kept)."""
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    if raw.shape[1] != 3:
        raise AdapterError(f"{Path(path).name}: {raw.shape[1]} columns, expected 3")
    if len(raw) and raw.iloc[0, 0].strip().lower() == "image_id":
        header = [str(c).strip() for c in raw.iloc[0]]
        if header != ["image_id", "melanoma", "seborrheic_keratosis"]:
            raise AdapterError(f"{Path(path).name}: unexpected header {header}")
        raw = raw.iloc[1:]
    if raw.empty:
        raise AdapterError(f"{Path(path).name}: no rows")
    rows = []
    for k, (iid, mel, sk) in enumerate(raw.itertuples(index=False, name=None), start=1):
        iid = iid.strip()
        if not IMAGE_ID.fullmatch(iid):
            raise AdapterError(f"{Path(path).name} row {k}: bad image id {iid!r}")
        m, s = _binary(mel.strip(), f"row {k} melanoma"), _binary(sk.strip(), f"row {k} seborrheic_keratosis")
        if m and s:
            raise AdapterError(f"{Path(path).name} row {k}: both melanoma and seborrheic keratosis")
        diagnosis = "melanoma" if m else "seborrheic_keratosis" if s else "nevus"
        rows.append((iid, diagnosis, float(m), float(s)))
    out = pd.DataFrame(rows, columns=["image_id", "diagnosis", *HEADS])
    if out["image_id"].duplicated().any():
        raise AdapterError(f"{Path(path).name}: duplicated image ids")
    return out


# ------------------------------------------------------------------------------------------------ split index
def _scan(folder: Path, kind: str) -> tuple[dict[str, Path], list[str]]:
    """Files of one kind in ``folder`` keyed by image id; returns (matches, ignored names). Two files of the same
    kind for one image (e.g. both ``.json`` and ``_features.json``) are an error."""
    rule = _FILE_RULES[kind]
    found: dict[str, Path] = {}
    ignored: list[str] = []
    for p in sorted(folder.iterdir()):
        m = rule.fullmatch(p.name) if p.is_file() else None
        if m is None:
            ignored.append(p.name)
            continue
        if m.group(1) in found:
            raise AdapterError(f"{folder.name}: two {kind} files for {m.group(1)}")
        found[m.group(1)] = p
    return found, ignored


def build_split_index(split: str, images_dir: str | Path, part1_dir: str | Path, part2_dir: str | Path,
                      part3_csv: str | Path) -> pd.DataFrame:
    """One row per image of ``split``. The image ids of the Part 3 CSV, the images, the superpixel maps, the lesion
    masks and the feature files must be exactly the same set; files that match none of the four name rules (for
    example a metadata CSV) are listed in ``attrs['ignored_files']``. Rows are sorted by image id."""
    if split not in SPLITS:
        raise AdapterError(f"unknown split {split!r}")
    labels = read_part3(part3_csv)
    images, ign_i = _scan(Path(images_dir), "image")
    superpixels, ign_s = _scan(Path(images_dir), "superpixels")
    masks, ign_m = _scan(Path(part1_dir), "mask")
    feats, ign_f = _scan(Path(part2_dir), "features")
    want = set(labels["image_id"])
    for kind, got in (("image", images), ("superpixels", superpixels), ("mask", masks), ("features", feats)):
        if set(got) != want:
            raise AdapterError(f"{split}: {kind} ids differ from Part 3 ({len(set(got) - want)} extra, "
                               f"{len(want - set(got))} missing)")
    out = labels.sort_values("image_id").reset_index(drop=True)
    out.insert(1, "split", split)
    out["image_path"] = [str(images[i]) for i in out["image_id"]]
    out["superpixels_path"] = [str(superpixels[i]) for i in out["image_id"]]
    out["mask_path"] = [str(masks[i]) for i in out["image_id"]]
    out["features_path"] = [str(feats[i]) for i in out["image_id"]]
    # an image file is "ignored" by the superpixel rule and vice versa; only names matching neither are reported
    data_ignored = sorted(set(ign_i) & set(ign_s))
    out.attrs["ignored_files"] = {"data": data_ignored, "part1": ign_m, "part2": ign_f}
    return out


# ------------------------------------------------------------------------------------------------ decoding
def _load(path: str | Path, mode: str, what: str) -> np.ndarray:
    """Decode one image file in exactly ``mode``; any open/decode failure becomes AdapterError."""
    try:
        with Image.open(path) as im:
            if im.mode != mode:
                raise AdapterError(f"{Path(path).name}: {what} mode {im.mode}, expected {mode}")
            return np.asarray(im, dtype=np.uint8)
    except AdapterError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise AdapterError(f"{Path(path).name}: {what} cannot be decoded ({type(exc).__name__})") from exc


def decode_rgb(path: str | Path) -> np.ndarray:
    """(H, W, 3) uint8. Only mode RGB is accepted; no EXIF transpose (the challenge removed EXIF tags)."""
    arr = _load(path, "RGB", "image")
    if arr.ndim != 3 or arr.shape[2] != 3 or min(arr.shape[:2]) < 1:
        raise AdapterError(f"{Path(path).name}: unexpected image shape {arr.shape}")
    return arr


def decode_lesion_mask(path: str | Path, shape: tuple[int, int]) -> np.ndarray:
    """(H, W) bool lesion mask; mode L, values only 0 and 255, same size as the image, at least one lesion pixel."""
    arr = _load(path, "L", "mask")
    if arr.shape != tuple(shape):
        raise AdapterError(f"{Path(path).name}: mask shape {arr.shape} differs from the image {tuple(shape)}")
    if not np.isin(arr, (0, 255)).all():
        raise AdapterError(f"{Path(path).name}: mask values other than 0 and 255")
    mask = arr == 255
    if not mask.any():
        raise AdapterError(f"{Path(path).name}: empty lesion mask")
    return mask


def decode_superpixels(path: str | Path, shape: tuple[int, int]) -> np.ndarray:
    """(H, W) int64 superpixel index = R + (G << 8) + (B << 16)."""
    arr = _load(path, "RGB", "superpixel")
    if arr.shape[:2] != tuple(shape):
        raise AdapterError(f"{Path(path).name}: superpixel shape {arr.shape[:2]} differs from the image {tuple(shape)}")
    a = arr.astype(np.int64)
    return a[..., 0] + (a[..., 1] << 8) + (a[..., 2] << 16)


def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``json.loads`` object hook of both Part 2 readers: a key repeated in one JSON object is refused (review
    20261119-133543Z L1), never silently overwritten by its last value."""
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def read_features(path: str | Path) -> dict[str, np.ndarray]:
    """Part 2 features -> {pattern slug: bool array over superpixels}; exactly the four published keys, one length."""
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=no_duplicate_keys)
    except (OSError, ValueError) as exc:
        raise AdapterError(f"{Path(path).name}: unreadable JSON ({exc})") from exc
    if not isinstance(obj, dict) or set(obj) != set(PATTERN_KEYS):
        keys = sorted(obj) if isinstance(obj, dict) else type(obj).__name__
        raise AdapterError(f"{Path(path).name}: keys {keys}, expected {sorted(PATTERN_KEYS)}")
    out: dict[str, np.ndarray] = {}
    n = None
    for key, slug in PATTERN_KEYS.items():
        v = obj[key]
        if not isinstance(v, list) or not v:
            raise AdapterError(f"{Path(path).name}: {key!r} is not a non-empty list")
        # JSON integers 0 or 1 only (review 20261119-130635Z M1); floats, booleans, strings, nulls, nested refused
        if not all(type(x) is int and x in (0, 1) for x in v):
            raise AdapterError(f"{Path(path).name}: {key!r} has entries other than the integers 0 and 1")
        a = np.asarray(v, dtype=np.float64)
        if n is not None and len(a) != n:
            raise AdapterError(f"{Path(path).name}: the four arrays differ in length")
        n = len(a)
        out[slug] = a.astype(bool)
    return out


def pattern_masks(spidx: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """(H, W) bool mask of each pattern: the union of its superpixels."""
    if spidx.size == 0 or not feats:
        raise AdapterError("an empty superpixel index or feature set")
    n = len(next(iter(feats.values())))
    lo, hi = int(spidx.min()), int(spidx.max())
    if lo < 0 or hi >= n:                     # name the offending index (review 20261119-133543Z L3)
        raise AdapterError(f"superpixel index {lo if lo < 0 else hi} is outside the {n} feature entries")
    return {p: np.asarray(feats[p], dtype=bool)[spidx] for p in PATTERNS}


# ------------------------------------------------------------------------------------------------ canvas
def to_canvas(arr: np.ndarray, size: int = 512) -> tuple[np.ndarray, dict[str, Any]]:
    """Aspect-preserving resize of an (H, W, 3) uint8 image (long side = ``size``, PIL bilinear with its
    antialiasing filter) into a centred, zero-padded ``size`` x ``size`` x 3 uint8 canvas, and its geometry."""
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
        raise AdapterError("to_canvas needs an (H, W, 3) uint8 image")
    H, W = arr.shape[:2]
    scale = size / float(max(H, W))
    nh, nw = max(1, round(H * scale)), max(1, round(W * scale))
    small = np.asarray(Image.fromarray(arr).resize((nw, nh), resample=Image.BILINEAR, reducing_gap=None),
                       dtype=np.uint8)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    oy, ox = (size - nh) // 2, (size - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small
    geom = {"image_w": W, "image_h": H, "scale_x": nw / float(W), "scale_y": nh / float(H), "pad_x": ox,
            "pad_y": oy, "canvas_w": nw, "canvas_h": nh, "size": size,
            "pad_fraction": 1.0 - (nw * nh) / float(size * size)}
    return canvas, geom


def overlap_matrix(n_src: int, n_dst: int):
    """Sparse (n_dst, n_src) matrix of exact 1-D overlaps: destination pixel i covers the source interval
    [i * n_src / n_dst, (i + 1) * n_src / n_dst); entry (i, y) is the length of its overlap with source pixel
    [y, y + 1) divided by the destination pixel's length, so every row sums to 1 (exact area averaging). The
    interval ends are exact rationals (fractions.Fraction); only the final weights are floats."""
    from fractions import Fraction

    from scipy.sparse import csr_matrix

    if n_src < 1 or n_dst < 1:
        raise AdapterError("overlap_matrix needs positive sizes")
    rows, cols, vals = [], [], []
    step = Fraction(n_src, n_dst)
    for i in range(n_dst):
        lo, hi = i * step, (i + 1) * step
        for y in range(int(lo), min(n_src, -(-hi.numerator // hi.denominator))):
            ov = min(hi, Fraction(y + 1)) - max(lo, Fraction(y))
            if ov > 0:
                rows.append(i)
                cols.append(y)
                vals.append(float(ov / step))
    return csr_matrix((vals, (rows, cols)), shape=(n_dst, n_src))


def mask_to_canvas(mask: np.ndarray, geom: Mapping[str, Any]) -> np.ndarray:
    """(size, size) float32 coverage in [0, 1] of a native-resolution bool mask on the canvas: the EXACT fraction of
    each canvas pixel's area (under the same pixel mapping as the image resize) covered by the mask, by separable
    exact interval overlap (:func:`overlap_matrix`); zero in the letterbox padding. The covered area is preserved:
    coverage.sum() * (H / canvas_h) * (W / canvas_w) == mask.sum() up to floating-point rounding."""
    if mask.shape != (geom["image_h"], geom["image_w"]):
        raise AdapterError(f"mask shape {mask.shape} differs from the image geometry")
    size = int(geom["size"])
    wy = overlap_matrix(geom["image_h"], geom["canvas_h"])
    wx = overlap_matrix(geom["image_w"], geom["canvas_w"])
    cov = np.asarray((wx @ (wy @ mask.astype(np.float64)).T).T, dtype=np.float64).clip(0.0, 1.0).astype(np.float32)
    out = np.zeros((size, size), dtype=np.float32)
    oy, ox = geom["pad_y"], geom["pad_x"]
    out[oy:oy + geom["canvas_h"], ox:ox + geom["canvas_w"]] = cov
    return out


def native_to_canvas_xy(x: float, y: float, geom: Mapping[str, Any]) -> tuple[float, float]:
    """A native pixel-centre coordinate (x, y in pixels) -> canvas coordinates normalised to [0, 1] of the full
    ``size`` x ``size`` canvas (the frame of the 4 x 4 grid: column 0 is the left edge, row 0 the top)."""
    size = float(geom["size"])
    return (x * geom["scale_x"] + geom["pad_x"]) / size, (y * geom["scale_y"] + geom["pad_y"]) / size


# ------------------------------------------------------------------------------------------------ targets B
def target_names() -> list[str]:
    """Ordered target columns of B."""
    return [*LESION_TARGETS, *(f"{p}_{s}" for p in PATTERNS for s in PATTERN_TARGET_SUFFIXES)]


def target_families() -> dict[str, list[str]]:
    """Target families. ``presence`` holds the Boolean targets; ``area``, ``centroid`` and ``periphery`` the
    pattern geometry (the families of the rho_ISIC aggregate); ``lesion`` the Part 1 lesion geometry, reported
    separately and never part of rho_ISIC."""
    return {"presence": [f"{p}_present" for p in PATTERNS],
            "area": [f"{p}_area_in_lesion" for p in PATTERNS],
            "centroid": [f"{p}_centroid_{a}" for p in PATTERNS for a in ("x", "y")],
            "periphery": [f"{p}_peripheral_share" for p in PATTERNS],
            "lesion": list(LESION_TARGETS)}


def _centroid(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    return float(xs.mean()) + 0.5, float(ys.mean()) + 0.5      # pixel centres


def semantic_targets(lesion: np.ndarray, patterns: Mapping[str, np.ndarray], geom: Mapping[str, Any],
                     periphery_fraction: float) -> tuple[dict[str, float], dict[str, int]]:
    """Semantic targets B of one image from its native-resolution lesion and pattern masks.

    The region of pattern p is R_p = pattern mask AND lesion mask (Part 2 superpixels can cross the lesion border;
    the pixels outside are counted in the QC record, never used). Targets:

    * ``lesion_area_fraction`` (of the image), ``lesion_centroid_x`` / ``_y`` (canvas-normalised);
    * ``<p>_present`` 1.0 if R_p is non-empty, else 0.0;
    * ``<p>_area_in_lesion`` = |R_p| / |lesion|;
    * ``<p>_centroid_x`` / ``_y`` of R_p in canvas-normalised coordinates (NaN when R_p is empty: unobserved);
    * ``<p>_peripheral_share`` = |R_p in the peripheral band| / |R_p| (NaN when R_p is empty), where the band is the
      lesion pixels whose Euclidean distance to the nearest non-lesion pixel is at most ``periphery_fraction`` times
      the largest such distance in the lesion.
    """
    from scipy.ndimage import distance_transform_edt

    if not 0.0 < periphery_fraction < 1.0:
        raise AdapterError("periphery_fraction must lie in (0, 1)")
    if not lesion.any():
        raise AdapterError("empty lesion mask")
    n_les = float(lesion.sum())
    lx, ly = native_to_canvas_xy(*_centroid(lesion), geom)
    t: dict[str, float] = {"lesion_area_fraction": n_les / lesion.size, "lesion_centroid_x": lx,
                           "lesion_centroid_y": ly}
    qc: dict[str, int] = {}
    # pad by one background pixel so a lesion touching the image border still has a boundary there
    dist = distance_transform_edt(np.pad(lesion, 1))[1:-1, 1:-1]
    band = lesion & (dist <= periphery_fraction * dist.max())
    for p in PATTERNS:
        m = np.asarray(patterns[p], dtype=bool)
        if m.shape != lesion.shape:
            raise AdapterError(f"{p}: mask shape differs from the lesion mask")
        r = m & lesion
        qc[f"{p}_px_outside_lesion"] = int((m & ~lesion).sum())
        n_r = float(r.sum())
        t[f"{p}_present"] = 1.0 if n_r > 0 else 0.0
        t[f"{p}_area_in_lesion"] = n_r / n_les
        if n_r > 0:
            cx, cy = native_to_canvas_xy(*_centroid(r), geom)
            t[f"{p}_centroid_x"], t[f"{p}_centroid_y"] = cx, cy
            t[f"{p}_peripheral_share"] = float((r & band).sum()) / n_r
        else:
            t[f"{p}_centroid_x"] = t[f"{p}_centroid_y"] = t[f"{p}_peripheral_share"] = float("nan")
    return {k: t[k] for k in target_names()}, qc


def process_record(row: Mapping[str, Any], size: int, periphery_fraction: float) -> dict[str, Any]:
    """Everything the cache step needs for one index row: the RGB canvas, its geometry, the lesion coverage, the
    coverage of each superpixel-derived pattern region R_p (pattern AND lesion, the same regions as the targets B),
    the targets B, the QC counts and the D4 difference hashes."""
    img = decode_rgb(row["image_path"])
    hw = img.shape[:2]
    lesion = decode_lesion_mask(row["mask_path"], hw)
    pats = pattern_masks(decode_superpixels(row["superpixels_path"], hw), read_features(row["features_path"]))
    canvas, geom = to_canvas(img, size)
    targets, qc = semantic_targets(lesion, pats, geom, periphery_fraction)
    return {"image_id": row["image_id"], "canvas": canvas, "geometry": geom,
            "lesion_canvas": mask_to_canvas(lesion, geom),
            # the localisation targets are the SAME regions as B: R_p = pattern AND lesion (review M4)
            "pattern_canvas": np.stack([mask_to_canvas(pats[p] & lesion, geom) for p in PATTERNS]),
            "targets": targets, "qc": qc, "dhash": dhash_bits_d4(canvas, geom)}


# ------------------------------------------------------------------------------------------------ grouping
HASH_SIDE = 16
HASH_BITS = HASH_SIDE * HASH_SIDE


def dhash_bits_d4(canvas: np.ndarray, geom: Mapping[str, Any], side: int = HASH_SIDE) -> np.ndarray:
    """(8, side * side) bool difference hashes of the image content (the canvas without its letterbox padding) in
    the 8 orientations of D4 (element k: k mod 4 quarter turns, then a left-right reflection when k >= 4, as
    ``train.d4_numpy``). Each: grey levels on a (side + 1) x side grid (PIL BOX), one bit per horizontal neighbour
    comparison. Used only to find near-duplicate images; a rotated or reflected copy matches one of the 8 rows."""
    oy, ox = geom["pad_y"], geom["pad_x"]
    content = np.ascontiguousarray(canvas[oy:oy + geom["canvas_h"], ox:ox + geom["canvas_w"]])
    out = np.zeros((8, side * side), dtype=bool)
    for k in range(8):
        v = np.rot90(content, k % 4, axes=(0, 1))
        if k >= 4:
            v = v[:, ::-1]
        grey = np.asarray(Image.fromarray(np.ascontiguousarray(v)).convert("L")
                          .resize((side + 1, side), resample=Image.BOX), dtype=np.int16)
        out[k] = (grey[:, 1:] > grey[:, :-1]).ravel()
    return out


def _check_bits(bits: np.ndarray, n: int) -> np.ndarray:
    b = np.asarray(bits)
    if b.dtype != bool or b.shape != (n, 8, HASH_BITS):
        raise AdapterError(f"hash rows must be bool with shape ({n}, 8, {HASH_BITS}); got {b.dtype} {b.shape}")
    return b


def _check_ids(ids: Sequence[str]) -> list[str]:
    ids = list(ids)
    if not ids or any(not isinstance(i, str) or not IMAGE_ID.fullmatch(i) for i in ids) or len(set(ids)) != len(ids):
        raise AdapterError("image ids must be a non-empty list of unique ISIC_<7 digits> strings")
    return ids


def d4_distance(bits_a: np.ndarray, bits_b: np.ndarray) -> np.ndarray:
    """(n_a, n_b) Hamming distances minimised over ALL 64 orientation pairs: min over j, k of d(a in orientation j,
    b in orientation k) (review 080333Z H1). The horizontal difference hash after an anisotropic resize is not
    D4-equivariant, so no pair may be skipped. The result is therefore invariant to rotating or reflecting either
    image, or both. Computed exactly with +-1 codes: d = (bits - <s_a, s_b>) / 2, integers well inside float32 range."""
    a = np.asarray(bits_a)
    b = np.asarray(bits_b)
    nb = b.shape[0]
    sb = (2.0 * b.reshape(nb * 8, -1).astype(np.float32) - 1.0).T          # (bits, n_b * 8)
    best = None
    for j in range(8):
        sa = 2.0 * a[:, j].astype(np.float32) - 1.0                          # (n_a, bits)
        dot = (sa @ sb).reshape(a.shape[0], nb, 8).max(axis=2)
        d = np.rint((a.shape[2] - dot) / 2.0).astype(np.int32)
        best = d if best is None else np.minimum(best, d)
    return best


def group_ids(image_ids: Sequence[str], bits: np.ndarray, max_hamming: int, max_group_size: int,
              links: Iterable[tuple[str, str]] = ()) -> list[str]:
    """Group label per image: connected components of "D4-minimised difference-hash Hamming distance <=
    max_hamming" plus any explicit ``links`` (pairs of image ids known to show the same lesion). The label is the
    smallest image id of the group. These are DETECTED image-duplicate groups only; they do not identify patients or
    lesions (design plan 4). A group larger than ``max_group_size`` stops the step (the threshold would be merging
    unrelated images)."""
    ids = _check_ids(image_ids)
    b = _check_bits(bits, len(ids))
    ok = all(isinstance(x, int) and not isinstance(x, bool) for x in (max_hamming, max_group_size))
    if not ok or not 0 <= max_hamming < HASH_BITS or max_group_size < 1:
        raise AdapterError("invalid grouping thresholds")
    parent = list(range(len(ids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    dist = d4_distance(b, b)
    for i, j in zip(*np.nonzero(np.triu(dist <= max_hamming, k=1)), strict=True):
        union(int(i), int(j))
    pos = {s: k for k, s in enumerate(ids)}
    for a, c in links:
        if a not in pos or c not in pos:
            raise AdapterError("a lesion link names an image outside this split")
        union(pos[a], pos[c])
    roots: dict[int, list[str]] = {}
    for k in range(len(ids)):
        roots.setdefault(find(k), []).append(ids[k])
    largest = max(len(m) for m in roots.values())
    if largest > max_group_size:
        raise AdapterError(f"a near-duplicate group has {largest} images (limit {max_group_size}); the hash "
                           "threshold merges unrelated images")
    label = {r: min(members) for r, members in roots.items()}
    return [label[find(k)] for k in range(len(ids))]


def cross_split_links(ids_a: Sequence[str], bits_a: np.ndarray, ids_b: Sequence[str], bits_b: np.ndarray,
                      max_hamming: int) -> list[tuple[str, str, int]]:
    """Detected duplicate links BETWEEN two official splits as (id in a, id in b, D4 distance); label-free: only
    image hashes are compared. Official split membership is never changed; links are counted and reported, and the
    linked images define the "clean subset" sensitivity analysis (design plan 4)."""
    a, b = _check_ids(ids_a), _check_ids(ids_b)
    if set(a) & set(b):
        raise AdapterError("an image id appears in two official splits")
    d = d4_distance(_check_bits(bits_a, len(a)), _check_bits(bits_b, len(b)))
    return [(a[i], b[j], int(d[i, j])) for i, j in zip(*np.nonzero(d <= max_hamming), strict=True)]


# ------------------------------------------------------------------------------------------------ folds
def _rank_key(salt: str, *parts: str) -> str:
    return hashlib.sha256((salt + "|".join(parts)).encode("utf-8")).hexdigest()


def assert_split(splits: Iterable[str], allowed: str) -> None:
    """Partition firewall: only rows of the ``allowed`` official split may reach this step."""
    bad = sorted(set(splits) - {allowed})
    if bad:
        raise AdapterError(f"rows of {bad} reached a step that may only read {allowed!r}")


def assign_folds(index: pd.DataFrame, folds_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Group-level outer folds and per-fold roles on the official TRAIN split (the pilot 01 rule with
    ``group_id`` in place of the patient): groups are stratified by their most severe diagnosis, ordered within the
    stratum by the salted SHA-256 of the group id and dealt round-robin into ``n_outer`` folds; inside each fold's
    development part the same ordering under the role salt gives ``select`` (rank % modulus in select_ranks),
    ``gate`` (in gate_ranks) and ``fit``; the fold itself is ``heldout``. Returns a copy with ``outer_fold`` and
    ``role_f<k>`` columns, sorted by image id."""
    assert_split(index["split"], "train")
    for col in ("image_id", "group_id", "diagnosis"):
        if col not in index or index[col].isna().any():
            raise AdapterError(f"assign_folds needs a non-null {col} column")
    _check_ids(index["image_id"].tolist())
    if not all(isinstance(x, str) and IMAGE_ID.fullmatch(x) for x in index["group_id"]):
        raise AdapterError("group ids must be image ids")
    if not index["diagnosis"].isin(DIAGNOSES).all():
        raise AdapterError("unknown diagnosis")
    k, mod = folds_cfg["n_outer"], folds_cfg["role_modulus"]
    sel_l, gate_l = list(folds_cfg["select_ranks"]), list(folds_cfg["gate_ranks"])
    ints = all(isinstance(x, int) and not isinstance(x, bool) for x in [k, mod, *sel_l, *gate_l])
    sel, gate = set(sel_l), set(gate_l)
    if (not ints or k < 2 or mod < 3 or not sel or not gate or sel & gate or len(sel) != len(sel_l)
            or len(gate) != len(gate_l) or min(sel | gate) < 0 or max(sel | gate) >= mod):
        raise AdapterError("invalid fold configuration")
    g = index.assign(_s=index["diagnosis"].map(STRATUM))
    grp = g.groupby("group_id")["_s"].max().rename("stratum").reset_index()
    grp["okey"] = [_rank_key(folds_cfg["outer_salt"], x) for x in grp["group_id"]]
    grp = grp.sort_values(["stratum", "okey", "group_id"]).reset_index(drop=True)
    grp["outer_fold"] = grp.groupby("stratum").cumcount() % k
    for f in range(k):
        dev = grp[grp["outer_fold"] != f].copy()
        dev["rkey"] = [_rank_key(folds_cfg["role_salt"], str(f), x) for x in dev["group_id"]]
        dev = dev.sort_values(["stratum", "rkey", "group_id"])
        rank = dev.groupby("stratum").cumcount() % mod
        role = np.where(rank.isin(sel), "select", np.where(rank.isin(gate), "gate", "fit"))
        rmap = dict(zip(dev["group_id"], role, strict=True))
        grp[f"role_f{f}"] = [rmap.get(x, "heldout") for x in grp["group_id"]]
    out = index.merge(grp.drop(columns=["okey", "stratum"]), on="group_id", how="left", validate="many_to_one")
    out = out.sort_values("image_id").reset_index(drop=True)
    if len(out) != len(index) or not out["outer_fold"].isin(range(k)).all():
        raise AdapterError("an image lost its outer fold")
    for f in range(k):
        role = out[f"role_f{f}"]
        if not role.isin(("fit", "select", "gate", "heldout")).all() or not (
                (role == "heldout") == (out["outer_fold"] == f)).all():
            raise AdapterError(f"fold {f}: an image has no valid role")
    return out


def check_fold_support(folds: pd.DataFrame, minimum: Mapping[str, int], n_outer: int) -> dict[str, dict[str, int]]:
    """Admission check of the fold table (before any fit): in every fold, the number of melanoma images in each role
    must reach ``minimum[role]``; returns the counts, raises otherwise."""
    counts: dict[str, dict[str, int]] = {}
    for f in range(n_outer):
        mel = folds[folds["diagnosis"] == "melanoma"][f"role_f{f}"].value_counts()
        counts[f"f{f}"] = {r: int(mel.get(r, 0)) for r in ("fit", "select", "gate", "heldout")}
        short = [r for r, m in minimum.items() if counts[f"f{f}"][r] < int(m)]
        if short:
            raise AdapterError(f"fold {f}: too few melanoma images in {short}")
    return counts
