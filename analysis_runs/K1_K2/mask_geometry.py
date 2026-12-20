"""Pure annotation geometry shared by E0 and K2; no model or image-canvas reader."""
import io
import json
import numpy as np
from PIL import Image
from scipy.signal import fftconvolve

EPS = 1e-6


def require(condition, label):
    if not condition:
        raise ValueError(label)


def geometry(shape, size=512):
    h, w = shape
    scale = size / float(max(h, w))
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    return {'image_w': w, 'image_h': h, 'scale_x': nw / float(w),
            'scale_y': nh / float(h), 'pad_x': (size-nw)//2, 'pad_y': (size-nh)//2,
            'canvas_w': nw, 'canvas_h': nh, 'size': size,
            'pad_fraction': 1.0-(nw*nh)/float(size*size)}


def feature_bytes(raw, adapter):
    """The frozen read_features validation, with bytes replacing its Path reader."""
    obj = json.loads(raw.decode('utf-8'), object_pairs_hook=adapter.no_duplicate_keys)
    require(isinstance(obj, dict) and set(obj) == set(adapter.PATTERN_KEYS), 'feature_keys')
    out, n = {}, None
    for key, slug in adapter.PATTERN_KEYS.items():
        values = obj[key]
        require(isinstance(values, list) and bool(values), 'feature_list')
        require(all(type(x) is int and x in (0, 1) for x in values), 'feature_values')
        require(n is None or n == len(values), 'feature_lengths')
        n = len(values)
        out[slug] = np.asarray(values, dtype=np.float64).astype(bool)
    return out


def regions(superpixel_bytes, lesion_bytes, features_bytes, adapter):
    with Image.open(io.BytesIO(lesion_bytes)) as im:
        shape = (im.height, im.width)
    lesion = adapter.decode_lesion_mask(io.BytesIO(lesion_bytes), shape)
    sp = adapter.decode_superpixels(io.BytesIO(superpixel_bytes), shape)
    native = adapter.pattern_masks(sp, feature_bytes(features_bytes, adapter))
    geom = geometry(shape)
    lmask = adapter.mask_to_canvas(lesion, geom)
    masks = [adapter.mask_to_canvas(native[p] & lesion, geom) for p in adapter.PATTERNS]
    require(np.isfinite(lmask).all() and all(np.isfinite(p).all() for p in masks), 'finite_masks')
    require(all(np.all(p <= lmask+EPS) for p in masks), 'pattern_inside_lesion')
    return lmask, masks


def crop(pattern):
    points = np.argwhere(pattern > 0)
    if not len(points):
        return None
    y0, x0 = points.min(axis=0)
    y1, x1 = points.max(axis=0)+1
    return pattern[y0:y1, x0:x1].copy()


def translations(pattern, lesion, first_only=False):
    """Exact discrete translations; FFT only screens candidates, then checks each mask."""
    patch = crop(pattern)
    if patch is None or float(np.maximum(lesion-pattern, 0).sum(dtype=np.float64)) <= 0:
        return None, np.empty((0, 2), dtype=np.int64)
    support = patch > 0
    allowed = (lesion > 0) & ~(pattern > 0)
    count = int(support.sum())
    if count > int(allowed.sum()):
        return patch, np.empty((0, 2), dtype=np.int64)
    hits = fftconvolve(allowed.astype(np.float64), support[::-1, ::-1].astype(np.float64), mode='valid')
    rounded = np.rint(hits)
    require(np.all(np.abs(hits-rounded) <= 1e-5), 'translation_integer_roundoff')
    candidate_map = rounded == count
    strict = allowed & (lesion >= float(patch.max())-EPS)
    strict_hits = fftconvolve(strict.astype(np.float64), support[::-1, ::-1].astype(np.float64), mode='valid')
    require(np.all(np.abs(strict_hits-np.rint(strict_hits)) <= 1e-5), 'strict_integer_roundoff')
    accepted_map = (np.rint(strict_hits) == count) & candidate_map
    if first_only and accepted_map.any():
        return patch, np.argwhere(accepted_map)[:1].astype(np.int64)
    candidates = np.argwhere(candidate_map & ~accepted_map)
    h, w = patch.shape
    for y, x in candidates:
        local_l = lesion[y:y+h, x:x+w]
        local_p = pattern[y:y+h, x:x+w]
        if np.all(patch <= local_l+EPS) and not np.any(support & (local_p > 0)):
            accepted_map[y,x] = True
            if first_only:
                break
    return patch, np.argwhere(accepted_map).astype(np.int64)


def fill_rgb(canvas, lesion, pattern):
    weights = np.maximum(lesion.astype(np.float64)-pattern.astype(np.float64), 0)
    total = float(weights.sum())
    require(total > 0, 'fill_support')
    return ((weights[..., None]*canvas.astype(np.float64)).sum(axis=(0, 1))/total).astype(np.float32)


def intervention(canvas, mask, fill):
    x = np.asarray(canvas, dtype=np.float32)
    require(x.shape[:2] == mask.shape and x.shape[2] == 3, 'canvas_shape')
    result = (1.0-mask[..., None])*x + mask[..., None]*fill
    require(np.isfinite(result).all(), 'finite_intervention')
    return np.ascontiguousarray(result, dtype=np.float32)


def controls(pattern, lesion, row, pattern_index, k=10):
    patch, possible = translations(pattern, lesion)
    require(len(possible) > 0, 'translation_support')
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261213, int(row), int(pattern_index)])))
    chosen = rng.choice(len(possible), size=k, replace=len(possible) < k)
    h, w = patch.shape
    masks = []
    for index in chosen:
        y, x = possible[index]
        mask = np.zeros_like(pattern)
        mask[y:y+h, x:x+w] = patch
        require(np.array_equal(mask[mask>0], patch[patch>0]), 'translated_weights')
        require(not np.any((mask>0)&(pattern>0)), 'control_overlap')
        require(np.all(mask <= lesion+EPS), 'control_inside_lesion')
        masks.append(mask)
    return masks
