"""Strict image, stencil-map, manifest and archive input handling."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np
import cv2
from PIL import Image


class InputError(ValueError):
    pass


@dataclass(frozen=True)
class Part:
    name: str
    value: int


def read_rgb(path):
    try:
        with Image.open(path) as im:
            # Alpha is composited explicitly; invisible RGB must not become evidence.
            rgba = im.convert('RGBA')
            bg = Image.new('RGBA', rgba.size, (0, 0, 0, 255))
            return np.array(Image.alpha_composite(bg, rgba).convert('RGB'))
    except (OSError, ValueError) as e:
        raise InputError(f'Cannot read image {Path(path).name}: {e}') from e


def read_parts(path, mask_name):
    try:
        raw = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise InputError(f'Cannot read mapping: {e}') from e
    warnings = []
    if not isinstance(raw, dict) or not raw:
        raise InputError('Mapping must be a nonempty JSON object.')
    if all(isinstance(v, int) and not isinstance(v, bool) for v in raw.values()):
        rows = [{'Name': k, 'StencilValue': v} for k, v in raw.items()]
    else:
        key = mask_name if mask_name in raw else None
        if key is None and len(raw) == 1:
            key = next(iter(raw))
            warnings.append(f'Mapping key {key!r} differs from selected mask {mask_name!r}; sole mapping used.')
        if key is None:
            raise InputError('Multiple mappings: select a mask whose filename matches a JSON key.')
        rows = raw[key]
    if not isinstance(rows, list) or not rows:
        raise InputError('Mapping entries must be a nonempty list.')
    parts = []
    for row in rows:
        if not isinstance(row, dict):
            raise InputError('Each mapping entry must be an object.')
        name, value = row.get('Name'), row.get('StencilValue')
        if not isinstance(name, str) or not name.strip():
            raise InputError('Every part needs a nonempty Name.')
        if type(value) is not int or not 1 <= value <= 65535:
            raise InputError('StencilValue must be an integer from 1 to 65535; zero is background.')
        parts.append(Part(name, value))
    if len({p.value for p in parts}) != len(parts) or len({p.name for p in parts}) != len(parts):
        raise InputError('Part names and stencil values must be unique.')
    return parts, warnings


def read_mask(path, parts, target_size):
    try:
        with Image.open(path) as im:
            a = np.array(im.convert('RGB') if im.mode == 'P' else im)
    except OSError as e:
        raise InputError(f'Cannot read mask: {e}') from e
    if a.ndim == 3:
        rgb = a[:, :, :3]
        if np.all(rgb[:, :, 1:] == 0):
            a, encoding = rgb[:, :, 0], 'red-channel RGB stencil'
        elif np.all(rgb == rgb[:, :, :1]):
            a, encoding = rgb[:, :, 0], 'equal-channel grayscale'
        else:
            raise InputError('Unsupported multicolor mask; supply integer labels or red-channel stencil IDs.')
    elif a.ndim == 2:
        encoding = 'integer grayscale'
    else:
        raise InputError('Mask must have 2 or 3 dimensions.')
    if a.dtype.kind not in 'ui' or int(a.max()) > 65535:
        raise InputError('Mask labels must be unsigned integers <= 65535.')
    unknown = set(map(int, np.unique(a))) - {0, *(p.value for p in parts)}
    if unknown:
        raise InputError(f'Unexpected stencil values: {sorted(unknown)}')
    original = a.copy()
    th, tw = target_size
    h, w = a.shape
    if abs((w / h) / (tw / th) - 1) > .005:
        raise InputError('CAD/mask aspect ratios differ; resizing is not a valid coordinate mapping.')
    warnings = []
    if (h, w) != (th, tw):
        warnings.append(f'Mask resized from {w}x{h} to {tw}x{th} using nearest-neighbor labels.')
        a = cv2.resize(a, (tw, th), interpolation=cv2.INTER_NEAREST)
    return a.astype(np.uint16), original, encoding, warnings


def largest_region(binary):
    count, cc, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros(binary.shape, np.uint8), 0
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[idx, cv2.CC_STAT_AREA])
    return (cc == idx).astype(np.uint8), area


def is_anti_aliasing_bleed(binary, min_fragment_components=5, max_bleed_component_area=250):
    """Return True if a label consists solely of fragmented 1-px boundary speckles.

    Anti-aliasing along CAD silhouettes creates thin 1-pixel intermediate values
    that collide with occluded stencil IDs. Isolated single-component test regions
    (e.g. a single pixel) return False so they continue to be flagged uncertain.
    """
    mask_u8 = binary.astype(np.uint8)
    if not mask_u8.any():
        return False
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    n_comp = count - 1
    if n_comp < min_fragment_components:
        return False
    max_area = int(stats[1:, cv2.CC_STAT_AREA].max())
    if max_area > max_bleed_component_area:
        return False
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    eroded = cv2.erode(mask_u8, struct4, iterations=1)
    return int(eroded.sum()) == 0


def fingerprint(path):
    p = Path(path)
    return {'name': p.name, 'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}


def safe_extract(archive, destination, max_bytes=300_000_000):
    """Validate the entire ZIP before writing; never extract traversal or symlink entries."""
    root = Path(destination).resolve()
    with zipfile.ZipFile(archive) as z:
        if sum(i.file_size for i in z.infolist()) > max_bytes or len(z.infolist()) > 300:
            raise InputError('Archive exceeds extraction limits.')
        targets = set()
        for info in z.infolist():
            name = info.filename.replace('\\', '/')
            p = (root / name).resolve()
            if not p.is_relative_to(root) or ':' in name or (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise InputError('Unsafe archive entry.')
            key = str(p).casefold()
            if key in targets or p.exists():
                raise InputError('Archive contains duplicate or existing destinations.')
            targets.add(key)
        root.mkdir(parents=True, exist_ok=True)
        z.extractall(root)
    return root
