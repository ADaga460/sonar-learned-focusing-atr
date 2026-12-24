"""Resonant vs. non-resonant data: Trung's `First Model` set, side views built from the depth
slices, and approximate ground-truth boxes around the resonance region.

`First Model/<ID>/MultiSlices/*.png` holds 20 depth slices per target. Per Trung's first-classifier
script (GitHub `First Classifier - Bi-Conv-LSTM/create_HDF5.py`): IDs 1-245 are non-resonant,
246-475 resonant. Only the slices exist for these targets (their AlongTrack/CrossTrack folders are
empty), so side views are rebuilt from the slices here.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

import cv2
import numpy as np

from .svss_png import read_intensity

LABELS = ("nonresonant", "resonant")


@dataclass
class RTarget:
    tid: str
    label: int  # 0 non-resonant, 1 resonant
    folder: str


def find_first_model_targets(root: str, n_nonresonant: int = 245) -> list[RTarget]:
    """Targets under `root` (the First Model folder); label from the folder's numeric ID."""
    out = []
    for name in sorted(os.listdir(root), key=lambda s: (len(s), s)):
        folder = os.path.join(root, name)
        if not os.path.isdir(folder) or not name[:5].strip().isdigit():
            continue
        tid = int(name[:5])
        out.append(RTarget(tid=name, label=0 if tid <= n_nonresonant else 1, folder=folder))
    if not out:
        raise FileNotFoundError(f"no numbered target folders under {root}")
    return out


def load_stack(folder: str, n_slices: int = 20, crop: int = 98) -> np.ndarray:
    """(n_slices, crop, crop) intensity stack, shallowest slice first, center-cropped, native resolution."""
    files = sorted(glob.glob(os.path.join(folder, "MultiSlices", "*.png")))
    if len(files) < n_slices:
        raise ValueError(f"{folder}: expected {n_slices} slices, found {len(files)}")
    out = []
    for f in files[:n_slices]:
        img = read_intensity(f)
        h, w = img.shape
        top, left = (h - crop) // 2, (w - crop) // 2
        out.append(img[top:top + crop, left:left + crop])
    return np.stack(out)


def side_view(stack: np.ndarray, side: str = "both", reduce: str = "mean") -> np.ndarray:
    """Depth-by-horizontal image(s) from a (depth, rows, cols) stack: depth runs down the image.

    side  x: collapse the rows (view along the image's row axis), y: collapse the columns,
          both: the two side-by-side (x | y), so every vertical strip is still one horizontal position.
    reduce mean ("summation of the slices" in the meeting notes) or max (a MIP).
    Which image axis is along-track in the slice PNGs is not yet confirmed.
    Each row is normalized against its own depth's background (see normalize_rows).
    """
    f = np.mean if reduce == "mean" else np.max
    sx, sy = normalize_rows(f(stack, axis=1)), normalize_rows(f(stack, axis=2))  # (depth, cols), (depth, rows)
    if side == "x":
        return sx
    if side == "y":
        return sy
    return np.concatenate([sx, sy], axis=1)


def normalize_rows(v: np.ndarray) -> np.ndarray:
    """Put every depth row on a common scale, then map the view to [0, 1].

    Each slice PNG was stretched to the full palette on export, so background brightness jumps from
    one depth to the next. Subtracting each row's median and dividing by its spread removes that
    export artifact; what remains is how much brighter a pixel is than its own depth's background.
    """
    med = np.median(v, axis=1, keepdims=True)
    spread = np.median(np.abs(v - med), axis=1, keepdims=True) * 1.4826 + 1e-6
    z = np.clip((v - med) / spread, -3, 8)
    return ((z + 3) / 11).astype(np.float32)


def auto_resonance_box(view: np.ndarray, k: float = 2.0, m: float = 0.5, max_gap: float = 0.08, min_pixels: int = 3):
    """Approximate box (row0, row1, col0, col1), inclusive, from the target down through its ringing.

    1. Target: pixels brighter than mean + k*std of the view; the brightest connected component.
    2. Ringing: the mean intensity of the target's columns is followed row by row below the target;
       the box extends down while it stays above background + m*std (background = median and std of
       the whole view), allowing gaps of up to max_gap * height rows.
    Returns None if no target passes step 1. A first heuristic, to be checked on real images with
    `scripts/show_resonance_boxes.py` and replaced by hand-drawn boxes where it fails.
    """
    v = view.astype(np.float32)
    hgt = v.shape[0]
    mask = (v > v.mean() + k * v.std()).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_pixels]
    if not comps:
        return None
    main = max(comps, key=lambda i: v[lab == i].max())
    x, y, w, h, _ = stats[main]
    r0, r1, c0, c1 = int(y), int(y + h - 1), int(x), int(x + w - 1)
    profile = v[:, c0:c1 + 1].mean(axis=1)
    if hgt >= 9:
        profile = np.convolve(profile, np.ones(3) / 3, mode="same")
    thr = np.median(v) + m * v.std()
    gap_allowed, gap, last = max(1, int(round(max_gap * hgt))), 0, r1
    for r in range(r1 + 1, hgt):
        if profile[r] > thr:
            last, gap = r, 0
        else:
            gap += 1
            if gap > gap_allowed:
                break
    return r0, int(last), c0, c1


def auto_resonance_boxes(view: np.ndarray, side: str, **kw) -> list:
    """Boxes for a side view; with side='both' each half (x view | y view) gets its own box,
    so ringing visible in both views is marked in both."""
    if side != "both":
        b = auto_resonance_box(view, **kw)
        return [list(b)] if b else []
    half = view.shape[1] // 2
    out = []
    for off, part in ((0, view[:, :half]), (half, view[:, half:])):
        b = auto_resonance_box(part, **kw)
        if b:
            out.append([b[0], b[1], b[2] + off, b[3] + off])
    return out


def box_to_mask(boxes, shape) -> np.ndarray:
    """Fill a list of (row0, row1, col0, col1) boxes, inclusive, into a 0/1 mask. [] or None = empty."""
    m = np.zeros(shape, np.float32)
    if boxes and not isinstance(boxes[0], (list, tuple)):
        boxes = [boxes]
    for r0, r1, c0, c1 in boxes or []:
        m[r0:r1 + 1, c0:c1 + 1] = 1.0
    return m


def load_boxes(path: str | None) -> dict:
    """Hand-drawn boxes {target id: [[row0, row1, col0, col1], ...]} in side-view pixels; overrides auto boxes.
    An empty list means "no resonance region"."""
    if not path:
        return {}
    with open(path) as f:
        return json.load(f)


def similarity_groups(x: np.ndarray, threshold: float = 0.99) -> np.ndarray:
    """Group rows of x (one flattened image per target) whose correlation exceeds threshold."""
    x = x.reshape(len(x), -1).astype(np.float64)
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
    corr = x @ x.T / x.shape[1]
    parent = list(range(len(x)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.where(np.triu(corr, 1) > threshold)):
        parent[root(i)] = root(j)
    _, ids = np.unique([root(i) for i in range(len(x))], return_inverse=True)
    return ids
