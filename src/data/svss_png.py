"""Load Trung Hoang's SVSS targets straight from their PNG folders.

Expected layout (as on the lab share):

    <root>/Munition/<id>/{MultiSlices,AlongTrack,CrossTrack}/*.png
    <root>/Shotput/<id>/...
    <root>/Steel_Alu/<id>/...

Labels come from the class folder a target sits in, not from ID ranges, so a gap
or reordering in the IDs cannot silently mislabel anything (a bug in the original
H5 scripts). Along-track and cross-track images are read from their own folders and
never swapped.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .colormap import is_palette_image, to_intensity

CLASSES = ("Munition", "Shotput", "Steel_Alu")
VIEWS = ("at", "ct", "slices", "proj")
PROJ_CHANNELS = ("max", "mean", "std", "peak_depth", "centroid_depth")


@dataclass
class Target:
    tid: str
    label: int
    folder: str


def find_targets(root: str) -> list[Target]:
    """List every target folder under the class folders of `root`."""
    targets = []
    for label, cls in enumerate(CLASSES):
        cls_dir = os.path.join(root, cls)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"missing class folder: {cls_dir}")
        for name in sorted(os.listdir(cls_dir)):
            folder = os.path.join(cls_dir, name)
            if os.path.isdir(folder):
                targets.append(Target(tid=f"{cls}/{name}", label=label, folder=folder))
    if not targets:
        raise FileNotFoundError(f"no targets found under {root}")
    return targets


def _read_gray(path: str, size: int, crop: int = 0) -> np.ndarray:
    """Read echo intensity, optionally center-crop to crop x crop, then resize to size x size.

    Cropping first matters: the exported PNGs differ in size by class (107x99 vs 108x103),
    so resizing the whole image would let the classifier read the class off the aspect ratio.
    """
    img = read_intensity(path)
    if crop:
        h, w = img.shape
        if h < crop or w < crop:
            raise ValueError(f"{path} is {h}x{w}, smaller than crop {crop}")
        top, left = (h - crop) // 2, (w - crop) // 2
        img = img[top:top + crop, left:left + crop]
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def read_intensity(path: str) -> np.ndarray:
    """Echo intensity in [0, 1] at the file's own resolution. Palette (color) images are mapped
    back through the export palette (see colormap.py); true grayscale images are divided by 255."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"could not read image: {path}")
    if is_palette_image(img):
        return to_intensity(img)
    return img[..., 0].astype(np.float32) / 255.0


def _single_png(folder: str) -> str:
    files = sorted(glob.glob(os.path.join(folder, "*.png")))
    if len(files) != 1:
        raise ValueError(f"expected exactly 1 PNG in {folder}, found {len(files)}")
    return files[0]


def load_slices(t: Target, size: int, n_slices: int = 20, crop: int = 0) -> np.ndarray:
    """The depth slices as a (n_slices, size, size) stack, shallowest first."""
    files = sorted(glob.glob(os.path.join(t.folder, "MultiSlices", "*.png")))
    if len(files) < n_slices:
        raise ValueError(f"{t.tid}: expected {n_slices} slices, found {len(files)}")
    return np.stack([_read_gray(f, size, crop) for f in files[:n_slices]])


def depth_projections(stack: np.ndarray) -> np.ndarray:
    """Collapse the depth axis of a (depth, H, W) stack into five plan-view maps (PROJ_CHANNELS).

    max             brightest value down each column (a top-down MIP)
    mean            average energy down each column
    std             how much the energy varies with depth (ringing makes it vary)
    peak_depth      depth of the brightest slice, 0 = shallowest, 1 = deepest
    centroid_depth  energy-weighted mean depth: deeper where energy rings on below the target

    A plain MIP keeps only `max`; the other four keep how energy is spread over depth, which is
    where resonance shows up.
    """
    d = stack.shape[0]
    z = np.linspace(0.0, 1.0, d, dtype=np.float32)[:, None, None]
    total = stack.sum(0)
    centroid = (stack * z).sum(0) / np.maximum(total, 1e-6)
    peak = stack.argmax(0).astype(np.float32) / max(d - 1, 1)
    return np.stack([stack.max(0), stack.mean(0), stack.std(0), peak, centroid]).astype(np.float32)


def load_target(t: Target, views: list[str], size: int, n_slices: int = 20, crop: int = 0) -> np.ndarray:
    """Return a (channels, size, size) float array: 1 per MIP, n_slices for 'slices', 5 for 'proj'."""
    chans = []
    for v in views:
        if v == "at":
            chans.append(_read_gray(_single_png(os.path.join(t.folder, "AlongTrack")), size, crop))
        elif v == "ct":
            chans.append(_read_gray(_single_png(os.path.join(t.folder, "CrossTrack")), size, crop))
        elif v in ("slices", "proj"):
            stack = load_slices(t, size, n_slices, crop)
            chans.extend(stack if v == "slices" else depth_projections(stack))
        else:
            raise ValueError(f"unknown view {v!r}; choose from {VIEWS}")
    return np.stack(chans, axis=0)


class SVSSDataset(Dataset):
    """Images are loaded once into memory (230 targets is small)."""

    def __init__(self, targets: list[Target], views: list[str], size: int = 128, augment: bool = False,
                 crop: int = 0, norm: str = "fixed"):
        self.targets = targets
        self.views = views
        self.augment = augment
        self.norm = norm
        self.x = np.stack([load_target(t, views, size, crop=crop) for t in targets])
        self.y = np.array([t.label for t in targets], dtype=np.int64)
        # Depth slices and their projections are horizontal planes, so 90-degree rotations and
        # flips keep their physics. MIPs have depth on the vertical axis: only a left-right flip.
        self.rotate_ok = all(v in ("slices", "proj") for v in views)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        x = self.x[i]
        if self.augment:
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1]
            if self.rotate_ok:
                x = np.rot90(x, k=np.random.randint(4), axes=(1, 2))
                if np.random.rand() < 0.5:
                    x = x[:, ::-1, :]
        x = np.ascontiguousarray(x)
        if self.norm == "per-image":
            # removes each channel's overall brightness and contrast, so only shape is left
            x = (x - x.mean(axis=(1, 2), keepdims=True)) / (x.std(axis=(1, 2), keepdims=True) + 1e-6)
        else:
            x = (x - 0.5) / 0.25
        return torch.from_numpy(x), torch.tensor(self.y[i])


def duplicate_groups(targets: list[Target], threshold: float = 0.99, size: int = 64) -> np.ndarray:
    """Group targets whose along-track and cross-track MIPs are near-identical (pixel correlation
    above `threshold`). Returns one group id per target; copies share an id, so grouped
    cross-validation keeps every copy in the same fold."""
    x = np.stack([load_target(t, ["at", "ct"], size).reshape(-1) for t in targets])
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
    corr = x @ x.T / x.shape[1]
    parent = list(range(len(targets)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.where(np.triu(corr, 1) > threshold)):
        parent[root(i)] = root(j)
    roots = [root(i) for i in range(len(targets))]
    _, ids = np.unique(roots, return_inverse=True)
    return ids
