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

CLASSES = ("Munition", "Shotput", "Steel_Alu")
VIEWS = ("at", "ct", "slices")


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


def _read_gray(path: str, size: int) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise OSError(f"could not read image: {path}")
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def _single_png(folder: str) -> str:
    files = sorted(glob.glob(os.path.join(folder, "*.png")))
    if len(files) != 1:
        raise ValueError(f"expected exactly 1 PNG in {folder}, found {len(files)}")
    return files[0]


def load_target(t: Target, views: list[str], size: int, n_slices: int = 20) -> np.ndarray:
    """Return a (channels, size, size) float array: one channel per MIP, n_slices for 'slices'."""
    chans = []
    for v in views:
        if v == "at":
            chans.append(_read_gray(_single_png(os.path.join(t.folder, "AlongTrack")), size))
        elif v == "ct":
            chans.append(_read_gray(_single_png(os.path.join(t.folder, "CrossTrack")), size))
        elif v == "slices":
            files = sorted(glob.glob(os.path.join(t.folder, "MultiSlices", "*.png")))
            if len(files) < n_slices:
                raise ValueError(f"{t.tid}: expected {n_slices} slices, found {len(files)}")
            chans.extend(_read_gray(f, size) for f in files[:n_slices])
        else:
            raise ValueError(f"unknown view {v!r}; choose from {VIEWS}")
    return np.stack(chans, axis=0)


class SVSSDataset(Dataset):
    """Images are loaded once into memory (230 targets is small)."""

    def __init__(self, targets: list[Target], views: list[str], size: int = 128, augment: bool = False):
        self.targets = targets
        self.views = views
        self.augment = augment
        self.x = np.stack([load_target(t, views, size) for t in targets])
        self.y = np.array([t.label for t in targets], dtype=np.int64)
        # Depth slices are horizontal planes, so 90-degree rotations and flips keep their
        # physics. MIPs have depth on the vertical axis: only a left-right flip is valid.
        self.rotate_ok = all(v == "slices" for v in views)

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
        x = (np.ascontiguousarray(x) - 0.5) / 0.25
        return torch.from_numpy(x), torch.tensor(self.y[i])
