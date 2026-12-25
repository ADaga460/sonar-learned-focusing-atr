"""Public linear AirSAS scenes (Blanford et al. 2024): load the delay-and-sum image and cut one patch per target.

Each scene file tXeY_NN.h5 holds seven targets of one type, hung in two rows (four, then three) at
nearly the same places in every collection. In the image the track runs left-right (columns, x) and
range increases downward (rows, y); late-time ringing therefore trails *below* each target's bright arc.

A patch is taken around each target's brightest pixel: `above` rows above it, `below` rows below it
(to include the ringing), and `half_width` columns either side. The image is ~3 mm per pixel.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

import h5py
import numpy as np

TARGETS = {"t0": "none", "t1": "solid_sphere", "t2": "hollow_sphere", "t3": "letter_O", "t4": "letter_Q"}
BACKGROUNDS = {"e1": "free_field", "e2": "flat_interface", "e3": "rough_interface", "e4": "partially_buried"}
# usual (row, col) of the seven targets in ch1 images, from t1e1_01 and t2e1_01; each scene is searched near these
NOMINAL = [(235, 447), (235, 690), (235, 923), (238, 1188), (488, 557), (488, 814), (490, 1060)]


@dataclass
class Patch:
    name: str        # e.g. t2e1_03_p4
    scene: str       # t2e1_03
    target: str      # t2
    background: str  # e1
    position: int    # 0-6, which of the seven slots (same slot = same place in the room)
    image: np.ndarray  # float32 dB magnitude, peak of the patch = 0


def scene_files(root: str, targets=("t1", "t2"), backgrounds=("e1",)) -> list[str]:
    files = sorted(glob.glob(os.path.join(root, "**", "*.h5"), recursive=True))
    keep = []
    for f in files:
        m = re.match(r"(t\d)(e\d)_\d+\.h5$", os.path.basename(f))
        if m and m.group(1) in targets and m.group(2) in backgrounds:
            keep.append(f)
    return keep


def load_image(path: str, channel: int = 1) -> np.ndarray:
    """Complex delay-and-sum image of one receiver channel (767 x 1667)."""
    with h5py.File(path, "r") as f:
        return f[f"ch{channel}/img_re"][()] + 1j * f[f"ch{channel}/img_im"][()]


def cut_patches(path: str, channel: int = 1, above: int = 24, below: int = 104, half_width: int = 48,
                search: int = 40, floor_db: float = -50.0) -> list[Patch]:
    """One dB patch per target. Each target is located as the brightest pixel within `search` pixels of its
    usual position; the patch is that target's magnitude in dB relative to its own peak, clipped at floor_db."""
    scene = os.path.basename(path)[:-3]
    mag = np.abs(load_image(path, channel))
    h, w = mag.shape
    out = []
    for k, (r, c) in enumerate(NOMINAL):
        r0, r1, c0, c1 = max(r - search, 0), min(r + search, h), max(c - search, 0), min(c + search, w)
        pr, pc = np.unravel_index(mag[r0:r1, c0:c1].argmax(), (r1 - r0, c1 - c0))
        pr, pc = pr + r0, pc + c0
        rows = slice(pr - above, pr + below)
        cols = slice(pc - half_width, pc + half_width)
        if rows.start < 0 or cols.start < 0 or rows.stop > h or cols.stop > w:
            continue
        p = mag[rows, cols]
        db = 20 * np.log10(p / p.max() + 1e-12)
        out.append(Patch(name=f"{scene}_p{k}", scene=scene, target=scene[:2], background=scene[2:4], position=k,
                         image=np.clip(db, floor_db, 0).astype(np.float32)))
    return out


def to_unit(db: np.ndarray, floor_db: float = -50.0) -> np.ndarray:
    """dB patch (floor_db..0) to 0..1 for the network and for display."""
    return ((db - floor_db) / -floor_db).astype(np.float32)
