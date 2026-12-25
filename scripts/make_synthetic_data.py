"""Make a SYNTHETIC stand-in for Trung's `First Model` folder, to test the pipeline without lab access.

Not sonar data: toy targets drawn to mimic the file format only. Each target folder gets 20 depth-slice
PNGs (108 x 103), drawn with the same export palette and stretched per slice like the real exports.
IDs 1..N are non-resonant (a target reflection only); N+1..2N are resonant (the reflection plus energy
that keeps ringing below it, fading and spreading with depth). A few exact copies are added, like the
duplicates found in the real set. Numbers trained on this mean nothing about real sonar.

    python scripts/make_synthetic_data.py --out "synthetic/First Model" --n 60
    python scripts/train_cam.py --data-root "synthetic/First Model" --n-nonresonant 60 --epochs 10
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.colormap import to_palette  # noqa: E402

H, W, D = 108, 103, 20


def target(rng, resonant: bool) -> np.ndarray:
    y, x = np.mgrid[:H, :W]
    cx, cy = W / 2 + rng.integers(-10, 10), H / 2 + rng.integers(-10, 10)
    top = rng.integers(2, 5)               # depth of the target reflection
    size = rng.uniform(25, 60)             # target footprint (pixels^2)
    ring = rng.uniform(0.3, 0.6)           # ringing strength
    decay = rng.uniform(4, 9)              # slices for ringing to fade by 1/e
    stack = np.empty((D, H, W), np.float32)
    for z in range(D):
        a = rng.normal(0.3, 0.08, (H, W))
        if top <= z <= top + 1:
            a += 0.6 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / size)
        if resonant and z > top + 1:
            dz = z - top - 1
            a += ring * np.exp(-dz / decay) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (size + 6 * dz))
        stack[z] = (a - a.min()) / (a.max() - a.min())   # each slice stretched to the full palette
    return stack


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="synthetic/First Model")
    p.add_argument("--n", type=int, default=60, help="targets per class")
    p.add_argument("--copies", type=int, default=4, help="exact duplicate targets to add")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    if os.path.exists(args.out) and os.listdir(args.out):
        sys.exit(f"{args.out} is not empty; choose another --out")
    for tid in range(1, 2 * args.n + 1):
        folder = os.path.join(args.out, str(tid))
        os.makedirs(os.path.join(folder, "MultiSlices"))
        os.makedirs(os.path.join(folder, "AlongTrack"))
        os.makedirs(os.path.join(folder, "CrossTrack"))
        for z, s in enumerate(target(rng, resonant=tid > args.n)):
            cv2.imwrite(os.path.join(folder, "MultiSlices", f"slice_{z + 1:02d}.png"), to_palette(s))
    for i in range(args.copies):  # copies get new IDs past the end, same class as their source
        src = int(rng.integers(1, 2 * args.n + 1))
        dst = 2 * args.n + 1 + i if src > args.n else None
        if dst:
            shutil.copytree(os.path.join(args.out, str(src)), os.path.join(args.out, str(dst)))
    print(f"wrote {2 * args.n} synthetic targets (+ copies) to {args.out}; non-resonant IDs 1-{args.n}")


if __name__ == "__main__":
    main()
