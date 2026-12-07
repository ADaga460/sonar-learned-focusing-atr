"""Synthetic illustration of stacked depth projections (not real data).

Builds toy 20-slice cubes for three shapes of resonant ringing described in the proposal:
shotput (spreads equally in all directions: a cone), munition (starts at the munition's length
along-track and widens: trapezoid along-track, triangle cross-track), pipe (does not widen
along-track). Plots slices, side-view MIPs and the five projection maps using the same
`depth_projections` function the training code uses.

    python scripts/projection_explainer.py --out docs/figures/projection_explainer.png
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.svss_png import PROJ_CHANNELS, depth_projections  # noqa: E402

N, D, TOP = 64, 20, 3  # image size, slices, depth where the ringing starts

# (along-track half-width, cross-track half-width) of the energy footprint at depth z
SHAPES = {
    "Shotput (cone)": lambda z: (2 + 1.2 * z, 2 + 1.2 * z),
    "Munition (trapezoid / triangle)": lambda z: (8 + 0.9 * z, 1.5 + 0.9 * z),
    "Pipe (no along-track spread)": lambda z: (14, 1.5 + 0.9 * z),
}


def cube(shape_fn, rng):
    y, x = np.mgrid[:N, :N] - N / 2  # x = along-track (horizontal), y = cross-track (vertical)
    vol = np.zeros((D, N, N), np.float32)
    for z in range(D):
        rx, ry = shape_fn(max(z - TOP, 0))
        r = np.sqrt((x / rx) ** 2 + (y / ry) ** 2)
        amp = 1.0 if z < TOP else np.exp(-(z - TOP) / 7)
        vol[z] = amp / (1 + np.exp((r - 1) * 8))  # soft-edged ellipse
    vol += rng.normal(0, 0.03, vol.shape).astype(np.float32)
    return np.clip(vol, 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="docs/figures/projection_explainer.png")
    args = p.parse_args()
    rng = np.random.default_rng(0)

    groups = [("Depth slices (top-down)", ["slice 2", "slice 8", "slice 15"]),
              ("Side-view MIPs (depth down)", ["along-track", "cross-track"]),
              ("Stacked depth projections: new 'proj' input", ["max", "mean", "std", "peak depth", "centroid depth"])]
    cols = [c for _, cs in groups for c in cs]
    fig, axes = plt.subplots(len(SHAPES), len(cols), figsize=(1.75 * len(cols), 2.0 * len(SHAPES) + 0.6))
    for r, (name, fn) in enumerate(SHAPES.items()):
        vol = cube(fn, rng)
        proj = depth_projections(vol)
        panels = [vol[2], vol[8], vol[15], vol.max(1), vol.max(2)] + list(proj)
        for c, (ax, img) in enumerate(zip(axes[r], panels)):
            depth_map = cols[c] in ("peak depth", "centroid depth")
            ax.imshow(img, cmap="Blues" if depth_map else "gray", vmin=0, vmax=1 if not cols[c] == "std" else img.max(),
                      aspect="auto" if c in (3, 4) else "equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
        axes[r, 0].set_ylabel(name, fontsize=9)
    fig.suptitle("SYNTHETIC ILLUSTRATION (toy cubes, not sonar data): how each input sees three ringing shapes",
                 fontsize=11, fontweight="bold")
    fig.text(0.5, 0.01, "Columns 1-3: depth slices. 4-5: side views as in Trung's MIPs. 6-10: the five 'proj' channels. "
             "Depth maps: light = shallow, dark = deep.", ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print("saved", args.out)


if __name__ == "__main__":
    main()
