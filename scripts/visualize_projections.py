"""Figure of what each input looks like for real targets: one row per class.

Columns: three depth slices, the along-track and cross-track MIPs, and the five stacked
depth projections (`--views proj`). Copies of a target are skipped so each row is a distinct target.

Example:
    python scripts/visualize_projections.py --data-root "$DATA" --out docs/figures/projections_real.png
    python scripts/visualize_projections.py --data-root "$DATA" --per-class 3   # 3 targets per class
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
from src.data.svss_png import (  # noqa: E402
    CLASSES, PROJ_CHANNELS, depth_projections, duplicate_groups, find_targets, load_slices, load_target,
)

LABELS = {"max": "max", "mean": "mean", "std": "std (ringing)", "peak_depth": "peak depth", "centroid_depth": "centroid depth"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", default="experiments/projections_real.png")
    p.add_argument("--per-class", type=int, default=1)
    p.add_argument("--crop", type=int, default=98)
    p.add_argument("--size", type=int, default=128)
    args = p.parse_args()

    targets = find_targets(args.data_root)
    groups = duplicate_groups(targets)
    picked, seen = [], set()
    for c in range(len(CLASSES)):
        for t, g in zip(targets, groups):
            if t.label == c and g not in seen and sum(x.label == c for x in picked) < args.per_class:
                picked.append(t)
                seen.add(g)

    cols = ["slice 1 (shallow)", "slice 10", "slice 20 (deep)", "along-track MIP", "cross-track MIP"] + [LABELS[c] for c in PROJ_CHANNELS]
    fig, axes = plt.subplots(len(picked), len(cols), figsize=(1.7 * len(cols), 1.9 * len(picked)), squeeze=False)
    for r, t in enumerate(picked):
        stack = load_slices(t, args.size, crop=args.crop)
        mips = load_target(t, ["at", "ct"], args.size, crop=args.crop)
        proj = depth_projections(stack)
        panels = [stack[0], stack[9], stack[-1], mips[0], mips[1]] + list(proj)
        for c, (ax, img) in enumerate(zip(axes[r], panels)):
            depth_map = cols[c] in ("peak depth", "centroid depth")
            ax.imshow(img, cmap="Blues" if depth_map else "gray", vmin=0 if depth_map else None, vmax=1 if depth_map else None)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=8)
        axes[r, 0].set_ylabel(t.tid, fontsize=8)
    fig.text(0.5, 0.005, "Depth maps: light = shallow, dark = deep. Slices and projections are top-down views; "
             "MIPs are side views with depth increasing downward.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print("saved", args.out)


if __name__ == "__main__":
    main()
