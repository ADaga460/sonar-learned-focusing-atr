"""Figure of side views with their automatic resonance boxes, to judge the boxes before training.

Rows: resonant targets first, then non-resonant (which get no box during training; their box is
drawn dashed here only to show what the detector would have picked). Also prints box statistics
and writes the boxes to JSON, which can be hand-corrected and passed to train_cam.py --boxes.

    python scripts/show_resonance_boxes.py --data-root "$HOME/Dataset/Second Stage/First Model" --n 12
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.colormap import to_palette  # noqa: E402
from src.data.resonance import auto_resonance_boxes, find_first_model_targets, load_stack, side_view  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--n-nonresonant", type=int, default=245, help="IDs up to this are non-resonant")
    p.add_argument("--n", type=int, default=12, help="targets per class in the figure")
    p.add_argument("--side", default="both", choices=["x", "y", "both"])
    p.add_argument("--reduce", default="mean", choices=["mean", "max"])
    p.add_argument("--box-k", type=float, default=2.0)
    p.add_argument("--box-m", type=float, default=0.5)
    p.add_argument("--out", default="experiments/resonance_boxes.png")
    p.add_argument("--json", default="experiments/auto_boxes.json")
    p.add_argument("--export-dir", default=None,
                   help="also write every side view as a PNG here (for tools/box_annotator.html), named by target ID")
    args = p.parse_args()

    targets = find_first_model_targets(args.data_root, args.n_nonresonant)
    boxes, stats = {}, []
    rng = np.random.default_rng(0)
    pick = {c: set(rng.choice([i for i, t in enumerate(targets) if t.label == c], size=min(args.n, sum(t.label == c for t in targets)), replace=False).tolist()) for c in (1, 0)}
    shown = []
    for i, t in enumerate(targets):
        v = side_view(load_stack(t.folder), args.side, args.reduce)
        b = auto_resonance_boxes(v, args.side, k=args.box_k, m=args.box_m)
        boxes[t.tid] = b if t.label == 1 else []
        if args.export_dir:
            os.makedirs(args.export_dir, exist_ok=True)
            cv2.imwrite(os.path.join(args.export_dir, f"{t.tid}.png"), to_palette(v))
        if t.label == 1:
            stats.append([(x[1] - x[0] + 1, x[3] - x[2] + 1) for x in b])
        if i in pick[t.label]:
            shown.append((t, v, b))

    found = [s for s in stats if s]
    print(f"resonant targets with at least one box: {len(found)}/{len(stats)}")
    if found:
        h, w = np.array([b for s in found for b in s]).T
        print(f"box height (rows of {shown[0][1].shape[0]}): median {np.median(h):.0f}, range {h.min()}-{h.max()} | "
              f"width (cols): median {np.median(w):.0f}, range {w.min()}-{w.max()}")
    os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
    with open(args.json, "w") as f:
        json.dump(boxes, f, indent=1)

    shown.sort(key=lambda s: -s[0].label)
    cols = 4
    rows = int(np.ceil(len(shown) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 1.9 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (t, v, b) in zip(axes.flat, shown):
        ax.imshow(to_palette(v)[..., ::-1], aspect="auto", interpolation="nearest")
        for r0, r1, c0, c1 in b:
            ax.add_patch(patches.Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0 + 1, r1 - r0 + 1, fill=False,
                                           edgecolor="red", linewidth=1.5, linestyle="-" if t.label else "--"))
        ax.set_title(f"{t.tid} ({'resonant' if t.label else 'non-resonant'})", fontsize=8)
    fig.suptitle(f"Side views from the 20 slices (depth down, side={args.side}, {args.reduce}); red = auto box "
                 "(dashed on non-resonant: not used)", fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print("saved", args.out, "and", args.json)


if __name__ == "__main__":
    main()
