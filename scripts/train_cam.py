"""Resonant vs. non-resonant classifier with a class-activation-map (CAM) loss on vertical strips.

Input: a side view of each target built from its 20 depth slices (depth runs down the image).
Ground truth for the map: a box around the resonance region (auto-detected, or hand-drawn via
--boxes), filled into a mask; non-resonant targets get an empty mask.
Loss = cross-entropy (resonant vs. non-resonant) + lambda * strip CAM loss (per vertical strip,
rows weighted by depth, averaged over strips, then over the batch).

Folds keep near-identical targets together (StratifiedGroupKFold), the checkpoint is chosen on a
validation slice of the training folds, and each test fold is scored once.

Example (from the repo root, on G6):
    python scripts/train_cam.py --data-root "$HOME/Dataset/Second Stage/First Model" --dry-run
    python scripts/train_cam.py --data-root "$HOME/Dataset/Second Stage/First Model"
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.resonance import (  # noqa: E402
    LABELS, auto_resonance_boxes, box_to_mask, find_first_model_targets, load_boxes, load_stack, side_view,
    similarity_groups,
)
from src.training.cam_cv import run_cross_validation  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", required=True, help="the First Model folder (numbered target folders)")
    p.add_argument("--n-nonresonant", type=int, default=245, help="IDs up to this are non-resonant")
    p.add_argument("--side", default="both", choices=["x", "y", "both"])
    p.add_argument("--reduce", default="mean", choices=["mean", "max"])
    p.add_argument("--boxes", default=None, help="JSON of hand-drawn boxes; overrides the auto boxes")
    p.add_argument("--box-k", type=float, default=2.0)
    p.add_argument("--box-m", type=float, default=0.5)
    p.add_argument("--strips", type=int, default=8, help="strip count, used only with --strip-mode separate")
    p.add_argument("--strip-mode", default="whole", choices=["whole", "separate"])
    p.add_argument("--lambda-cam", type=float, default=1.0, help="weight of the resonance loss; 0 = classifier only")
    p.add_argument("--depth-alpha", type=float, default=0.5, help="row weight runs from 1-alpha (top) to 1 (bottom)")
    p.add_argument("--weight-sigma", type=float, default=8.0, help="vertical blur (rows) of the box in the weight map; 0 = hard edges")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--cam-stride", type=int, default=8, choices=[8, 16], help="8: 16x16 map for a 128 input, 16: 8x8 (faster)")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--fold", type=int, default=None, help="run only this fold (0-based); results are combined once all folds exist")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dup-threshold", type=float, default=0.99)
    p.add_argument("--out", default="experiments")
    p.add_argument("--name", default=None)
    p.add_argument("--dry-run", action="store_true", help="load data, report boxes and duplicates, and stop")
    return p.parse_args()


def prepare(args):
    """Side views, masks and labels for every target, at input size, plus the boxes at side-view size."""
    targets = find_first_model_targets(args.data_root, args.n_nonresonant)
    manual = load_boxes(args.boxes)
    views, xs, ms, boxes = [], [], [], {}
    for t in targets:
        v = side_view(load_stack(t.folder), args.side, args.reduce)
        if t.tid in manual:
            box = manual[t.tid]
        elif t.label == 1:
            box = auto_resonance_boxes(v, args.side, k=args.box_k, m=args.box_m)
        else:
            box = []
        boxes[t.tid] = box
        mask = box_to_mask(box, v.shape)
        views.append(v)
        xs.append(cv2.resize(v, (args.size, args.size), interpolation=cv2.INTER_LINEAR))
        ms.append(cv2.resize(mask, (args.size, args.size), interpolation=cv2.INTER_NEAREST))
    return targets, np.stack(xs).astype(np.float32), np.stack(ms).astype(np.float32), views, boxes


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    targets, x, m, views, boxes = prepare(args)
    y = np.array([t.label for t in targets])
    groups = similarity_groups(np.stack([cv2.resize(v, (48, 20)) for v in views]), args.dup_threshold)
    n_res = int((y == 1).sum())
    n_box = sum(1 for t in targets if t.label == 1 and boxes[t.tid])
    print(f"{len(targets)} targets: {int((y == 0).sum())} non-resonant, {n_res} resonant | device={device} | {time.time() - t0:.0f}s to load")
    print(f"side view {views[0].shape} (depth x horizontal), side={args.side} reduce={args.reduce} -> input {args.size}x{args.size}")
    print(f"resonance boxes found for {n_box}/{n_res} resonant targets ({'hand-drawn + auto' if args.boxes else 'auto'})")
    print(f"{len(np.unique(groups))} distinct targets after grouping near-identical copies ({len(targets) - len(np.unique(groups))} copies)")
    if args.dry_run:
        return

    name = args.name or f"cam_{args.side}_{args.strip_mode}_s{args.strips}_lam{args.lambda_cam:g}_seed{args.seed}"
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "boxes.json"), "w") as f:
        json.dump(boxes, f, indent=1)
    run_cross_validation(x, m, y, groups, [t.tid for t in targets], args, out,
                         flip="halves" if args.side == "both" else "whole", labels=LABELS,
                         caption="Depth runs down. Cyan = ground-truth resonance box. Test fold 0.", device=device)

if __name__ == "__main__":
    main()
