"""Train the CAM classifier on AirSAS target patches: by default solid (t1, label 0) vs. hollow (t2, label 1)
spheres in free field, from the delay-and-sum (unfocused) images.

Each scene gives seven patches (one per target, see src/data/airsas.py). Folds hold out whole target
positions (--group-by position, default), so a physical slot in the room never appears in both training
and test; --group-by scene holds out whole collections instead. Ground-truth maps come from boxes drawn
in tools/box_annotator.html (--boxes) or, failing that, automatic boxes; the negative class gets empty maps.

    python scripts/train_airsas.py --dry-run                     # counts
    python scripts/train_airsas.py --export-patches data/airsas/patches   # PNGs for the drawing tool
    python scripts/train_airsas.py --boxes data/airsas/patches/boxes.json
    python scripts/train_airsas.py --lambda-cam 0                # classifier only, no resonance loss
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data.airsas import TARGETS, cut_patches, scene_files, to_unit  # noqa: E402
from src.data.resonance import auto_resonance_box, box_to_mask, load_boxes  # noqa: E402
from src.training.cam_cv import run_cross_validation  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", default=os.path.join(ROOT, "data", "airsas", "scenes"))
    p.add_argument("--targets", nargs=2, default=["t1", "t2"], help="negative class, positive class")
    p.add_argument("--backgrounds", nargs="+", default=["e1"])
    p.add_argument("--channel", type=int, default=1, choices=[1, 2, 3, 4])
    p.add_argument("--group-by", default="position", choices=["position", "scene"])
    p.add_argument("--boxes", default=None, help="boxes.json from tools/box_annotator.html")
    p.add_argument("--no-auto-boxes", action="store_true", help="positives without a drawn box get an empty map")
    p.add_argument("--export-patches", default=None, help="write patch PNGs + index.json to this folder and stop")
    p.add_argument("--strips", type=int, default=8, help="strip count, used only with --strip-mode separate")
    p.add_argument("--strip-mode", default="whole", choices=["whole", "separate"])
    p.add_argument("--lambda-cam", type=float, default=1.0, help="weight of the resonance loss; 0 = classifier only")
    p.add_argument("--depth-alpha", type=float, default=0.5)
    p.add_argument("--weight-sigma", type=float, default=8.0, help="vertical blur (rows) of the box in the weight map; 0 = hard edges")
    p.add_argument("--cam-stride", type=int, default=8, choices=[8, 16])
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--fold", type=int, default=None, help="run only this fold (0-based); results are combined once all folds exist")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments")
    p.add_argument("--name", default=None)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    files = scene_files(args.data_root, tuple(args.targets), tuple(args.backgrounds))
    if not files:
        sys.exit(f"no {args.targets} scenes with backgrounds {args.backgrounds} in {args.data_root}; run scripts/get_airsas.py")
    patches = [p for f in files for p in cut_patches(f, args.channel)]
    names = [p.name for p in patches]
    x = np.stack([to_unit(p.image) for p in patches])
    y = np.array([args.targets.index(p.target) for p in patches])
    labels = (TARGETS[args.targets[0]], TARGETS[args.targets[1]])

    if args.export_patches:
        os.makedirs(args.export_patches, exist_ok=True)
        for n, img in zip(names, x):
            cv2.imwrite(os.path.join(args.export_patches, n + ".png"), (img * 255).astype(np.uint8))
        auto = {n: ([list(b)] if (b := auto_resonance_box(img)) else []) if lab == 1 else []
                for n, img, lab in zip(names, x, y)}
        with open(os.path.join(args.export_patches, "auto_boxes.json"), "w") as f:
            json.dump(auto, f, indent=1)
        print(f"wrote {len(names)} patch PNGs ({x.shape[1]}x{x.shape[2]}) and auto_boxes.json to {args.export_patches}")
        print("open tools/box_annotator.html in a browser, load the PNGs (and auto_boxes.json to start from), save boxes.json")
        return

    drawn = load_boxes(args.boxes)
    masks, n_drawn, n_auto = [], 0, 0
    for n, img, lab in zip(names, x, y):
        if n in drawn:
            boxes, n_drawn = drawn[n], n_drawn + 1
        elif lab == 1 and not args.no_auto_boxes:
            b = auto_resonance_box(img)
            boxes, n_auto = ([list(b)] if b else []), n_auto + 1
        else:
            boxes = []
        masks.append(box_to_mask(boxes, img.shape))
    m = np.stack(masks)
    groups = np.array([p.position if args.group_by == "position" else hash(p.scene) % 10**9 for p in patches])
    print(f"{len(files)} scenes -> {len(patches)} patches {x.shape[1:]}: {int((y == 0).sum())} {labels[0]}, "
          f"{int((y == 1).sum())} {labels[1]} | backgrounds {args.backgrounds}, channel {args.channel}")
    print(f"maps: {n_drawn} hand-drawn, {n_auto} auto | folds grouped by {args.group_by} ({len(np.unique(groups))} groups)")
    if len(np.unique(groups)) < args.folds:
        sys.exit(f"only {len(np.unique(groups))} groups for {args.folds} folds; lower --folds")
    if args.dry_run:
        return
    name = args.name or f"airsas_{'-'.join(args.targets)}_{'-'.join(args.backgrounds)}_lam{args.lambda_cam:g}_seed{args.seed}"
    run_cross_validation(x, m, y, groups, names, args, os.path.join(args.out, name), flip="whole", labels=labels,
                         caption="Range increases downward. Cyan = ground-truth box. Delay-and-sum (unfocused). Test fold 0.")


if __name__ == "__main__":
    main()
