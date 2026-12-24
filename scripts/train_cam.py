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
import copy
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.resonance import (  # noqa: E402
    LABELS, auto_resonance_boxes, box_to_mask, find_first_model_targets, load_boxes, load_stack, side_view,
    similarity_groups,
)
from src.models.cam_net import CAMNet, run_strips, strip_cam_loss  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", required=True, help="the First Model folder (numbered target folders)")
    p.add_argument("--n-nonresonant", type=int, default=245, help="IDs up to this are non-resonant")
    p.add_argument("--side", default="both", choices=["x", "y", "both"])
    p.add_argument("--reduce", default="mean", choices=["mean", "max"])
    p.add_argument("--boxes", default=None, help="JSON of hand-drawn boxes; overrides the auto boxes")
    p.add_argument("--box-k", type=float, default=2.0)
    p.add_argument("--box-m", type=float, default=0.5)
    p.add_argument("--strips", type=int, default=8)
    p.add_argument("--strip-mode", default="whole", choices=["whole", "separate"])
    p.add_argument("--lambda-cam", type=float, default=1.0, help="0 = plain classifier, no map loss")
    p.add_argument("--depth-alpha", type=float, default=0.5, help="row weight runs from 1-alpha (top) to 1 (bottom)")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--cam-stride", type=int, default=8, choices=[8, 16], help="8: 16x16 map for a 128 input, 16: 8x8 (faster)")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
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


class SideViews(Dataset):
    def __init__(self, x, m, y, augment, side):
        self.x, self.m, self.y, self.augment, self.side = x, m, y, augment, side

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x, m = self.x[i], self.m[i]
        if self.augment and np.random.rand() < 0.5:  # left-right flip; each half on its own for side=both
            if self.side == "both":
                h = x.shape[1] // 2
                x = np.concatenate([x[:, :h][:, ::-1], x[:, h:][:, ::-1]], axis=1)
                m = np.concatenate([m[:, :h][:, ::-1], m[:, h:][:, ::-1]], axis=1)
            else:
                x, m = x[:, ::-1], m[:, ::-1]
        x = (np.ascontiguousarray(x) - 0.5) / 0.25
        return torch.from_numpy(x)[None], torch.from_numpy(np.ascontiguousarray(m)), torch.tensor(self.y[i])


@torch.no_grad()
def evaluate(model, loader, args, device):
    model.eval()
    ys, ps, cams, ms, loss = [], [], [], [], 0.0
    for x, m, y in loader:
        x, m, y = x.to(device), m.to(device), y.to(device)
        logits, cam = run_strips(model, x, args.strips, args.strip_mode)
        loss += (F.cross_entropy(logits, y, reduction="sum") + args.lambda_cam * len(y) * strip_cam_loss(cam, m, args.strips, args.depth_alpha)).item()
        ys.append(y.cpu().numpy()); ps.append(logits.argmax(1).cpu().numpy())
        cams.append(torch.sigmoid(cam).cpu().numpy()); ms.append(m.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(cams), np.concatenate(ms), loss / max(1, sum(len(a) for a in ys))


def map_scores(cams, masks, y):
    """On resonant targets with a box: does the map's peak fall in the box, and IoU of map > 0.5 with the box."""
    hit, iou = [], []
    for c, m, lab in zip(cams, masks, y):
        if lab != 1 or m.sum() == 0:
            continue
        r, col = np.unravel_index(c.argmax(), c.shape)
        hit.append(float(m[r, col] > 0))
        pred = c > 0.5
        union = np.logical_or(pred, m > 0).sum()
        iou.append(float(np.logical_and(pred, m > 0).sum() / union) if union else 0.0)
    return (float(np.mean(hit)) if hit else float("nan")), (float(np.mean(iou)) if iou else float("nan"))


def run_fold(k, tr, te, data, groups, args, device):
    x, m, y = data
    inner_splits = max(2, min(round(1 / args.val_frac), *[len(set(groups[tr][y[tr] == c])) for c in (0, 1)]))
    inner = StratifiedGroupKFold(inner_splits, shuffle=True, random_state=args.seed + k)
    fi, vi = next(inner.split(np.zeros(len(tr)), y[tr], groups[tr]))
    fit, val = tr[fi], tr[vi]
    mk = lambda idx, aug: SideViews(x[idx], m[idx], y[idx], aug, args.side)  # noqa: E731
    fit_dl = DataLoader(mk(fit, True), batch_size=args.batch_size, shuffle=True, drop_last=len(fit) > args.batch_size)
    val_dl, test_dl = DataLoader(mk(val, False), batch_size=64), DataLoader(mk(te, False), batch_size=64)

    model = CAMNet(1, 2, not args.no_pretrained, args.cam_stride).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, best_state, best_epoch, hist = (-1.0, float("inf")), None, -1, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot = ce_sum = cam_sum = 0.0
        for xb, mb, yb in fit_dl:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            logits, cam = run_strips(model, xb, args.strips, args.strip_mode)
            ce, cl = F.cross_entropy(logits, yb), strip_cam_loss(cam, mb, args.strips, args.depth_alpha)
            loss = ce + args.lambda_cam * cl
            opt.zero_grad(); loss.backward(); opt.step()
            tot += len(yb); ce_sum += ce.item() * len(yb); cam_sum += cl.item() * len(yb)
        sched.step()
        vy, vp, _, _, vloss = evaluate(model, val_dl, args, device)
        vbal = balanced_accuracy_score(vy, vp)
        hist.append({"epoch": epoch, "ce": ce_sum / tot, "cam_loss": cam_sum / tot, "val_loss": vloss, "val_bal_acc": vbal})
        if (vbal, -vloss) > (best[0], -best[1]):
            best, best_state, best_epoch = (vbal, vloss), copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(best_state)
    ty, tp, tc, tm, _ = evaluate(model, test_dl, args, device)
    cm = confusion_matrix(ty, tp, labels=[0, 1])
    pointing, iou = map_scores(tc, tm, ty)
    res = {"fold": k, "accuracy": float((ty == tp).mean()), "balanced_accuracy": float(balanced_accuracy_score(ty, tp)),
           "recall": {LABELS[i]: float(cm[i, i] / max(cm[i].sum(), 1)) for i in (0, 1)}, "confusion_matrix": cm.tolist(),
           "map_pointing": pointing, "map_iou": iou, "best_epoch": best_epoch, "val_bal_acc": best[0],
           "n_fit": len(fit), "n_val": len(val), "n_test": len(te)}
    return res, hist, (te, tp, tc)


def save_figure(out, targets, data, te, tp, tc, n=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, m, y = data
    pick = [i for c in (1, 0) for i in [j for j in range(len(te)) if y[te[j]] == c][:n]]
    fig, axes = plt.subplots(2, len(pick), figsize=(2.1 * len(pick), 4.4), squeeze=False)
    for col, j in enumerate(pick):
        i = te[j]
        for row, (img, title) in enumerate([(x[i], "input + box"), (tc[j], "predicted map")]):
            ax = axes[row, col]
            ax.imshow(img, cmap="gray" if row == 0 else "magma", vmin=0, vmax=1)
            if m[i].sum():
                ax.contour(m[i], levels=[0.5], colors="cyan", linewidths=1)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(f"{targets[i].tid}\ntrue {LABELS[y[i]]}\npred {LABELS[tp[j]]}", fontsize=7)
        axes[0, 0].set_ylabel("input + box", fontsize=8); axes[1, 0].set_ylabel("predicted map", fontsize=8)
    fig.text(0.5, 0.01, "Depth runs down. Cyan = ground-truth resonance box. Test fold 0.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(out, "maps_fold0.png"), dpi=150)
    plt.close(fig)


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
    skf = StratifiedGroupKFold(args.folds, shuffle=True, random_state=args.seed)
    folds = []
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y, groups)):
        res, hist, (te_idx, tp, tc) = run_fold(k, tr, te, (x, m, y), groups, args, device)
        folds.append(res)
        with open(os.path.join(out, f"history_fold{k}.json"), "w") as f:
            json.dump(hist, f, indent=1)
        if k == 0:
            save_figure(out, targets, (x, m, y), te_idx, tp, tc)
        print(f"fold {k}: bal_acc {res['balanced_accuracy']:.3f}  map pointing {res['map_pointing']:.2f}  "
              f"map IoU {res['map_iou']:.2f}  (best epoch {res['best_epoch']})  [{time.time() - t0:.0f}s]")

    ms = lambda key: (float(np.nanmean([f[key] for f in folds])), float(np.nanstd([f[key] for f in folds])))  # noqa: E731
    summary = {"args": vars(args), "n_targets": len(y), "n_distinct": int(len(np.unique(groups))),
               "balanced_accuracy": ms("balanced_accuracy"), "accuracy": ms("accuracy"),
               "map_pointing": ms("map_pointing"), "map_iou": ms("map_iou"),
               "confusion_matrix_total": np.sum([f["confusion_matrix"] for f in folds], axis=0).tolist(), "folds": folds}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("\n=== summary (mean ± std over folds) ===")
    for key in ("balanced_accuracy", "accuracy", "map_pointing", "map_iou"):
        print(f"{key:<18} {summary[key][0]:.3f} ± {summary[key][1]:.3f}")
    print("confusion matrix (rows true, cols predicted; non-resonant, resonant):")
    for row in summary["confusion_matrix_total"]:
        print("   ", row)
    print(f"saved to {out} (results.json, boxes.json, maps_fold0.png)")


if __name__ == "__main__":
    main()
