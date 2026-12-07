"""Cross-validated 2D classifier on Trung's SVSS images (munition / shotput / steel-aluminum).

Each fold: train on the training folds minus a stratified validation slice, pick the epoch with
the best validation balanced accuracy, then score that checkpoint once on the held-out fold.
The held-out fold is never used to choose anything.

Example (from the repo root):
    python scripts/train_2d.py --data-root "$HOME/Dataset/Second Stage/Dataset 80-20 Jointly Train/80 pct - 184 samples" --views at,ct
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.svss_png import CLASSES, SVSSDataset, duplicate_groups, find_targets  # noqa: E402
from src.models.cls2d import build_classifier  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", required=True, help="folder holding Munition/, Shotput/, Steel_Alu/")
    p.add_argument("--views", default="at,ct", help="comma list from at, ct, slices (20 channels), proj (5 depth-projection maps)")
    p.add_argument("--arch", default="resnet18", choices=["resnet18", "densenet121"])
    p.add_argument("--no-pretrained", action="store_true", help="train from scratch instead of ImageNet weights")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--crop", type=int, default=98, help="center-crop to this many pixels before resizing (0 = off)")
    p.add_argument("--norm", default="fixed", choices=["fixed", "per-image"],
                   help="per-image removes each image's brightness and contrast")
    p.add_argument("--no-group", action="store_true",
                   help="do not keep duplicate targets in the same fold (reproduces the leaky setup)")
    p.add_argument("--dup-threshold", type=float, default=0.99)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="experiments")
    p.add_argument("--name", default=None, help="run folder name (default: views_arch_seed)")
    p.add_argument("--dry-run", action="store_true", help="load the data, print counts, and stop")
    return p.parse_args()


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps, loss_sum = [], [], 0.0
    crit = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += crit(logits, y).item()
        ys.append(y.cpu().numpy())
        ps.append(logits.argmax(1).cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return y, p, loss_sum / len(y)


def metrics(y, p):
    cm = confusion_matrix(y, p, labels=list(range(len(CLASSES))))
    recall = cm.diagonal() / np.maximum(cm.sum(1), 1)
    return {
        "accuracy": float((y == p).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "recall": {c: float(r) for c, r in zip(CLASSES, recall)},
        "confusion_matrix": cm.tolist(),
    }


def run_fold(k, train_t, train_g, test_t, args, device):
    # validation slice taken by group too, so a copy of a validation target is never trained on
    per_class = min(len({g for t, g in zip(train_t, train_g) if t.label == c}) for c in range(len(CLASSES)))
    n_inner = max(2, min(round(1 / args.val_frac), per_class))
    inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=args.seed + k)
    fit_i, val_i = next(inner.split(np.zeros(len(train_t)), [t.label for t in train_t], train_g))
    fit_t, val_t = [train_t[i] for i in fit_i], [train_t[i] for i in val_i]
    views = args.views.split(",")
    kw = dict(size=args.size, crop=args.crop, norm=args.norm)
    fit_ds = SVSSDataset(fit_t, views, augment=True, **kw)
    val_ds = SVSSDataset(val_t, views, **kw)
    test_ds = SVSSDataset(test_t, views, **kw)
    fit_dl = DataLoader(fit_ds, batch_size=args.batch_size, shuffle=True, drop_last=len(fit_ds) > args.batch_size)
    val_dl = DataLoader(val_ds, batch_size=64)
    test_dl = DataLoader(test_ds, batch_size=64)

    model = build_classifier(fit_ds.x.shape[1], len(CLASSES), args.arch, not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()

    best = (-1.0, float("inf"))  # (val balanced acc, val loss)
    best_state, best_epoch, history = None, -1, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in fit_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(y)
        sched.step()
        vy, vp, vloss = predict(model, val_dl, device)
        vbal = balanced_accuracy_score(vy, vp)
        history.append({"epoch": epoch, "train_loss": tr_loss / len(fit_ds), "val_loss": vloss, "val_bal_acc": vbal})
        if (vbal, -vloss) > (best[0], -best[1]):
            best, best_state, best_epoch = (vbal, vloss), copy.deepcopy(model.state_dict()), epoch

    model.load_state_dict(best_state)
    ty, tp, _ = predict(model, test_dl, device)
    m = metrics(ty, tp)
    m.update({"fold": k, "best_epoch": best_epoch, "val_bal_acc": best[0], "n_fit": len(fit_t), "n_val": len(val_t), "n_test": len(test_t)})
    preds = [{"target": t.tid, "label": CLASSES[a], "pred": CLASSES[b]} for t, a, b in zip(test_t, ty, tp)]
    return m, history, preds


def main():
    args = parse_args()
    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    targets = find_targets(args.data_root)
    counts = {c: sum(t.label == i for t in targets) for i, c in enumerate(CLASSES)}
    print(f"{len(targets)} targets {counts} | views={args.views} arch={args.arch} device={device}")
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    groups = np.arange(len(targets)) if args.no_group else duplicate_groups(targets, args.dup_threshold)
    n_dup = len(targets) - len(np.unique(groups))
    print(f"{len(np.unique(groups))} distinct targets after grouping near-identical copies "
          f"({n_dup} copies; grouping {'OFF' if args.no_group else 'on'}) | crop={args.crop} norm={args.norm}")
    if args.dry_run:
        x = SVSSDataset(targets[:3], args.views.split(","), args.size, crop=args.crop).x
        print("input shape per target:", x.shape[1:])
        return

    tag = ("_leaky" if args.no_group else "") + ("_pernorm" if args.norm == "per-image" else "")
    name = args.name or f"{args.views.replace(',', '+')}_{args.arch}{tag}_seed{args.seed}"
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)

    skf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    labels = [t.label for t in targets]
    folds, all_preds, t0 = [], [], time.time()
    with open(os.path.join(out, "groups.json"), "w") as f:
        json.dump({t.tid: int(g) for t, g in zip(targets, groups)}, f, indent=1)
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(targets)), labels, groups)):
        m, hist, preds = run_fold(k, [targets[i] for i in tr], groups[tr], [targets[i] for i in te], args, device)
        folds.append(m)
        all_preds += [dict(p, fold=k) for p in preds]
        with open(os.path.join(out, f"history_fold{k}.json"), "w") as f:
            json.dump(hist, f, indent=1)
        print(f"fold {k}: acc {m['accuracy']:.3f}  bal_acc {m['balanced_accuracy']:.3f}  "
              f"(best epoch {m['best_epoch']}, val bal_acc {m['val_bal_acc']:.3f})  [{time.time() - t0:.0f}s]")

    def ms(key, sub=None):
        v = np.array([f[key][sub] if sub else f[key] for f in folds])
        return float(v.mean()), float(v.std())

    summary = {
        "args": vars(args),
        "n_targets": len(targets),
        "n_distinct": int(len(np.unique(groups))),
        "accuracy": ms("accuracy"),
        "balanced_accuracy": ms("balanced_accuracy"),
        "recall": {c: ms("recall", c) for c in CLASSES},
        "confusion_matrix_total": np.sum([f["confusion_matrix"] for f in folds], axis=0).tolist(),
        "folds": folds,
    }
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(out, "predictions.json"), "w") as f:
        json.dump(all_preds, f, indent=1)

    print("\n=== summary (mean ± std over folds) ===")
    print(f"accuracy           {summary['accuracy'][0]:.3f} ± {summary['accuracy'][1]:.3f}")
    print(f"balanced accuracy  {summary['balanced_accuracy'][0]:.3f} ± {summary['balanced_accuracy'][1]:.3f}")
    for c in CLASSES:
        print(f"recall {c:<11} {summary['recall'][c][0]:.3f} ± {summary['recall'][c][1]:.3f}")
    print("confusion matrix (rows = true, cols = predicted;", ", ".join(CLASSES) + "):")
    for row in summary["confusion_matrix_total"]:
        print("   ", row)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
