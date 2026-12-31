"""Cross-validated training of the CAM classifier with the strip map loss, shared by train_cam.py
(Trung's First Model side views) and train_airsas.py (AirSAS target patches).

Folds keep each group (near-identical copies, or one physical target position) together, the checkpoint
is chosen on a validation slice of the training folds, and each test fold is scored once.
"""

from __future__ import annotations

import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

from ..models.cam_net import CAMNet, resonance_loss, run_strips


class MaskedImages(Dataset):
    """Images (0..1) with their ground-truth masks and labels. flip: 'halves' flips each half of the image
    on its own (two side views placed side by side), 'whole' flips the whole image, 'none' never flips."""

    def __init__(self, x, m, y, augment, flip="whole"):
        self.x, self.m, self.y, self.augment, self.flip = x, m, y, augment, flip

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x, m = self.x[i], self.m[i]
        if self.augment and self.flip != "none" and np.random.rand() < 0.5:  # left-right flip
            if self.flip == "halves":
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
        loss += (F.cross_entropy(logits, y, reduction="sum") + args.lambda_cam * len(y) * resonance_loss(cam, m, args.depth_alpha, getattr(args, "weight_sigma", 8.0))).item()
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


def run_fold(k, tr, te, data, groups, args, device, flip="whole", labels=("negative", "positive")):
    x, m, y = data
    inner_splits = max(2, min(round(1 / args.val_frac), *[len(set(groups[tr][y[tr] == c])) for c in (0, 1)]))
    inner = StratifiedGroupKFold(inner_splits, shuffle=True, random_state=args.seed + k)
    fi, vi = next(inner.split(np.zeros(len(tr)), y[tr], groups[tr]))
    fit, val = tr[fi], tr[vi]
    mk = lambda idx, aug: MaskedImages(x[idx], m[idx], y[idx], aug, flip)  # noqa: E731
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
            ce, cl = F.cross_entropy(logits, yb), resonance_loss(cam, mb, args.depth_alpha, getattr(args, "weight_sigma", 8.0))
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
           "recall": {labels[i]: float(cm[i, i] / max(cm[i].sum(), 1)) for i in (0, 1)}, "confusion_matrix": cm.tolist(),
           "map_pointing": pointing, "map_iou": iou, "best_epoch": best_epoch, "val_bal_acc": best[0],
           "n_fit": len(fit), "n_val": len(val), "n_test": len(te)}
    return res, hist, (te, tp, tc)


def save_figure(out, names, data, te, tp, tc, labels, caption, n=4):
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
                ax.set_title(f"{names[i]}\ntrue {labels[y[i]]}\npred {labels[tp[j]]}", fontsize=7)
        axes[0, 0].set_ylabel("input + box", fontsize=8); axes[1, 0].set_ylabel("predicted map", fontsize=8)
    fig.text(0.5, 0.01, caption, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(out, "maps_fold0.png"), dpi=150)
    plt.close(fig)


def run_cross_validation(x, m, y, groups, names, args, out, flip="whole", labels=("negative", "positive"),
                         caption="Cyan = ground-truth box. Test fold 0.", device=None):
    """x: (N, H, W) images in 0..1, m: (N, H, W) masks, y: (N,) 0/1 labels, groups: (N,) fold groups.
    args needs folds, seed, val_frac, epochs, batch_size, lr, strips, strip_mode, lambda_cam, depth_alpha,
    no_pretrained, cam_stride. Writes results.json, history_fold*.json and maps_fold0.png to out."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    skf = StratifiedGroupKFold(args.folds, shuffle=True, random_state=args.seed)
    only = getattr(args, "fold", None)
    folds = []
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y, groups)):
        path = os.path.join(out, f"fold{k}.json")
        if only is not None and k != only:          # one fold per call; pick up the others from disk
            if os.path.exists(path):
                with open(path) as f:
                    folds.append(json.load(f))
            continue
        res, hist, (te_idx, tp, tc) = run_fold(k, tr, te, (x, m, y), groups, args, device, flip, labels)
        folds.append(res)
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        with open(os.path.join(out, f"history_fold{k}.json"), "w") as f:
            json.dump(hist, f, indent=1)
        if k == 0:
            save_figure(out, names, (x, m, y), te_idx, tp, tc, labels, caption)
        print(f"fold {k}: bal_acc {res['balanced_accuracy']:.3f}  map pointing {res['map_pointing']:.2f}  "
              f"map IoU {res['map_iou']:.2f}  (best epoch {res['best_epoch']})  [{time.time() - t0:.0f}s]")
    if len(folds) < args.folds:
        print(f"{len(folds)}/{args.folds} folds done in {out}; run the rest with --fold, the summary is written after the last")
        return None

    ms = lambda key: (float(np.nanmean([f[key] for f in folds])), float(np.nanstd([f[key] for f in folds])))  # noqa: E731
    summary = {"args": vars(args), "n_targets": len(y), "n_groups": int(len(np.unique(groups))),
               "balanced_accuracy": ms("balanced_accuracy"), "accuracy": ms("accuracy"),
               "map_pointing": ms("map_pointing"), "map_iou": ms("map_iou"),
               "confusion_matrix_total": np.sum([f["confusion_matrix"] for f in folds], axis=0).tolist(), "folds": folds}
    summary["args"].pop("fold", None)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("\n=== summary (mean ± std over folds) ===")
    for key in ("balanced_accuracy", "accuracy", "map_pointing", "map_iou"):
        print(f"{key:<18} {summary[key][0]:.3f} ± {summary[key][1]:.3f}")
    print(f"confusion matrix (rows true, cols predicted; {labels[0]}, {labels[1]}):")
    for row in summary["confusion_matrix_total"]:
        print("   ", row)
    print(f"saved to {out} (results.json, maps_fold0.png)")
    return summary


