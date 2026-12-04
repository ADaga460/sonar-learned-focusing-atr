"""Sanity checks for suspiciously high accuracy: near-duplicate targets and export shortcuts.

1. Raw image sizes and intensity statistics per class (a class that differs in size or
   brightness scaling can be classified without looking at the target).
2. A classifier on trivial features only (image size, mean, std, percentiles). High accuracy
   here means a shortcut exists.
3. Nearest-neighbour search on raw pixels: for each target, its most similar other target and
   their correlation. Many pairs near 1.0 suggest the same object appears more than once, which
   lets cross-validation put near-copies in both train and test.

Example:
    python scripts/check_leakage.py --data-root "$DATA" --views at
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.svss_png import CLASSES, find_targets, load_target  # noqa: E402

FOLDERS = {"at": "AlongTrack", "ct": "CrossTrack"}


def raw_stats(folder: str):
    path = sorted(glob.glob(os.path.join(folder, "*.png")))[0]
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    color = img.ndim == 3 and not (np.allclose(img[..., 0], img[..., 1]) and np.allclose(img[..., 1], img[..., 2]))
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    return img.shape[0], img.shape[1], color, g.mean(), g.std(), *np.percentile(g, [1, 50, 99])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--views", default="at")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    views = args.views.split(",")
    targets = find_targets(args.data_root)
    y = np.array([t.label for t in targets])
    cv = StratifiedKFold(5, shuffle=True, random_state=args.seed)

    print("== 1. raw image properties per class (mean over targets) ==")
    feats = []
    for v in [v for v in views if v in FOLDERS]:
        rows = np.array([raw_stats(os.path.join(t.folder, FOLDERS[v])) for t in targets], dtype=np.float64)
        feats.append(rows)
        print(f"[{v}] columns: height, width, is_color, mean, std, p1, p50, p99")
        for i, c in enumerate(CLASSES):
            r = rows[y == i]
            sizes = sorted({(int(a), int(b)) for a, b in r[:, :2]})
            print(f"  {c:<10} sizes={sizes[:4]}{'...' if len(sizes) > 4 else ''}  color={r[:, 2].mean():.2f}  "
                  f"mean={r[:, 3].mean():6.1f}  std={r[:, 4].mean():5.1f}  p1={r[:, 5].mean():5.1f}  "
                  f"p50={r[:, 6].mean():5.1f}  p99={r[:, 7].mean():5.1f}")

    if feats:
        f = np.concatenate(feats, axis=1)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        s = cross_val_score(clf, f, y, cv=cv, scoring="balanced_accuracy")
        print(f"\n== 2. classifier on trivial features only: balanced acc {s.mean():.3f} ± {s.std():.3f} "
              f"(chance = {1 / len(CLASSES):.3f}) ==")
        print("   well above chance means a class can be told apart by size or brightness alone.")

    x = np.stack([load_target(t, views, 64).reshape(-1) for t in targets])
    xz = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
    corr = xz @ xz.T / x.shape[1]
    np.fill_diagonal(corr, -np.inf)
    nn_idx = corr.argmax(1)
    nn_corr = corr.max(1)
    knn = cross_val_score(KNeighborsClassifier(1, metric="correlation"), x, y, cv=cv, scoring="balanced_accuracy")
    print(f"\n== 3. nearest neighbour on raw pixels ({args.views}, 64x64) ==")
    print(f"   1-NN balanced acc {knn.mean():.3f} ± {knn.std():.3f}")
    for thr in (0.99, 0.95, 0.90):
        print(f"   targets whose nearest other target has correlation > {thr}: {(nn_corr > thr).sum()} / {len(targets)}")
    print("   most similar pairs:")
    seen = set()
    for i in np.argsort(-nn_corr)[:20]:
        j = nn_idx[i]
        if (j, i) in seen:
            continue
        seen.add((i, j))
        print(f"     {nn_corr[i]:.3f}  {targets[i].tid:<16} <-> {targets[j].tid}")
    print("\nIf many pairs are near 1.0 or 1-NN is near 100%, ask whether these are repeat looks at the same"
          " physical object; if so, cross-validation must split by object, not by target folder.")


if __name__ == "__main__":
    main()
