#!/usr/bin/env bash
# Compare 2D inputs on the same 5 folds: along-track MIP, cross-track MIP, both MIPs, 20 depth slices.
# Usage: bash scripts/run_baselines.sh "/path/to/80 pct - 184 samples" [extra train_2d.py args]
set -euo pipefail
ROOT="$1"; shift || true
# Each input runs twice: default normalization, and per-image normalization (brightness removed).
mkdir -p experiments
for V in at ct at,ct slices; do
  for N in fixed per-image; do
    echo "=== views: $V  norm: $N ==="
    python scripts/train_2d.py --data-root "$ROOT" --views "$V" --norm "$N" "$@" 2>&1 | tee "experiments/log_${V/,/+}_${N}.txt"
  done
done
grep -H "balanced accuracy" experiments/log_*_*.txt
