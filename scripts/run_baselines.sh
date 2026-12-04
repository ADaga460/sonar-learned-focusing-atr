#!/usr/bin/env bash
# Compare 2D inputs on the same 5 folds: along-track MIP, cross-track MIP, both MIPs, 20 depth slices.
# Usage: bash scripts/run_baselines.sh "/path/to/80 pct - 184 samples" [extra train_2d.py args]
set -euo pipefail
ROOT="$1"; shift || true
for V in at ct at,ct slices; do
  echo "=== views: $V ==="
  python scripts/train_2d.py --data-root "$ROOT" --views "$V" "$@" 2>&1 | tee "experiments/log_${V/,/+}.txt"
done
grep -H "balanced accuracy" experiments/log_*.txt
