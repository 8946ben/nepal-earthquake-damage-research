#!/usr/bin/env bash
# Full reproduction (round 2, CV micro-F1 = 0.75531).
# Four foreground 5-fold LightGBM runs (~25 min total on 10 threads) + blend.
# Usage: bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

export LGB_THREADS="${LGB_THREADS:-10}"

echo "== model 1/4: extra-trees, 160 leaves =="
python3 train2.py --variant v2 --folds 5 --lr 0.05 \
    --extra-trees --leaves 160 --ff 0.65 --min-data 40 \
    --model-seed 77 --tag v2_et --save --verbose

echo "== model 2/4: extra-trees, 96 leaves =="
python3 train2.py --variant v2 --folds 5 --lr 0.05 \
    --extra-trees --leaves 96 --ff 0.7 --min-data 60 \
    --model-seed 123 --tag v2_et2 --save --verbose

echo "== model 3/4: multiclass + in-fold geo target encoding =="
python3 train2.py --variant v2_te --folds 5 --lr 0.05 \
    --model-seed 31 --tag v2_te --save --verbose

echo "== model 4/4: ordinal (two-threshold binary) =="
python3 train2.py --variant v2 --ordinal --folds 5 --lr 0.06 \
    --model-seed 11 --tag ord_a --save --verbose

echo "== equal-weight blend + artifacts =="
python3 blend2.py

echo "== independent verification =="
python3 /seed/*/check_submission.py
