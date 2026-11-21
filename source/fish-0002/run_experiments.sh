#!/bin/bash
# Run several LightGBM configurations in parallel; only probability matrices
# are written (no shared submission/oof files).
set -e
cd /workspace
export FG_JOBS=16

python3 train.py --tag lgbm_a --no-write > logs_a.txt 2>&1 &
P1=$!
python3 train.py --tag lgbm_b --no-write --num-leaves 127 --lr 0.04 --min-child-samples 25 > logs_b.txt 2>&1 &
P2=$!
python3 train.py --tag lgbm_c --no-write --num-leaves 31 --lr 0.03 --n-est 3200 --min-child-samples 20 > logs_c.txt 2>&1 &
P3=$!
python3 train.py --tag lgbm_d --no-write --te-set all --te-full --num-leaves 127 --lr 0.04 --min-child-samples 25 > logs_d.txt 2>&1 &
P4=$!

wait $P1 $P2 $P3 $P4
echo "all experiments done"
for f in logs_a.txt logs_b.txt logs_c.txt logs_d.txt; do
  echo "=== $f ==="
  grep -E "fold [0-9]|OOF|runtime" "$f" | tail -7
done
