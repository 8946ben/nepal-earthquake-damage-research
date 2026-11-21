#!/bin/bash
# Round-2 full reproduction. All training runs in the FOREGROUND (no &/nohup).
# Split: StratifiedKFold(5, shuffle=True, random_state=42) for EVERY base model.
# Total runtime ~70 min on 80-core CPU. Interim probability matrices are saved
# under runs/ so any stage can be re-run independently.
set -e
cd /workspace
export FG_JOBS=40

# base models (round-1 champion + round-2 variants)
python3 train.py --te-alpha 25 --lr 0.05 --num-leaves 63 --tag lgbm_v2
python3 models_v2.py --model lgbm2 --tag lgbm_allfull --te-cols all --te-full \
    --num-leaves 127 --lr 0.04 --min-child 25 --n-est 2500 \
    --colsample 0.8 --subsample 0.8 --reg-lambda 2.0 --early-stop 60 --threads 40
python3 models_v2.py --model xgb --tag xgb_g7 --te-cols geo --max-depth 7 \
    --lr 0.06 --n-est 700 --min-child 15 --subsample 0.85 --colsample 0.85 \
    --reg-lambda 5.0 --early-stop 40 --threads 40

# final ensemble (equal weights + small class-log-offset calibration on OOF)
python3 blend.py --tags lgbm_v2 lgbm_allfull xgb_g7 \
    --weights 1 1 1 --offsets 0 0.04 0.03
