"""One-command reproduction of all round-2 deliverables (foreground, blocking).

  python3 run_all.py

Pipeline (all steps use StratifiedKFold(5, shuffle=True, random_state=42)):
  Round-1 members:
    1. LightGBM base, seed 42           -> artifacts/lgbm_base_*
    2. LightGBM base, seed 123          -> artifacts/lgbm_base_s123_*
    3. LightGBM full (in-fold LOO TE)   -> artifacts/lgbm_full_*
  Round-2 members (train2.py: interaction features + inner-OOF TE):
    4. LightGBM v2 (TE, lr .04)         -> artifacts/lgbm_v2_*
    5. XGBoost v2 (TE, hist)            -> artifacts/xgb_v2_*
    6. LightGBM interactions, no TE     -> artifacts/lgbm_inter_*
    7. LightGBM v2, TE smoothing 100    -> artifacts/lgbm_v2s100_*
    8. LightGBM interactions, seed 123  -> artifacts/lgbm_inter_s123_*
    9. LightGBM v2, lr .02              -> artifacts/lgbm_v2lr02_*
  10. stack.py: blend weight search (coarse grid + coordinate ascent from the
      round-1 optimum) + class-multiplier calibration; nested-CV meta-learners
      are compared in logs/r2_stack9.log (blend wins). Writes submission.csv,
      oof_predictions.csv, .fishgroup/metrics.json.
  11. Error analysis                    -> artifacts/error_analysis.md
  12. Acceptance check                  -> FG_RESULT {"passed": true, ...}

Requires: pandas numpy scikit-learn lightgbm xgboost.
Total runtime ~25 min foreground on 24 threads.
"""
import subprocess
import sys

INIT_WEIGHTS = ('{"lgbm_base":0.1,"lgbm_base_s123":0.25,"lgbm_full":0.15,'
                '"lgbm_v2":0.15,"xgb_v2":0.1,"lgbm_inter":0.2,"lgbm_v2s100":0.05}')
TAGS = ["lgbm_base", "lgbm_base_s123", "lgbm_full", "lgbm_v2", "xgb_v2",
        "lgbm_inter", "lgbm_v2s100", "lgbm_inter_s123", "lgbm_v2lr02"]

STEPS = [
    [sys.executable, "train.py", "--config", "base", "--tag", "lgbm_base"],
    [sys.executable, "train.py", "--config", "base", "--seed", "123",
     "--fold-seed", "42", "--tag", "lgbm_base_s123"],
    [sys.executable, "train.py", "--config", "full", "--tag", "lgbm_full"],
    [sys.executable, "train2.py", "--model", "lgbm", "--tag", "lgbm_v2"],
    [sys.executable, "train2.py", "--model", "xgb", "--rounds", "3000",
     "--early", "120", "--tag", "xgb_v2"],
    [sys.executable, "train2.py", "--model", "lgbm", "--no-te", "--tag", "lgbm_inter"],
    [sys.executable, "train2.py", "--model", "lgbm", "--smoothing", "100",
     "--tag", "lgbm_v2s100"],
    [sys.executable, "train2.py", "--model", "lgbm", "--no-te", "--seed", "123",
     "--tag", "lgbm_inter_s123"],
    [sys.executable, "train2.py", "--model", "lgbm", "--lr", "0.02",
     "--rounds", "8000", "--early", "300", "--tag", "lgbm_v2lr02"],
    [sys.executable, "stack.py", "--skip-meta", "--tags", *TAGS,
     "--init-weights", INIT_WEIGHTS],
    [sys.executable, "analyze.py"],
    [sys.executable, "check_submission.py"],
]

if __name__ == "__main__":
    for cmd in STEPS:
        print("+", " ".join(cmd), flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            sys.exit(r.returncode)