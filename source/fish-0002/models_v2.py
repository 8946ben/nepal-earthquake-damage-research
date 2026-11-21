#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-2 models: produce honest 5-fold OOF probability matrices on the
*identical* StratifiedKFold(5, shuffle=True, random_state=42) split used by
round 1, so all base models can be ensembled and the ensemble OOF is valid.

Subcommands (run ONE per foreground command, no background jobs):
    python3 models_v2.py --model cat   --tag cat   --depth 9  ...
    python3 models_v2.py --model xgb   --tag xgb   ...
    python3 models_v2.py --model lgbm2 --tag lgbm2 ...

Each run writes runs/oof_proba_<tag>.npy and runs/test_proba_<tag>.npy plus
runs/metrics_<tag>.json. It never touches the shared submission/oof files.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score

from train import (load_data, build_base_features, add_target_encoding,
                   OUTER_SPLITS, OUTER_SEED, LOW_CARD_CAT, GEO_COLS, RUNS)

COMBO_PREFIX = "key_"


def encode_cats_as_int(X):
    """Convert pandas Categorical columns to stable integer codes."""
    X = X.copy()
    for c in X.columns:
        if str(X[c].dtype) == "category":
            X[c] = X[c].cat.codes.astype("int32")
    return X


def run_model(args):
    t0 = time.time()
    df, y, test_v, fmt = load_data()
    X_tr_raw, X_te_raw, cat_features, combo_keys = build_base_features(df, test_v)
    skf = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=OUTER_SEED)

    oof_proba = np.zeros((len(X_tr_raw), 3), dtype=np.float32)
    test_proba_sum = np.zeros((len(X_te_raw), 3), dtype=np.float64)
    fold_scores = []
    best_iters = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr_raw, y), 1):
        xt = X_tr_raw.iloc[tr_idx].reset_index(drop=True)
        xv = X_tr_raw.iloc[va_idx].reset_index(drop=True)
        yt, yv = y[tr_idx], y[va_idx]

        if args.model == "cat":
            # CatBoost handles geo/low-card categoricals natively; no manual TE.
            drop = [c for c in combo_keys]
            xt = xt.drop(columns=drop); xv = xv.drop(columns=drop)
            xte = X_te_raw.drop(columns=drop).copy()
            for c in cat_features:  # pandas Categorical -> str for CatBoost
                xt[c] = xt[c].astype(str); xv[c] = xv[c].astype(str); xte[c] = xte[c].astype(str)
            for c in GEO_COLS:  # geo_2/3 are numeric in build_base_features
                xt[c] = xt[c].astype(str); xv[c] = xv[c].astype(str); xte[c] = xte[c].astype(str)
            cat_cols = LOW_CARD_CAT + GEO_COLS
            from catboost import CatBoostClassifier
            model = CatBoostClassifier(
                loss_function="MultiClass", iterations=args.iterations,
                learning_rate=args.lr, depth=args.depth, l2_leaf_reg=args.l2,
                random_seed=OUTER_SEED + fold, cat_features=cat_cols,
                early_stopping_rounds=args.early_stop, verbose=False,
                thread_count=args.threads, allow_writing_files=False,
                task_type="CPU",
            )
            model.fit(xt, yt, eval_set=(xv, yv), use_best_model=True)
            bi = model.best_iteration_
            pv = model.predict_proba(xv)
            pt = model.predict_proba(xte)

        else:
            # LGBM / XGB: fold-safe target encoding first.
            if args.te_cols == "all":
                te_cols = (["geo_level_2_id", "geo_level_3_id", "geo_1_2", "geo_2_3"]
                           + combo_keys + LOW_CARD_CAT)
            else:
                te_cols = ["geo_level_2_id", "geo_level_3_id", "geo_1_2", "geo_2_3"]
            xt, xv, xte = add_target_encoding(
                xt, yt, xv, X_te_raw.copy(), te_cols, args.te_alpha, args.te_full)
            xt = xt.drop(columns=combo_keys); xv = xv.drop(columns=combo_keys)
            xte = xte.drop(columns=combo_keys)
            if args.model == "xgb":
                xt = encode_cats_as_int(xt); xv = encode_cats_as_int(xv)
                xte = encode_cats_as_int(xte)
                from xgboost import XGBClassifier
                model = XGBClassifier(
                    objective="multi:softprob", num_class=3, n_estimators=args.n_est,
                    learning_rate=args.lr, max_depth=args.max_depth,
                    min_child_weight=args.min_child, subsample=args.subsample,
                    colsample_bytree=args.colsample, reg_lambda=args.reg_lambda,
                    reg_alpha=args.reg_alpha, tree_method="hist",
                    max_bin=256, random_state=OUTER_SEED + fold + args.seed_offset,
                    n_jobs=args.threads, eval_metric="mlogloss", verbosity=0,
                    early_stopping_rounds=args.early_stop,
                )
                model.fit(xt, yt - 1, eval_set=[(xv, yv - 1)], verbose=False)
                bi = model.best_iteration
                pv = model.predict_proba(xv)
                pt = model.predict_proba(xte)
            else:  # lgbm2
                import lightgbm as lgb
                model = lgb.LGBMClassifier(
                    objective="multiclass", num_class=3, learning_rate=args.lr,
                    num_leaves=args.num_leaves, min_child_samples=args.min_child,
                    colsample_bytree=args.colsample, subsample=args.subsample,
                    subsample_freq=1, reg_lambda=args.reg_lambda,
                    reg_alpha=args.reg_alpha, n_estimators=args.n_est,
                    random_state=OUTER_SEED + fold + args.seed_offset, n_jobs=args.threads,
                    verbosity=-1, max_bin=255,
                )
                model.fit(xt, yt, eval_set=[(xv, yv)], eval_metric="multi_logloss",
                          callbacks=[lgb.early_stopping(args.early_stop, verbose=False)],
                          categorical_feature=cat_features)
                bi = model.best_iteration_
                pv = model.predict_proba(xv)
                pt = model.predict_proba(xte)

        oof_proba[va_idx] = pv
        test_proba_sum += pt
        s = accuracy_score(yv, pv.argmax(axis=1) + 1)
        fold_scores.append(s); best_iters.append(int(bi))
        print(f"fold {fold}: acc={s:.5f} best_iter={bi} elapsed={time.time()-t0:.0f}s",
              flush=True)

    cv_f1 = f1_score(y, oof_proba.argmax(axis=1) + 1, average="micro")
    print(f"\nOOF micro-F1 = {cv_f1:.6f}")
    print("per-class F1:", dict(zip([1, 2, 3], np.round(
        f1_score(y, oof_proba.argmax(axis=1) + 1, average=None, labels=[1, 2, 3]), 4))))

    os.makedirs(RUNS, exist_ok=True)
    np.save(os.path.join(RUNS, f"oof_proba_{args.tag}.npy"), oof_proba)
    np.save(os.path.join(RUNS, f"test_proba_{args.tag}.npy"),
            test_proba_sum / OUTER_SPLITS)

    metrics = {
        "cv_f1": round(float(cv_f1), 6),
        "fold_accuracies": [round(float(x), 6) for x in fold_scores],
        "best_iters": best_iters,
        "model": args.model,
        "config": vars(args),
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(RUNS, f"metrics_{args.tag}.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"wrote runs/oof_proba_{args.tag}.npy, runs/test_proba_{args.tag}.npy; "
          f"runtime {time.time()-t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cat", "xgb", "lgbm2"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.06)
    # catboost
    ap.add_argument("--depth", type=int, default=9)
    ap.add_argument("--iterations", type=int, default=3000)
    ap.add_argument("--l2", type=float, default=5.0)
    # xgb / lgbm
    ap.add_argument("--n-est", type=int, default=2500)
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--num-leaves", type=int, default=63)
    ap.add_argument("--min-child", type=int, default=40)
    ap.add_argument("--subsample", type=float, default=0.85)
    ap.add_argument("--colsample", type=float, default=0.85)
    ap.add_argument("--reg-lambda", type=float, default=1.0)
    ap.add_argument("--reg-alpha", type=float, default=0.0)
    ap.add_argument("--early-stop", type=int, default=70)
    # target encoding
    ap.add_argument("--te-cols", choices=["geo", "all"], default="geo")
    ap.add_argument("--te-alpha", type=float, default=25.0)
    ap.add_argument("--te-full", action="store_true")
    args = ap.parse_args()
    run_model(args)


if __name__ == "__main__":
    main()
