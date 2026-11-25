#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-7 fallback: finer geo x age / floor fold-safe target encoding.

Same lgbm_v2 base config, but adds label-derived statistics for fine
location x age / location x floor combos. All encodings are inner-fold OOF for
training rows and fit on the whole training fold for val/test (no leakage).
ONE FOLD PER FOREGROUND COMMAND; identical StratifiedKFold(5, rs=42).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

from train import (load_data, build_base_features, add_target_encoding,
                   OUTER_SPLITS, OUTER_SEED, RUNS, LOW_CARD_CAT)

EXTRA_KEYS = ["key_geo3_agebin", "key_geo2_agebin", "key_geo3_floors",
              "key_geo2_floors", "key_geo1_foundation_agebin"]


def _add_keys(X):
    X = X.copy()
    age_bin = pd.cut(X["age"], bins=[-1, 5, 10, 20, 40, 100000],
                     labels=False).astype(int).astype(str)
    floors = X["count_floors_pre_eq"].astype(str)
    X["key_geo3_agebin"] = X["geo_level_3_id"].astype(str) + "_" + age_bin
    X["key_geo2_agebin"] = X["geo_level_2_id"].astype(str) + "_" + age_bin
    X["key_geo3_floors"] = X["geo_level_3_id"].astype(str) + "_" + floors
    X["key_geo2_floors"] = X["geo_level_2_id"].astype(str) + "_" + floors
    X["key_geo1_foundation_agebin"] = (X["geo_level_1_id"].astype(str) + "_"
                                       + X["foundation_type"].astype(str) + "_"
                                       + age_bin)
    return X


def _prepare():
    df, y, test_v, fmt = load_data()
    X_tr_raw, X_te_raw, cat_features, combo_keys = build_base_features(df, test_v)
    X_tr_raw, X_te_raw = _add_keys(X_tr_raw), _add_keys(X_te_raw)
    skf = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=OUTER_SEED)
    folds = list(skf.split(X_tr_raw, y))
    return df, y, test_v, fmt, X_tr_raw, X_te_raw, cat_features, combo_keys, folds


def run_fold(args, fold):
    t0 = time.time()
    (df, y, test_v, fmt, X_tr_raw, X_te_raw, cat_features,
     combo_keys, folds) = _prepare()
    tr_idx, va_idx = folds[fold]
    xt = X_tr_raw.iloc[tr_idx].reset_index(drop=True)
    xv = X_tr_raw.iloc[va_idx].reset_index(drop=True)
    yt, yv = y[tr_idx], y[va_idx]
    te_cols = (["geo_level_2_id", "geo_level_3_id", "geo_1_2", "geo_2_3"]
               + combo_keys + LOW_CARD_CAT + EXTRA_KEYS)
    xt, xv, xte = add_target_encoding(xt, yt, xv, X_te_raw.copy(), te_cols,
                                      args.te_alpha, True)
    drop = [c for c in combo_keys + EXTRA_KEYS if c in xt.columns]
    for D in (xt, xv, xte):
        D.drop(columns=drop, inplace=True)
    import lightgbm as lgb
    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=3, learning_rate=args.lr,
        num_leaves=args.num_leaves, min_child_samples=args.min_child,
        colsample_bytree=args.colsample, subsample=args.subsample,
        subsample_freq=1, reg_lambda=args.reg_lambda, reg_alpha=args.reg_alpha,
        n_estimators=args.n_est, random_state=OUTER_SEED + fold,
        n_jobs=args.threads, verbosity=-1, max_bin=255,
    )
    model.fit(xt, yt, eval_set=[(xv, yv)], eval_metric="multi_logloss",
              callbacks=[lgb.early_stopping(args.early_stop, verbose=False)],
              categorical_feature=cat_features)
    pv = model.predict_proba(xv).astype("float32")
    pt = model.predict_proba(xte).astype("float64")
    acc = accuracy_score(yv, pv.argmax(axis=1) + 1)
    print(f"{args.tag} fold {fold}: acc={acc:.5f} best_iter={model.best_iteration_} "
          f"elapsed={time.time()-t0:.0f}s", flush=True)
    os.makedirs(RUNS, exist_ok=True)
    oof = np.zeros((len(y), 3), dtype="float32"); oof[va_idx] = pv
    np.save(os.path.join(RUNS, f"part_{args.tag}_oof_f{fold}.npy"), oof)
    np.save(os.path.join(RUNS, f"part_{args.tag}_test_f{fold}.npy"), pt)
    with open(os.path.join(RUNS, f"part_{args.tag}_f{fold}.json"), "w") as f:
        json.dump({"fold": fold, "acc": round(float(acc), 6),
                   "best_iter": int(model.best_iteration_),
                   "elapsed": round(time.time() - t0, 1)}, f)


def combine(args):
    df, y, test_v, fmt = _prepare()[:4]
    oof = np.zeros((len(y), 3), "float64"); test = np.zeros((len(test_v), 3), "float64")
    for fold in range(OUTER_SPLITS):
        oof += np.load(os.path.join(RUNS, f"part_{args.tag}_oof_f{fold}.npy"))
        test += np.load(os.path.join(RUNS, f"part_{args.tag}_test_f{fold}.npy"))
    test /= OUTER_SPLITS
    oof32, test32 = oof.astype("float32"), test.astype("float32")
    cv = f1_score(y, oof32.argmax(1) + 1, average="micro")
    print(f"COMBINED {args.tag}: OOF micro-F1 = {cv:.6f}")
    print("per-class F1:", dict(zip([1, 2, 3], np.round(
        f1_score(y, oof32.argmax(1) + 1, average=None, labels=[1, 2, 3]), 4))))
    np.save(os.path.join(RUNS, f"oof_proba_{args.tag}.npy"), oof32)
    np.save(os.path.join(RUNS, f"test_proba_{args.tag}.npy"), test32)
    with open(os.path.join(RUNS, f"metrics_{args.tag}.json"), "w") as f:
        json.dump({"cv_f1": round(float(cv), 6), "config": vars(args)}, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--n-est", type=int, default=2000)
    ap.add_argument("--num-leaves", type=int, default=63)
    ap.add_argument("--min-child", type=int, default=40)
    ap.add_argument("--subsample", type=float, default=0.85)
    ap.add_argument("--colsample", type=float, default=0.85)
    ap.add_argument("--reg-lambda", type=float, default=1.0)
    ap.add_argument("--reg-alpha", type=float, default=0.0)
    ap.add_argument("--early-stop", type=int, default=60)
    ap.add_argument("--te-alpha", type=float, default=25.0)
    args = ap.parse_args()
    if args.combine:
        combine(args)
    else:
        run_fold(args, args.fold)


if __name__ == "__main__":
    main()
