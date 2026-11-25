#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-7: class-1 sample-weighted fold-wise training.

Trains lgbm_v2 / lgbm_extra / CatBoost with per-sample weight on class 1
(weight = args.class1_weight, others = 1.0). The weight is applied ONLY inside
each training fold; validation/test are unweighted and the fold split is the
identical StratifiedKFold(5, shuffle=True, random_state=42).

ONE FOLD PER FOREGROUND COMMAND (no background jobs). `--combine` assembles
honest 5-fold OOF / 5-fold-averaged test probability matrices.

Usage:
  python3 models_w.py --model lgbm2     --tag lgbm_v2_w15    --fold 0 --class1-weight 1.5 --threads 10
  python3 models_w.py --model lgbm_extra --tag lgbm_extra_w20 --fold 0 --class1-weight 2.0 --threads 10
  python3 models_w.py --model catboost  --tag catboost_w15   --fold 0 --class1-weight 1.5 --threads 10
  python3 models_w.py --model lgbm2     --tag lgbm_v2_w15    --combine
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
                   OUTER_SPLITS, OUTER_SEED, RUNS, LOW_CARD_CAT, GEO_COLS)
from models_v2 import encode_cats_as_int


def _prepare():
    df, y, test_v, fmt = load_data()
    X_tr_raw, X_te_raw, cat_features, combo_keys = build_base_features(df, test_v)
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

    w = np.ones(len(yt), dtype="float64")
    w[yt == 1] = args.class1_weight

    if args.model == "catboost":
        te_cols = (["geo_level_2_id", "geo_level_3_id", "geo_1_2", "geo_2_3"]
                   + combo_keys + LOW_CARD_CAT)
        xt, xv, xte = add_target_encoding(xt, yt, xv, X_te_raw.copy(), te_cols,
                                          args.te_alpha, True)
        for D in (xt, xv, xte):
            D.drop(columns=[c for c in combo_keys if c in D.columns], inplace=True)
        cats = [c for c in cat_features if c in xt.columns]
        for D in (xt, xv, xte):
            for c in cats:
                D[c] = D[c].astype(str)
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(
            loss_function="MultiClass", eval_metric="MultiClass",
            iterations=args.n_est, learning_rate=args.lr, depth=args.depth,
            l2_leaf_reg=args.l2, random_seed=OUTER_SEED + fold + args.seed_offset,
            thread_count=args.threads, verbose=False, allow_writing_files=False,
            task_type="CPU", one_hot_max_size=10,
            early_stopping_rounds=args.early_stop,
        )
        model.fit(xt, yt, sample_weight=w, cat_features=cats,
                  eval_set=(xv, yv), verbose=False, use_best_model=True)
        bi = model.best_iteration_
    else:
        # lgbm_v2 (te_full=True) and lgbm_extra (te_full=False) both use all TE cols.
        te_cols = (["geo_level_2_id", "geo_level_3_id", "geo_1_2", "geo_2_3"]
                   + combo_keys + LOW_CARD_CAT)
        xt, xv, xte = add_target_encoding(xt, yt, xv, X_te_raw.copy(), te_cols,
                                          args.te_alpha, args.te_full)
        for D in (xt, xv, xte):
            D.drop(columns=[c for c in combo_keys if c in D.columns], inplace=True)
        import lightgbm as lgb
        model = lgb.LGBMClassifier(
            objective="multiclass", num_class=3, learning_rate=args.lr,
            num_leaves=args.num_leaves, min_child_samples=args.min_child,
            colsample_bytree=args.colsample, subsample=args.subsample,
            subsample_freq=1, reg_lambda=args.reg_lambda, reg_alpha=args.reg_alpha,
            n_estimators=args.n_est, random_state=OUTER_SEED + fold + args.seed_offset,
            n_jobs=args.threads, verbosity=-1, max_bin=255,
            extra_trees=(args.model == "lgbm_extra"),
        )
        model.fit(xt, yt, sample_weight=w, eval_set=[(xv, yv)],
                  eval_metric="multi_logloss",
                  callbacks=[lgb.early_stopping(args.early_stop, verbose=False)],
                  categorical_feature=cat_features)
        bi = model.best_iteration_

    pv = model.predict_proba(xv).astype("float32")
    pt = model.predict_proba(xte).astype("float64")
    acc = accuracy_score(yv, pv.argmax(axis=1) + 1)
    print(f"{args.tag} fold {fold}: acc={acc:.5f} best_iter={bi} "
          f"elapsed={time.time()-t0:.0f}s", flush=True)

    os.makedirs(RUNS, exist_ok=True)
    oof = np.zeros((len(y), 3), dtype="float32")
    oof[va_idx] = pv
    np.save(os.path.join(RUNS, f"part_{args.tag}_oof_f{fold}.npy"), oof)
    np.save(os.path.join(RUNS, f"part_{args.tag}_test_f{fold}.npy"), pt)
    with open(os.path.join(RUNS, f"part_{args.tag}_f{fold}.json"), "w") as f:
        json.dump({"fold": fold, "acc": round(float(acc), 6),
                   "best_iter": int(bi), "elapsed": round(time.time() - t0, 1)}, f)
    print(f"wrote fold-{fold} partials; elapsed {time.time()-t0:.1f}s", flush=True)


def combine(args):
    df, y, test_v, fmt = _prepare()[:4]
    oof = np.zeros((len(y), 3), dtype="float64")
    test = np.zeros((len(test_v), 3), dtype="float64")
    accs, its = [], []
    for fold in range(OUTER_SPLITS):
        o = np.load(os.path.join(RUNS, f"part_{args.tag}_oof_f{fold}.npy"))
        t = np.load(os.path.join(RUNS, f"part_{args.tag}_test_f{fold}.npy"))
        oof += o
        test += t
        with open(os.path.join(RUNS, f"part_{args.tag}_f{fold}.json")) as f:
            d = json.load(f)
        accs.append(d["acc"]); its.append(d["best_iter"])
    test /= OUTER_SPLITS
    oof32, test32 = oof.astype("float32"), test.astype("float32")
    cv_f1 = f1_score(y, oof32.argmax(axis=1) + 1, average="micro")
    print(f"COMBINED {args.tag}: OOF micro-F1 = {cv_f1:.6f}")
    print("fold accs:", accs, "best_iters:", its)
    print("per-class F1:", dict(zip([1, 2, 3], np.round(
        f1_score(y, oof32.argmax(1) + 1, average=None, labels=[1, 2, 3]), 4))))
    np.save(os.path.join(RUNS, f"oof_proba_{args.tag}.npy"), oof32)
    np.save(os.path.join(RUNS, f"test_proba_{args.tag}.npy"), test32)
    with open(os.path.join(RUNS, f"metrics_{args.tag}.json"), "w") as f:
        json.dump({"cv_f1": round(float(cv_f1), 6), "fold_accuracies": accs,
                   "best_iters": its, "config": vars(args)}, f, indent=2)
    print(f"wrote runs/oof_proba_{args.tag}.npy & test_proba_{args.tag}.npy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lgbm2", "lgbm_extra", "catboost"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fold", type=int, default=-1, help="0..4 train one fold")
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--class1-weight", type=float, default=2.0)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--n-est", type=int, default=2000)
    ap.add_argument("--num-leaves", type=int, default=63)
    ap.add_argument("--min-child", type=int, default=40)
    ap.add_argument("--subsample", type=float, default=0.85)
    ap.add_argument("--colsample", type=float, default=0.85)
    ap.add_argument("--reg-lambda", type=float, default=1.0)
    ap.add_argument("--reg-alpha", type=float, default=0.0)
    ap.add_argument("--early-stop", type=int, default=60)
    ap.add_argument("--te-cols", choices=["geo", "all"], default="all")
    ap.add_argument("--te-alpha", type=float, default=25.0)
    ap.add_argument("--te-full", action="store_true")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--l2", type=float, default=5.0)
    args = ap.parse_args()
    if args.combine:
        combine(args)
    else:
        if args.fold < 0 or args.fold >= OUTER_SPLITS:
            raise SystemExit("--fold must be 0..4")
        run_fold(args, args.fold)


if __name__ == "__main__":
    main()
