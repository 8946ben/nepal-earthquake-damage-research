#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CatBoost 5-fold CV for Nepal building damage grade prediction.

CatBoost handles the high-cardinality geo categoricals with ordered target
statistics natively (leakage-safe), so no manual target encoding is used here.
Writes OOF + test probability matrices to runs/ for later ensembling.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

from train import (load_data, build_base_features, OUTER_SPLITS, OUTER_SEED,
                   LOW_CARD_CAT, GEO_COLS, FG, OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.07)
    ap.add_argument("--iterations", type=int, default=2500)
    ap.add_argument("--l2", type=float, default=5.0)
    ap.add_argument("--early-stop", type=int, default=80)
    ap.add_argument("--tag", type=str, default="cat")
    args = ap.parse_args()

    t0 = time.time()
    df, y, test_v, fmt = load_data()
    X_tr, X_te, super_cols, _ = build_base_features(df, test_v)

    cat_cols = LOW_CARD_CAT + GEO_COLS  # geo_2/3 as native categoricals
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype(str)
        X_te[c] = X_te[c].astype(str)
    # drop the numeric duplicate freq_* of geo cats is fine; keep them.

    oof_pred = np.zeros(len(X_tr), dtype=np.int64)
    oof_proba = np.zeros((len(X_tr), 3), dtype=np.float32)
    test_proba_sum = np.zeros((len(X_te), 3), dtype=np.float64)
    skf = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=OUTER_SEED)
    fold_scores = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y), 1):
        xt, xv = X_tr.iloc[tr_idx], X_tr.iloc[va_idx]
        yt, yv = y[tr_idx], y[va_idx]
        model = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=args.iterations,
            learning_rate=args.lr,
            depth=args.depth,
            l2_leaf_reg=args.l2,
            random_seed=OUTER_SEED + fold,
            cat_features=cat_cols,
            early_stopping_rounds=args.early_stop,
            verbose=False,
            thread_count=-1,
            allow_writing_files=False,
        )
        model.fit(xt, yt, eval_set=(xv, yv), use_best_model=True)
        proba_v = model.predict_proba(xv)
        pred_v = proba_v.argmax(axis=1) + 1
        oof_proba[va_idx] = proba_v
        oof_pred[va_idx] = pred_v
        test_proba_sum += model.predict_proba(X_te)
        s = accuracy_score(yv, pred_v)
        fold_scores.append(s)
        print(f"fold {fold}: acc={s:.5f} best_iter={model.best_iteration_} "
              f"elapsed={time.time()-t0:.0f}s", flush=True)

    cv_f1 = f1_score(y, oof_pred, average="micro")
    print(f"\nOOF micro-F1 = {cv_f1:.6f}")
    print("per-class F1:", dict(zip([1, 2, 3], np.round(
        f1_score(y, oof_pred, average=None, labels=[1, 2, 3]), 4))))
    print("confusion:\n", confusion_matrix(y, oof_pred, labels=[1, 2, 3]))

    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    np.save(os.path.join(OUT, "runs", f"oof_proba_{args.tag}.npy"), oof_proba)
    np.save(os.path.join(OUT, "runs", f"test_proba_{args.tag}.npy"),
            test_proba_sum / OUTER_SPLITS)
    pd.DataFrame({"building_id": df["building_id"].values,
                  "damage_grade": oof_pred.astype(int)}).to_csv(
        os.path.join(OUT, "runs", f"oof_{args.tag}.csv"), index=False)

    metrics = {
        "cv_f1": round(float(cv_f1), 6),
        "fold_accuracies": [round(float(x), 6) for x in fold_scores],
        "per_class_f1": {str(k): round(float(v), 6) for k, v in zip(
            [1, 2, 3], f1_score(y, oof_pred, average=None, labels=[1, 2, 3]))},
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT, "runs", f"metrics_{args.tag}.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"runtime {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
