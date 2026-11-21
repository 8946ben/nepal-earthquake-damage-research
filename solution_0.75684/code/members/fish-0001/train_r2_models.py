#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Round 2 Additional Model Diversity Training (5-Fold StratifiedKFold, seed=42):
Trains 3 diverse gradient boosted architectures on enhanced contextual + SVD + multi-level TE features:
  1. LGB_Deep319: Deep LightGBM Multiclass (num_leaves=319, max_depth=14, lr=0.038, extra regularization)
  2. XGB_Hist_D9: Deeper Histogram XGBoost (max_depth=9, max_bin=128, lr=0.065, colsample=0.50)
  3. CatBoost_D7: Symmetric-Tree (Oblivious Tree) CatBoost Multiclass (depth=7, lr=0.095)

Supports running specific folds via CLI argument: e.g. `python3 train_r2_models.py 0 1 2`
and incrementally saves out-of-fold and test probability matrices to `artifacts/`.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss

from exp_fe_f12 import build_enhanced_features, compute_enhanced_te_pair

os.makedirs("artifacts", exist_ok=True)


def load_or_init(path, shape):
    if os.path.isfile(path):
        return np.load(path)
    return np.zeros(shape, dtype=np.float64)


def main():
    folds_to_run = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [0, 1, 2, 3, 4]
    t0 = time.time()
    print(f"[R2 Train] Running folds: {folds_to_run}", flush=True)

    train_val = pd.read_csv("data/train_values.csv")
    train_lbl = pd.read_csv("data/train_labels.csv")
    test_val = pd.read_csv("data/test_values.csv")
    y = train_lbl["damage_grade"].values - 1

    train_fe, test_fe = build_enhanced_features(train_val, test_val)

    base_cats = [
        "land_surface_condition",
        "foundation_type",
        "roof_type",
        "ground_floor_type",
        "other_floor_type",
        "position",
        "plan_configuration",
        "legal_ownership_status",
        "found_roof_combo",
        "floor_combo",
    ]
    high_card_drop = [
        "geo1_struct",
        "geo2_struct",
        "geo3_struct",
        "geo2_super",
        "geo3_super",
        "geo3_found_roof",
        "geo3_floors",
        "geo2_super_struct",
        "geo3_super_struct",
        "exact_dup_id",
        "no_age_dup_id",
        "no_age_fam_dup_id",
        "geo3_struct_fl_id",
    ]
    cat_cols_A = base_cats + [
        "geo_level_1_id",
        "geo_level_2_id",
        "geo_level_3_id",
        "struct_combo",
        "super_bitmask",
    ]

    n_train = len(train_fe)
    n_test = len(test_fe)
    combined = pd.concat(
        [
            train_fe.drop(columns=["building_id"] + high_card_drop),
            test_fe.drop(columns=["building_id"] + high_card_drop),
        ],
        ignore_index=True,
    )
    for c in cat_cols_A:
        combined[c] = combined[c].astype("category")

    X_all = combined.iloc[:n_train].reset_index(drop=True)
    X_test_base = combined.iloc[n_train:].reset_index(drop=True)

    oof_lgb_deep = load_or_init("artifacts/oof_lgb_deep.npy", (n_train, 3))
    test_lgb_deep_folds = load_or_init("artifacts/test_lgb_deep_folds.npy", (5, n_test, 3))

    oof_xgb_d9 = load_or_init("artifacts/oof_xgb_d9.npy", (n_train, 3))
    test_xgb_d9_folds = load_or_init("artifacts/test_xgb_d9_folds.npy", (5, n_test, 3))

    oof_cb_d7 = load_or_init("artifacts/oof_cb_d7.npy", (n_train, 3))
    test_cb_d7_folds = load_or_init("artifacts/test_cb_d7_folds.npy", (5, n_test, 3))

    oof_r1_ens = (
        0.35 * np.load("artifacts/oof_lgb1.npy")
        + 0.25 * np.load("artifacts/oof_lgb2.npy")
        + 0.15 * np.load("artifacts/oof_ord.npy")
        + 0.25 * np.load("artifacts/oof_xgb.npy")
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_all, y)):
        if fold not in folds_to_run:
            continue
        f_t0 = time.time()
        print(f"\n--- [R2] Fold {fold + 1} / 5 ---", flush=True)

        tr_te, va_te, te_te = compute_enhanced_te_pair(
            train_fe.iloc[trn_idx],
            y[trn_idx],
            train_fe.iloc[val_idx],
            test_fe,
            inner_splits=5,
            seed=200 + fold,
        )

        X_tr = pd.concat([X_all.iloc[trn_idx], tr_te], axis=1)
        X_va = pd.concat([X_all.iloc[val_idx], va_te], axis=1)
        X_te = pd.concat([X_test_base, te_te], axis=1)
        y_tr, y_va = y[trn_idx], y[val_idx]

        # 1. LGB_Deep319
        t_m = time.time()
        m_lgb_deep = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=2200,
            learning_rate=0.038,
            num_leaves=319,
            max_depth=14,
            colsample_bytree=0.50,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=65,
            cat_smooth=100.0,
            cat_l2=25.0,
            max_cat_to_onehot=12,
            reg_alpha=2.0,
            reg_lambda=10.0,
            n_jobs=10,
            random_state=7042 + fold,
            verbose=-1,
        )
        m_lgb_deep.fit(
            X_tr,
            y_tr,
            eval_X=X_va,
            eval_y=y_va,
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_lgb_deep[val_idx] = m_lgb_deep.predict_proba(X_va)
        test_lgb_deep_folds[fold] = m_lgb_deep.predict_proba(X_te)
        f1_ld = float((oof_lgb_deep[val_idx].argmax(axis=1) == y_va).mean())
        ll_ld = float(log_loss(y_va, oof_lgb_deep[val_idx]))
        print(
            f"  [LGB-Deep319] F1={f1_ld:.5f} | LL={ll_ld:.5f} | iter={m_lgb_deep.best_iteration_} ({time.time()-t_m:.1f}s)",
            flush=True,
        )

        # Prepare numeric float32 matrices for XGBoost & CatBoost
        X_tr_num = X_tr.copy()
        X_va_num = X_va.copy()
        X_te_num = X_te.copy()
        for c in X_tr_num.select_dtypes(include=["category"]).columns:
            X_tr_num[c] = X_tr_num[c].cat.codes
            X_va_num[c] = X_va_num[c].cat.codes
            X_te_num[c] = X_te_num[c].cat.codes
        X_tr_num = X_tr_num.astype(np.float32)
        X_va_num = X_va_num.astype(np.float32)
        X_te_num = X_te_num.astype(np.float32)

        # 2. XGB_Hist_D9
        t_m = time.time()
        m_xgb_d9 = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            n_estimators=1500,
            learning_rate=0.065,
            max_depth=9,
            max_bin=128,
            colsample_bytree=0.50,
            subsample=0.8,
            min_child_weight=40,
            reg_alpha=1.5,
            reg_lambda=6.0,
            tree_method="hist",
            early_stopping_rounds=35,
            n_jobs=10,
            random_state=8042 + fold,
        )
        m_xgb_d9.fit(X_tr_num, y_tr, eval_set=[(X_va_num, y_va)], verbose=False)
        oof_xgb_d9[val_idx] = m_xgb_d9.predict_proba(X_va_num)
        test_xgb_d9_folds[fold] = m_xgb_d9.predict_proba(X_te_num)
        f1_xd9 = float((oof_xgb_d9[val_idx].argmax(axis=1) == y_va).mean())
        ll_xd9 = float(log_loss(y_va, oof_xgb_d9[val_idx]))
        print(
            f"  [XGB-Hist-D9] F1={f1_xd9:.5f} | LL={ll_xd9:.5f} | iter={m_xgb_d9.best_iteration} ({time.time()-t_m:.1f}s)",
            flush=True,
        )

        # 3. CatBoost_D7 (Symmetric Oblivious Trees)
        t_m = time.time()
        m_cb = cb.CatBoostClassifier(
            loss_function="MultiClass",
            iterations=1500,
            learning_rate=0.095,
            depth=7,
            l2_leaf_reg=6.0,
            random_seed=9042 + fold,
            thread_count=12,
            verbose=False,
        )
        m_cb.fit(X_tr_num, y_tr, eval_set=(X_va_num, y_va), early_stopping_rounds=40, verbose=False)
        oof_cb_d7[val_idx] = m_cb.predict_proba(X_va_num)
        test_cb_d7_folds[fold] = m_cb.predict_proba(X_te_num)
        f1_cb = float((oof_cb_d7[val_idx].argmax(axis=1) == y_va).mean())
        ll_cb = float(log_loss(y_va, oof_cb_d7[val_idx]))
        print(
            f"  [CatBoost-D7] F1={f1_cb:.5f} | LL={ll_cb:.5f} | iter={m_cb.get_best_iteration()} ({time.time()-t_m:.1f}s)",
            flush=True,
        )

        # Compare Fold R1 vs R1+R2 blend
        f1_r1 = float((oof_r1_ens[val_idx].argmax(axis=1) == y_va).mean())
        ll_r1 = float(log_loss(y_va, oof_r1_ens[val_idx]))
        p_r2 = 0.40 * oof_lgb_deep[val_idx] + 0.40 * oof_xgb_d9[val_idx] + 0.20 * oof_cb_d7[val_idx]
        p_comb = 0.55 * oof_r1_ens[val_idx] + 0.45 * p_r2
        f1_comb = float((p_comb.argmax(axis=1) == y_va).mean())
        ll_comb = float(log_loss(y_va, p_comb))
        print(
            f"  >> Fold {fold + 1} R1 F1={f1_r1:.5f} (LL={ll_r1:.5f}) -> R1+R2 F1={f1_comb:.5f} (LL={ll_comb:.5f}) [+{f1_comb-f1_r1:.5f}] ({time.time()-f_t0:.1f}s)",
            flush=True,
        )

        # Save incremental checkpoints
        np.save("artifacts/oof_lgb_deep.npy", oof_lgb_deep)
        np.save("artifacts/test_lgb_deep_folds.npy", test_lgb_deep_folds)
        np.save("artifacts/test_lgb_deep.npy", test_lgb_deep_folds.mean(axis=0))

        np.save("artifacts/oof_xgb_d9.npy", oof_xgb_d9)
        np.save("artifacts/test_xgb_d9_folds.npy", test_xgb_d9_folds)
        np.save("artifacts/test_xgb_d9.npy", test_xgb_d9_folds.mean(axis=0))

        np.save("artifacts/oof_cb_d7.npy", oof_cb_d7)
        np.save("artifacts/test_cb_d7_folds.npy", test_cb_d7_folds)
        np.save("artifacts/test_cb_d7.npy", test_cb_d7_folds.mean(axis=0))

    print(f"\n[R2 Train] Folds {folds_to_run} completed in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
