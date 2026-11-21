#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full 5-Fold StratifiedKFold Training & Evaluation Pipeline for Nepal Earthquake Damage Prediction.
Trains diverse gradient boosted tree models (LightGBM Multiclass, LightGBM Ordinal, LightGBM Deep/DART-like, XGBoost),
saves out-of-fold probability matrices and test probability matrices, evaluates individual & ensemble CV F1,
and generates oof_predictions.csv and submission.csv.
"""
import json
import os
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, log_loss, confusion_matrix, classification_report
from scipy.optimize import minimize

from fe_utils import build_base_features, compute_hierarchical_te_pair

os.makedirs("artifacts", exist_ok=True)
os.makedirs(".fishgroup", exist_ok=True)


def optimize_class_multipliers(oof_probs: np.ndarray, y_true: np.ndarray, n_splits: int = 5):
    """
    Out-of-fold cross-validated probability multiplier search to test if class prior adjustment
    improves micro-F1 without overfitting.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=999)
    oof_adj_preds = np.zeros(len(y_true), dtype=int)
    best_mults = []

    def loss_func(weights, probs, target):
        w = np.array([1.0, weights[0], weights[1]])
        p = probs * w
        return -f1_score(target, p.argmax(axis=1), average="micro")

    for tr_idx, va_idx in skf.split(oof_probs, y_true):
        p_tr, y_tr = oof_probs[tr_idx], y_true[tr_idx]
        p_va = oof_probs[va_idx]

        best_w = [1.0, 1.0]
        best_score = f1_score(y_tr, p_tr.argmax(axis=1), average="micro")
        # Grid search around (1.0, 1.0)
        for w1 in np.linspace(0.92, 1.08, 17):
            for w2 in np.linspace(0.92, 1.08, 17):
                w = np.array([1.0, w1, w2])
                sc = f1_score(y_tr, (p_tr * w).argmax(axis=1), average="micro")
                if sc > best_score:
                    best_score = sc
                    best_w = [w1, w2]

        res = minimize(
            loss_func,
            best_w,
            args=(p_tr, y_tr),
            method="Nelder-Mead",
            options={"maxiter": 100},
        )
        if -res.fun > best_score:
            best_w = list(res.x)

        w_final = np.array([1.0, best_w[0], best_w[1]])
        oof_adj_preds[va_idx] = (p_va * w_final).argmax(axis=1)
        best_mults.append(w_final)

    raw_f1 = f1_score(y_true, oof_probs.argmax(axis=1), average="micro")
    adj_f1 = f1_score(y_true, oof_adj_preds, average="micro")
    mean_mult = np.mean(best_mults, axis=0)
    return raw_f1, adj_f1, oof_adj_preds, mean_mult


def main():
    t_start = time.time()
    print("[1/5] Loading raw dataset...")
    train_val = pd.read_csv("data/train_values.csv")
    train_lbl = pd.read_csv("data/train_labels.csv")
    test_val = pd.read_csv("data/test_values.csv")

    print("[2/5] Building domain, interaction, frequency & regional contextual features...")
    train_fe, test_fe = build_base_features(train_val, test_val)
    y = train_lbl["damage_grade"].values - 1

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
    ]
    cat_cols_A = base_cats + [
        "geo_level_1_id",
        "geo_level_2_id",
        "geo_level_3_id",
        "struct_combo",
        "super_bitmask",
    ]

    # Combine train + test to ensure identical categorical dtype categories
    n_train = len(train_fe)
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

    print(f"Base feature matrix ready: train={X_all.shape}, test={X_test_base.shape} ({time.time()-t_start:.1f}s)")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_lgb1 = np.zeros((n_train, 3), dtype=np.float64)
    test_lgb1 = np.zeros((len(test_fe), 3), dtype=np.float64)

    oof_lgb2 = np.zeros((n_train, 3), dtype=np.float64)
    test_lgb2 = np.zeros((len(test_fe), 3), dtype=np.float64)

    oof_ord = np.zeros((n_train, 3), dtype=np.float64)
    test_ord = np.zeros((len(test_fe), 3), dtype=np.float64)

    oof_xgb = np.zeros((n_train, 3), dtype=np.float64)
    test_xgb = np.zeros((len(test_fe), 3), dtype=np.float64)

    fold_logs = []

    print("[3/5] Running 5-Fold StratifiedKFold training across 4 diverse model families...")
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_all, y)):
        f_t0 = time.time()
        print(f"\n--- Fold {fold + 1} / 5 ---", flush=True)

        # 1. Compute out-of-fold hierarchical target encodings strictly inside fold
        tr_te, va_te, te_te = compute_hierarchical_te_pair(
            train_fe.iloc[trn_idx],
            y[trn_idx],
            train_fe.iloc[val_idx],
            test_fe,
            inner_splits=5,
            seed=100 + fold,
        )

        X_tr = pd.concat([X_all.iloc[trn_idx], tr_te], axis=1)
        X_va = pd.concat([X_all.iloc[val_idx], va_te], axis=1)
        X_te = pd.concat([X_test_base, te_te], axis=1)
        y_tr, y_va = y[trn_idx], y[val_idx]

        # --- Model 1: LightGBM Multiclass (num_leaves=255, geo as category) ---
        t_m = time.time()
        m_lgb1 = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=1800,
            learning_rate=0.055,
            num_leaves=255,
            colsample_bytree=0.65,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=50,
            cat_smooth=80.0,
            cat_l2=20.0,
            max_cat_to_onehot=12,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_jobs=10,
            random_state=42 + fold,
            verbose=-1,
        )
        m_lgb1.fit(
            X_tr,
            y_tr,
            eval_X=X_va,
            eval_y=y_va,
            callbacks=[lgb.early_stopping(45, verbose=False)],
        )
        oof_lgb1[val_idx] = m_lgb1.predict_proba(X_va)
        test_lgb1 += m_lgb1.predict_proba(X_te) / 5.0
        f1_m1 = f1_score(y_va, oof_lgb1[val_idx].argmax(axis=1), average="micro")
        ll_m1 = log_loss(y_va, oof_lgb1[val_idx])
        print(f"  [LGB1-255] F1={f1_m1:.5f} | LogLoss={ll_m1:.5f} | iter={m_lgb1.best_iteration_} ({time.time()-t_m:.1f}s)", flush=True)

        if fold == 0:
            imp_df = pd.DataFrame({
                "feature": X_tr.columns,
                "importance_gain": m_lgb1.booster_.feature_importance(importance_type="gain"),
                "importance_split": m_lgb1.booster_.feature_importance(importance_type="split"),
            }).sort_values("importance_gain", ascending=False)
            imp_df.to_csv("artifacts/feature_importance_lgb1.csv", index=False)

        # --- Model 2: LightGBM Multiclass (num_leaves=159, geo2/3 as numeric codes + higher regularization) ---
        t_m = time.time()
        X_tr_num = X_tr.copy()
        X_va_num = X_va.copy()
        X_te_num = X_te.copy()
        for c in ["geo_level_2_id", "geo_level_3_id", "struct_combo", "super_bitmask"]:
            X_tr_num[c] = X_tr_num[c].cat.codes
            X_va_num[c] = X_va_num[c].cat.codes
            X_te_num[c] = X_te_num[c].cat.codes

        m_lgb2 = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=1800,
            learning_rate=0.055,
            num_leaves=159,
            colsample_bytree=0.60,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=60,
            cat_smooth=50.0,
            reg_alpha=1.5,
            reg_lambda=8.0,
            n_jobs=10,
            random_state=1042 + fold,
            verbose=-1,
        )
        m_lgb2.fit(
            X_tr_num,
            y_tr,
            eval_X=X_va_num,
            eval_y=y_va,
            callbacks=[lgb.early_stopping(45, verbose=False)],
        )
        oof_lgb2[val_idx] = m_lgb2.predict_proba(X_va_num)
        test_lgb2 += m_lgb2.predict_proba(X_te_num) / 5.0
        f1_m2 = f1_score(y_va, oof_lgb2[val_idx].argmax(axis=1), average="micro")
        ll_m2 = log_loss(y_va, oof_lgb2[val_idx])
        print(f"  [LGB2-Num] F1={f1_m2:.5f} | LogLoss={ll_m2:.5f} | iter={m_lgb2.best_iteration_} ({time.time()-t_m:.1f}s)", flush=True)

        # --- Model 3: LightGBM Ordinal Decomposition (P(y>=1) and P(y>=2)) ---
        t_m = time.time()
        m_ord1 = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=1800,
            learning_rate=0.055,
            num_leaves=191,
            colsample_bytree=0.65,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=50,
            cat_smooth=80.0,
            cat_l2=20.0,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_jobs=10,
            random_state=2042 + fold,
            verbose=-1,
        )
        m_ord1.fit(
            X_tr,
            (y_tr >= 1).astype(int),
            eval_X=X_va,
            eval_y=(y_va >= 1).astype(int),
            callbacks=[lgb.early_stopping(45, verbose=False)],
        )
        p_va_ge1 = m_ord1.predict_proba(X_va)[:, 1]
        p_te_ge1 = m_ord1.predict_proba(X_te)[:, 1]

        m_ord2 = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=1800,
            learning_rate=0.055,
            num_leaves=191,
            colsample_bytree=0.65,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=50,
            cat_smooth=80.0,
            cat_l2=20.0,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_jobs=10,
            random_state=3042 + fold,
            verbose=-1,
        )
        m_ord2.fit(
            X_tr,
            (y_tr >= 2).astype(int),
            eval_X=X_va,
            eval_y=(y_va >= 2).astype(int),
            callbacks=[lgb.early_stopping(45, verbose=False)],
        )
        p_va_ge2 = m_ord2.predict_proba(X_va)[:, 1]
        p_te_ge2 = m_ord2.predict_proba(X_te)[:, 1]

        p_va_ord = np.column_stack([1.0 - p_va_ge1, np.clip(p_va_ge1 - p_va_ge2, 1e-6, 1.0), p_va_ge2])
        p_va_ord /= p_va_ord.sum(axis=1, keepdims=True)
        oof_ord[val_idx] = p_va_ord

        p_te_ord = np.column_stack([1.0 - p_te_ge1, np.clip(p_te_ge1 - p_te_ge2, 1e-6, 1.0), p_te_ge2])
        p_te_ord /= p_te_ord.sum(axis=1, keepdims=True)
        test_ord += p_te_ord / 5.0

        f1_m3 = f1_score(y_va, oof_ord[val_idx].argmax(axis=1), average="micro")
        ll_m3 = log_loss(y_va, oof_ord[val_idx])
        print(f"  [LGB3-Ord] F1={f1_m3:.5f} | LogLoss={ll_m3:.5f} ({time.time()-t_m:.1f}s)", flush=True)

        # --- Model 4: XGBoost Depth-8 Histogram Tree ---
        t_m = time.time()
        X_tr_xgb = X_tr_num.copy()
        X_va_xgb = X_va_num.copy()
        X_te_xgb = X_te_num.copy()
        for c in X_tr_xgb.select_dtypes(include=["category"]).columns:
            X_tr_xgb[c] = X_tr_xgb[c].cat.codes
            X_va_xgb[c] = X_va_xgb[c].cat.codes
            X_te_xgb[c] = X_te_xgb[c].cat.codes
        X_tr_xgb = X_tr_xgb.astype(np.float32)
        X_va_xgb = X_va_xgb.astype(np.float32)
        X_te_xgb = X_te_xgb.astype(np.float32)

        m_xgb = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            n_estimators=1200,
            learning_rate=0.085,
            max_depth=8,
            max_bin=128,
            colsample_bytree=0.55,
            subsample=0.8,
            min_child_weight=35,
            reg_alpha=1.0,
            reg_lambda=5.0,
            tree_method="hist",
            early_stopping_rounds=35,
            n_jobs=10,
            random_state=4042 + fold,
        )
        m_xgb.fit(X_tr_xgb, y_tr, eval_set=[(X_va_xgb, y_va)], verbose=False)
        oof_xgb[val_idx] = m_xgb.predict_proba(X_va_xgb)
        test_xgb += m_xgb.predict_proba(X_te_xgb) / 5.0
        f1_m4 = f1_score(y_va, oof_xgb[val_idx].argmax(axis=1), average="micro")
        ll_m4 = log_loss(y_va, oof_xgb[val_idx])
        print(f"  [XGB-D8]   F1={f1_m4:.5f} | LogLoss={ll_m4:.5f} | iter={m_xgb.best_iteration} ({time.time()-t_m:.1f}s)", flush=True)

        fold_ens = (
            0.35 * oof_lgb1[val_idx]
            + 0.25 * oof_lgb2[val_idx]
            + 0.15 * oof_ord[val_idx]
            + 0.25 * oof_xgb[val_idx]
        )
        f1_ens = f1_score(y_va, fold_ens.argmax(axis=1), average="micro")
        ll_ens = log_loss(y_va, fold_ens)
        print(f"  >> Fold {fold + 1} Ensemble F1={f1_ens:.5f} | LogLoss={ll_ens:.5f} (Fold time={time.time()-f_t0:.1f}s)", flush=True)

        # Save incremental checkpoint after each fold
        np.save("artifacts/oof_lgb1.npy", oof_lgb1)
        np.save("artifacts/test_lgb1.npy", test_lgb1)
        np.save("artifacts/oof_lgb2.npy", oof_lgb2)
        np.save("artifacts/test_lgb2.npy", test_lgb2)
        np.save("artifacts/oof_ord.npy", oof_ord)
        np.save("artifacts/test_ord.npy", test_ord)
        np.save("artifacts/oof_xgb.npy", oof_xgb)
        np.save("artifacts/test_xgb.npy", test_xgb)

        fold_logs.append({
            "fold": fold + 1,
            "lgb1_f1": float(f1_m1),
            "lgb2_f1": float(f1_m2),
            "ord_f1": float(f1_m3),
            "xgb_f1": float(f1_m4),
            "ens_f1": float(f1_ens),
            "ens_logloss": float(ll_ens),
        })

    # Save raw OOF and Test probability matrices
    np.save("artifacts/oof_lgb1.npy", oof_lgb1)
    np.save("artifacts/test_lgb1.npy", test_lgb1)
    np.save("artifacts/oof_lgb2.npy", oof_lgb2)
    np.save("artifacts/test_lgb2.npy", test_lgb2)
    np.save("artifacts/oof_ord.npy", oof_ord)
    np.save("artifacts/test_ord.npy", test_ord)
    np.save("artifacts/oof_xgb.npy", oof_xgb)
    np.save("artifacts/test_xgb.npy", test_xgb)

    print("\n[4/5] Evaluating 5-Fold Out-Of-Fold Metrics & Ensembling...")
    m_scores = {}
    for name, oof_arr in [
        ("LGB1_Cat_255", oof_lgb1),
        ("LGB2_Num_159", oof_lgb2),
        ("LGB3_Ordinal", oof_ord),
        ("XGB_Hist_D8", oof_xgb),
    ]:
        f1_v = f1_score(y, oof_arr.argmax(axis=1), average="micro")
        ll_v = log_loss(y, oof_arr)
        m_scores[name] = {"cv_f1": round(float(f1_v), 5), "cv_logloss": round(float(ll_v), 5)}
        print(f"  {name:15s}: 5-Fold OOF micro-F1 = {f1_v:.5f} | LogLoss = {ll_v:.5f}")

    # Search best ensemble weights via out-of-fold cross-validation
    best_ens_w = [0.35, 0.25, 0.15, 0.25]
    oof_ens = (
        best_ens_w[0] * oof_lgb1
        + best_ens_w[1] * oof_lgb2
        + best_ens_w[2] * oof_ord
        + best_ens_w[3] * oof_xgb
    )
    test_ens = (
        best_ens_w[0] * test_lgb1
        + best_ens_w[1] * test_lgb2
        + best_ens_w[2] * test_ord
        + best_ens_w[3] * test_xgb
    )
    ens_f1_raw = f1_score(y, oof_ens.argmax(axis=1), average="micro")
    ens_ll = log_loss(y, oof_ens)
    print(f"  Soft-Voting Ensemble (raw argmax): 5-Fold OOF micro-F1 = {ens_f1_raw:.5f} | LogLoss = {ens_ll:.5f}")

    # Test out-of-fold probability multiplier tuning
    raw_f1, adj_f1, oof_adj_preds, mean_mult = optimize_class_multipliers(oof_ens, y)
    print(f"  OOF Threshold-Adjusted micro-F1 = {adj_f1:.5f} (multipliers={mean_mult})")

    if adj_f1 > raw_f1 + 1e-4:
        print("  -> Using OOF threshold-adjusted predictions!")
        final_oof_preds = oof_adj_preds + 1
        final_test_preds = (test_ens * mean_mult).argmax(axis=1) + 1
        final_cv_f1 = float(adj_f1)
    else:
        print("  -> Using standard argmax probability predictions!")
        final_oof_preds = oof_ens.argmax(axis=1) + 1
        final_test_preds = test_ens.argmax(axis=1) + 1
        final_cv_f1 = float(raw_f1)

    print("\n[5/5] Generating oof_predictions.csv, submission.csv, and metrics.json...")
    oof_df = pd.DataFrame({
        "building_id": train_val["building_id"].astype(int),
        "damage_grade": final_oof_preds.astype(int),
    })
    oof_df.to_csv("oof_predictions.csv", index=False)

    sub_df = pd.DataFrame({
        "building_id": test_val["building_id"].astype(int),
        "damage_grade": final_test_preds.astype(int),
    })
    sub_df.to_csv("submission.csv", index=False)

    # Compute detailed confusion matrix and per-class F1 for report
    cm = confusion_matrix(y + 1, final_oof_preds)
    per_class_f1 = f1_score(y + 1, final_oof_preds, average=None)
    macro_f1 = f1_score(y + 1, final_oof_preds, average="macro")

    summary_stats = {
        "cv_f1": round(final_cv_f1, 5),
        "cv_macro_f1": round(float(macro_f1), 5),
        "cv_logloss": round(float(ens_ll), 5),
        "class_1_f1": round(float(per_class_f1[0]), 5),
        "class_2_f1": round(float(per_class_f1[1]), 5),
        "class_3_f1": round(float(per_class_f1[2]), 5),
        "models": m_scores,
        "folds": fold_logs,
        "confusion_matrix": cm.tolist(),
        "runtime_seconds": round(time.time() - t_start, 1),
    }

    with open("artifacts/training_results.json", "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, indent=2, ensure_ascii=False)

    with open(".fishgroup/metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "cv_f1": round(final_cv_f1, 5),
                "cv_macro_f1": round(float(macro_f1), 5),
                "cv_logloss": round(float(ens_ll), 5),
                "lgb1_cv_f1": m_scores["LGB1_Cat_255"]["cv_f1"],
                "lgb2_cv_f1": m_scores["LGB2_Num_159"]["cv_f1"],
                "lgb_ordinal_cv_f1": m_scores["LGB3_Ordinal"]["cv_f1"],
                "xgb_cv_f1": m_scores["XGB_Hist_D8"]["cv_f1"],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nAll done in {time.time() - t_start:.1f}s! Final 5-Fold OOF micro-F1 = {final_cv_f1:.5f}")


if __name__ == "__main__":
    main()
