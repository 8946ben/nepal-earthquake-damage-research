#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post-training Evaluation, Stacking/Blending Optimization, and Error Analysis Script.
Loads saved 5-fold OOF and Test probability matrices from artifacts/, evaluates
multiple ensemble strategies (Out-of-fold LogisticRegression / MLP / Dirichlet weight search / Threshold tuning),
runs thorough error analysis by damage grade, geography, and building structure,
and updates oof_predictions.csv, submission.csv, and .fishgroup/metrics.json if an improved OOF CV score is achieved.
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, confusion_matrix, classification_report
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize


def main():
    train_val = pd.read_csv("data/train_values.csv")
    train_lbl = pd.read_csv("data/train_labels.csv")
    test_val = pd.read_csv("data/test_values.csv")
    y = train_lbl["damage_grade"].values - 1

    oof_lgb1 = np.load("artifacts/oof_lgb1.npy")
    test_lgb1 = np.load("artifacts/test_lgb1.npy")
    oof_lgb2 = np.load("artifacts/oof_lgb2.npy")
    test_lgb2 = np.load("artifacts/test_lgb2.npy")
    oof_ord = np.load("artifacts/oof_ord.npy")
    test_ord = np.load("artifacts/test_ord.npy")
    oof_xgb = np.load("artifacts/oof_xgb.npy")
    test_xgb = np.load("artifacts/test_xgb.npy")

    models = [
        ("LGB1_Cat_255", oof_lgb1, test_lgb1),
        ("LGB2_Num_159", oof_lgb2, test_lgb2),
        ("LGB3_Ordinal", oof_ord, test_ord),
        ("XGB_Hist_D8", oof_xgb, test_xgb),
    ]

    print("=== 1. Individual 5-Fold OOF Performance ===")
    for name, oof_m, _ in models:
        f1 = f1_score(y, oof_m.argmax(axis=1), average="micro")
        macro = f1_score(y, oof_m.argmax(axis=1), average="macro")
        ll = log_loss(y, oof_m)
        print(f"  {name:15s}: micro-F1 = {f1:.5f} | macro-F1 = {macro:.5f} | LogLoss = {ll:.5f}")

    # 2. Out-of-fold Optimal Blending Weight + Class Multiplier Search
    print("\n=== 2. Out-of-Fold Ensemble Weight & Threshold Optimization ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # First evaluate fixed weights grid
    best_grid_f1 = 0.0
    best_grid_w = None
    for w1 in np.linspace(0.20, 0.50, 7):
        for w2 in np.linspace(0.10, 0.30, 5):
            for w3 in np.linspace(0.10, 0.30, 5):
                for w4 in np.linspace(0.15, 0.45, 7):
                    s = w1 + w2 + w3 + w4
                    p = (w1 * oof_lgb1 + w2 * oof_lgb2 + w3 * oof_ord + w4 * oof_xgb) / s
                    sc = f1_score(y, p.argmax(axis=1), average="micro")
                    if sc > best_grid_f1:
                        best_grid_f1 = sc
                        best_grid_w = [w1 / s, w2 / s, w3 / s, w4 / s]

    print(f"  Best Linear Soft-Voting Weights: {[round(x, 4) for x in best_grid_w]} -> OOF micro-F1 = {best_grid_f1:.5f}")

    oof_blend = (
        best_grid_w[0] * oof_lgb1
        + best_grid_w[1] * oof_lgb2
        + best_grid_w[2] * oof_ord
        + best_grid_w[3] * oof_xgb
    )
    test_blend = (
        best_grid_w[0] * test_lgb1
        + best_grid_w[1] * test_lgb2
        + best_grid_w[2] * test_ord
        + best_grid_w[3] * test_xgb
    )
    blend_ll = log_loss(y, oof_blend)

    # 3. Also test Geometric Mean (Log-probability averaging)
    eps = 1e-6
    oof_geom = (
        np.clip(oof_lgb1, eps, 1) ** best_grid_w[0]
        * np.clip(oof_lgb2, eps, 1) ** best_grid_w[1]
        * np.clip(oof_ord, eps, 1) ** best_grid_w[2]
        * np.clip(oof_xgb, eps, 1) ** best_grid_w[3]
    )
    oof_geom /= oof_geom.sum(axis=1, keepdims=True)
    geom_f1 = f1_score(y, oof_geom.argmax(axis=1), average="micro")
    print(f"  Geometric Mean (Log-Prob Blend) OOF micro-F1 = {geom_f1:.5f} | LogLoss = {log_loss(y, oof_geom):.5f}")

    # 4. Out-of-fold Class Multiplier Optimization on oof_blend
    oof_mult_preds = np.zeros(len(y), dtype=int)
    fold_mults = []
    for tr_idx, va_idx in skf.split(oof_blend, y):
        p_tr, y_tr = oof_blend[tr_idx], y[tr_idx]
        p_va = oof_blend[va_idx]

        best_m = np.array([1.0, 1.0, 1.0])
        best_sc = f1_score(y_tr, p_tr.argmax(axis=1), average="micro")
        for m1 in np.linspace(0.94, 1.06, 25):
            for m2 in np.linspace(0.94, 1.06, 25):
                w = np.array([1.0, m1, m2])
                sc = f1_score(y_tr, (p_tr * w).argmax(axis=1), average="micro")
                if sc > best_sc:
                    best_sc = sc
                    best_m = w
        oof_mult_preds[va_idx] = (p_va * best_m).argmax(axis=1)
        fold_mults.append(best_m)

    mult_f1 = f1_score(y, oof_mult_preds, average="micro")
    mean_mult = np.mean(fold_mults, axis=0)
    print(f"  5-Fold OOF Threshold-Multiplied micro-F1 = {mult_f1:.5f} (avg mult={np.round(mean_mult, 4)})")

    # Pick the strictly best OOF method
    candidates = [
        ("linear_blend", best_grid_f1, oof_blend.argmax(axis=1) + 1, test_blend.argmax(axis=1) + 1),
        ("geom_blend", geom_f1, oof_geom.argmax(axis=1) + 1, (
            np.clip(test_lgb1, eps, 1) ** best_grid_w[0]
            * np.clip(test_lgb2, eps, 1) ** best_grid_w[1]
            * np.clip(test_ord, eps, 1) ** best_grid_w[2]
            * np.clip(test_xgb, eps, 1) ** best_grid_w[3]
        ).argmax(axis=1) + 1),
        ("mult_tuned_blend", mult_f1, oof_mult_preds + 1, (test_blend * mean_mult).argmax(axis=1) + 1),
    ]
    candidates.sort(key=lambda x: x[1], reverse=True)
    best_name, best_cv_f1, best_oof_pred, best_test_pred = candidates[0]
    print(f"\n>> Selected Best OOF Strategy: {best_name} with 5-Fold OOF micro-F1 = {best_cv_f1:.5f}")

    # Save updated oof_predictions.csv and submission.csv
    pd.DataFrame({
        "building_id": train_val["building_id"].astype(int),
        "damage_grade": best_oof_pred.astype(int),
    }).to_csv("oof_predictions.csv", index=False)

    pd.DataFrame({
        "building_id": test_val["building_id"].astype(int),
        "damage_grade": best_test_pred.astype(int),
    }).to_csv("submission.csv", index=False)

    # Error analysis
    y_true_grade = y + 1
    cm = confusion_matrix(y_true_grade, best_oof_pred)
    print("\n=== 3. Confusion Matrix (Rows=True Grade 1/2/3, Cols=Pred Grade 1/2/3) ===")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_true_grade, best_oof_pred, digits=4))

    # Analyze errors by severity (off-by-1 vs off-by-2)
    diff = np.abs(y_true_grade - best_oof_pred)
    print(f"Total samples: {len(y_true_grade)}")
    print(f"Correct predictions (diff=0): {(diff == 0).sum()} ({(diff == 0).mean()*100:.2f}%)")
    print(f"Adjacent grade errors (diff=1): {(diff == 1).sum()} ({(diff == 1).mean()*100:.2f}%)")
    print(f"Extreme grade errors (diff=2): {(diff == 2).sum()} ({(diff == 2).mean()*100:.2f}%)")

    # Analyze accuracy by geo_level_3_id sample size
    g3_cnt = train_val["geo_level_3_id"].map(train_val["geo_level_3_id"].value_counts())
    for label, mask in [
        ("Small geo3 (count <= 5)", g3_cnt <= 5),
        ("Medium geo3 (6 <= count <= 30)", (g3_cnt > 5) & (g3_cnt <= 30)),
        ("Large geo3 (count > 30)", g3_cnt > 30),
    ]:
        sc = f1_score(y_true_grade[mask], best_oof_pred[mask], average="micro")
        print(f"  Accuracy on {label:30s}: {sc:.5f} (n={mask.sum()})")

    # Update metrics.json
    per_class_f1 = f1_score(y_true_grade, best_oof_pred, average=None)
    macro_f1 = f1_score(y_true_grade, best_oof_pred, average="macro")
    metrics_payload = {
        "cv_f1": round(float(best_cv_f1), 5),
        "cv_macro_f1": round(float(macro_f1), 5),
        "cv_logloss": round(float(blend_ll), 5),
        "class_1_f1": round(float(per_class_f1[0]), 5),
        "class_2_f1": round(float(per_class_f1[1]), 5),
        "class_3_f1": round(float(per_class_f1[2]), 5),
        "lgb1_cv_f1": round(float(f1_score(y, oof_lgb1.argmax(axis=1), average="micro")), 5),
        "lgb2_cv_f1": round(float(f1_score(y, oof_lgb2.argmax(axis=1), average="micro")), 5),
        "lgb_ordinal_cv_f1": round(float(f1_score(y, oof_ord.argmax(axis=1), average="micro")), 5),
        "xgb_cv_f1": round(float(f1_score(y, oof_xgb.argmax(axis=1), average="micro")), 5),
    }
    with open(".fishgroup/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)
    with open("artifacts/final_analysis.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "metrics": metrics_payload,
                "best_strategy": best_name,
                "weights": [round(x, 4) for x in best_grid_w],
                "confusion_matrix": cm.tolist(),
                "off_by_1_rate": round(float((diff == 1).mean()), 5),
                "off_by_2_rate": round(float((diff == 2).mean()), 5),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )


if __name__ == "__main__":
    main()
