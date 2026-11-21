#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Nepal 2015 Gorkha earthquake building damage grade prediction.

Single-label 3-class problem => micro-F1 == accuracy.

Full reproducible pipeline:
    load -> EDA -> feature engineering -> StratifiedKFold(5) CV
    (LightGBM + fold-safe out-of-fold target encoding) -> OOF predictions
    -> test predictions averaged over 5 fold models -> submission.csv,
    oof_predictions.csv, .fishgroup/metrics.json.

Target encodings are fit strictly inside each training fold; training rows get
inner-fold OOF encodings, so no label ever leaks into its own feature.

Usage:
    python3 train.py                      # default best config
    python3 train.py --no-te              # baseline (no target encoding)
    python3 train.py --te-full --num-leaves 127 --lr 0.04 --tag lgbm_v2
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
OUT = ROOT
FG = os.path.join(ROOT, ".fishgroup")
RUNS = os.path.join(ROOT, "runs")
OUTER_SPLITS = 5
OUTER_SEED = 42
INNER_SEED = 2024

LOW_CARD_CAT = [
    "land_surface_condition", "foundation_type", "roof_type",
    "ground_floor_type", "other_floor_type", "position",
    "plan_configuration", "legal_ownership_status",
]
SECONDARY_SPEC = [
    "has_secondary_use_agriculture", "has_secondary_use_hotel",
    "has_secondary_use_rental", "has_secondary_use_institution",
    "has_secondary_use_school", "has_secondary_use_industry",
    "has_secondary_use_health_post", "has_secondary_use_gov_office",
    "has_secondary_use_use_police", "has_secondary_use_other",
]
GEO_COLS = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]


def load_data():
    train_v = pd.read_csv(os.path.join(DATA, "train_values.csv"))
    labels = pd.read_csv(os.path.join(DATA, "train_labels.csv"))
    test_v = pd.read_csv(os.path.join(DATA, "test_values.csv"))
    fmt = pd.read_csv(os.path.join(DATA, "submission_format.csv"))
    df = train_v.merge(labels, on="building_id", how="left", validate="one_to_one")
    y = df["damage_grade"].astype(int).values
    assert df["damage_grade"].notna().all()
    return df.drop(columns=["damage_grade"]), y, test_v, fmt


def eda_summary(df, y, test_v):
    vc = pd.Series(y).value_counts().sort_index()
    lines = [
        "=== EDA ===",
        f"train rows: {len(df)}, test rows: {len(test_v)}, features: {df.shape[1]-1}",
        "label distribution: " + ", ".join(f"{k}:{v}({v/len(y)*100:.2f}%)" for k, v in vc.items()),
        "majority-class accuracy: %.5f" % (vc.max() / len(y)),
        "missing values: train=%d test=%d" % (df.isna().sum().sum(), test_v.isna().sum().sum()),
        "note: micro-F1 equals accuracy for single-label multiclass",
    ]
    msg = "\n".join(lines)
    print(msg)
    return msg


def build_base_features(df, test_v):
    """Deterministic, label-free feature engineering applied to train+test together."""
    super_cols = [c for c in df.columns if c.startswith("has_superstructure_")]
    combined = pd.concat([df.drop(columns=["building_id"]),
                          test_v.drop(columns=["building_id"])], ignore_index=True)
    X = combined.copy()

    X["count_superstructure"] = X[super_cols].sum(axis=1)
    X["count_secondary_specific"] = X[SECONDARY_SPEC].sum(axis=1)
    X["height_area_ratio"] = X["height_percentage"] / (X["area_percentage"] + 1)
    X["area_height_product"] = X["area_percentage"] * X["height_percentage"]
    X["floors_times_height"] = X["count_floors_pre_eq"] * X["height_percentage"]
    X["floors_div_height"] = X["count_floors_pre_eq"] / (X["height_percentage"] + 1)
    X["area_per_floor"] = X["area_percentage"] / (X["count_floors_pre_eq"] + 1)
    X["is_very_old"] = (X["age"] >= 50).astype(int)
    X["age_x_floors"] = X["age"] * X["count_floors_pre_eq"]

    X["geo_1_2"] = X["geo_level_1_id"] * 10000 + X["geo_level_2_id"]
    X["geo_2_3"] = X["geo_level_2_id"] * 100000 + X["geo_level_3_id"]

    for c in GEO_COLS + ["geo_1_2", "geo_2_3"]:
        X["freq_" + c] = X[c].map(X[c].value_counts()).astype("float32")
    for c in LOW_CARD_CAT:
        X["freq_" + c] = X[c].map(X[c].value_counts()).astype("float32")

    # combo keys for target encoding only (strings; excluded from model features)
    te_key_cols = []
    for g in ["geo_level_1_id", "geo_level_2_id"]:
        for c in ["foundation_type", "roof_type", "land_surface_condition",
                  "ground_floor_type"]:
            name = f"key_{g}_{c}"
            X[name] = X[g].astype(str) + "_" + X[c].astype(str)
            te_key_cols.append(name)

    model_cat = LOW_CARD_CAT + ["geo_level_1_id"]
    for c in model_cat:
        X[c] = pd.Categorical(X[c], categories=sorted(X[c].unique()))

    n_tr = len(df)
    X_tr = X.iloc[:n_tr].reset_index(drop=True)
    X_te = X.iloc[n_tr:].reset_index(drop=True)
    return X_tr, X_te, model_cat, te_key_cols


def _te_map(keys, vals, prior, alpha):
    g = pd.DataFrame({"k": np.asarray(keys), "v": np.asarray(vals)}).groupby("k")["v"]
    agg = g.agg(["sum", "count"])
    return (agg["sum"] + alpha * prior) / (agg["count"] + alpha)


def add_target_encoding(X_tr, y_tr, X_val, X_test, te_cols, alpha=25.0,
                        full=False, inner_splits=5):
    """Fold-safe target encoding. Training rows use inner-fold OOF; val/test use
    a map fit on the whole training fold. Adds smoothed mean grade, P(grade=3),
    and (if full) P(grade=1), P(grade=2)."""
    X_tr, X_val, X_test = X_tr.copy(), X_val.copy(), X_test.copy()
    y_tr = pd.Series(np.asarray(y_tr), index=X_tr.index)
    priors = {"mean": float(y_tr.mean()), "p3": float((y_tr == 3).mean()),
              "p1": float((y_tr == 1).mean()), "p2": float((y_tr == 2).mean())}
    stats = ["mean", "p3", "p1", "p2"] if full else ["mean", "p3"]
    targets = {"mean": y_tr, "p1": (y_tr == 1).astype(int),
               "p2": (y_tr == 2).astype(int), "p3": (y_tr == 3).astype(int)}
    inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=INNER_SEED)

    for col in te_cols:
        oof = {s: np.full(len(X_tr), np.nan) for s in stats}
        for a, b in inner.split(X_tr, y_tr):
            for s in stats:
                m = _te_map(X_tr[col].iloc[a], targets[s].iloc[a], priors[s], alpha)
                oof[s][b] = X_tr[col].iloc[b].map(m).fillna(priors[s]).values
        for s in stats:
            X_tr[f"te_{s}_{col}"] = oof[s].astype("float32")
            m = _te_map(X_tr[col], targets[s], priors[s], alpha)
            for D in (X_val, X_test):
                D[f"te_{s}_{col}"] = D[col].map(m).fillna(priors[s]).astype("float32").values
    return X_tr, X_val, X_test


def make_params(args, seed):
    return dict(objective="multiclass", num_class=3, learning_rate=args.lr,
                num_leaves=args.num_leaves, min_child_samples=args.min_child_samples,
                colsample_bytree=args.colsample, subsample=args.subsample,
                subsample_freq=1, reg_lambda=args.reg_lambda,
                reg_alpha=args.reg_alpha, n_estimators=args.n_est,
                random_state=seed, n_jobs=int(os.environ.get("FG_JOBS", "-1")),
                verbosity=-1, max_bin=255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-te", action="store_true")
    ap.add_argument("--te-set", choices=["geo", "all"], default="geo",
                    help="geo: 4 geo keys only; all: also combos + low-card cats")
    ap.add_argument("--te-full", action="store_true", help="add P(grade=1), P(grade=2) stats")
    ap.add_argument("--no-write", action="store_true",
                    help="only save probability matrices (for parallel experiments)")
    ap.add_argument("--te-alpha", type=float, default=25.0)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--num-leaves", type=int, default=63)
    ap.add_argument("--min-child-samples", type=int, default=40)
    ap.add_argument("--colsample", type=float, default=0.85)
    ap.add_argument("--subsample", type=float, default=0.85)
    ap.add_argument("--reg-lambda", type=float, default=1.0)
    ap.add_argument("--reg-alpha", type=float, default=0.0)
    ap.add_argument("--n-est", type=int, default=2000)
    ap.add_argument("--early-stop", type=int, default=60)
    ap.add_argument("--tag", type=str, default="lgbm")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(FG, exist_ok=True)
    os.makedirs(RUNS, exist_ok=True)
    df, y, test_v, fmt = load_data()
    eda_summary(df, y, test_v)
    X_tr_raw, X_te_raw, cat_features, combo_keys = build_base_features(df, test_v)

    geo_te = ["geo_level_2_id", "geo_level_3_id", "geo_1_2", "geo_2_3"]
    te_cols = (geo_te + combo_keys + LOW_CARD_CAT if args.te_set == "all" else geo_te) \
        if not args.no_te else []
    print("TE cols (%d): %s" % (len(te_cols), te_cols), flush=True)

    drop_cols = combo_keys  # string keys never fed to the model

    oof_pred = np.zeros(len(X_tr_raw), dtype=np.int64)
    oof_proba = np.zeros((len(X_tr_raw), 3), dtype=np.float32)
    test_proba_sum = np.zeros((len(X_te_raw), 3), dtype=np.float64)
    skf = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=OUTER_SEED)
    fold_scores = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr_raw, y), 1):
        xt = X_tr_raw.iloc[tr_idx].reset_index(drop=True)
        xv = X_tr_raw.iloc[va_idx].reset_index(drop=True)
        yt, yv = y[tr_idx], y[va_idx]
        if te_cols:
            xt, xv, xte_fold = add_target_encoding(
                xt, yt, xv, X_te_raw.copy(), te_cols, args.te_alpha, args.te_full)
        else:
            xte_fold = X_te_raw.copy()
        xt = xt.drop(columns=[c for c in drop_cols if c in xt.columns])
        xv = xv.drop(columns=[c for c in drop_cols if c in xv.columns])
        xte_fold = xte_fold.drop(columns=[c for c in drop_cols if c in xte_fold.columns])

        model = lgb.LGBMClassifier(**make_params(args, OUTER_SEED + fold))
        model.fit(xt, yt, eval_set=[(xv, yv)], eval_metric="multi_logloss",
                  callbacks=[lgb.early_stopping(args.early_stop, verbose=False)],
                  categorical_feature=cat_features)
        pv = model.predict_proba(xv)
        oof_proba[va_idx] = pv
        oof_pred[va_idx] = pv.argmax(axis=1) + 1
        test_proba_sum += model.predict_proba(xte_fold)
        s = accuracy_score(yv, oof_pred[va_idx])
        fold_scores.append(s)
        print(f"fold {fold}: acc={s:.5f} best_iter={model.best_iteration_} "
              f"elapsed={time.time()-t0:.0f}s", flush=True)

    cv_f1 = f1_score(y, oof_pred, average="micro")
    cv_acc = accuracy_score(y, oof_pred)
    print(f"\nOOF micro-F1 = {cv_f1:.6f}  (accuracy = {cv_acc:.6f})")
    per_class = f1_score(y, oof_pred, average=None, labels=[1, 2, 3])
    print("per-class F1:", dict(zip([1, 2, 3], np.round(per_class, 4))))
    print("confusion:\n", confusion_matrix(y, oof_pred, labels=[1, 2, 3]))

    np.save(os.path.join(RUNS, f"oof_proba_{args.tag}.npy"), oof_proba)
    np.save(os.path.join(RUNS, f"test_proba_{args.tag}.npy"),
            test_proba_sum / OUTER_SPLITS)

    if args.no_write:
        print(f"--no-write: skipped final outputs; runtime {time.time()-t0:.1f}s")
        return

    pd.DataFrame({"building_id": df["building_id"].values,
                  "damage_grade": oof_pred.astype(int)}).to_csv(
        os.path.join(OUT, "oof_predictions.csv"), index=False)
    test_pred = test_proba_sum.argmax(axis=1) + 1
    sub = fmt[["building_id"]].merge(
        pd.DataFrame({"building_id": test_v["building_id"].values,
                      "damage_grade": test_pred.astype(int)}),
        on="building_id", how="left", validate="one_to_one")
    sub["damage_grade"] = sub["damage_grade"].astype(int)
    sub.to_csv(os.path.join(OUT, "submission.csv"), index=False)

    metrics = {
        "cv_f1": round(float(cv_f1), 6),
        "cv_accuracy": round(float(accuracy_score(y, oof_pred)), 6),
        "fold_accuracies": [round(float(x), 6) for x in fold_scores],
        "per_class_f1": {str(k): round(float(v), 6) for k, v in zip([1, 2, 3], per_class)},
        "model": "LightGBM multiclass 5-fold",
        "target_encoding": bool(te_cols),
        "config": {k: getattr(args, k) for k in ["te_alpha", "lr", "num_leaves",
                   "min_child_samples", "colsample", "subsample", "reg_lambda",
                   "reg_alpha", "n_est"]},
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(FG, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    with open(os.path.join(RUNS, f"metrics_{args.tag}.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"wrote submission.csv ({len(sub)}), oof_predictions.csv ({len(oof_pred)}); "
          f"runtime {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
