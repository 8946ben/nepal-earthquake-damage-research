"""Gorkha earthquake damage grade prediction.

Reproducible pipeline: load -> feature engineering -> 5-fold StratifiedKFold CV
(LightGBM) -> OOF predictions + submission. Target encoding is fitted inside
each fold to avoid label leakage.

Usage:
  python3 train.py --config base      # baseline, no target encoding
  python3 train.py --config full      # + in-fold target encoding & extra features
  python3 train.py --config full --seed 42 --tag lgbm_full
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

DATA = Path("data")
OUT = Path("artifacts")
CAT_COLS = [
    "land_surface_condition", "foundation_type", "roof_type",
    "ground_floor_type", "other_floor_type", "position",
    "plan_configuration", "legal_ownership_status",
]
GEO_COLS = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]
SUPER_COLS = [c for c in [
    "has_superstructure_adobe_mud", "has_superstructure_mud_mortar_stone",
    "has_superstructure_stone_flag", "has_superstructure_cement_mortar_stone",
    "has_superstructure_mud_mortar_brick", "has_superstructure_cement_mortar_brick",
    "has_superstructure_timber", "has_superstructure_bamboo",
    "has_superstructure_rc_non_engineered", "has_superstructure_rc_engineered",
    "has_superstructure_other",
]]
SECOND_COLS = [
    "has_secondary_use", "has_secondary_use_agriculture", "has_secondary_use_hotel",
    "has_secondary_use_rental", "has_secondary_use_institution", "has_secondary_use_school",
    "has_secondary_use_industry", "has_secondary_use_health_post",
    "has_secondary_use_gov_office", "has_secondary_use_use_police", "has_secondary_use_other",
]


def load_data():
    tv = pd.read_csv(DATA / "train_values.csv")
    tl = pd.read_csv(DATA / "train_labels.csv")
    te = pd.read_csv(DATA / "test_values.csv")
    tr = tv.merge(tl, on="building_id", validate="1:1")
    assert len(tr) == 260601 and len(te) == 86868
    return tr, te


def basic_features(df):
    """Label-independent features, computed on train+test concat."""
    X = df.copy()
    for c in CAT_COLS:
        X[c] = X[c].astype("category").cat.codes.astype(np.int32)
    # frequency encoding (no labels involved)
    for c in GEO_COLS + ["geo_1_2", "geo_2_3", "geo_1_2_3"]:
        if c == "geo_1_2":
            key = df.geo_level_1_id.astype(str) + "_" + df.geo_level_2_id.astype(str)
        elif c == "geo_2_3":
            key = df.geo_level_2_id.astype(str) + "_" + df.geo_level_3_id.astype(str)
        elif c == "geo_1_2_3":
            key = (df.geo_level_1_id.astype(str) + "_" + df.geo_level_2_id.astype(str)
                   + "_" + df.geo_level_3_id.astype(str))
        else:
            key = df[c]
        freq = key.value_counts()
        X[c + "_freq"] = key.map(freq).astype(np.int32)
    X["n_superstructure"] = df[SUPER_COLS].sum(axis=1)
    X["n_secondary_use"] = df[SECOND_COLS].sum(axis=1)
    X["area_x_height"] = df.area_percentage * df.height_percentage
    X["area_per_floor"] = df.area_percentage / df.count_floors_pre_eq
    X["height_per_floor"] = df.height_percentage / df.count_floors_pre_eq
    X["floors_x_age"] = df.count_floors_pre_eq * df.age
    X["families_per_area"] = df.count_families / df.area_percentage.clip(lower=1)
    X["age_bin"] = pd.cut(df.age, [-1, 5, 10, 15, 20, 25, 30, 40, 50, 70, 100, 1000],
                          labels=False).astype(np.int32)
    X["volume_proxy"] = df.area_percentage * df.height_percentage * df.count_floors_pre_eq
    X["mud_stone_x_age"] = df.has_superstructure_mud_mortar_stone * df.age
    X["cement_brick_flag"] = df.has_superstructure_cement_mortar_brick
    return X


def _keys(df, c):
    if c == "geo_1_2":
        return df.geo_level_1_id.astype(str) + "_" + df.geo_level_2_id.astype(str)
    if c == "geo_2_3":
        return df.geo_level_2_id.astype(str) + "_" + df.geo_level_3_id.astype(str)
    return df[c]


def target_encode(tr_X, va_X, te_X, y_tr, cols, smoothing=20.0):
    """Smoothed mean-target encoding fitted on the training fold only.

    Training rows use leave-one-out statistics so a row's own label never
    enters its encoding; validation/test rows use full-group statistics.
    """
    prior = float(np.mean(y_tr))
    prior3 = float(np.mean(y_tr == 3))
    for c in cols:
        ktr, kva, kte = _keys(tr_X, c), _keys(va_X, c), _keys(te_X, c)
        for target, p0, suffix in ((y_tr, prior, "_te"),
                                   ((y_tr == 3).astype(float), prior3, "_te3")):
            g = pd.DataFrame({"k": ktr.values, "y": target}).groupby("k")["y"].agg(["sum", "count"])
            s_map, n_map = g["sum"], g["count"]
            s_tr = ktr.map(s_map).values
            n_tr = ktr.map(n_map).values
            loo = (s_tr - target + p0 * smoothing) / (n_tr - 1 + smoothing)
            full_enc = (g["sum"] + p0 * smoothing) / (g["count"] + smoothing)
            name = c + suffix
            tr_X[name] = loo.astype(np.float32)
            va_X[name] = kva.map(full_enc).fillna(p0).astype(np.float32)
            te_X[name] = kte.map(full_enc).fillna(p0).astype(np.float32)
    return tr_X, va_X, te_X


def get_params(seed, config):
    p = dict(
        objective="multiclass", num_class=3, metric="multi_logloss",
        learning_rate=0.05, num_leaves=127, max_depth=-1,
        min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8,
        bagging_freq=1, lambda_l2=1.0, num_threads=20, verbosity=-1,
        seed=seed,
    )
    if config == "base":
        p.update(num_leaves=63, learning_rate=0.08)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["base", "full"], default="full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fold-seed", type=int, default=None,
                    help="StratifiedKFold random_state; defaults to --seed")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=4000)
    ap.add_argument("--early", type=int, default=150)
    args = ap.parse_args()
    tag = args.tag or f"lgbm_{args.config}_s{args.seed}"
    OUT.mkdir(exist_ok=True)
    t0 = time.time()

    tr, te = load_data()
    y = tr.damage_grade.values
    ntr = len(tr)
    full = pd.concat([tr.drop(columns="damage_grade"), te], ignore_index=True)
    X = basic_features(full)
    drop_cols = ["building_id"]
    feat_cols = [c for c in X.columns if c not in drop_cols]
    Xtr, Xte = X.iloc[:ntr].reset_index(drop=True), X.iloc[ntr:].reset_index(drop=True)
    # keep raw geo ids for in-fold TE keys
    print(f"[{tag}] features: {len(feat_cols)} (+TE in full config), config={args.config}", flush=True)

    te_cols = GEO_COLS + ["geo_1_2", "geo_2_3"] if args.config == "full" else []
    fold_seed = args.seed if args.fold_seed is None else args.fold_seed
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=fold_seed)
    oof = np.zeros((ntr, 3), dtype=np.float64)
    test_pred = np.zeros((len(te), 3), dtype=np.float64)
    fold_scores, best_iters = [], []
    params = get_params(args.seed, args.config)

    for fold, (itr, iva) in enumerate(skf.split(Xtr, y)):
        Xf_tr = Xtr.iloc[itr].copy()
        Xf_va = Xtr.iloc[iva].copy()
        Xf_te = Xte.copy()
        yf_tr, yf_va = y[itr] - 1, y[iva] - 1
        if te_cols:
            Xf_tr, Xf_va, Xf_te = target_encode(Xf_tr, Xf_va, Xf_te, y[itr], te_cols)
        cols = feat_cols + [c + s for c in te_cols for s in ("_te", "_te3")]
        dtr = lgb.Dataset(Xf_tr[cols], label=yf_tr)
        dva = lgb.Dataset(Xf_va[cols], label=yf_va, reference=dtr)
        model = lgb.train(
            params, dtr, num_boost_round=args.rounds, valid_sets=[dva],
            callbacks=[lgb.early_stopping(args.early, verbose=False),
                       lgb.log_evaluation(500)],
        )
        pv = model.predict(Xf_va[cols], num_iteration=model.best_iteration)
        pt = model.predict(Xf_te[cols], num_iteration=model.best_iteration)
        oof[iva] = pv
        test_pred += pt / args.folds
        s = f1_score(y[iva], pv.argmax(axis=1) + 1, average="micro")
        fold_scores.append(s)
        best_iters.append(model.best_iteration)
        print(f"[{tag}] fold {fold}: f1={s:.5f} best_iter={model.best_iteration} "
              f"elapsed={time.time()-t0:.0f}s", flush=True)
        model.save_model(str(OUT / f"{tag}_fold{fold}.txt"))

    oof_pred = oof.argmax(axis=1) + 1
    cv = f1_score(y, oof_pred, average="micro")
    print(f"[{tag}] CV micro-F1 = {cv:.5f}  folds={['%.5f'%s for s in fold_scores]}", flush=True)

    pd.DataFrame({"building_id": tr.building_id.values, "damage_grade": oof_pred}) \
        .to_csv(OUT / f"{tag}_oof.csv", index=False)
    sub = pd.DataFrame({"building_id": te.building_id.values,
                        "damage_grade": test_pred.argmax(axis=1) + 1})
    fmt = pd.read_csv(DATA / "submission_format.csv")
    sub = fmt[["building_id"]].merge(sub, on="building_id", validate="1:1")
    sub.to_csv(OUT / f"{tag}_submission.csv", index=False)
    np.save(OUT / f"{tag}_oof_probs.npy", oof)
    np.save(OUT / f"{tag}_test_probs.npy", test_pred)
    meta = dict(tag=tag, config=args.config, seed=args.seed, fold_seed=fold_seed,
                cv_f1=float(cv),
                fold_f1=[float(s) for s in fold_scores], best_iters=best_iters,
                n_features=len(feat_cols) + 2 * len(te_cols),
                elapsed_s=round(time.time() - t0, 1))
    (OUT / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()