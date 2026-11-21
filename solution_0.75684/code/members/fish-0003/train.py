#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Nepal Gorkha earthquake building damage grade prediction.

Trains a LightGBM multiclass model with StratifiedKFold CV, produces
out-of-fold predictions and a test submission.

Usage:
    python3 train.py                      # full run, writes outputs
    python3 train.py --variant te --folds 5
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, KFold

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SEED = 42
TARGET = "damage_grade"


def load_data():
    tr = pd.read_csv(os.path.join(DATA, "train_values.csv"))
    lb = pd.read_csv(os.path.join(DATA, "train_labels.csv"))
    te = pd.read_csv(os.path.join(DATA, "test_values.csv"))
    tr = tr.merge(lb, on="building_id", how="left")
    return tr, te


def encode_cats(tr, te):
    """Label-encode the nominal string columns consistently."""
    cat_cols = [
        "land_surface_condition", "foundation_type", "roof_type",
        "ground_floor_type", "other_floor_type", "position",
        "plan_configuration", "legal_ownership_status",
    ]
    for c in cat_cols:
        cats = pd.Categorical(pd.concat([tr[c], te[c]], ignore_index=True)).categories
        tr[c] = pd.Categorical(tr[c], categories=cats).codes.astype("int16")
        te[c] = pd.Categorical(te[c], categories=cats).codes.astype("int16")
    return tr, te, cat_cols


SS_COLS = [c for c in [
    "has_superstructure_adobe_mud", "has_superstructure_mud_mortar_stone",
    "has_superstructure_stone_flag", "has_superstructure_cement_mortar_stone",
    "has_superstructure_mud_mortar_brick", "has_superstructure_cement_mortar_brick",
    "has_superstructure_timber", "has_superstructure_bamboo",
    "has_superstructure_rc_non_engineered", "has_superstructure_rc_engineered",
    "has_superstructure_other"]]

SEC_COLS = [c for c in [
    "has_secondary_use_agriculture", "has_secondary_use_hotel",
    "has_secondary_use_rental", "has_secondary_use_institution",
    "has_secondary_use_school", "has_secondary_use_industry",
    "has_secondary_use_health_post", "has_secondary_use_gov_office",
    "has_secondary_use_use_police", "has_secondary_use_other"]]


def add_base_features(tr, te):
    """Geographic frequency counts and numeric interactions (label-free)."""
    n_tr = len(tr)
    full = pd.concat([tr.drop(columns=[TARGET]), te], ignore_index=True)
    for c in ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]:
        vc = full[c].value_counts()
        tr[c + "_count"] = tr[c].map(vc).astype("int32")
        te[c + "_count"] = te[c].map(vc).astype("int32")
    # geo3 count relative to its geo2 parent
    g2 = full.groupby("geo_level_2_id").size().rename("g2n")
    tmp = full[["geo_level_2_id", "geo_level_3_id"]].merge(
        g2, left_on="geo_level_2_id", right_index=True, how="left")
    geo3_in_geo2 = tmp.groupby("geo_level_3_id").size()
    tr["geo3_share_in_geo2"] = (tr["geo_level_3_id"].map(geo3_in_geo2)
                                / tr["geo_level_2_id"].map(g2.to_dict())).astype("float32")
    te["geo3_share_in_geo2"] = (te["geo_level_3_id"].map(geo3_in_geo2)
                                / te["geo_level_2_id"].map(g2.to_dict())).astype("float32")

    for df in (tr, te):
        df["superstructure_count"] = df[SS_COLS].sum(axis=1).astype("int8")
        df["secondary_use_count"] = df[SEC_COLS].sum(axis=1).astype("int8")
        df["area_x_height"] = (df["area_percentage"] * df["height_percentage"]).astype("float32")
        df["height_per_floor"] = (df["height_percentage"]
                                  / df["count_floors_pre_eq"]).astype("float32")
        df["area_per_floor"] = (df["area_percentage"]
                                / df["count_floors_pre_eq"]).astype("float32")
        df["floors_x_families"] = (df["count_floors_pre_eq"]
                                   * df["count_families"]).astype("int16")
        df["age_clip"] = df["age"].clip(upper=100).astype("int16")
        df["age_is_max"] = (df["age"] >= 995).astype("int8")
        # coarse geo composites (nominal ids, useful as categorical)
        df["geo12"] = (df["geo_level_1_id"] * 1500 + df["geo_level_2_id"]).astype("int32")

    # neighborhood structure aggregates (label-free): mean building profile per geo
    agg_cols = ["area_percentage", "height_percentage", "count_floors_pre_eq", "age"]
    for g in (2, 3):
        key = f"geo_level_{g}_id"
        grp = full.groupby(key)[agg_cols].mean()
        for col in agg_cols:
            m = full[key].map(grp[col]).to_numpy(np.float32)
            m_tr = m[:n_tr]
            m_te = m[n_tr:]
            tr[f"g{g}_{col}_mean"] = m_tr
            te[f"g{g}_{col}_mean"] = m_te
            tr[f"g{g}_{col}_rel"] = (tr[col].to_numpy(np.float32) / (m_tr + 1e-3))
            te[f"g{g}_{col}_rel"] = (te[col].to_numpy(np.float32) / (m_te + 1e-3))
    # co-occurrence counts for geo x structural combinations (label-free)
    n_tr2 = len(tr)
    full = pd.concat([tr.drop(columns=[TARGET]), te], ignore_index=True)
    pairs = [("geo_level_3_id", "foundation_type"),
             ("geo_level_3_id", "roof_type"),
             ("geo_level_3_id", "ground_floor_type"),
             ("geo_level_3_id", "superstructure_count"),
             ("geo_level_3_id", "count_floors_pre_eq"),
             ("geo_level_2_id", "foundation_type"),
             ("geo_level_2_id", "roof_type")]
    for a, b in pairs:
        vc = full.groupby([a, b]).size()
        name = f"cnt_{a.replace('geo_level_', 'g').replace('_id', '')}_{b}"
        tr[name] = tr.set_index([a, b]).index.map(vc).astype("int32")
        te[name] = te.set_index([a, b]).index.map(vc).astype("int32")
    return tr, te


def smooth_te(df_fit, key, y, n_classes, alpha):
    """Return per-class smoothed P(y=c|key) mappings and global prior."""
    prior = np.bincount(y, minlength=n_classes) / len(y)
    tmp = pd.DataFrame({"k": df_fit[key].to_numpy()})
    for c in range(n_classes):
        tmp[f"y{c}"] = (y == c)
    g = tmp.groupby("k").sum()
    cnt = pd.Series(1.0, index=g.index)
    for c in range(n_classes):
        cnt = cnt + g[f"y{c}"]
    maps = [((g[f"y{c}"] + prior[c] * alpha) / (cnt + alpha)).rename(c)
            for c in range(n_classes)]
    return maps, prior


class TargetEncoder:
    """Out-of-fold target encoding to avoid leakage in the training fold."""

    def __init__(self, keys, n_classes=3, alpha=20.0, inner_folds=5, seed=SEED):
        self.keys = keys
        self.n_classes = n_classes
        self.alpha = alpha
        self.inner_folds = inner_folds
        self.seed = seed

    def _names(self):
        return [f"te_{k}_{i}" for k in self.keys for i in range(self.n_classes)]

    def _apply(self, df, stats):
        enc = np.zeros((len(df), len(self.keys) * self.n_classes), dtype=np.float32)
        pos = 0
        for key in self.keys:
            maps, prior = stats[key]
            col = df[key]
            for c in range(self.n_classes):
                enc[:, pos] = col.map(maps[c]).fillna(prior[c]).to_numpy(np.float32)
                pos += 1
        return enc

    def fit_transform_train(self, df, y):
        """Encoding for training rows via inner K-fold OOF."""
        stats = {}
        enc = np.zeros((len(df), len(self.keys) * self.n_classes), dtype=np.float32)
        kf = KFold(n_splits=self.inner_folds, shuffle=True, random_state=self.seed)
        pre = []
        for in_tr, in_va in kf.split(df):
            st = {k: smooth_te(df.iloc[in_tr], k, y[in_tr], self.n_classes, self.alpha)
                  for k in self.keys}
            pre.append((in_va, st))
        for in_va, st in pre:
            enc[in_va] = self._apply(df.iloc[in_va], st)
        return enc

    def fit_full(self, df, y):
        self.stats_ = {k: smooth_te(df, k, y, self.n_classes, self.alpha)
                       for k in self.keys}
        return self

    def transform(self, df):
        return self._apply(df, self.stats_)


def build_matrix(tr, te, variant, cat_cols, te_keys, te_alpha=20.0, seed=SEED):
    drop = ["building_id", TARGET]
    base_cols = [c for c in tr.columns if c not in drop]

    if variant == "raw":
        use = [c for c in base_cols if not c.endswith("_count")
               and c not in ("geo3_share_in_geo2", "superstructure_count",
                             "secondary_use_count", "area_x_height",
                             "height_per_floor", "area_per_floor",
                             "floors_x_families", "age_clip", "age_is_max", "geo12")
               and "_mean" not in c and "_rel" not in c]
    elif variant == "freq":
        use = [c for c in base_cols if c != "geo12"
               and "_mean" not in c and "_rel" not in c]
    elif variant == "freq_geo12":
        use = [c for c in base_cols if "_mean" not in c and "_rel" not in c]
    elif variant in ("hood", "te"):
        use = [c for c in base_cols if c != "geo12"
               and not c.startswith("cnt_")]
    elif variant in ("te_noid", "te_hood", "te_hood_noid", "hood2",
                     "hood_cat2", "hood_cat23", "hood2_cat23"):
        use = [c for c in base_cols if c != "geo12"]
        if variant in ("hood2", "hood_cat2", "hood_cat23", "hood2_cat23"):
            pass
        else:
            use = [c for c in use if not c.startswith("cnt_")]
    else:
        raise ValueError(variant)

    X = tr[use].copy()
    Xt = te[use].copy()
    y = tr[TARGET].to_numpy() - 1
    return X, Xt, y


def te_concat(base, extra, keys, n_classes=3):
    names = [f"te_{k}_{i}" for k in keys for i in range(n_classes)]
    return pd.concat([base.reset_index(drop=True),
                      pd.DataFrame(extra, columns=names)], axis=1)


def lgb_params(seed=SEED, lr=0.08):
    env = os.environ
    return dict(
        objective="multiclass",
        num_class=3,
        metric="multi_logloss",
        learning_rate=lr,
        num_leaves=int(env.get("LGB_LEAVES", 128)),
        min_data_in_leaf=int(env.get("LGB_MIN_DATA", 60)),
        feature_fraction=float(env.get("LGB_FF", 0.75)),
        bagging_fraction=float(env.get("LGB_BF", 0.85)),
        bagging_freq=1,
        lambda_l2=float(env.get("LGB_L2", 1.0)),
        cat_smooth=float(env.get("LGB_CAT_SMOOTH", 20)),
        max_cat_threshold=int(env.get("LGB_MAX_CAT", 64)),
        min_data_per_group=int(env.get("LGB_MIN_GROUP", 50)),
        num_threads=int(env.get("LGB_THREADS", "10")),
        verbosity=-1,
        seed=seed,
    )


def run_cv(X, Xt, y, cat_cols, folds=5, seed=SEED, rounds=4000, lr=0.08,
           early_stop=150, verbose=False, te_keys=None, te_alpha=20.0,
           drop_cols=None):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.zeros((len(X), 3))
    test_prob = np.zeros((len(Xt), 3))
    best_iters = []
    cat_feats = [c for c in cat_cols if c in X.columns]
    for c in cat_feats:
        X[c] = X[c].astype("category")
        Xt[c] = Xt[c].astype("category")
    t0 = time.time()
    for fold, (itr, iva) in enumerate(skf.split(X, y)):
        print(f"  fold {fold} start ({time.time()-t0:.0f}s)", flush=True)
        Xtr, Xva, Xte = X.iloc[itr], X.iloc[iva], Xt
        if te_keys:
            enc = TargetEncoder(te_keys, alpha=te_alpha, seed=seed + fold)
            tr_enc = enc.fit_transform_train(Xtr, y[itr])
            enc.fit_full(Xtr, y[itr])
            Xtr = te_concat(Xtr, tr_enc, te_keys)
            Xva = te_concat(Xva, enc.transform(Xva), te_keys)
            Xte = te_concat(Xt, enc.transform(Xt), te_keys)
        if drop_cols:
            drop = [c for c in drop_cols if c in Xtr.columns]
            Xtr = Xtr.drop(columns=drop)
            Xva = Xva.drop(columns=drop)
            Xte = Xte.drop(columns=drop)
        dtr = lgb.Dataset(Xtr, y[itr], categorical_feature=cat_feats,
                          free_raw_data=True)
        dva = lgb.Dataset(Xva, y[iva], categorical_feature=cat_feats,
                          reference=dtr, free_raw_data=True)
        model = lgb.train(lgb_params(seed, lr), dtr, num_boost_round=rounds,
                          valid_sets=[dva],
                          callbacks=[lgb.early_stopping(early_stop, verbose=False)])
        oof[iva] = model.predict(Xva, num_iteration=model.best_iteration)
        test_prob += model.predict(Xte, num_iteration=model.best_iteration) / folds
        best_iters.append(model.best_iteration)
        if verbose:
            f = f1_score(y[iva], oof[iva].argmax(1), average="micro")
            print(f"  fold {fold}: f1={f:.5f} best_iter={model.best_iteration} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    pred = oof.argmax(1)
    cv_f1 = f1_score(y, pred, average="micro")
    return oof, test_prob, cv_f1, best_iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="freq")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--rounds", type=int, default=4000)
    ap.add_argument("--te-alpha", type=float, default=20.0)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    tr, te = load_data()
    tr, te, cat_cols = encode_cats(tr, te)
    tr, te = add_base_features(tr, te)
    te_keys = ["geo_level_3_id", "geo_level_2_id"]
    X, Xt, y = build_matrix(tr, te, args.variant, cat_cols, te_keys,
                            te_alpha=args.te_alpha, seed=args.seed)
    if args.variant in ("hood_cat2", "hood_cat23", "hood2_cat23"):
        geo_cats = ["geo_level_2_id"]
        if args.variant in ("hood_cat23", "hood2_cat23"):
            geo_cats.append("geo_level_3_id")
        for c in geo_cats:
            cats = sorted(set(X[c].unique()) | set(Xt[c].unique()))
            X[c] = pd.Categorical(X[c], categories=cats)
            Xt[c] = pd.Categorical(Xt[c], categories=cats)
        cat_cols = cat_cols + geo_cats
    print(f"variant={args.variant} X={X.shape} Xt={Xt.shape} "
          f"cats={len(cat_cols)}")
    oof, test_prob, cv_f1, iters = run_cv(
        X, Xt, y, cat_cols, folds=args.folds, seed=args.seed,
        rounds=args.rounds, lr=args.lr, verbose=args.verbose,
        te_keys=(te_keys if args.variant.startswith("te") else None),
        te_alpha=args.te_alpha,
        drop_cols=(["geo_level_2_id", "geo_level_3_id"]
                   if args.variant in ("te_noid", "te_hood_noid") else None))
    print(f"CV micro-F1 = {cv_f1:.5f}  mean_best_iter={np.mean(iters):.0f}")

    if args.save:
        pred = oof.argmax(1) + 1
        pd.DataFrame({"building_id": tr["building_id"], "damage_grade": pred}) \
            .to_csv("oof_predictions.csv", index=False)
        sub = pd.DataFrame({"building_id": te["building_id"],
                            "damage_grade": test_prob.argmax(1) + 1})
        sub.to_csv("submission.csv", index=False)
        np.save(f"tests_probs_{args.variant}.npy", test_prob)
        np.save(f"oof_probs_{args.variant}.npy", oof)
        with open(".fishgroup/metrics.json", "w") as f:
            json.dump({"cv_f1": round(float(cv_f1), 5),
                       "variant": args.variant,
                       "best_iters": [int(i) for i in iters]}, f, indent=2)
        print("saved submission.csv, oof_predictions.csv")


if __name__ == "__main__":
    main()
