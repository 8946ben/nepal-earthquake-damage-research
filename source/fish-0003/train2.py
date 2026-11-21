#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-2 experiments: richer label-free features, parameter/seed diversity,
ordinal (two-threshold binary) formulation. All runs use the SAME 5-fold
StratifiedKFold split (shuffle=True, random_state=42) so OOF scores are
comparable with round 1.

Usage:
    python3 train2.py --variant v2 --folds 5 --lr 0.05 --save
    python3 train2.py --variant v2_te --folds 5 --lr 0.05 --save
    python3 train2.py --variant ordinal --folds 5 --lr 0.06 --save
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

import train as T

SEED = 42
N_CLASSES = 3

SS_COLS = T.SS_COLS
SEC_COLS = T.SEC_COLS

QUALITY_SCORE = {
    "has_superstructure_adobe_mud": 0,
    "has_superstructure_bamboo": 0,
    "has_superstructure_other": 0,
    "has_superstructure_mud_mortar_stone": 1,
    "has_superstructure_stone_flag": 1,
    "has_superstructure_timber": 1,
    "has_superstructure_mud_mortar_brick": 2,
    "has_superstructure_cement_mortar_stone": 3,
    "has_superstructure_rc_non_engineered": 4,
    "has_superstructure_cement_mortar_brick": 5,
    "has_superstructure_rc_engineered": 6,
}


def add_v2_features(tr, te):
    """Extra label-free features: geo dispersion, within-geo rank, material
    composition of the neighborhood, structural quality score, combos."""
    full = pd.concat([tr.drop(columns=[T.TARGET]), te], ignore_index=True)
    agg_cols = ["area_percentage", "height_percentage", "count_floors_pre_eq", "age"]

    # geo dispersion + geo1 means/shares
    for key, short in [("geo_level_1_id", "g1"),
                       ("geo_level_2_id", "g2"),
                       ("geo_level_3_id", "g3")]:
        g = full.groupby(key)
        size = g.size().rename("n")
        for col in agg_cols:
            std = g[col].std().rename("s")
            med = g[col].median().rename("m")
            tr[f"{short}_{col}_std"] = tr[key].map(std).to_numpy(np.float32)
            te[f"{short}_{col}_std"] = te[key].map(std).to_numpy(np.float32)
            tr[f"{short}_{col}_med"] = tr[key].map(med).to_numpy(np.float32)
            te[f"{short}_{col}_med"] = te[key].map(med).to_numpy(np.float32)
        if short == "g1":
            tr["g1_area_mean"] = tr[key].map(g["area_percentage"].mean()).to_numpy(np.float32)
            te["g1_area_mean"] = te[key].map(g["area_percentage"].mean()).to_numpy(np.float32)
            tr["g1_height_mean"] = tr[key].map(g["height_percentage"].mean()).to_numpy(np.float32)
            te["g1_height_mean"] = te[key].map(g["height_percentage"].mean()).to_numpy(np.float32)
        # share of the parent population in its parent
        if short in ("g2", "g3"):
            tr[f"{short}_share"] = (tr[key + "_count"] / len(full)).astype("float32") \
                if key + "_count" in tr.columns else np.nan
            te[f"{short}_share"] = (te[key + "_count"] / len(full)).astype("float32") \
                if key + "_count" in te.columns else np.nan

    # percentile rank inside geo3
    rank_src = full.groupby("geo_level_3_id")
    for col in agg_cols:
        r = rank_src[col].rank(pct=True).to_numpy(np.float32)
        tr[f"g3_{col}_rank"] = r[:len(tr)]
        te[f"g3_{col}_rank"] = r[len(tr):]

    # material composition of the neighborhood (label-free)
    for key, short in [("geo_level_3_id", "g3"), ("geo_level_2_id", "g2")]:
        gm = full.groupby(key)[SS_COLS].mean()
        for c in SS_COLS:
            name = c.replace("has_superstructure_", "")
            tr[f"{short}_ss_{name}"] = tr[key].map(gm[c]).to_numpy(np.float32)
            te[f"{short}_ss_{name}"] = te[key].map(gm[c]).to_numpy(np.float32)
    # deviation from neighborhood composition for key materials
    for c in ["has_superstructure_rc_engineered",
              "has_superstructure_mud_mortar_stone",
              "has_superstructure_cement_mortar_stone",
              "has_superstructure_cement_mortar_brick",
              "has_superstructure_adobe_mud"]:
        name = c.replace("has_superstructure_", "")
        tr[f"g3_ss_{name}_dev"] = (tr[c] - tr[f"g3_ss_{name}"]).astype("float32")
        te[f"g3_ss_{name}_dev"] = (te[c] - te[f"g3_ss_{name}"]).astype("float32")

    # structural quality ordinal score (weakest -> strongest)
    q_tr = np.zeros(len(tr), np.int8)
    q_te = np.zeros(len(te), np.int8)
    for c, v in QUALITY_SCORE.items():
        q_tr = np.maximum(q_tr, (tr[c].to_numpy() * v).astype(np.int8))
        q_te = np.maximum(q_te, (te[c].to_numpy() * v).astype(np.int8))
    tr["quality_score"] = q_tr
    te["quality_score"] = q_te

    # structural combos as integer codes
    for df in (tr, te):
        df["found_roof"] = (df["foundation_type"] * 10 + df["roof_type"]).astype("int16")
        df["ground_roof"] = (df["ground_floor_type"] * 10 + df["roof_type"]).astype("int16")
        df["found_ground"] = (df["foundation_type"] * 10
                              + df["ground_floor_type"]).astype("int16")
        df["pos_found"] = (df["position"] * 10 + df["foundation_type"]).astype("int16")
        # combos with quality
        df["quality_x_floors"] = (df["quality_score"]
                                  * df["count_floors_pre_eq"]).astype("int16")
        df["quality_x_age"] = (df["quality_score"] * df["age_clip"]).astype("int16")
        # ratios
        df["area_per_family"] = (df["area_percentage"]
                                 / (df["count_families"] + 1)).astype("float32")
        df["floors_per_family"] = (df["count_floors_pre_eq"]
                                   / (df["count_families"] + 1)).astype("float32")
        df["height_per_area"] = (df["height_percentage"]
                                 / (df["area_percentage"] + 1e-3)).astype("float32")
        df["age_per_floor"] = (df["age_clip"]
                               / df["count_floors_pre_eq"]).astype("float32")
    return tr, te


def base_variant_cols(tr, variant):
    drop = ["building_id", T.TARGET]
    cols = [c for c in tr.columns if c not in drop and c != "geo12"]
    if variant in ("v2", "v2_te"):
        return cols
    raise ValueError(variant)


def build_matrix(tr, te, variant):
    use = base_variant_cols(tr, variant)
    X = tr[use].copy()
    Xt = te[use].copy()
    y = tr[T.TARGET].to_numpy() - 1
    return X, Xt, y, use


def run_cv(X, Xt, y, cat_cols, model_seed, lr, folds=5, rounds=4000,
           early_stop=150, verbose=False, params_override=None,
           te_keys=None, use_ordinal=False):
    """Shared-fold CV. Fold split is always SEED=42; model_seed varies the
    model only. Returns oof probs (n,3), test probs (m,3), cv_f1, iters."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    n, m = len(X), len(Xt)
    oof = np.zeros((n, 3))
    test_prob = np.zeros((m, 3))
    best_iters = []
    cat_feats = [c for c in cat_cols if c in X.columns]
    for c in cat_feats:
        X[c] = X[c].astype("category")
        Xt[c] = Xt[c].astype("category")
    t0 = time.time()

    def params(seed, objective="multiclass"):
        p = T.lgb_params(seed, lr)
        if params_override:
            p.update(params_override)
        if objective != "multiclass":
            p["objective"] = "binary"
            p["metric"] = "binary_logloss"
            p.pop("num_class", None)
        return p

    for fold, (itr, iva) in enumerate(skf.split(X, y)):
        t_fold = time.time()
        Xtr, Xva, Xte = X.iloc[itr], X.iloc[iva], Xt
        mu = None
        if te_keys:
            enc = T.TargetEncoder(te_keys, alpha=20.0, seed=model_seed + fold)
            tr_enc = enc.fit_transform_train(Xtr, y[itr])
            enc.fit_full(Xtr, y[itr])
            Xtr = T.te_concat(Xtr, tr_enc, te_keys)
            Xva = T.te_concat(Xva, enc.transform(Xva), te_keys)
            Xte = T.te_concat(Xt, enc.transform(Xte), te_keys)
        if use_ordinal:
            b1 = (y[itr] >= 1).astype(int)  # class >= 2
            b2 = (y[itr] >= 2).astype(int)  # class == 3
            dtr = lgb.Dataset(Xtr, b1, categorical_feature=cat_feats)
            dva = lgb.Dataset(Xva, (y[iva] >= 1).astype(int), reference=dtr)
            m1 = lgb.train(params(model_seed + fold, "binary"), dtr, num_boost_round=rounds,
                           valid_sets=[dva],
                           callbacks=[lgb.early_stopping(early_stop, verbose=False)])
            p1_va = m1.predict(Xva, num_iteration=m1.best_iteration)
            p1_te = m1.predict(Xte, num_iteration=m1.best_iteration)
            dtr = lgb.Dataset(Xtr, b2, categorical_feature=cat_feats)
            dva = lgb.Dataset(Xva, (y[iva] >= 2).astype(int), reference=dtr)
            m2 = lgb.train(params(model_seed + fold + 100, "binary"), dtr,
                           num_boost_round=rounds, valid_sets=[dva],
                           callbacks=[lgb.early_stopping(early_stop, verbose=False)])
            p2_va = m2.predict(Xva, num_iteration=m2.best_iteration)
            p2_te = m2.predict(Xte, num_iteration=m2.best_iteration)
            oof[iva, 0] = 1.0 - p1_va
            oof[iva, 1] = p1_va - p2_va
            oof[iva, 2] = p2_va
            test_prob[:, 0] += (1.0 - p1_te) / folds
            test_prob[:, 1] += (p1_te - p2_te) / folds
            test_prob[:, 2] += p2_te / folds
            best_iters.extend([m1.best_iteration, m2.best_iteration])
        else:
            dtr = lgb.Dataset(Xtr, y[itr], categorical_feature=cat_feats)
            dva = lgb.Dataset(Xva, y[iva], reference=dtr)
            model = lgb.train(params(model_seed + fold), dtr,
                              num_boost_round=rounds, valid_sets=[dva],
                              callbacks=[lgb.early_stopping(early_stop, verbose=False)])
            oof[iva] = model.predict(Xva, num_iteration=model.best_iteration)
            test_prob += model.predict(Xte, num_iteration=model.best_iteration) / folds
            best_iters.append(model.best_iteration)
        if verbose:
            f = f1_score(y[iva], oof[iva].argmax(1), average="micro")
            print(f"  fold {fold}: f1={f:.5f} best_iter={best_iters[-1]} "
                  f"({time.time()-t_fold:.0f}s)", flush=True)

    cv_f1 = f1_score(y, oof.argmax(1), average="micro")
    return oof, test_prob, cv_f1, best_iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="v2")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--rounds", type=int, default=4000)
    ap.add_argument("--model-seed", type=int, default=SEED)
    ap.add_argument("--ordinal", action="store_true")
    ap.add_argument("--extra-trees", action="store_true")
    ap.add_argument("--leaves", type=int, default=0)
    ap.add_argument("--min-data", type=int, default=0)
    ap.add_argument("--ff", type=float, default=0.0)
    ap.add_argument("--max-cat", type=int, default=0)
    ap.add_argument("--cat-smooth", type=float, default=0.0)
    ap.add_argument("--min-group", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    tr, te = T.load_data()
    tr, te, cat_cols = T.encode_cats(tr, te)
    tr, te = T.add_base_features(tr, te)
    tr, te = add_v2_features(tr, te)
    X, Xt, y, _ = build_matrix(tr, te, args.variant)

    geo_cats = ["geo_level_2_id", "geo_level_3_id"]
    cat_cols = list(cat_cols) + geo_cats
    extra_cats = ["found_roof", "ground_roof", "found_ground", "pos_found"]
    cat_cols = cat_cols + extra_cats
    for c in geo_cats + extra_cats:
        cats = sorted(set(X[c].unique()) | set(Xt[c].unique()))
        X[c] = pd.Categorical(X[c], categories=cats)
        Xt[c] = pd.Categorical(Xt[c], categories=cats)

    override = {}
    if args.extra_trees:
        override["extra_trees"] = True
    if args.leaves:
        override["num_leaves"] = args.leaves
    if args.min_data:
        override["min_data_in_leaf"] = args.min_data
    if args.ff:
        override["feature_fraction"] = args.ff
    if args.max_cat:
        override["max_cat_threshold"] = args.max_cat
    if args.cat_smooth:
        override["cat_smooth"] = args.cat_smooth
    if args.min_group:
        override["min_data_per_group"] = args.min_group

    print(f"variant={args.variant} X={X.shape} cats={len(cat_cols)} "
          f"ordinal={args.ordinal} seed={args.model_seed} override={override}",
          flush=True)
    oof, test_prob, cv_f1, iters = run_cv(
        X, Xt, y, cat_cols, model_seed=args.model_seed, lr=args.lr,
        folds=args.folds, rounds=args.rounds, verbose=args.verbose,
        params_override=override or None,
        te_keys=(["geo_level_3_id", "geo_level_2_id"]
                 if args.variant == "v2_te" else None),
        use_ordinal=args.ordinal)
    print(f"CV micro-F1 = {cv_f1:.5f}  mean_best_iter={np.mean(iters):.0f}")

    if args.save:
        tag = args.tag or f"{args.variant}_lr{args.lr}_s{args.model_seed}"
        np.save(f"oof_probs_{tag}.npy", oof)
        np.save(f"tests_probs_{tag}.npy", test_prob)
        with open(f"logs/run_{tag}.json", "w") as fh:
            json.dump({"cv_f1": round(float(cv_f1), 5), "tag": tag,
                       "variant": args.variant, "lr": args.lr,
                       "model_seed": args.model_seed,
                       "best_iters": [int(i) for i in iters]}, fh, indent=2)
        print(f"saved oof_probs_{tag}.npy tests_probs_{tag}.npy")


if __name__ == "__main__":
    main()
