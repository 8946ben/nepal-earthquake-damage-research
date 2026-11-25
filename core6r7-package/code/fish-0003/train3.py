#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-3 experiment harness.

Same 5-fold StratifiedKFold(5, shuffle=True, random_state=42) split as rounds
1-2. Each invocation trains a subset of folds and writes per-fold fragments to
frags/{tag}_f{k}.npz, so long runs can be split into several foreground
commands. Combine afterwards:
    python3 train3.py --combine TAG

Variants:
    v2   : round-2 features (143 cols)
    v3   : v2 + geo3 categorical composition / quality profile / combo counts
    te3  : v2/v3 + inner-fold OOF target encoding on geo3, geo2 and two
           geo3 x structure interaction keys
Models:
    lgb (multiclass), ova (multiclassova), reg (ordinal regression),
    hgb (sklearn HistGradientBoosting)
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

import train as T
from train2 import add_v2_features

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))

CAT_COLS = ["land_surface_condition", "foundation_type", "roof_type",
            "ground_floor_type", "other_floor_type", "position",
            "plan_configuration", "legal_ownership_status"]
EXTRA_CATS = ["found_roof", "ground_roof", "found_ground", "pos_found"]


def add_v3_features(tr, te):
    """Geo3 categorical composition, quality profile, combo counts, ranks."""
    full = pd.concat([tr.drop(columns=[T.TARGET]), te], ignore_index=True)
    key3 = "geo_level_3_id"

    # construction profile of the geo3 neighbourhood: share of each category
    for c in CAT_COLS:
        share = full.groupby([key3, c]).size() / full.groupby(key3).size()
        for val in sorted(full[c].unique()):
            name = f"g3_sh_{c.split('_')[0]}_{int(val)}"
            s = share.xs(val, level=c).rename(name)
            tr[name] = tr[key3].map(s).to_numpy(np.float32)
            te[name] = te[key3].map(s).to_numpy(np.float32)

    g3 = full.groupby(key3)
    # quality / profile aggregates
    aggs = {"quality_score": ["mean", "std"],
            "superstructure_count": ["mean"],
            "secondary_use_count": ["mean"],
            "count_families": ["mean", "max"],
            "area_per_family": ["mean"]}
    for col, fns in aggs.items():
        for fn in fns:
            s = getattr(g3[col], fn)().rename(f"g3_{col}_{fn}")
            tr[f"g3_{col}_{fn}"] = tr[key3].map(s).to_numpy(np.float32)
            te[f"g3_{col}_{fn}"] = te[key3].map(s).to_numpy(np.float32)

    # within-geo3 percentile ranks of structure features
    for col in ["quality_score", "count_families", "superstructure_count"]:
        r = full.groupby(key3)[col].rank(pct=True).to_numpy(np.float32)
        tr[f"g3_{col}_rank"] = r[:len(tr)]
        te[f"g3_{col}_rank"] = r[len(tr):]

    # deviation from neighbourhood average
    for col in ["quality_score", "age_clip"]:
        m = tr[key3].map(g3[col].mean()).to_numpy(np.float32)
        tr[f"g3_{col}_dev"] = (tr[col].to_numpy(np.float32) - m).astype(np.float32)
        m = te[key3].map(g3[col].mean()).to_numpy(np.float32)
        te[f"g3_{col}_dev"] = (te[col].to_numpy(np.float32) - m).astype(np.float32)

    # counts of exact structure combos inside geo3 (label-free)
    for b in ["found_roof", "quality_score", "found_ground"]:
        vc = full.groupby([key3, b]).size()
        name = f"g3_cnt_{b}"
        tr[name] = tr.set_index([key3, b]).index.map(vc).astype("int32")
        te[name] = te.set_index([key3, b]).index.map(vc).astype("int32")
        tr[name + "_sh"] = (tr[name] / tr["geo_level_3_id_count"]).astype("float32")
        te[name + "_sh"] = (te[name] / te["geo_level_3_id_count"]).astype("float32")

    # interaction keys for target encoding
    for df in (tr, te):
        df["g3_found"] = (df[key3] * 10 + df["foundation_type"]).astype("int64")
        df["g3_quality"] = (df[key3] * 10 + df["quality_score"]).astype("int64")
    return tr, te


def build_data(variant, use_te):
    tr, te = T.load_data()
    tr, te, cat_cols = T.encode_cats(tr, te)
    tr, te = T.add_base_features(tr, te)
    tr, te = add_v2_features(tr, te)
    if variant == "v3":
        tr, te = add_v3_features(tr, te)
    geo_cats = ["geo_level_2_id", "geo_level_3_id"]
    cat_cols = list(cat_cols) + geo_cats + EXTRA_CATS
    if use_te:
        cat_cols = [c for c in cat_cols if c not in geo_cats]
    use = [c for c in tr.columns if c not in ("building_id", T.TARGET, "geo12")]
    X, Xt = tr[use].copy(), te[use].copy()
    for c in [c for c in cat_cols if c in X.columns]:
        cats = sorted(set(X[c].unique()) | set(Xt[c].unique()))
        X[c] = pd.Categorical(X[c], categories=cats)
        Xt[c] = pd.Categorical(Xt[c], categories=cats)
    y = tr[T.TARGET].to_numpy() - 1
    return tr, te, X, Xt, y, cat_cols


def lgb_params(seed, lr, objective="multiclass"):
    p = T.lgb_params(seed, lr)
    p["num_threads"] = int(os.environ.get("LGB_THREADS", "16"))
    if objective != "multiclass":
        p["objective"] = objective
        p["metric"] = "multi_logloss" if objective == "multiclassova" else "l2"
        p.pop("num_class", None) if objective != "multiclassova" else None
    return p


def softmax_ordinal(pred, centers=(0.0, 1.0, 2.0), tau=0.35):
    d = pred[:, None] - np.asarray(centers)[None, :]
    z = -d ** 2 / (2 * tau ** 2)
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_lgb(Xtr, ytr, Xva, yva, Xte, p, rounds, early_stop, objective):
    import lightgbm as lgb
    cat_feats = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"]
    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=cat_feats)
    dva = lgb.Dataset(Xva, yva, categorical_feature=cat_feats, reference=dtr)
    m = lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(early_stop, verbose=False)])
    pv = m.predict(Xva, num_iteration=m.best_iteration)
    pt = m.predict(Xte, num_iteration=m.best_iteration)
    return pv, pt, m.best_iteration


def fit_hgb(Xtr, ytr, Xva, Xte, p, cats):
    """HistGB needs numeric input; high-cardinality geo ids are dropped and
    low-cardinality categoricals are passed as categorical codes."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    drop = ["geo_level_2_id", "geo_level_3_id"]
    num = Xtr.drop(columns=drop, errors="ignore")
    num_va = Xva[num.columns]
    num_te = Xte[num.columns]

    def prep(df):
        cols = {}
        for c in df.columns:
            if c in cats and df[c].nunique() <= 100:
                cols[c] = df[c].astype("category").cat.codes.astype(np.int32)
            else:
                cols[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
        return pd.DataFrame(cols)

    num, num_va, num_te = prep(num), prep(num_va), prep(num_te)
    cat_mask = np.array([c in cats and num[c].max() < 250 for c in num.columns])
    m = HistGradientBoostingClassifier(categorical_features=cat_mask, **p)
    m.fit(num, ytr)
    return m.predict_proba(num_va), m.predict_proba(num_te), m.n_iter_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="v2")
    ap.add_argument("--model", default="lgb")
    ap.add_argument("--tag", required=False)
    ap.add_argument("--only-folds", default="")
    ap.add_argument("--combine", default="")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--rounds", type=int, default=4000)
    ap.add_argument("--early-stop", type=int, default=150)
    ap.add_argument("--model-seed", type=int, default=42)
    ap.add_argument("--te", action="store_true")
    ap.add_argument("--te-keys", default="all", choices=["all", "geo"])
    ap.add_argument("--te-alpha", type=float, default=20.0)
    ap.add_argument("--extra-trees", action="store_true")
    ap.add_argument("--leaves", type=int, default=0)
    ap.add_argument("--ff", type=float, default=0.0)
    ap.add_argument("--min-data", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.combine:
        combine(args.combine)
        return

    os.makedirs("frags", exist_ok=True)
    tag = args.tag or f"{args.variant}_{args.model}_lr{args.lr}_s{args.model_seed}"
    folds_req = ([int(x) for x in args.only_folds.split(",")]
                 if args.only_folds else [0, 1, 2, 3, 4])

    t0 = time.time()
    tr, te, X, Xt, y, cat_cols = build_data(args.variant, args.te)
    print(f"tag={tag} X={X.shape} cats={len(cat_cols)} te={args.te} "
          f"build={time.time()-t0:.0f}s", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(skf.split(np.zeros(len(y)), y))

    override = {}
    if args.extra_trees:
        override["extra_trees"] = True
    if args.leaves:
        override["num_leaves"] = args.leaves
    if args.ff:
        override["feature_fraction"] = args.ff
    if args.min_data:
        override["min_data_in_leaf"] = args.min_data

    hgb_params = dict(max_iter=args.rounds if args.rounds < 3000 else 1200,
                      learning_rate=args.lr, max_leaf_nodes=args.leaves or 127,
                      min_samples_leaf=args.min_data or 40,
                      l2_regularization=1.0, max_bins=255,
                      early_stopping=True, n_iter_no_change=args.early_stop,
                      validation_fraction=0.1, random_state=args.model_seed)

    scores = {}
    for k in folds_req:
        path = f"frags/{tag}_f{k}.npz"
        if os.path.exists(path) and not args.force:
            d = np.load(path)
            scores[k] = float(d["f1"])
            print(f"  fold {k}: cached f1={scores[k]:.5f}", flush=True)
            continue
        t_f = time.time()
        itr, iva = splits[k]
        Xtr, Xva = X.iloc[itr].copy(), X.iloc[iva].copy()
        Xte = Xt
        if args.te:
            keys = ["geo_level_3_id", "geo_level_2_id"]
            if args.variant == "v3" and args.te_keys == "all":
                keys += ["g3_found", "g3_quality"]
            enc = T.TargetEncoder(keys, alpha=args.te_alpha, seed=args.model_seed + k)
            enc_tr = enc.fit_transform_train(Xtr, y[itr])
            enc.fit_full(Xtr, y[itr])
            names = [f"te_{kk}_{i}" for kk in keys for i in range(3)]
            Xtr = pd.concat([Xtr.reset_index(drop=True),
                             pd.DataFrame(enc_tr, columns=names)], axis=1)
            Xva = pd.concat([Xva.reset_index(drop=True),
                             pd.DataFrame(enc.transform(Xva), columns=names)], axis=1)
            Xte = pd.concat([Xte.reset_index(drop=True),
                             pd.DataFrame(enc.transform(Xte), columns=names)], axis=1)
        if args.model == "lgb":
            pv, pt, bi = fit_lgb(Xtr, y[itr], Xva, y[iva], Xte,
                                 lgb_params(args.model_seed + k, args.lr) | override,
                                 args.rounds, args.early_stop, "multiclass")
        elif args.model == "ova":
            p = lgb_params(args.model_seed + k, args.lr, "multiclassova") | override
            p["num_class"] = 3
            pv, pt, bi = fit_lgb(Xtr, y[itr], Xva, y[iva], Xte, p,
                                 args.rounds, args.early_stop, "multiclassova")
        elif args.model == "reg":
            p = lgb_params(args.model_seed + k, args.lr, "regression") | override
            p["objective"] = "regression"
            p["metric"] = "l2"
            p.pop("num_class", None)
            pv, pt, bi = fit_lgb(Xtr, y[itr].astype(float), Xva,
                                 y[iva].astype(float), Xte, p,
                                 args.rounds, args.early_stop, "regression")
            f = f1_score(y[iva], np.clip(np.rint(pv), 0, 2).astype(int),
                         average="micro")
            np.savez(path, idx=iva, oof=softmax_ordinal(pv).astype(np.float32),
                     test=softmax_ordinal(pt).astype(np.float32),
                     f1=f, best_iter=bi)
            scores[k] = float(f)
            print(f"  fold {k}: f1={f:.5f} iter={bi} ({time.time()-t_f:.0f}s)",
                  flush=True)
            continue
        elif args.model == "hgb":
            pv, pt, bi = fit_hgb(Xtr, y[itr], Xva, Xte, hgb_params, cat_cols)
        elif args.model == "ord":
            p = lgb_params(args.model_seed + k, args.lr) | override
            p["objective"] = "binary"
            p["metric"] = "binary_logloss"
            p.pop("num_class", None)
            pv1, pt1, bi1 = fit_lgb(Xtr, (y[itr] >= 1).astype(int), Xva,
                                    (y[iva] >= 1).astype(int), Xte, p.copy(),
                                    args.rounds, args.early_stop, "binary")
            p2 = p.copy()
            p2["seed"] = p["seed"] + 100
            pv2, pt2, bi2 = fit_lgb(Xtr, (y[itr] >= 2).astype(int), Xva,
                                    (y[iva] >= 2).astype(int), Xte, p2,
                                    args.rounds, args.early_stop, "binary")
            pv = np.column_stack([1 - pv1, pv1 - pv2, pv2])
            pt = np.column_stack([1 - pt1, pt1 - pt2, pt2])
            bi = f"{bi1}/{bi2}"
        else:
            raise ValueError(args.model)
        f = f1_score(y[iva], pv.argmax(1), average="micro")
        np.savez(path, idx=iva, oof=pv.astype(np.float32),
                 test=pt.astype(np.float32), f1=f, best_iter=bi)
        scores[k] = float(f)
        print(f"  fold {k}: f1={f:.5f} iter={bi} ({time.time()-t_f:.0f}s)",
              flush=True)

    print(f"{tag}: folds={scores} mean={np.mean(list(scores.values())):.5f}",
          flush=True)


def combine(tag):
    labels = pd.read_csv("data/train_labels.csv")
    y = labels["damage_grade"].to_numpy() - 1
    n, m = len(y), pd.read_csv("data/submission_format.csv").shape[0]
    oof = np.full((n, 3), np.nan, dtype=np.float32)
    test = np.zeros((m, 3), dtype=np.float32)
    iters = []
    for k in range(5):
        d = np.load(f"frags/{tag}_f{k}.npz")
        oof[d["idx"]] = d["oof"]
        test += d["test"] / 5.0
        try:
            iters.append(int(d["best_iter"]))
        except (TypeError, ValueError):
            iters.append(str(d["best_iter"]))
    assert not np.isnan(oof).any(), "missing folds"
    oof /= oof.sum(1, keepdims=True)
    test /= test.sum(1, keepdims=True)
    np.save(f"oof_probs_{tag}.npy", oof)
    np.save(f"tests_probs_{tag}.npy", test)
    cv = f1_score(y, oof.argmax(1), average="micro")
    os.makedirs("logs", exist_ok=True)
    with open(f"logs/run_{tag}.json", "w") as fh:
        json.dump({"cv_f1": round(float(cv), 5), "tag": tag,
                   "best_iters": iters}, fh, indent=2)
    print(f"combined {tag}: CV micro-F1 = {cv:.5f} iters={iters}")


if __name__ == "__main__":
    main()
