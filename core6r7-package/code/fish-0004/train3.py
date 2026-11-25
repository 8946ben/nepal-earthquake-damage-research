"""Round-3 trainer: regional context features + per-fold foreground execution.

New in round 3 (`context_features`): label-free statistics of the neighbourhood
each building lives in — group means/shares/composition at geo_level_1/2/3, each
building's deviation from its own region, and cross-frequency counts. Nothing
here uses labels, so there is no leakage path; target encoding (when enabled)
reuses the round-2 in-fold out-of-fold encoder.

Folds are run one (or a few) at a time so every command stays in the foreground:

  python3 train3.py build                                     # feature cache
  python3 train3.py train --tag lgbm_ctx3 --preset ctx  --fold 0
  ...
  python3 train3.py train --tag lgbm_ctx3 --preset ctx  --fold 0 1 2 3 4
  python3 train3.py assemble --tag lgbm_ctx3
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from train import (DATA, OUT, CAT_COLS, GEO_COLS, SUPER_COLS, SECOND_COLS,
                   load_data, basic_features)
from train2 import TE_COLS, extra_features, target_encode2

FOLD_SEED = 42
NFOLD = 5
FEAT_PKL = OUT / "feat3.pkl"
NUM_CTX = ["area_percentage", "height_percentage", "age", "count_floors_pre_eq",
           "count_families"]
MODE_CTX = ["foundation_type", "roof_type", "ground_floor_type",
            "other_floor_type", "land_surface_condition"]
SHARE_CTX = SUPER_COLS + ["n_superstructure", "n_secondary_use"]
# Columns fed to CatBoost as native categoricals. CatBoost computes ordered
# (leave-one-out style) target statistics on these inside the training fold, which
# is exactly the "in-fold OOF target encoding" without the offline encoder's cost.
CAT_FEATURE_NAMES = CAT_COLS + GEO_COLS + [
    f"{c}_mode_g{lvl}" for lvl in (2, 3)
    for c in ["foundation_type", "roof_type", "ground_floor_type",
              "other_floor_type", "land_surface_condition"]
]


def _mode_share(df, key, cat):
    """(mode value, mode share) per group, without touching labels."""
    t = pd.DataFrame({"g": np.asarray(key), "c": df[cat].to_numpy()})
    cnt = t.groupby(["g", "c"], sort=False).size().rename("n").reset_index()
    tot = cnt.groupby("g", sort=False)["n"].transform("sum")
    cnt["share"] = cnt["n"] / tot
    top = cnt.sort_values(["g", "n"], ascending=[True, False], kind="stable").drop_duplicates("g")
    return top.set_index("g")["c"], top.set_index("g")["share"]


def context_features(X):
    """Label-free regional context: composition, deviation, cross frequencies."""
    X = X.copy()
    base_cols = list(X.columns)
    bits = (2 ** np.arange(len(SUPER_COLS), dtype=np.int64))
    X["mat_mask"] = X[SUPER_COLS].to_numpy(np.int64) @ bits
    X["area_bin"] = pd.qcut(X.area_percentage, 12, labels=False, duplicates="drop")
    X["height_bin"] = pd.qcut(X.height_percentage, 12, labels=False, duplicates="drop")
    X["floors_cap"] = X.count_floors_pre_eq.clip(upper=10)
    X["age_cap"] = X.age.clip(upper=90)
    for lvl in (2, 3):
        key = X[f"geo_level_{lvl}_id"]
        g = X.groupby(key, sort=False)
        for c in NUM_CTX:
            m = g[c].transform("mean")
            s = g[c].transform("std")
            X[f"{c}_dm{lvl}"] = (X[c] - m).astype(np.float32)
            X[f"{c}_rm{lvl}"] = (X[c] / (m + 1e-3)).astype(np.float32)
            if lvl == 3:
                # singleton geo3 groups have undefined std
                X[f"{c}_zs3"] = ((X[c] - m) / (s + 1e-6)).fillna(0.0).astype(np.float32)
        for c in SHARE_CTX:
            X[f"share_{c}_g{lvl}"] = g[c].transform("mean").astype(np.float32)
        if lvl == 3:
            # region-average building = the "typical" neighbour, used as a reference
            X["old_brick_share_g3"] = (X.share_has_superstructure_mud_mortar_brick_g3
                                       + X.share_has_superstructure_cement_mortar_brick_g3)
            X["age_x_mudstone_g3"] = (X.share_has_superstructure_mud_mortar_stone_g3
                                      * X.age).astype(np.float32)
            X["rc_x_floors_g3"] = (X.share_has_superstructure_rc_non_engineered_g3
                                   * X.count_floors_pre_eq).astype(np.float32)
            X["weak_x_height_g3"] = (X.share_has_superstructure_adobe_mud_g3
                                     * X.height_percentage).astype(np.float32)
        for c in MODE_CTX:
            mode, share = _mode_share(X, key, c)
            gv = key.map(mode).astype(np.int32)
            X[f"{c}_mode_g{lvl}"] = gv
            X[f"{c}_match_g{lvl}"] = (gv == X[c]).astype(np.int8)
            X[f"{c}_modeshare_g{lvl}"] = key.map(share).astype(np.float32)
    # cross-frequency counts (how common is this kind of building here)
    pairs = [(["geo_level_3_id", "foundation_type"], "g3_fnd"),
             (["geo_level_3_id", "roof_type"], "g3_roof"),
             (["geo_level_3_id", "count_floors_pre_eq"], "g3_floors"),
             (["geo_level_3_id", "age_bin"], "g3_agebin"),
             (["geo_level_3_id", "area_bin"], "g3_areabin"),
             (["geo_level_3_id", "mat_mask"], "g3_matmask"),
             (["geo_level_2_id", "mat_mask"], "g2_matmask"),
             (["geo_level_3_id", "foundation_type", "count_floors_pre_eq"], "g3_fnd_floors"),
             (["geo_level_3_id", "plan_configuration"], "g3_plan"),
             (["geo_level_3_id", "ground_floor_type", "other_floor_type"], "g3_gf_of"),
             (["geo_level_1_id", "mat_mask"], "g1_matmask")]
    for cols, name in pairs:
        codes = [pd.factorize(X[c].astype(np.int64) if X[c].dtype.kind in "if"
                              else X[c].astype(str))[0] for c in cols]
        keys = pd.Series(np.zeros(len(X), dtype=np.int64))
        for code in codes:
            keys = keys * 100003 + code.astype(np.int64)
        f = keys.factorize()[0]
        cnt = np.bincount(f)
        X["cnt_" + name] = cnt[f].astype(np.int32)
    X["log_cnt_g3"] = np.log1p(X.cnt_g3_matmask).astype(np.float32)
    return X, [c for c in X.columns if c not in base_cols]


def build_feature_cache():
    tr, te = load_data()
    y = tr.damage_grade.values
    ntr = len(tr)
    full = pd.concat([tr.drop(columns="damage_grade"), te], ignore_index=True)
    X, ctx_cols = context_features(extra_features(basic_features(full)))
    feat_cols = [c for c in X.columns if c != "building_id"]
    X = X[feat_cols].astype(np.float32)
    OUT.mkdir(exist_ok=True)
    with open(FEAT_PKL, "wb") as fh:
        pickle.dump({"X": X, "ntr": ntr, "feat_cols": feat_cols, "ctx_cols": ctx_cols,
                     "bid_tr": tr.building_id.values, "bid_te": te.building_id.values},
                    fh, protocol=4)
    print(f"[build] rows={len(X)} features={len(feat_cols)} -> {FEAT_PKL}", flush=True)


def load_feature_cache(feat="v3"):
    with open(FEAT_PKL, "rb") as fh:
        d = pickle.load(fh)
    cols = list(d["feat_cols"])
    if feat == "v2":
        cols = [c for c in cols if c not in set(d["ctx_cols"])]
    elif feat == "ctxonly":
        cols = [c for c in cols if c in set(d["ctx_cols"])]
    return d["X"], d["ntr"], cols, d["bid_tr"], d["bid_te"]


def fold_splits(y, n=NFOLD, seed=FOLD_SEED):
    skf = StratifiedKFold(n_splits=n, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


PARAMS = {
    # round-2 reference config, on top of v3 features
    "ctx": dict(learning_rate=0.04, num_leaves=127, min_data_in_leaf=40,
                feature_fraction=0.6, bagging_fraction=0.8, lambda_l2=5.0),
    # large leaves + heavy regularisation
    "big": dict(learning_rate=0.03, num_leaves=255, min_data_in_leaf=60,
                feature_fraction=0.4, bagging_fraction=0.8, lambda_l2=15.0, lambda_l1=1.0),
    # extremely random trees: same trees, fully random split selection
    "et": dict(learning_rate=0.05, num_leaves=255, min_data_in_leaf=20,
               feature_fraction=0.4, bagging_fraction=0.7, lambda_l2=3.0,
               extra_trees=True),
    "etsmall": dict(learning_rate=0.05, num_leaves=127, min_data_in_leaf=40,
                    feature_fraction=0.5, bagging_fraction=0.8, lambda_l2=5.0,
                    extra_trees=True),
    # cheap variant: few bins + higher lr so a fold stays well under 2 min on a
    # contended shared host (dense context features dominate histogram cost)
    "fast": dict(learning_rate=0.05, num_leaves=127, min_data_in_leaf=40,
                 feature_fraction=0.5, bagging_fraction=0.8, lambda_l2=5.0),
    "tiny": dict(learning_rate=0.02, num_leaves=63, min_data_in_leaf=100,
                 feature_fraction=0.7, bagging_fraction=0.9, lambda_l2=2.0),
}


def _lgb_model(preset, seed, rounds, max_bin=255):
    import lightgbm as lgb
    p = dict(objective="multiclass", num_class=3, metric="multi_logloss",
             max_depth=-1, bagging_freq=1, num_threads=12, verbosity=-1,
             seed=seed, feature_fraction_seed=seed, bagging_seed=seed,
             n_estimators=rounds, max_bin=max_bin)
    p.update(PARAMS[preset])
    return lgb.LGBMClassifier(**p)


XGB_PARAMS = {
    "ctx": dict(learning_rate=0.03, max_depth=9, min_child_weight=20,
                subsample=0.8, colsample_bytree=0.5, reg_lambda=10.0),
    # shallow + wide sampling: different bias/variance point, more decorrelated
    "xsmall": dict(learning_rate=0.05, max_depth=7, min_child_weight=40,
                   subsample=0.7, colsample_bytree=0.6, reg_lambda=5.0),
    # deepest + slowest, strongest regularisation: highest bias reduction
    "deep": dict(learning_rate=0.02, max_depth=10, min_child_weight=30,
                 subsample=0.7, colsample_bytree=0.4, reg_lambda=20.0,
                 reg_alpha=1.0),
    "mid": dict(learning_rate=0.04, max_depth=8, min_child_weight=10,
                subsample=0.85, colsample_bytree=0.7, reg_lambda=3.0),
}

# CatBoost base config is fixed by the round-5 brief (depth8/lr.06); preset only
# tweaks regularisation to give a decorrelated second member if ever wanted.
CAT_PARAMS = {
    "ctx": {},
}


def _xgb_model(preset, seed):
    import xgboost as xgb  # noqa: F401
    p = dict(objective="multi:softprob", num_class=3, eval_metric="mlogloss",
             tree_method="hist", nthread=40, seed=seed)
    p.update(XGB_PARAMS.get(preset, XGB_PARAMS["ctx"]))
    return p


def _cat_model(preset, seed, rounds, thread_count=48):
    from catboost import CatBoostClassifier
    p = dict(iterations=rounds, learning_rate=0.06, depth=8, l2_leaf_reg=5.0,
             loss_function="MultiClass", eval_metric="MultiClass",
             bootstrap_type="Bayesian", bagging_temperature=1.0,
             random_seed=seed, task_type="CPU", thread_count=thread_count,
             verbose=0, allow_writing_files=False)
    p.update(CAT_PARAMS.get(preset, {}))
    return CatBoostClassifier(**p)


def run_fold(tag, preset, model, fold, use_te, seed, rounds, early, smoothing,
             pseudo_from=None, pseudo_conf=0.0, feat="v3", max_bin=255,
             class1_weight=1.0, fold_seed=FOLD_SEED):
    """Train one fold, persist its val probs + test probs. Foreground only."""
    t0 = time.time()
    X, ntr, feat_cols, bid_tr, _ = load_feature_cache(feat)
    tr = pd.read_csv(DATA / "train_labels.csv")
    y = tr.damage_grade.values
    assert np.array_equal(bid_tr, tr.building_id.values), "label/feature row order mismatch"
    splits = fold_splits(y, seed=fold_seed)
    itr, iva = splits[fold]
    Xtr_all, Xte_all = X.iloc[:ntr], X.iloc[ntr:]
    a, b, c = Xtr_all.iloc[itr].copy(), Xtr_all.iloc[iva].copy(), Xte_all.copy()
    cols = list(feat_cols)
    if use_te:
        a, b, c = target_encode2(a, b, c, y[itr], TE_COLS, smoothing=smoothing, seed=seed)
        cols = cols + [k + s for k in TE_COLS for s in ("_te", "_te3")]
    ya = y[itr] - 1
    if pseudo_from is not None:
        # pseudo labels come from the SAME fold's model family, i.e. a model that
        # never saw this validation fold's labels -> no leakage into the val fold
        pt = np.load(OUT / f"{pseudo_from}_p{fold}_test.npy")
        conf = pt.max(1)
        lab = pt.argmax(1) + 1
        keep = conf >= pseudo_conf
        print(f"[{tag}] fold{fold} pseudo rows={int(keep.sum())} "
              f"dist={np.bincount(lab[keep], minlength=3).tolist()}", flush=True)
        csel = c.loc[keep]
        if model == "lgbm":
            a = pd.concat([a, csel], ignore_index=True)
            ya = np.concatenate([ya, lab[keep] - 1])
        else:
            a = pd.concat([a, csel], ignore_index=True)
            ya = np.concatenate([ya, lab[keep] - 1])
    # class-1 (grade 1) emphasis: one scalar applied to grade-1 training rows
    w_tr = None
    if class1_weight != 1.0:
        w_tr = np.where(np.asarray(ya) == 0, float(class1_weight), 1.0)
    if model == "lgbm":
        import lightgbm as lgb
        m = _lgb_model(preset, seed, rounds, max_bin)
        m.fit(a[cols], ya, sample_weight=w_tr, eval_set=[(b[cols], y[iva] - 1)],
              eval_metric="multi_logloss",
              callbacks=[lgb.early_stopping(early, verbose=False),
                         lgb.log_evaluation(1000)],
              feature_name=cols, categorical_feature=[])
        pv, pt = m.predict_proba(b[cols]), m.predict_proba(c[cols])
        bi = int(m.best_iteration_ or 0)
    elif model == "xgb":
        import xgboost as xgb
        p = _xgb_model(preset, seed)
        dtr = xgb.DMatrix(a[cols], label=ya, weight=w_tr)
        dva = xgb.DMatrix(b[cols], label=y[iva] - 1)
        dte = xgb.DMatrix(c[cols])
        gm = xgb.train(p, dtr, num_boost_round=rounds, evals=[(dva, "va")],
                       early_stopping_rounds=early, verbose_eval=1000)
        pv = gm.predict(dva, iteration_range=(0, gm.best_iteration + 1))
        pt = gm.predict(dte, iteration_range=(0, gm.best_iteration + 1))
        bi = int(gm.best_iteration)
    else:  # catboost: native categorical features -> ordered in-fold target stats
        cat_names = [n for n in CAT_FEATURE_NAMES if n in cols]

        def _prep(df):
            d = df[cols].copy()
            for n in cat_names:
                d[n] = d[n].to_numpy().astype(np.int64)
            return d

        m = _cat_model(preset, seed, rounds)
        m.fit(_prep(a), ya, sample_weight=w_tr, cat_features=cat_names,
              eval_set=(_prep(b), y[iva] - 1), early_stopping_rounds=early)
        pv = m.predict_proba(_prep(b))
        pt = m.predict_proba(_prep(c))
        bi = int(m.best_iteration_ or 0)
    np.save(OUT / f"{tag}_p{fold}_oof.npy", np.asarray(pv, dtype=np.float32))
    np.save(OUT / f"{tag}_p{fold}_idx.npy", iva)
    np.save(OUT / f"{tag}_p{fold}_test.npy", np.asarray(pt, dtype=np.float32))
    s = f1_score(y[iva], np.asarray(pv).argmax(1) + 1, average="micro")
    meta = dict(tag=tag, fold=fold, f1=float(s), best_iter=bi, n_feat=len(cols),
                feat=feat, pseudo=pseudo_from, conf=pseudo_conf,
                class1_weight=class1_weight, fold_seed=fold_seed,
                elapsed=round(time.time() - t0, 1))
    (OUT / f"{tag}_p{fold}_meta.json").write_text(json.dumps(meta))
    print(f"[{tag}] fold {fold}: f1={s:.5f} best_iter={bi} n_feat={len(cols)} "
          f"elapsed={meta['elapsed']}s", flush=True)


def assemble(tag, model="lgbm", preset="ctx", seed=42, use_te=True, feat="v3"):
    tr = pd.read_csv(DATA / "train_labels.csv")
    tv = pd.read_csv(DATA / "train_values.csv")
    y = tr.damage_grade.values
    n = len(y)
    X, ntr, feat_cols, bid_tr, bid_te = load_feature_cache(feat)
    oof = np.zeros((n, 3), dtype=np.float64)
    test = np.zeros((len(X) - ntr, 3), dtype=np.float64)
    scores, iters = [], []
    for k in range(NFOLD):
        pv = np.load(OUT / f"{tag}_p{k}_oof.npy")
        idx = np.load(OUT / f"{tag}_p{k}_idx.npy")
        oof[idx] = pv
        test += np.load(OUT / f"{tag}_p{k}_test.npy") / NFOLD
        mm = json.loads((OUT / f"{tag}_p{k}_meta.json").read_text())
        scores.append(mm["f1"]); iters.append(mm["best_iter"])
    assert (oof.sum(1) > 0).all(), "missing folds"
    cv = f1_score(y, oof.argmax(1) + 1, average="micro")
    print(f"[{tag}] CV micro-F1 = {cv:.5f} folds={['%.5f' % s for s in scores]}", flush=True)
    np.save(OUT / f"{tag}_oof_probs.npy", oof)
    np.save(OUT / f"{tag}_test_probs.npy", test)
    pd.DataFrame({"building_id": bid_tr, "damage_grade": oof.argmax(1) + 1}) \
        .to_csv(OUT / f"{tag}_oof.csv", index=False)
    meta = dict(tag=tag, model=model, preset=preset, seed=seed, fold_seed=FOLD_SEED,
                feat=feat, use_te=use_te, cv_f1=float(cv), fold_f1=scores,
                best_iters=iters, n_features=len(feat_cols))
    (OUT / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    t = sub.add_parser("train")
    t.add_argument("--tag", required=True)
    t.add_argument("--preset", default="ctx")
    t.add_argument("--model", default="lgbm", choices=["lgbm", "xgb", "cat"])
    t.add_argument("--fold", type=int, nargs="+", required=True)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--no-te", action="store_true")
    t.add_argument("--rounds", type=int, default=6000)
    t.add_argument("--early", type=int, default=200)
    t.add_argument("--smoothing", type=float, default=20.0)
    t.add_argument("--pseudo-from", default=None)
    t.add_argument("--pseudo-conf", type=float, default=0.9)
    t.add_argument("--feat", default="v3", choices=["v2", "v3", "ctxonly"])
    t.add_argument("--max-bin", type=int, default=255)
    t.add_argument("--class1-weight", type=float, default=1.0,
                   help="sample weight applied to grade-1 training rows (in-fold)")
    t.add_argument("--fold-seed", type=int, default=FOLD_SEED,
                   help="StratifiedKFold random_state (round-9 fold-seed bagging)")
    a = sub.add_parser("assemble")
    a.add_argument("--tag", required=True)
    a.add_argument("--preset", default="ctx")
    a.add_argument("--model", default="lgbm")
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--no-te", action="store_true")
    a.add_argument("--feat", default="v3", choices=["v2", "v3", "ctxonly"])
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.cmd == "build":
        build_feature_cache()
    elif args.cmd == "train":
        for f in args.fold:
            run_fold(args.tag, args.preset, args.model, f, not args.no_te, args.seed,
                     args.rounds, args.early, args.smoothing,
                     pseudo_from=args.pseudo_from, pseudo_conf=args.pseudo_conf,
                     feat=args.feat, max_bin=args.max_bin,
                     class1_weight=args.class1_weight, fold_seed=args.fold_seed)
    else:
        assemble(args.tag, args.model, args.preset, args.seed, not args.no_te, args.feat)


if __name__ == "__main__":
    main()
