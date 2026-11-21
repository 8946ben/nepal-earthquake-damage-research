"""Round-2 trainer: richer features + in-fold target encoding, three libraries.

All models share StratifiedKFold(5, shuffle=True, random_state=--fold-seed)
so OOF probabilities are blendable/stackable.

Usage:
  python3 train2.py --model lgbm --folds 2 --tag test_lgbm   # quick check
  python3 train2.py --model lgbm --tag lgbm_v2               # full 5-fold
  python3 train2.py --model xgb  --tag xgb_v2
  python3 train2.py --model cat  --tag cat_v2
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from train import (DATA, OUT, CAT_COLS, GEO_COLS, SUPER_COLS, SECOND_COLS,
                   load_data, basic_features, _keys, target_encode)

# categorical interaction pairs (label-independent)
INTER_PAIRS = [
    ("foundation_type", "roof_type"),
    ("foundation_type", "ground_floor_type"),
    ("roof_type", "other_floor_type"),
    ("foundation_type", "plan_configuration"),
    ("land_surface_condition", "foundation_type"),
    ("position", "plan_configuration"),
]
TE_COLS = GEO_COLS + ["geo_1_2", "geo_2_3", "geo_1_2_3",
                      "foundation_type", "roof_type"]


def _keys2(df, c):
    if c == "geo_1_2_3":
        return (df.geo_level_1_id.astype(str) + "_" + df.geo_level_2_id.astype(str)
                + "_" + df.geo_level_3_id.astype(str))
    return _keys(df, c)


def _oof_encode(ktr, target, p0, smoothing, seed):
    """5-fold out-of-fold smoothed mean encoding inside the training fold."""
    enc = np.empty(len(ktr), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    strat = np.round(target * 10).astype(int) if target.max() <= 1 else target.astype(int)
    for ii, io in skf.split(np.zeros(len(ktr)), strat):
        g = pd.DataFrame({"k": ktr.values[ii], "y": target[ii]}).groupby("k")["y"].agg(["sum", "count"])
        full_enc = (g["sum"] + p0 * smoothing) / (g["count"] + smoothing)
        enc[io] = pd.Series(ktr.values[io]).map(full_enc).fillna(p0).values
    return enc


def target_encode2(tr_X, va_X, te_X, y_tr, cols, smoothing=20.0, seed=42):
    prior = float(np.mean(y_tr))
    prior3 = float(np.mean(y_tr == 3))
    for c in cols:
        ktr, kva, kte = _keys2(tr_X, c), _keys2(va_X, c), _keys2(te_X, c)
        for target, p0, suffix in ((y_tr, prior, "_te"),
                                   ((y_tr == 3).astype(float), prior3, "_te3")):
            g = pd.DataFrame({"k": ktr.values, "y": target}).groupby("k")["y"].agg(["sum", "count"])
            full_enc = (g["sum"] + p0 * smoothing) / (g["count"] + smoothing)
            # inner-OOF encoding: LOO values act as label fingerprints that a
            # strong GBDT memorizes, so every training row is encoded by a
            # model of its group that never saw its own label
            tr_enc = _oof_encode(ktr, target, p0, smoothing, seed)
            name = c + suffix
            tr_X[name] = tr_enc.astype(np.float32)
            va_X[name] = kva.map(full_enc).fillna(p0).astype(np.float32)
            te_X[name] = kte.map(full_enc).fillna(p0).astype(np.float32)
    return tr_X, va_X, te_X


def extra_features(X):
    """Label-independent interactions on top of basic_features output."""
    for a, b in INTER_PAIRS:
        X[a + "_x_" + b] = (X[a].astype(np.int32) * 100 + X[b].astype(np.int32))
    X["area_div_height"] = X.area_percentage / X.height_percentage.clip(lower=1)
    X["families_per_floor"] = X.count_families / X.count_floors_pre_eq
    X["age_x_area"] = X.age * X.area_percentage
    X["age_x_n_super"] = X.age * X.n_superstructure
    X["height_x_floors"] = X.height_percentage * X.count_floors_pre_eq
    X["stone_mud_flag"] = ((X.has_superstructure_mud_mortar_stone == 1)
                           & (X.has_superstructure_cement_mortar_stone == 0)).astype(np.int32)
    X["rc_any"] = ((X.has_superstructure_rc_non_engineered == 1)
                   | (X.has_superstructure_rc_engineered == 1)).astype(np.int32)
    return X


def build_frames():
    tr, te = load_data()
    y = tr.damage_grade.values
    ntr = len(tr)
    full = pd.concat([tr.drop(columns="damage_grade"), te], ignore_index=True)
    X = extra_features(basic_features(full))
    Xtr = X.iloc[:ntr].reset_index(drop=True)
    Xte = X.iloc[ntr:].reset_index(drop=True)
    feat_cols = [c for c in X.columns if c != "building_id"]
    return tr, te, y, Xtr, Xte, feat_cols


def train_lgbm(Xtr, Xte, y, feat_cols, seed, folds, rounds, early, itr_list, smoothing=20.0, use_te=True, lr=0.04):
    import lightgbm as lgb
    params = dict(
        objective="multiclass", num_class=3, metric="multi_logloss",
        learning_rate=lr, num_leaves=127, max_depth=-1,
        min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8,
        bagging_freq=1, lambda_l2=5.0, num_threads=24, verbosity=-1, seed=seed,
    )
    te_cols = TE_COLS
    oof = np.zeros((len(y), 3))
    test_pred = np.zeros((len(Xte), 3))
    scores, iters = [], []
    for fold, (itr, iva) in itr_list:
        a, b, c = Xtr.iloc[itr].copy(), Xtr.iloc[iva].copy(), Xte.copy()
        if use_te:
            a, b, c = target_encode2(a, b, c, y[itr], te_cols, smoothing=smoothing, seed=seed)
            cols = feat_cols + [k + s for k in te_cols for s in ("_te", "_te3")]
        else:
            cols = feat_cols
        dtr = lgb.Dataset(a[cols], label=y[itr] - 1)
        dva = lgb.Dataset(b[cols], label=y[iva] - 1, reference=dtr)
        m = lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(early, verbose=False),
                                 lgb.log_evaluation(500)])
        oof[iva] = m.predict(b[cols], num_iteration=m.best_iteration)
        test_pred += m.predict(c[cols], num_iteration=m.best_iteration) / folds
        s = f1_score(y[iva], oof[iva].argmax(1) + 1, average="micro")
        scores.append(s); iters.append(m.best_iteration)
        m.save_model(str(OUT / f"TMP_fold{fold}.txt"))
        yield fold, s, m.best_iteration
    yield oof, test_pred, scores, iters


def train_xgb(Xtr, Xte, y, feat_cols, seed, folds, rounds, early, itr_list, smoothing=20.0, use_te=True):
    import xgboost as xgb
    params = dict(
        objective="multi:softprob", num_class=3, eval_metric="mlogloss",
        tree_method="hist", learning_rate=0.05, max_depth=8,
        min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
        reg_lambda=5.0, nthread=24, seed=seed,
    )
    te_cols = TE_COLS
    oof = np.zeros((len(y), 3))
    test_pred = np.zeros((len(Xte), 3))
    scores, iters = [], []
    for fold, (itr, iva) in itr_list:
        a, b, c = Xtr.iloc[itr].copy(), Xtr.iloc[iva].copy(), Xte.copy()
        if use_te:
            a, b, c = target_encode2(a, b, c, y[itr], te_cols, smoothing=smoothing, seed=seed)
            cols = feat_cols + [k + s for k in te_cols for s in ("_te", "_te3")]
        else:
            cols = feat_cols
        dtr = xgb.DMatrix(a[cols], label=y[itr] - 1)
        dva = xgb.DMatrix(b[cols], label=y[iva] - 1)
        dte = xgb.DMatrix(c[cols])
        m = xgb.train(params, dtr, num_boost_round=rounds,
                      evals=[(dva, "va")], early_stopping_rounds=early,
                      verbose_eval=500)
        oof[iva] = m.predict(dva, iteration_range=(0, m.best_iteration + 1))
        test_pred += m.predict(dte, iteration_range=(0, m.best_iteration + 1)) / folds
        s = f1_score(y[iva], oof[iva].argmax(1) + 1, average="micro")
        scores.append(s); iters.append(int(m.best_iteration))
        m.save_model(str(OUT / f"TMP_fold{fold}.json"))
        yield fold, s, int(m.best_iteration)
    yield oof, test_pred, scores, iters


def train_cat(Xtr, Xte, y, feat_cols, seed, folds, rounds, early, itr_list):
    from catboost import CatBoostClassifier, Pool
    cat_idx = [feat_cols.index(c) for c in CAT_COLS + [a + "_x_" + b for a, b in INTER_PAIRS]]
    # native categorical handling: pass raw string codes as int categories
    oof = np.zeros((len(y), 3))
    test_pred = np.zeros((len(Xte), 3))
    scores, iters = [], []
    for fold, (itr, iva) in itr_list:
        a, b, c = Xtr.iloc[itr], Xtr.iloc[iva], Xte
        ptr = Pool(a[feat_cols], label=y[itr] - 1, cat_features=cat_idx)
        pva = Pool(b[feat_cols], label=y[iva] - 1, cat_features=cat_idx)
        m = CatBoostClassifier(
            loss_function="MultiClass", eval_metric="MultiClass",
            iterations=rounds, learning_rate=0.08, depth=8,
            l2_leaf_reg=5.0, random_seed=seed, thread_count=24,
            early_stopping_rounds=early, verbose=500,
            allow_writing_files=False,
        )
        m.fit(ptr, eval_set=pva, use_best_model=True)
        oof[iva] = m.predict_proba(b[feat_cols])
        test_pred += m.predict_proba(c[feat_cols]) / folds
        s = f1_score(y[iva], oof[iva].argmax(1) + 1, average="micro")
        scores.append(s); iters.append(int(m.get_best_iteration()))
        m.save_model(str(OUT / f"TMP_fold{fold}.cbm"))
        yield fold, s, int(m.get_best_iteration())
    yield oof, test_pred, scores, iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lgbm", "xgb", "cat"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fold-seed", type=int, default=42)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=5000)
    ap.add_argument("--early", type=int, default=200)
    ap.add_argument("--smoothing", type=float, default=20.0)
    ap.add_argument("--no-te", action="store_true")
    ap.add_argument("--lr", type=float, default=0.04)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    tr, te, y, Xtr, Xte, feat_cols = build_frames()
    print(f"[{args.tag}] model={args.model} features={len(feat_cols)} "
          f"(+{2*len(TE_COLS)} TE for lgbm/xgb)", flush=True)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.fold_seed)
    itr_list = list(enumerate(skf.split(Xtr, y)))
    fn = {"lgbm": train_lgbm, "xgb": train_xgb, "cat": train_cat}[args.model]
    kw = {} if args.model == "cat" else dict(smoothing=args.smoothing, use_te=not args.no_te)
    if args.model == "lgbm":
        kw["lr"] = args.lr
    gen = fn(Xtr, Xte, y, feat_cols, args.seed, args.folds, args.rounds, args.early, itr_list, **kw)
    for item in gen:
        if len(item) == 3:
            fold, s, bi = item
            print(f"[{args.tag}] fold {fold}: f1={s:.5f} best_iter={bi} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
        else:
            oof, test_pred, scores, iters = item
    # rename temp fold models to final tag
    ext = {"lgbm": "txt", "xgb": "json", "cat": "cbm"}[args.model]
    for fold in range(args.folds):
        p = OUT / f"TMP_fold{fold}.{ext}"
        if p.exists():
            p.rename(OUT / f"{args.tag}_fold{fold}.{ext}")
    cv = f1_score(y, oof.argmax(1) + 1, average="micro")
    print(f"[{args.tag}] CV micro-F1 = {cv:.5f} folds={['%.5f'%s for s in scores]}", flush=True)
    pd.DataFrame({"building_id": tr.building_id.values,
                  "damage_grade": oof.argmax(1) + 1}).to_csv(OUT / f"{args.tag}_oof.csv", index=False)
    np.save(OUT / f"{args.tag}_oof_probs.npy", oof)
    np.save(OUT / f"{args.tag}_test_probs.npy", test_pred)
    meta = dict(tag=args.tag, model=args.model, seed=args.seed, fold_seed=args.fold_seed,
                cv_f1=float(cv), fold_f1=[float(s) for s in scores], best_iters=iters,
                elapsed_s=round(time.time() - t0, 1))
    (OUT / f"{args.tag}_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()