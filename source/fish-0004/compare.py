"""CatBoost / XGBoost comparison on the same StratifiedKFold(5, shuffle, seed=42)
splits as train.py, so OOF probabilities can be blended.

Usage: python3 compare.py --model catboost|xbg [--seed 42]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from train import (CAT_COLS, GEO_COLS, OUT, basic_features, load_data,
                   target_encode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["catboost", "xbg"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=5000)
    ap.add_argument("--early", type=int, default=150)
    args = ap.parse_args()
    tag = f"{args.model}_s{args.seed}"
    OUT.mkdir(exist_ok=True)
    t0 = time.time()

    tr, te = load_data()
    y = tr.damage_grade.values
    ntr = len(tr)
    full = pd.concat([tr.drop(columns="damage_grade"), te], ignore_index=True)
    X = basic_features(full)
    feat_cols = [c for c in X.columns if c != "building_id"]
    Xtr, Xte = X.iloc[:ntr].reset_index(drop=True), X.iloc[ntr:].reset_index(drop=True)
    te_cols = GEO_COLS + ["geo_1_2", "geo_2_3"]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    oof = np.zeros((ntr, 3))
    test_pred = np.zeros((len(te), 3))
    fold_scores, best_iters = [], []

    for fold, (itr, iva) in enumerate(skf.split(Xtr, y)):
        Xf_tr = Xtr.iloc[itr].copy()
        Xf_va = Xtr.iloc[iva].copy()
        Xf_te = Xte.copy()
        Xf_tr, Xf_va, Xf_te = target_encode(Xf_tr, Xf_va, Xf_te, y[itr], te_cols)
        cols = feat_cols + [c + s for c in te_cols for s in ("_te", "_te3")]
        ytr, yva = y[itr] - 1, y[iva] - 1

        if args.model == "catboost":
            from catboost import CatBoostClassifier, Pool
            # raw categoricals for CatBoost (string cols kept from original data)
            for c in CAT_COLS:
                Xf_tr[c] = full.iloc[itr][c].values
                Xf_va[c] = full.iloc[iva][c].values
                Xf_te[c] = full.iloc[ntr:][c].values
            cat_idx = [cols.index(c) for c in CAT_COLS]
            ptr = Pool(Xf_tr[cols], ytr, cat_features=cat_idx)
            pva = Pool(Xf_va[cols], yva, cat_features=cat_idx)
            model = CatBoostClassifier(
                iterations=args.rounds, learning_rate=0.05, depth=8,
                l2_leaf_reg=3.0, loss_function="MultiClass", random_seed=args.seed,
                early_stopping_rounds=args.early, thread_count=24, verbose=500,
                allow_writing_files=False,
            )
            model.fit(ptr, eval_set=pva)
            pv = model.predict_proba(Xf_va[cols])
            pt = model.predict_proba(Xf_te[cols])
            bi = model.get_best_iteration()
        else:
            import xgboost as xgb
            dtr = xgb.DMatrix(Xf_tr[cols], label=ytr)
            dva = xgb.DMatrix(Xf_va[cols], label=yva)
            dte = xgb.DMatrix(Xf_te[cols])
            params = dict(
                objective="multi:softprob", num_class=3, eta=0.05, max_depth=10,
                min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=2.0, tree_method="hist", nthread=24, seed=args.seed,
                eval_metric="mlogloss",
            )
            model = xgb.train(params, dtr, num_boost_round=args.rounds,
                              evals=[(dva, "va")], early_stopping_rounds=args.early,
                              verbose_eval=500)
            pv = model.predict(dva, iteration_range=(0, model.best_iteration + 1))
            pt = model.predict(dte, iteration_range=(0, model.best_iteration + 1))
            bi = model.best_iteration

        oof[iva] = pv
        test_pred += pt / 5
        s = f1_score(y[iva], pv.argmax(axis=1) + 1, average="micro")
        fold_scores.append(s)
        best_iters.append(int(bi))
        print(f"[{tag}] fold {fold}: f1={s:.5f} best_iter={bi} "
              f"elapsed={time.time()-t0:.0f}s", flush=True)

    cv = f1_score(y, oof.argmax(axis=1) + 1, average="micro")
    print(f"[{tag}] CV micro-F1 = {cv:.5f}", flush=True)
    pd.DataFrame({"building_id": tr.building_id.values,
                  "damage_grade": oof.argmax(axis=1) + 1}).to_csv(OUT / f"{tag}_oof.csv", index=False)
    sub = pd.DataFrame({"building_id": te.building_id.values,
                        "damage_grade": test_pred.argmax(axis=1) + 1})
    fmt = pd.read_csv(Path("data/submission_format.csv"))
    sub = fmt[["building_id"]].merge(sub, on="building_id", validate="1:1")
    sub.to_csv(OUT / f"{tag}_submission.csv", index=False)
    np.save(OUT / f"{tag}_oof_probs.npy", oof)
    np.save(OUT / f"{tag}_test_probs.npy", test_pred)
    meta = dict(tag=tag, cv_f1=float(cv), fold_f1=[float(s) for s in fold_scores],
                best_iters=best_iters, elapsed_s=round(time.time() - t0, 1))
    (OUT / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()