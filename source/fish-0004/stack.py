"""Round-2 stacking: combine OOF/test probs of several base models.

Candidates compared on the SAME 5-fold OOF (fold seed 42):
  1. weighted probability blend (simplex grid search)
  2. multinomial LogisticRegression meta-learner, scored by nested 5-fold CV
  3. small LightGBM meta-learner, scored by nested 5-fold CV
Then class-multiplier threshold calibration on the winner.

Usage: python3 stack.py --tags lgbm_base lgbm_base_s123 lgbm_full lgbm_v2 xgb_v2
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train import DATA, OUT, load_data

FOLD_SEED = 42


def f1(y, p):
    # micro-F1 == accuracy for single-label multiclass; vectorized for speed
    return float((p.argmax(1) + 1 == y).mean())


def refine(y, oofs, w, best_s, passes=6, deltas=(-0.1, -0.05, -0.025, 0.025, 0.05, 0.1)):
    n = len(oofs)
    w = w.astype(np.float32).copy()
    best = (best_s, w)
    for _ in range(passes):
        improved = False
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                for d in deltas:
                    ww = w.copy()
                    ww[i] += d
                    ww[j] -= d
                    if np.any(ww < -1e-9):
                        continue
                    s = f1(y, np.tensordot(ww, oofs, axes=1))
                    if s > best[0] + 1e-6:
                        best, w, improved = (s, ww), ww, True
        if not improved:
            break
    return best


def blend_search(y, oofs, init_w=None):
    n = len(oofs)
    oofs = oofs.astype(np.float32)
    step = 10 if n <= 6 else 5  # coarse grid resolution (1/step)
    best = (-1.0, None)
    for w in itertools.product(range(step + 1), repeat=n):
        if sum(w) != step:
            continue
        w = np.array(w, dtype=np.float32) / step
        s = f1(y, np.tensordot(w, oofs, axes=1))
        if s > best[0]:
            best = (s, w)
    best = refine(y, oofs, best[1], best[0], passes=4)
    if init_w is not None:
        s = f1(y, np.tensordot(init_w.astype(np.float32), oofs, axes=1))
        cand = refine(y, oofs, init_w, s, passes=8)
        if cand[0] > best[0]:
            best = cand
    return best


def nested_meta(y, feat_oof, feat_test, make_model, name):
    """Honest meta OOF: inner 5-fold CV over the base-model OOF features."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=FOLD_SEED)
    meta_oof = np.zeros((len(y), 3))
    for itr, iva in skf.split(feat_oof, y):
        m = make_model()
        m.fit(feat_oof[itr], y[itr] - 1)
        meta_oof[iva] = m.predict_proba(feat_oof[iva])
    s = f1(y, meta_oof)
    m = make_model()
    m.fit(feat_oof, y - 1)
    meta_test = m.predict_proba(feat_test)
    print(f"[stack] meta={name} nested-OOF F1={s:.5f}", flush=True)
    return s, meta_oof, meta_test


def calibrate(y, p, steps=6):
    """Coordinate ascent on class multipliers (w3 fixed at 1)."""
    w = np.ones(3)
    best = f1(y, p * w)
    for _ in range(steps):
        improved = False
        for k in (0, 1):
            for mult in (0.85, 0.9, 0.95, 0.98, 1.02, 1.05, 1.1, 1.15, 1.2):
                ww = w.copy()
                ww[k] = mult
                s = f1(y, p * ww)
                if s > best + 1e-6:
                    best, w, improved = s, ww, True
        if not improved:
            break
    return best, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--skip-meta", action="store_true")
    ap.add_argument("--init-weights", default=None,
                    help="JSON dict tag->weight used as extra blend start point")
    args = ap.parse_args()
    tr, te = load_data()
    y = tr.damage_grade.values
    fold_seeds = set()
    for t in args.tags:
        meta = json.loads((OUT / f"{t}_meta.json").read_text())
        fold_seeds.add(meta.get("fold_seed", meta["seed"]))
    if fold_seeds != {FOLD_SEED}:
        raise SystemExit(f"fold seeds mismatch: {fold_seeds}")
    oofs = np.stack([np.load(OUT / f"{t}_oof_probs.npy") for t in args.tags])
    tests = np.stack([np.load(OUT / f"{t}_test_probs.npy") for t in args.tags])
    assert oofs.shape[1] == len(y) and np.all(oofs.sum(2) > 0.99)
    singles = {t: round(f1(y, o), 5) for t, o in zip(args.tags, oofs)}
    print("[stack] singles:", json.dumps(singles), flush=True)

    results = {}
    # 1. weighted blend
    init_w = None
    if args.init_weights:
        d = json.loads(args.init_weights)
        init_w = np.array([d.get(t, 0.0) for t in args.tags])
        init_w = init_w / init_w.sum()
    sb, wb = blend_search(y, oofs, init_w)
    bo = np.tensordot(wb, oofs, axes=1)
    bt = np.tensordot(wb, tests, axes=1)
    results["blend"] = (sb, bo, bt, {"weights": dict(zip(args.tags, wb.tolist()))})
    print(f"[stack] blend F1={sb:.5f} weights={dict(zip(args.tags, wb.tolist()))}", flush=True)

    # 2/3. meta-learners on concatenated probabilities
    feat_oof = oofs.transpose(1, 0, 2).reshape(len(y), -1)
    feat_test = tests.transpose(1, 0, 2).reshape(len(tests[0]), -1)
    for C in (() if args.skip_meta else (0.01, 0.1, 1.0, 10.0)):
        s, mo, mt = nested_meta(
            y, feat_oof, feat_test,
            lambda C=C: make_pipeline(StandardScaler(),
                                      LogisticRegression(C=C, max_iter=2000)),
            f"lr_C{C}")
        results[f"lr_C{C}"] = (s, mo, mt, {"C": C})
    import lightgbm as lgb

    def make_lgb_meta():
        return lgb.LGBMClassifier(
            objective="multiclass", num_class=3, n_estimators=250,
            learning_rate=0.05, num_leaves=15, min_child_samples=200,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, n_jobs=16, verbosity=-1, random_state=FOLD_SEED)

    if not args.skip_meta:
        s, mo, mt = nested_meta(y, feat_oof, feat_test, make_lgb_meta, "lgb_meta")
        results["lgb_meta"] = (s, mo, mt, {})

    name = max(results, key=lambda k: results[k][0])
    s, po, pt, extra = results[name]
    print(f"[stack] winner={name} F1={s:.5f}", flush=True)

    # threshold calibration
    sc, wc = calibrate(y, po)
    print(f"[stack] calibrated F1={sc:.5f} multipliers={wc.tolist()}", flush=True)
    if sc > s + 1e-5:
        po, pt, s = po * wc, pt * wc, sc
        extra["class_multipliers"] = wc.tolist()
    else:
        extra["class_multipliers"] = [1.0, 1.0, 1.0]

    oof_pred = po.argmax(1) + 1
    test_pred = pt.argmax(1) + 1
    pd.DataFrame({"building_id": tr.building_id.values, "damage_grade": oof_pred}) \
        .to_csv("oof_predictions.csv", index=False)
    fmt = pd.read_csv(DATA / "submission_format.csv")
    sub = pd.DataFrame({"building_id": te.building_id.values, "damage_grade": test_pred})
    sub = fmt[["building_id"]].merge(sub, on="building_id", validate="1:1")
    sub.to_csv("submission.csv", index=False)
    np.save(OUT / "final_oof_probs.npy", po)
    np.save(OUT / "final_test_probs.npy", pt)

    cm = confusion_matrix(y, oof_pred, labels=[1, 2, 3])
    per_class = f1_score(y, oof_pred, average=None, labels=[1, 2, 3])
    metrics = {
        "cv_f1": round(float(f1(y, po)), 5),
        "cv_scheme": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "method": name,
        "method_detail": extra,
        "candidate_cv_f1": {k: round(v[0], 5) for k, v in results.items()},
        "single_model_cv_f1": singles,
        "per_class_f1": {str(k): round(float(v), 5) for k, v in zip([1, 2, 3], per_class)},
        "confusion_matrix": cm.tolist(),
    }
    Path(".fishgroup").mkdir(exist_ok=True)
    Path(".fishgroup/metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()