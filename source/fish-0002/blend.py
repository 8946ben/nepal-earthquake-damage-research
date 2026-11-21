#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Blend base-model OOF/test probability matrices and write final deliverables.

Base OOF probabilities are honest 5-fold predictions on the identical
StratifiedKFold(5, shuffle=True, random_state=42) split. Blending weights are
fit on OOF with a small convex optimization (only k weights for k models),
which does not leak any label into a base model's own OOF prediction.

Usage:
    python3 blend.py --tags lgbm_v2 lgbm_allfull [xgb ...]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

from train import load_data, OUT, FG, RUNS, OUTER_SPLITS


def load_proba(tag, kind):
    p = os.path.join(RUNS, f"{kind}_proba_{tag}.npy")
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    return np.load(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None,
                    help="explicit weights (else optimized on OOF logloss)")
    ap.add_argument("--offsets", nargs=3, type=float, default=None,
                    help="additive offsets to class log-probabilities [c1,c2,c3]")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    df, y, test_v, fmt = load_data()
    oofs = [load_proba(t, "oof") for t in args.tags]
    tests = [load_proba(t, "test") for t in args.tags]
    for p in oofs + tests:
        assert p.shape == (len(y), 3) or p.shape == (len(test_v), 3), p.shape

    k = len(oofs)
    if args.weights and len(args.weights) == k:
        w = np.array(args.weights, dtype=float)
    elif k == 1:
        w = np.array([1.0])
    else:
        # optimize convex weights on OOF logloss (labels used only for weights)
        def loss(z):
            ww = np.exp(z - z.max()); ww = ww / ww.sum()
            bp = sum(wi * p for wi, p in zip(ww, oofs))
            bp = np.clip(bp, 1e-9, 1)
            yl = y - 1
            return -np.log(bp[np.arange(len(y)), yl]).mean()
        best = None
        for seed in range(4):
            z0 = np.random.default_rng(seed).normal(0, 0.5, k)
            r = minimize(loss, z0, method="Nelder-Mead",
                         options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-6})
            if best is None or r.fun < best.fun:
                best = r
        w = np.exp(best.x - best.x.max()); w = w / w.sum()

    w = w / w.sum()  # probabilities must stay in [0, 1] for log/exp calibration
    print("tags:", args.tags)
    print("weights:", dict(zip(args.tags, np.round(w, 4))))

    blend_oof = sum(wi * p for wi, p in zip(w, oofs))
    blend_test = sum(wi * p for wi, p in zip(w, tests))
    if args.offsets:
        off = np.asarray(args.offsets, dtype=float)
        blend_oof = np.log(np.clip(blend_oof, 1e-9, 1)) + off
        blend_test = np.log(np.clip(blend_test, 1e-9, 1)) + off
        blend_oof = np.exp(blend_oof - blend_oof.max(1, keepdims=True))
        blend_test = np.exp(blend_test - blend_test.max(1, keepdims=True))
    pred = blend_oof.argmax(axis=1) + 1
    test_pred = blend_test.argmax(axis=1) + 1

    cv_f1 = f1_score(y, pred, average="micro")
    cv_acc = accuracy_score(y, pred)
    pc = f1_score(y, pred, average=None, labels=[1, 2, 3])
    print(f"\nBLEND OOF micro-F1 = {cv_f1:.6f} (accuracy={cv_acc:.6f})")
    print("per-class F1:", dict(zip([1, 2, 3], np.round(pc, 4))))
    print("confusion:\n", confusion_matrix(y, pred, labels=[1, 2, 3]))
    print("test dist:", dict(zip([1, 2, 3], np.bincount(test_pred, minlength=4)[1:])))

    # also report each individual model F1 for comparison
    for t, p in zip(args.tags, oofs):
        print(f"  individual {t}: {f1_score(y, p.argmax(axis=1)+1, average='micro'):.6f}")

    if args.no_write:
        return

    pd.DataFrame({"building_id": df["building_id"].values,
                  "damage_grade": pred.astype(int)}).to_csv(
        os.path.join(OUT, "oof_predictions.csv"), index=False)
    sub = fmt[["building_id"]].merge(
        pd.DataFrame({"building_id": test_v["building_id"].values,
                      "damage_grade": test_pred.astype(int)}),
        on="building_id", how="left", validate="one_to_one")
    sub["damage_grade"] = sub["damage_grade"].astype(int)
    sub.to_csv(os.path.join(OUT, "submission.csv"), index=False)

    metrics = {
        "cv_f1": round(float(cv_f1), 6),
        "cv_accuracy": round(float(cv_acc), 6),
        "per_class_f1": {str(k): round(float(v), 6) for k, v in zip([1, 2, 3], pc)},
        "model": "ensemble of " + " + ".join(args.tags),
        "blend_weights": {t: round(float(wi), 4) for t, wi in zip(args.tags, w)},
    }
    with open(os.path.join(FG, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print("wrote submission.csv, oof_predictions.csv, .fishgroup/metrics.json")


if __name__ == "__main__":
    main()
