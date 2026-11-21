#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quick experiments on top of base OOF probability matrices (no refit of base
models). Reports OOF micro-F1 for: fixed blend, class-log-offset calibration,
and cross-fitted logistic-regression meta learner."""
import os
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from train import load_data, RUNS, OUTER_SEED

def load(tag, kind):
    return np.load(os.path.join(RUNS, f"{kind}_proba_{tag}.npy"))

def main():
    import sys
    tags = sys.argv[1:] if len(sys.argv) > 1 else ["lgbm_v2", "lgbm_allfull", "xgb_g7"]
    df, y, _, _ = load_data()
    oofs = [load(t, "oof") for t in tags]
    tests = [load(t, "test") for t in tags]
    P = sum(oofs) / len(oofs)
    print("equal-weight blend F1:", f1_score(y, P.argmax(1)+1, average="micro"))

    # --- class log-offset calibration on OOF ---
    def acc_from_offset(o):
        lp = np.log(np.clip(P, 1e-9, 1)) + o
        return f1_score(y, lp.argmax(1)+1, average="micro")
    best = (-1, None)
    for c in np.arange(-0.30, 0.31, 0.01):
        for d in np.arange(-0.30, 0.31, 0.01):
            a = acc_from_offset(np.array([0.0, c, d]))
            if a > best[0]: best = (a, (0.0, c, d))
    print("best class-offset F1: %.6f  offsets=%s" % (best[0], np.round(best[1], 3)))

    # softmax-weighted blend + offsets, optimized jointly by CMA-like random search
    # (12 params too many; do coordinate ascent on the 2 weights + 2 offsets)
    rng = np.random.default_rng(0)
    w = np.array([1/3]*3); o = np.array([0.0, 0.0, 0.0])
    def f1w(params):
        ww = np.exp(np.concatenate([[0], params[:2]])); ww /= ww.sum()
        oo = np.concatenate([[0], params[2:]])
        pp = sum(wi*p for wi,p in zip(ww, oofs))
        return f1_score(y, (np.log(np.clip(pp,1e-9,1))+oo).argmax(1)+1, average="micro")
    params = np.array([0.0,0.0,0.0,0.0])
    cur = f1w(params)
    for it in range(60):
        improved = False
        for i in range(4):
            for delta in (0.05, -0.05, 0.01, -0.01):
                q = params.copy(); q[i] += delta
                v = f1w(q)
                if v > cur + 1e-7:
                    params, cur = q, v; improved = True
        if not improved: break
    ww = np.exp(np.concatenate([[0], params[:2]])); ww/=ww.sum()
    print("joint (weights+offsets) F1: %.6f weights=%s offsets=%s" %
          (cur, np.round(ww,3), np.round(params[2:],3)))

    # --- cross-fitted logistic regression meta learner on concatenated probs ---
    Xmeta = np.concatenate(oofs, axis=1)
    Xtest = np.concatenate(tests, axis=1)
    oof_meta = np.zeros(len(y), dtype=int)
    skf = StratifiedKFold(5, shuffle=True, random_state=OUTER_SEED)
    for a,b in skf.split(Xmeta, y):
        m = LogisticRegression(max_iter=1000, C=1.0)
        m.fit(Xmeta[a], y[a])
        oof_meta[b] = m.predict(Xmeta[b])
    print("cross-fit logistic meta F1:", f1_score(y, oof_meta, average="micro"))

if __name__ == "__main__":
    main()
