#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V3 门槛探针：现有 260 列 cache + ExtraTrees 二分类（1 vs {2,3}）。

目的：
  1) 计算 s=P(y=1|x) 的 OOF AUC 与融合 p1 的相关系数；
  2) 门槛：AUC >= 0.952 且 corr <= 0.98 才进入 V1/V2；
  3) 无论是否过门槛，都顺带评估 3 类化后作为第 7 成员的增益、加权插入、门控覆盖。

运行（容器内）：
  cd /workspace && python3 v3_probe.py
输出：
  v3_probe/probe.json
  v3_probe/s_oof.npy, s_test.npy
  v3_probe/s_val_f{f}.npy, s_test_f{f}.npy
"""
import os
import json
import time
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score

BASE = "/workspace"
CD = os.path.join(BASE, "cache_r6")
IN = os.path.join(BASE, "r5", "in")
OUT = os.path.join(BASE, "v3_probe")
os.makedirs(OUT, exist_ok=True)

CORE = ["f1__hill9", "f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__r7"]
N_FOLDS = 5


def norm(a):
    a = np.nan_to_num(a.astype(np.float64))
    a = np.clip(a, 0.0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return a / s


def to_num(df):
    d = df.copy()
    for c in d.select_dtypes(include=["category"]).columns:
        d[c] = d[c].cat.codes
    return d.astype(np.float32)


def f1_micro(y, pred):
    return float((y == pred).mean())


def main():
    t0 = time.time()
    with open(os.path.join(BASE, "data", "train_labels.csv")) as f:
        y_all = pd.read_csv(f)["damage_grade"].values.astype(int) - 1
    n = len(y_all)
    with open(os.path.join(BASE, "data", "test_values.csv")) as f:
        n_test = len(pd.read_csv(f))

    s_oof = np.full(n, np.nan)
    s_test_acc = np.zeros(n_test)
    fold_val = []
    fold_rows = []

    for f in range(N_FOLDS):
        tf = time.time()
        with open(os.path.join(CD, "fold%d.pkl" % f), "rb") as fh:
            obj = pickle.load(fh)
        X_tr, X_va, X_te = to_num(obj["X_tr"]), to_num(obj["X_va"]), to_num(obj["X_te"])
        y_tr, y_va, val_idx = obj["y_tr"], obj["y_va"], obj["val_idx"]
        z_tr = (y_tr == 0).astype(int)

        clf = ExtraTreesClassifier(
            n_estimators=300, max_features="sqrt", min_samples_leaf=5,
            class_weight="balanced_subsample", n_jobs=48,
            random_state=4200 + f, bootstrap=False,
        )
        clf.fit(X_tr, z_tr)
        sv = clf.predict_proba(X_va)[:, 1]
        st = clf.predict_proba(X_te)[:, 1]
        s_oof[val_idx] = sv
        s_test_acc += st / N_FOLDS
        fold_val.append(np.asarray(val_idx))
        np.save(os.path.join(OUT, "s_val_f%d.npy" % f), sv.astype(np.float32))
        np.save(os.path.join(OUT, "s_test_f%d.npy" % f), st.astype(np.float32))
        auc = roc_auc_score((y_va == 0).astype(int), sv)
        fold_rows.append({"fold": f, "auc_c1": float(auc), "sec": round(time.time() - tf, 1)})
        print("[fold %d] AUC=%.5f  %.1fs" % (f, auc, time.time() - tf), flush=True)

    assert not np.isnan(s_oof).any()
    np.save(os.path.join(OUT, "s_oof.npy"), s_oof.astype(np.float32))
    np.save(os.path.join(OUT, "s_test.npy"), s_test_acc.astype(np.float32))

    # ---- 核心融合概率 ----
    O = np.stack([norm(np.load(os.path.join(IN, k + "__oof.npy"))) for k in CORE])
    T = np.stack([norm(np.load(os.path.join(IN, k + "__test.npy"))) for k in CORE])
    P, Pt = O.mean(0), T.mean(0)
    base_pred, base_test = P.argmax(1), Pt.argmax(1)
    base_acc = f1_micro(y_all, base_pred)

    auc_all = roc_auc_score((y_all == 0).astype(int), s_oof)
    corr = float(np.corrcoef(s_oof, P[:, 0])[0, 1])
    gate = {"auc": float(auc_all), "corr": corr,
            "auc_pass": bool(auc_all >= 0.952), "corr_pass": bool(corr <= 0.98)}
    gate["pass"] = bool(gate["auc_pass"] and gate["corr_pass"])
    print("\nOOF AUC=%.5f  corr(s, blend p1)=%.4f  gate=%s" % (auc_all, corr, gate["pass"]))

    # ---- 3 类化：保留融合的 2/3 条件比例 ----
    s = np.clip(s_oof, 1e-6, 1 - 1e-6)
    stt = np.clip(s_test_acc, 1e-6, 1 - 1e-6)
    m23 = np.clip(P[:, 1] + P[:, 2], 1e-9, None)
    r = P[:, 2] / m23
    spec = np.stack([s, (1 - s) * (1 - r), (1 - s) * r], 1)
    m23t = np.clip(Pt[:, 1] + Pt[:, 2], 1e-9, None)
    rt = Pt[:, 2] / m23t
    spec_t = np.stack([stt, (1 - stt) * (1 - rt), (1 - stt) * rt], 1)

    res = {"gate": gate, "single_auc": float(auc_all), "corr": corr,
           "base_acc": base_acc, "fold_et": fold_rows,
           "spec_single_acc": f1_micro(y_all, spec.argmax(1)),
           "spec_corr": [float(np.corrcoef(spec[:, k], P[:, k])[0, 1]) for k in range(3)]}

    # 方式 A：第 7 成员等权
    p7 = (P * 6 + spec) / 7
    res["add7"] = {"acc": f1_micro(y_all, p7.argmax(1)),
                   "delta": f1_micro(y_all, p7.argmax(1)) - base_acc}

    # 方式 B：加权插入，嵌套选 w
    ws = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    picks = []
    for f in range(N_FOLDS):
        va = fold_val[f]
        tr = np.setdiff1d(np.arange(n), va)
        best = (-1, None)
        for w in ws:
            pa = ((P[tr] * 6 + spec[tr] * w) / (6 + w)).argmax(1)
            a = f1_micro(y_all[tr], pa)
            if a > best[0]:
                best = (a, w)
        w = best[1]
        pa = ((P[va] * 6 + spec[va] * w) / (6 + w)).argmax(1)
        picks.append({"fold": f, "w": w, "acc": f1_micro(y_all[va], pa)})
    res["weighted_nested"] = {"acc": float(np.mean([p["acc"] for p in picks])), "picks": picks}
    res["weighted_nested"]["delta"] = res["weighted_nested"]["acc"] - base_acc

    # 方式 C：门控覆盖，嵌套选 tau
    taus = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.01]

    def gated(p, sv, tau):
        q = p.copy()
        mask = np.abs(sv - q[:, 0]) > tau
        q[mask, 0] = sv[mask]
        m = np.clip(q[:, 1] + q[:, 2], 1e-9, None)
        rr = q[:, 2] / m
        q[:, 1] = (1 - q[:, 0]) * (1 - rr)
        q[:, 2] = (1 - q[:, 0]) * rr
        return q.argmax(1)

    picks_t = []
    for f in range(N_FOLDS):
        va = fold_val[f]
        tr = np.setdiff1d(np.arange(n), va)
        best = (-1, None)
        for tau in taus:
            a = f1_micro(y_all[tr], gated(P[tr], s_oof[tr], tau))
            if a > best[0]:
                best = (a, tau)
        tau = best[1]
        picks_t.append({"fold": f, "tau": tau,
                        "acc": f1_micro(y_all[va], gated(P[va], s_oof[va], tau)),
                        "changed": int((gated(P[va], s_oof[va], tau) != base_pred[va]).sum())})
    res["gated_nested"] = {"acc": float(np.mean([p["acc"] for p in picks_t])), "picks": picks_t}
    res["gated_nested"]["delta"] = res["gated_nested"]["acc"] - base_acc
    # 全 OOF 最优 tau（仅参考）
    best_tau = max(taus, key=lambda t: f1_micro(y_all, gated(P, s_oof, t)))
    res["gated_full_best"] = {"tau": best_tau,
                              "acc": f1_micro(y_all, gated(P, s_oof, best_tau)),
                              "changed": int((gated(P, s_oof, best_tau) != base_pred).sum())}

    # 测试侧：门控改判行数
    res["test_changed_gate"] = {str(t): int((gated(Pt, stt, t) != base_test).sum()) for t in taus[:-1]}

    json.dump(res, open(os.path.join(OUT, "probe.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print("\nDONE %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
