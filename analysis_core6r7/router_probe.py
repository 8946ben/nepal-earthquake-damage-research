#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""路由/门控可行性探针（Mixture-of-Experts）。

问题：再训练一个模型 B，并用一个 router 按样本在 core6r7 与 B 之间选择，能否超过 0.75723？

分析：
  1) oracle 上限：core 错而 B 对的行数（完美路由能修好的上限）；
  2) 置信度路由：只按 core 置信度切换（基线）；
  3) 特征路由：LGB 用原始特征 + 双方概率/置信度/分歧训练“是否切换到 B”，嵌套阈值；
  4) 与"B 只在 core 正确行上训练"的退化版本对比（构造上 switch 集≈0）。

输出：out/router_probe.json
"""
import os
import json
import itertools

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.join(ROOT, "probs")
OUT = os.path.join(ROOT, "out")
DATA = os.path.join(os.path.dirname(ROOT), "nepal-earthquake-damage-agent-task", "data")
os.makedirs(OUT, exist_ok=True)

CORE = ["f1__hill9", "f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__r7"]


def norm(a):
    a = np.nan_to_num(a.astype(np.float64))
    a = np.clip(a, 0.0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return a / s


def load(key):
    o = norm(np.load(os.path.join(PROB, key + "__oof.npy")))
    return o


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-9, 1))).sum(1)


def margin(p):
    s = np.sort(p, axis=1)
    return s[:, -1] - s[:, -2]


def main():
    tr = pd.read_csv(os.path.join(DATA, "train_values.csv"))
    lab = pd.read_csv(os.path.join(DATA, "train_labels.csv"))
    y = lab.set_index("building_id").reindex(tr["building_id"])["damage_grade"].values.astype(int) - 1
    n = len(y)

    O = np.stack([load(k) for k in CORE])
    P = O.mean(0)
    core_pred = P.argmax(1)
    core_ok = core_pred == y
    core_acc = float(core_ok.mean())
    print("core acc=%.5f  errors=%d" % (core_acc, (~core_ok).sum()))

    # ---------- 1. 各候选 B 的 oracle 切换集 ----------
    keys = sorted(f[:-len("__oof.npy")] for f in os.listdir(PROB) if f.endswith("__oof.npy"))
    rows = []
    for k in keys:
        if k in CORE:
            continue
        b = load(k)
        bp = b.argmax(1)
        bok = bp == y
        switch = int((~core_ok & bok).sum())   # core 错 B 对
        harm = int((core_ok & ~bok).sum())     # core 对 B 错
        rows.append({"B": k, "B_acc": float(bok.mean()),
                     "switchable": switch, "harmful": harm,
                     "union_oracle_acc": float(((core_ok | bok).mean())),
                     "corr_p1": float(np.corrcoef(b[:, 0], P[:, 0])[0, 1]),
                     "disagree": float((bp != core_pred).mean())})
    rows.sort(key=lambda d: -d["switchable"])
    print("\n按 oracle 可修复数排序（前 12）:")
    for r in rows[:12]:
        print("  %-16s Bacc=%.5f switch=%5d harm=%5d union=%.5f corr=%.4f" %
              (r["B"], r["B_acc"], r["switchable"], r["harmful"], r["union_oracle_acc"], r["corr_p1"]))

    # ---------- 2. 选两个 B 做路由实验 ----------
    # 一个"互补但弱"（switch 最多），一个"较强且互补"（B_acc 高且 switch 多）
    cand = sorted(rows, key=lambda d: -(d["switchable"] + 2000 * d["B_acc"]))[:3]
    picks = [cand[0]["B"]]
    best_acc = max(rows, key=lambda d: d["B_acc"])["B"]
    if best_acc not in picks:
        picks.append(best_acc)
    print("\n路由实验选用 B:", picks)

    # 原始特征
    raw = tr.drop(columns=["building_id"]).copy()
    for c in raw.select_dtypes(include=["object", "category"]).columns:
        raw[c] = raw[c].astype("category").cat.codes
    raw = raw.astype(np.float32)

    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(n), y))

    def meta_features(b):
        bp = b.argmax(1)
        feats = [raw,
                 pd.DataFrame(P, columns=["core_p1", "core_p2", "core_p3"]),
                 pd.DataFrame(b, columns=["B_p1", "B_p2", "B_p3"])]
        extra = pd.DataFrame({
            "core_conf": P.max(1), "core_margin": margin(P), "core_ent": entropy(P),
            "B_conf": b.max(1), "B_margin": margin(b), "B_ent": entropy(b),
            "agree": (bp == core_pred).astype(np.float32),
            "l1": np.abs(P - b).sum(1),
            "d_p1": P[:, 0] - b[:, 0], "d_p2": P[:, 1] - b[:, 1], "d_p3": P[:, 2] - b[:, 2],
        })
        return pd.concat(feats + [extra], axis=1)

    report = {"core_acc": core_acc, "candidates": rows, "picks": picks, "runs": {}}

    for Bkey in picks:
        B = load(Bkey)
        bp = B.argmax(1)
        bok = bp == y
        oracle = float((core_ok | bok).mean())
        X = meta_features(B)
        # 目标：core 错且 B 对 -> 应该切换到 B
        target = (~core_ok & bok).astype(int)
        pos = int(target.sum())
        print("\n=== B=%s  oracle=%.5f  switch=%d (%.3f%%) ===" %
              (Bkey, oracle, pos, 100 * pos / n))

        # 置信度基线：core_conf < c 时切换
        conf_router = []
        for f, (_, va) in enumerate(folds):
            tr_idx = np.setdiff1d(np.arange(n), va)
            best = (-1, None)
            for c in np.arange(0.40, 0.96, 0.01):
                pred = core_pred[tr_idx].copy()
                sw = P[tr_idx].max(1) < c
                pred[sw] = bp[tr_idx][sw]
                a = float((pred == y[tr_idx]).mean())
                if a > best[0]:
                    best = (a, c)
            c = best[1]
            pred = core_pred[va].copy()
            sw = P[va].max(1) < c
            pred[sw] = bp[va][sw]
            conf_router.append({"fold": f, "c": float(c),
                                "acc": float((pred == y[va]).mean()),
                                "switched": int(sw.sum())})
        conf_acc = float(np.mean([r["acc"] for r in conf_router]))

        # 特征路由：LGB 二分类 + 内层阈值
        oof_r = np.zeros(n)
        fold_rows = []
        for f, (_, va) in enumerate(folds):
            tr_idx = np.setdiff1d(np.arange(n), va)
            # 内层三段切分：训练 / 早停 / 选阈值
            inner = StratifiedKFold(5, shuffle=True, random_state=100 + f)
            parts = list(inner.split(np.zeros(len(tr_idx)), target[tr_idx]))
            tr_sub = tr_idx[parts[0][0]]
            es_sub = tr_idx[parts[0][1]]
            th_sub = tr_idx[parts[1][1]]
            params = dict(objective="binary", learning_rate=0.04, num_leaves=63,
                          min_child_samples=120, feature_fraction=0.8, bagging_fraction=0.8,
                          bagging_freq=1, reg_lambda=5.0, n_jobs=24, verbose=-1,
                          scale_pos_weight=10.0)
            ds = lgb.Dataset(X.iloc[tr_sub], label=target[tr_sub])
            dv = lgb.Dataset(X.iloc[es_sub], label=target[es_sub], reference=ds)
            m = lgb.train(params, ds, num_boost_round=600,
                          valid_sets=[dv], callbacks=[lgb.early_stopping(40, verbose=False)])
            r_th = m.predict(X.iloc[th_sub])
            # 在阈值段上选切换阈值：直接最大化最终 acc
            best = (-1, None)
            for t in np.arange(0.05, 0.96, 0.01):
                pred = core_pred[th_sub].copy()
                sw = (r_th >= t) & (bp[th_sub] != core_pred[th_sub])
                pred[sw] = bp[th_sub][sw]
                a = float((pred == y[th_sub]).mean())
                if a > best[0]:
                    best = (a, t)
            t = best[1]
            r_va = m.predict(X.iloc[va])
            oof_r[va] = r_va
            pred = core_pred[va].copy()
            sw = (r_va >= t) & (bp[va] != core_pred[va])
            pred[sw] = bp[va][sw]
            fold_rows.append({"fold": f, "t": float(t), "acc": float((pred == y[va]).mean()),
                              "switched": int(sw.sum()),
                              "fixed": int((sw & (~core_ok[va]) & bok[va]).sum()),
                              "broke": int((sw & core_ok[va] & (~bok[va])).sum())})
        feat_acc = float(np.mean([r["acc"] for r in fold_rows]))
        auc_router = float(roc_auc_score(target, oof_r))
        print("conf-only router=%.5f | feature router=%.5f (router AUC=%.4f)" %
              (conf_acc, feat_acc, auc_router))
        for r in fold_rows:
            print("   fold%d t=%.2f acc=%.5f switch=%d fix=%d break=%d" %
                  (r["fold"], r["t"], r["acc"], r["switched"], r["fixed"], r["broke"]))

        report["runs"][Bkey] = {
            "oracle": oracle, "positive": pos,
            "conf_router": {"acc": conf_acc, "folds": conf_router},
            "feature_router": {"acc": feat_acc, "auc": auc_router, "folds": fold_rows},
            "B_acc": float(bok.mean()),
        }

    # ---------- 3. 退化版本：B 只在 core 正确行上训练 ----------
    # 说明其 switch 集必然≈0，仅给出构造性结论
    report["degenerate_note"] = (
        "若 B 只在 core 正确行上训练，则 B 对 core 错误的 63,265 行没有任何训练信号；"
        "路由切换到 B 时 B 只能靠泛化猜测，switch 修复集约等于 0。"
    )

    json.dump(report, open(os.path.join(OUT, "router_probe.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print("\nwrote", os.path.join(OUT, "router_probe.json"))


if __name__ == "__main__":
    main()
