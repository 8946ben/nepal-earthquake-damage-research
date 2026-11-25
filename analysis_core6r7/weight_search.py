#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""23 个基础模型的权重搜索（Caruana 贪心，logloss 内准则）。

关键：不用"全 OOF 拟合 -> 全 OOF 评估"（会虚高），而是
    每折用其余 4 折拟合权重，在留出折打分，5 折平均 -> nested 诚实分数。
输入：probs/*.npy + probs_raw/ + data/
输出：out/weight_search.json
"""
import os
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.join(ROOT, "probs")
RAW = os.path.join(ROOT, "probs_raw")
OUT = os.path.join(ROOT, "out")
DATA = os.path.join(os.path.dirname(ROOT), "nepal-earthquake-damage-agent-task", "data")
LABELS = [0, 1, 2]


def norm(a):
    a = np.nan_to_num(a.astype(np.float64))
    a = np.clip(a, 0.0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return a / s


def caruana(probs, y, K=40):
    """贪心前向选择（可重复），内准则 logloss，返回整数权重。"""
    W = np.zeros(len(probs), dtype=int)
    cur = np.zeros_like(probs[0])
    k = 0
    for _ in range(K):
        best_i, best_ll = -1, np.inf
        for i, p in enumerate(probs):
            cand = (cur * k + p) / (k + 1)
            ll = log_loss(y, cand, labels=LABELS)
            if ll < best_ll - 1e-12:
                best_ll, best_i = ll, i
        W[best_i] += 1
        cur = (cur * k + probs[best_i]) / (k + 1)
        k += 1
    return W


def build_members():
    """返回 [(name, slot, fusion, oof, test), ...]，与 pool23.py 一致。"""
    def std(key):
        return (norm(np.load(os.path.join(PROB, key + "__oof.npy"))),
                norm(np.load(os.path.join(PROB, key + "__test.npy"))))

    def raw(path):
        return norm(np.load(os.path.join(RAW, path)))

    S = [
        ("lgb_deep", "①", False, lambda: std("b__lgb_deep")),
        ("xgb_d9", "①", False, lambda: std("b__xgb_d9")),
        ("xgb_d8", "①", False, lambda: std("b__xgb")),
        ("f3_ensemble", "①", True, lambda: std("b__f3ens")),
        ("f3_v2_et", "①", False, lambda: std("b__f3v2et")),
        ("f4_final", "①", True, lambda: std("b__f4final")),
        ("v3_ff75_82", "②", False, lambda: (raw("oof_probs_v3et_tegeo_ff75_82.npy"),
                                             raw("tests_probs_v3et_tegeo_ff75_82.npy"))),
        ("v3_lr03_81", "②", False, lambda: (raw("oof_probs_v3et_tegeo_lr03_81.npy"),
                                            raw("tests_probs_v3et_tegeo_lr03_81.npy"))),
        ("v3_l128_83", "②", False, lambda: (raw("oof_probs_v3et_tegeo_l128_83.npy"),
                                            raw("tests_probs_v3et_tegeo_l128_83.npy"))),
        ("v3_tegeo_80", "②", False, lambda: (raw("oof_probs_v3et_tegeo_80.npy"),
                                             raw("tests_probs_v3et_tegeo_80.npy"))),
        ("v3_l192_85", "②", False, lambda: (raw("oof_probs_v3et_tegeo_l192_85.npy"),
                                            raw("tests_probs_v3et_tegeo_l192_85.npy"))),
        ("v3et_77", "②", False, lambda: (raw("oof_probs_v3et_77.npy"),
                                         raw("tests_probs_v3et_77.npy"))),
        ("v3et_te_77", "②", False, lambda: (raw("oof_probs_v3et_te_77.npy"),
                                            raw("tests_probs_v3et_te_77.npy"))),
        ("v3ova_51", "②", False, lambda: (raw("oof_probs_v3ova_51.npy"),
                                          raw("tests_probs_v3ova_51.npy"))),
        ("v3ord_11", "②", False, lambda: (raw("oof_probs_v3ord_11.npy"),
                                          raw("tests_probs_v3ord_11.npy"))),
        ("c3", "④", False, lambda: (raw("artifacts/lgbm_c3_oof_probs.npy"),
                                    raw("artifacts/lgbm_c3_test_probs.npy"))),
        ("xgb_s42", "④", False, lambda: std("f4__xgb")),
        ("xgb_s7", "④", False, lambda: std("f4__xgb2")),
        ("xgb_small", "④", False, lambda: std("f4__xgb3")),
        ("r2_blend", "④", True, lambda: (raw("artifacts/final_oof_probs.npy"),
                                         raw("artifacts/final_test_probs.npy"))),
        ("champion4", "⑥", True, lambda: std("f2__final4")),
        ("lgbm_fine_te", "⑥", False, lambda: (raw("runs/oof_proba_lgbm_fine_te.npy"),
                                              raw("runs/test_proba_lgbm_fine_te.npy"))),
        ("lgbm_v2_w20", "⑥", False, lambda: std("f1__w20")),
    ]
    out = []
    for name, slot, fusion, fn in S:
        o, t = fn()
        out.append(dict(name=name, slot=slot, fusion=fusion, o=o, t=t))
    return out


def main():
    train = pd.read_csv(os.path.join(DATA, "train_values.csv"))
    labels = pd.read_csv(os.path.join(DATA, "train_labels.csv"))
    y = labels.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int) - 1
    members = build_members()
    names = [m["name"] for m in members]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(y)), y))

    # 参考：本地已有 6 槽交付
    def std6(key):
        return norm(np.load(os.path.join(PROB, key + "__oof.npy")))
    base = np.mean([std6(k) for k in
                    ["f1__hill9", "f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__r7"]], 0)
    base_f1 = f1_score(y, base.argmax(1), average="micro")
    base_ll = log_loss(y, base, labels=LABELS)

    # 组定义（组内等权，组间可加权）
    groups = {"①": [], "②": [], "④": [], "⑥": []}
    for i, m in enumerate(members):
        groups[m["slot"]].append(i)
    gkeys = list(groups)
    gprobs = []
    for g in gkeys:
        gprobs.append(np.mean([members[i]["o"] for i in groups[g]], 0))

    def eval_nested(pool_probs, tag):
        nested_f1, nested_ll, fold_w = [], [], []
        for f, (tr, va) in enumerate(folds):
            W = caruana([p[tr] for p in pool_probs], y[tr], K=40)
            ens = np.average([p[va] for p in pool_probs], axis=0, weights=W) if W.sum() else \
                np.mean([p[va] for p in pool_probs], 0)
            nested_f1.append(f1_score(y[va], ens.argmax(1), average="micro"))
            nested_ll.append(log_loss(y[va], ens, labels=LABELS))
            fold_w.append(W.tolist())
        return dict(tag=tag, nested_f1=round(float(np.mean(nested_f1)), 6),
                    nested_ll=round(float(np.mean(nested_ll)), 6),
                    folds=[round(v, 6) for v in nested_f1], fold_weights=fold_w)

    results = {}

    # 等权对照（同样 5 折口径）
    eq_f1, eq_ll = [], []
    for f, (tr, va) in enumerate(folds):
        ens = np.mean([m["o"][va] for m in members], 0)
        eq_f1.append(f1_score(y[va], ens.argmax(1), average="micro"))
        eq_ll.append(log_loss(y[va], ens, labels=LABELS))
    results["equal23"] = dict(nested_f1=round(float(np.mean(eq_f1)), 6),
                              nested_ll=round(float(np.mean(eq_ll)), 6),
                              folds=[round(v, 6) for v in eq_f1])

    # A: 23 个自由权重
    results["free23"] = eval_nested([m["o"] for m in members], "free23")
    # B: 19 个原子自由权重
    atom_idx = [i for i, m in enumerate(members) if not m["fusion"]]
    results["free19"] = eval_nested([members[i]["o"] for i in atom_idx], "free19")
    # C: 4 组组内等权、组间加权
    results["group4"] = eval_nested(gprobs, "group4")

    # 全 OOF 拟合（有偏，仅用于量化偏差）
    W_full = caruana([m["o"] for m in members], y, K=40)
    ens_full = np.average([m["o"] for m in members], axis=0, weights=W_full)
    full_f1 = f1_score(y, ens_full.argmax(1), average="micro")
    full_ll = log_loss(y, ens_full, labels=LABELS)

    print(f"[BASE core6r7]      F1={base_f1:.5f} LL={base_ll:.5f}")
    print(f"[equal23 5-folds]   F1={results['equal23']['nested_f1']:.5f} "
          f"LL={results['equal23']['nested_ll']:.5f}")
    for k in ["free23", "free19", "group4"]:
        r = results[k]
        print(f"[{k:8s} nested]  F1={r['nested_f1']:.5f} LL={r['nested_ll']:.5f} "
              f"folds={r['folds']}")
    print(f"[全OOF拟合(有偏)]   F1={full_f1:.5f} LL={full_ll:.5f}  "
          f"偏差 vs nested(free23)={full_f1 - results['free23']['nested_f1']:+.5f}")

    w = {names[i]: int(v) for i, v in enumerate(W_full) if v > 0}
    w = dict(sorted(w.items(), key=lambda kv: -kv[1]))
    print("\n全 OOF 贪心权重（参考，不应直接交付）：")
    for k, v in w.items():
        print(f"  {k:16s} {v:2d}")

    results["full_oof_fit"] = dict(f1=round(full_f1, 6), ll=round(full_ll, 6),
                                   weights=w,
                                   bias_vs_nested=round(full_f1 - results["free23"]["nested_f1"], 6))
    results["base_core6r7"] = dict(f1=round(float(base_f1), 6), ll=round(float(base_ll), 6))
    results["note"] = ("nested = 每折用其余4折拟合权重、在留出折打分再平均；"
                       "full_oof_fit 是在全部 OOF 上拟合并自评，含选择偏差。")
    json.dump(results, open(os.path.join(OUT, "weight_search.json"), "w"),
              indent=2, ensure_ascii=False)
    print("\nwrote", os.path.join(OUT, "weight_search.json"))


if __name__ == "__main__":
    main()
