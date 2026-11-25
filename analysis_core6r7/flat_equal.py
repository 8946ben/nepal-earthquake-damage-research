#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""扁平化等权实验：不再区分顶层 6 个成员，把所有可获得的子成员/原子模型直接等权。

只做分析，不训练、不改交付。
输入：probs/*.npy + ../nepal-earthquake-damage-agent-task/data/
输出：out/flat_equal.json
"""
import os
import json
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss

ROOT = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.join(ROOT, "probs")
OUT = os.path.join(ROOT, "out")
DATA = os.path.join(os.path.dirname(ROOT), "nepal-earthquake-damage-agent-task", "data")
os.makedirs(OUT, exist_ok=True)


def norm(a):
    a = np.nan_to_num(a.astype(np.float64))
    a = np.clip(a, 0.0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return a / s


def main():
    train = pd.read_csv(os.path.join(DATA, "train_values.csv"))
    labels = pd.read_csv(os.path.join(DATA, "train_labels.csv"))
    y = labels.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int) - 1

    def load(key):
        o = norm(np.load(os.path.join(PROB, key + "__oof.npy")))
        t = norm(np.load(os.path.join(PROB, key + "__test.npy")))
        return o, t

    def score(o):
        return (float(f1_score(y, o.argmax(1), average="micro")),
                float(log_loss(y, o, labels=[0, 1, 2])))

    available = sorted(
        f[: -len("__oof.npy")] for f in os.listdir(PROB) if f.endswith("__oof.npy")
    )
    print("available keys:", len(available))

    single = {}
    for k in available:
        o, t = load(k)
        f1, ll = score(o)
        single[k] = dict(o=o, t=t, f1=f1, ll=ll)
        print(f"  {k:22s} F1={f1:.5f} LL={ll:.5f}")

    # ---- 基准：当前交付 core6r7 ----
    base_keys = ["f1__hill9", "f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__r7"]
    base_o = np.mean([single[k]["o"] for k in base_keys], 0)
    base_t = np.mean([single[k]["t"] for k in base_keys], 0)
    base_f1, base_ll = score(base_o)
    print(f"\n[BASE core6r7 6-slot]  F1={base_f1:.5f} LL={base_ll:.5f}")

    # ---- 池定义 ----
    # P1: 可获得的最细粒度原子单模（不含内嵌融合体）
    atom_pool = [
        "b__lgb_deep", "b__xgb_d9", "b__xgb", "b__f3v2et",
        "f3__ff75_82", "f3__l128_83", "f3__lr03_81",
        "f4__xgb", "f4__xgb2", "f4__xgb3", "f4__c3big",
        "f1__w20",
    ]
    # P2: 叶子条目 + 4 个内嵌融合体当作单个成员
    leaf_pool = atom_pool + ["b__f3ens", "b__f4final", "f2__final4"]

    # P3: 页面 23 条目口径中，本地可得的全部（缺 final9 的 6 个单模 + fine_te）
    #     ① 6 + ② 3(可得) + ④ 5 + ⑥ 2(可得) = 16
    page16 = [
        "b__lgb_deep", "b__xgb_d9", "b__xgb", "b__f3ens", "b__f3v2et", "b__f4final",
        "f3__ff75_82", "f3__l128_83", "f3__lr03_81",
        "f4__c3big", "f4__xgb", "f4__xgb2", "f4__xgb3", "b__f4final",
        "f2__final4", "f1__w20",
    ]
    page15 = list(dict.fromkeys(page16))  # 去重：b__f4final 只算一次

    results = {}
    for name, pool in [("atom12", atom_pool), ("leaf15", leaf_pool),
                       ("page16", page16), ("page15", page15)]:
        pool = [k for k in pool if k in single]
        o = np.mean([single[k]["o"] for k in pool], 0)
        t = np.mean([single[k]["t"] for k in pool], 0)
        f1, ll = score(o)
        results[name] = dict(n=len(pool), members=pool, cv_f1=round(f1, 6), cv_ll=round(ll, 6),
                            d_vs_base=round(f1 - base_f1, 6))
        print(f"[{name:8s} n={len(pool):2d}]  F1={f1:.5f} LL={ll:.5f}  Δ={f1-base_f1:+.5f}")

    # ---- 补充：逆权重启发（按成员数平均，即族内等权再族间等权）----
    # 6 槽内部的平均，避免 blk 内多成员被稀释
    groups = {
        "hill9": ["b__lgb_deep", "b__xgb_d9", "b__xgb", "b__f3ens", "b__f3v2et", "b__f4final"],
        "final9": ["f3__ff75_82", "f3__l128_83", "f3__lr03_81"],
        "ff75": ["f3__ff75_82"],
        "blend4": ["f4__c3big", "f4__xgb", "f4__xgb2", "f4__xgb3"],
        "xgb": ["f4__xgb"],
        "chirui": ["f2__final4", "f1__w20"],
    }
    gvecs = []
    for g, keys in groups.items():
        keys = [k for k in keys if k in single]
        gvecs.append(np.mean([single[k]["o"] for k in keys], 0))
    grp_o = np.mean(gvecs, 0)
    grp_f1, grp_ll = score(grp_o)
    results["group_equal6"] = dict(cv_f1=round(grp_f1, 6), cv_ll=round(grp_ll, 6),
                                   d_vs_base=round(grp_f1 - base_f1, 6))
    print(f"[group6  ]  F1={grp_f1:.5f} LL={grp_ll:.5f}  Δ={grp_f1-base_f1:+.5f}")

    json.dump(dict(base=dict(cv_f1=round(base_f1, 6), cv_ll=round(base_ll, 6), members=base_keys),
                   single={k: dict(cv_f1=round(v["f1"], 6), cv_ll=round(v["ll"], 6))
                           for k, v in single.items()},
                   experiments=results),
              open(os.path.join(OUT, "flat_equal.json"), "w"), indent=2, ensure_ascii=False)
    print("\nwrote", os.path.join(OUT, "flat_equal.json"))

    # ---- 分折稳定性 + argmax 差异 ----
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    atom_o = np.mean([single[k]["o"] for k in atom_pool if k in single], 0)
    print("\nfold   base_f1  atom12_f1   base_ll  atom12_ll")
    fb, fa = [], []
    for i, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        b1 = f1_score(y[va], base_o[va].argmax(1), average="micro")
        a1 = f1_score(y[va], atom_o[va].argmax(1), average="micro")
        bl = log_loss(y[va], base_o[va], labels=[0, 1, 2])
        al = log_loss(y[va], atom_o[va], labels=[0, 1, 2])
        fb.append(b1); fa.append(a1)
        print(f"  {i}   {b1:.5f}   {a1:.5f}    {bl:.5f}   {al:.5f}")
    print(f"mean  {np.mean(fb):.5f}   {np.mean(fa):.5f}")
    print(f"atom12 better on {sum(a > b for a, b in zip(fa, fb))}/5 folds")
    diff = int((base_o.argmax(1) != atom_o.argmax(1)).sum())
    print(f"argmax differs on {diff} / {len(y)} rows ({diff/len(y)*100:.3f}%)")


if __name__ == "__main__":
    main()
