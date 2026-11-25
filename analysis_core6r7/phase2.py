#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""core6r7 第二步：用现成概率池做成员替换 / 扩容 / 诚实嵌套评估。

不训练新模型，只回答"换成员会不会更好"。
"""
import os
import json
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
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
    t = norm(np.load(os.path.join(PROB, key + "__test.npy")))
    return o, t


def main():
    train = pd.read_csv(os.path.join(DATA, "train_values.csv"))
    labels = pd.read_csv(os.path.join(DATA, "train_labels.csv"))
    y = labels.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int) - 1
    n = len(y)
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(n), y))

    keys = sorted(f[:-len("__oof.npy")] for f in os.listdir(PROB) if f.endswith("__oof.npy"))
    M = {}
    for k in keys:
        M[k] = load(k)[0]
    acc = {k: float((M[k].argmax(1) == y).mean()) for k in keys}

    core_o = np.stack([M[k] for k in CORE])
    base_pred = core_o.mean(0).argmax(1)
    base_acc = float((base_pred == y).mean())
    base_ll = float(log_loss(y, core_o.mean(0), labels=[0, 1, 2]))
    base_fold = [float((base_pred[va] == y[va]).mean()) for _, va in folds]
    print("base acc=%.5f ll=%.5f" % (base_acc, base_ll))

    # ---------- 候选池：单模 acc >= 0.7535 且与核心成员预测不完全重复 ----------
    cand = []
    for k in sorted(keys, key=lambda x: -acc[x]):
        if acc[k] < 0.7535:
            continue
        if k in CORE:
            continue
        pa = M[k].argmax(1)
        if any(float((pa == M[j].argmax(1)).mean()) > 0.995 for j in CORE + cand):
            continue
        cand.append(k)
    print("候选池 %d 个:" % len(cand))
    for k in cand:
        best_corr = float(min(np.corrcoef(M[k][:, 1], M[j][:, 1])[0, 1] for j in CORE))
        print("  %-16s acc=%.5f  与核心最小p2相关=%.4f" % (k, acc[k], best_corr))

    # ---------- 单点替换 ----------
    rows = []
    for slot, old in enumerate(CORE):
        keep = [k for k in CORE if k != old]
        for new in cand:
            p = np.stack([M[k] for k in keep] + [M[new]]).mean(0)
            pr = p.argmax(1)
            a = float((pr == y).mean())
            fold = [float((pr[va] == y[va]).mean()) for _, va in folds]
            ll = float(log_loss(y, p, labels=[0, 1, 2]))
            rows.append({"slot": old, "new": new, "acc": a, "d_acc": a - base_acc,
                         "logloss": ll, "d_ll": ll - base_ll,
                         "fold_better": int(sum(f > b for f, b in zip(fold, base_fold))),
                         "fold_delta": [round(f - b, 6) for f, b in zip(fold, base_fold)],
                         "single_acc": acc[new]})
    sw = pd.DataFrame(rows).sort_values("acc", ascending=False)
    sw.to_csv(os.path.join(OUT, "swaps.csv"), index=False)
    print("\n最佳 12 个单点替换:")
    print(sw.head(12).to_string(index=False))

    # ---------- 扩容等权（7/8 成员） ----------
    add_rows = []
    for k in cand:
        p = np.stack([M[j] for j in CORE] + [M[k]]).mean(0)
        pr = p.argmax(1)
        a = float((pr == y).mean())
        fold = [float((pr[va] == y[va]).mean()) for _, va in folds]
        add_rows.append({"add": k, "acc": a, "d_acc": a - base_acc,
                         "d_ll": float(log_loss(y, p, labels=[0, 1, 2])) - base_ll,
                         "fold_better": int(sum(f > b for f, b in zip(fold, base_fold)))})
    add = pd.DataFrame(add_rows).sort_values("acc", ascending=False)
    add.to_csv(os.path.join(OUT, "additions.csv"), index=False)
    print("\n最佳 8 个新增成员:")
    print(add.head(8).to_string(index=False))

    # ---------- 7 成员等权（核心 + 1）组合的诚实嵌套"选谁" ----------
    pool = CORE + cand
    O = np.stack([M[k] for k in pool])
    P = len(pool)
    nested_pick = []
    picks = {}
    for fi, (_, va) in enumerate(folds):
        tr = np.setdiff1d(np.arange(n), va)
        best_a, best_k = -1, None
        for j in range(P):
            if pool[j] in CORE:
                continue
            sel = [pool.index(c) for c in CORE] + [j]
            a = float((O[sel][:, tr].mean(0).argmax(1) == y[tr]).mean())
            if a > best_a:
                best_a, best_k = a, pool[j]
        sel = [pool.index(c) for c in CORE] + [pool.index(best_k)]
        nested_pick.append(float((O[sel][:, va].mean(0).argmax(1) == y[va]).mean()))
        picks[best_k] = picks.get(best_k, 0) + 1
    nested_add = float(np.mean(nested_pick))
    print("\n嵌套'加一个'诚实估计=%.5f (base %.5f, 偏差 %+.5f) picks=%s" %
          (nested_add, base_acc, nested_add - base_acc, picks))

    # ---------- 6/7/8 成员全组合搜索 + 诚实嵌套 ----------
    # 只保留候选池中 acc>=0.7545 且与核心最小相关<0.99 的，控制规模
    sub = [k for k in cand if acc[k] >= 0.7545]
    pool2 = CORE + sub[:6]
    O2 = np.stack([M[k] for k in pool2])
    combos = []
    for k in (6, 7):
        for c in itertools.combinations(range(len(pool2)), k):
            if not any(pool2[j] in CORE for j in c):
                continue
            pr = O2[list(c)].mean(0).argmax(1)
            a = float((pr == y).mean())
            fa = [float((pr[va] == y[va]).mean()) for _, va in folds]
            combos.append((c, a, fa))
    print("搜索组合数 =", len(combos))
    combos.sort(key=lambda x: -x[1])
    print("搜索最佳 5 个:")
    for c, a, fa in combos[:5]:
        print("  %.5f %s" % (a, "+".join(pool2[j] for j in c)))
    nested_search = []
    for fi, (_, va) in enumerate(folds):
        tr = np.setdiff1d(np.arange(n), va)
        best_a, best_c = -1, None
        for c, a, fa in combos:
            aa = float((O2[list(c)][:, tr].mean(0).argmax(1) == y[tr]).mean())
            if aa > best_a:
                best_a, best_c = aa, c
        nested_search.append(float((O2[list(best_c)][:, va].mean(0).argmax(1) == y[va]).mean()))
    print("搜索+嵌套诚实估计=%.5f (偏差 %+.5f)" %
          (float(np.mean(nested_search)), float(np.mean(nested_search)) - base_acc))

    # ---------- 成员间"同样错误"画像 ----------
    err = np.stack([M[k].argmax(1) != y for k in CORE])
    corr_err = np.corrcoef(err.astype(float))
    print("\n核心成员错误相关矩阵:")
    print(np.round(corr_err, 3))
    # 类 1 内错误相关
    m1 = y == 0
    corr1 = np.corrcoef(err[:, m1].astype(float))
    print("类1子集错误相关:\n", np.round(corr1, 3))

    json.dump({
        "base_acc": base_acc, "base_ll": base_ll, "base_fold": base_fold,
        "candidates": [{"key": k, "acc": acc[k]} for k in cand],
        "best_swaps": sw.head(10).to_dict("records"),
        "best_additions": add.head(10).to_dict("records"),
        "nested_add_one": {"acc": nested_add, "delta": nested_add - base_acc, "picks": picks},
        "search_best": [{"acc": a, "members": [pool2[j] for j in c]} for c, a, fa in combos[:10]],
        "nested_search": {"acc": float(np.mean(nested_search)), "folds": nested_search},
        "err_corr": corr_err.tolist(),
        "err_corr_class1": corr1.tolist(),
    }, open(os.path.join(OUT, "phase2.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
