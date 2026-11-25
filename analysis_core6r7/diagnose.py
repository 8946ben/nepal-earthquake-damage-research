#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""core6r7 诊断：成员重要性 / 子集消融 / 多样性 / 误差预算 / 瓶颈定位。

只做分析，不训练、不改交付。
输入：probs/*.npy（来自 fish 工作区 r5/in）+ 本地 data/
输出：out/diagnose.json, out/subsets.csv, out/pairs.csv
"""
import os
import json
import itertools
from collections import OrderedDict

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, confusion_matrix
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.join(ROOT, "probs")
OUT = os.path.join(ROOT, "out")
DATA = os.path.join(os.path.dirname(ROOT), "nepal-earthquake-damage-agent-task", "data")
os.makedirs(OUT, exist_ok=True)

MEMBERS = OrderedDict([
    ("p1_hill9", "f1__hill9"),
    ("p2_final9", "f3__final9"),
    ("p3_ff75", "f3__ff75_82"),
    ("p4_blend4", "f4__blend4"),
    ("p5_xgb", "f4__xgb"),
    ("p6_chirui_r7", "f2__r7"),
])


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
    test = pd.read_csv(os.path.join(DATA, "test_values.csv"))
    y = labels.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int) - 1
    n = len(y)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(n), y))
    names = list(MEMBERS.keys())

    O, T = [], []
    for nm, key in MEMBERS.items():
        o, t = load(key)
        assert o.shape == (n, 3) and t.shape == (len(test), 3), (nm, o.shape, t.shape)
        O.append(o)
        T.append(t)
    O = np.stack(O)  # (6,n,3)
    T = np.stack(T)
    m = len(names)

    res = {"members": names, "n": n}

    # ---------- 1. 单成员画像 ----------
    single = []
    for i, nm in enumerate(names):
        p = O[i]
        pred = p.argmax(1)
        f1s = f1_score(y, pred, average=None, labels=[0, 1, 2])
        single.append({
            "name": nm,
            "acc": float((pred == y).mean()),
            "logloss": float(log_loss(y, p, labels=[0, 1, 2])),
            "f1_1": float(f1s[0]), "f1_2": float(f1s[1]), "f1_3": float(f1s[2]),
            "pred_dist": [float((pred == k).mean()) for k in range(3)],
            "mean_prob": [float(p[:, k].mean()) for k in range(3)],
            "mean_conf": float(p.max(1).mean()),
            # 类 1 的二分类 AUC 风格：p1 对 y==0
            "auc_c1": float(_auc(y == 0, p[:, 0])),
        })
    res["single"] = single

    # ---------- 2. 全部 64 子集（等权） ----------
    subset_rows = []
    subsets = []
    for r in range(1, m + 1):
        for c in itertools.combinations(range(m), r):
            p = O[list(c)].mean(0)
            pred = p.argmax(1)
            acc = float((pred == y).mean())
            fold_acc = [float((pred[va] == y[va]).mean()) for _, va in folds]
            ll = float(log_loss(y, p, labels=[0, 1, 2]))
            subsets.append(dict(idx=c, acc=acc, ll=ll, fold=fold_acc,
                                name="+".join(names[j] for j in c), k=r))
    subsets.sort(key=lambda d: -d["acc"])
    for d in subsets:
        subset_rows.append({"subset": d["name"], "k": d["k"], "acc": round(d["acc"], 6),
                            "logloss": round(d["ll"], 6),
                            **{"f%d" % (i + 1): round(v, 6) for i, v in enumerate(d["fold"])}})
    pd.DataFrame(subset_rows).to_csv(os.path.join(OUT, "subsets.csv"), index=False)

    full = [d for d in subsets if d["k"] == m][0]
    res["full"] = {"acc": full["acc"], "logloss": full["ll"], "fold": full["fold"]}
    res["top_subsets"] = [{"name": d["name"], "k": d["k"], "acc": round(d["acc"], 6),
                           "fold": [round(v, 6) for v in d["fold"]]} for d in subsets[:12]]
    res["bottom_subsets"] = [{"name": d["name"], "k": d["k"], "acc": round(d["acc"], 6)}
                             for d in subsets[-8:]]

    # ---------- 3. 留一消融 ----------
    loo = []
    for i, nm in enumerate(names):
        keep = [j for j in range(m) if j != i]
        p = O[keep].mean(0)
        acc = float((p.argmax(1) == y).mean())
        fold_acc = [float((p[va].argmax(1) == y[va]).mean()) for _, va in folds]
        ll = float(log_loss(y, p, labels=[0, 1, 2]))
        f1s = f1_score(y, p.argmax(1), average=None, labels=[0, 1, 2])
        loo.append({"removed": nm, "acc": acc, "d_acc": acc - full["acc"], "logloss": ll,
                    "d_logloss": ll - full["ll"],
                    "f1_1": float(f1s[0]), "f1_2": float(f1s[1]), "f1_3": float(f1s[2]),
                    "fold_all_better": int(sum(fa > ff for fa, ff in zip(fold_acc, full["fold"])))})
    res["leave_one_out"] = sorted(loo, key=lambda d: d["d_acc"])

    # ---------- 4. 精确 Shapley（效用 = 子集 OOF accuracy） ----------
    acc_by_mask = {0: 1.0 / 3.0}  # 空联盟 = 随机猜
    for d in subsets:
        mask = 0
        for j in d["idx"]:
            mask |= 1 << j
        acc_by_mask[mask] = d["acc"]
    from math import factorial
    shap = np.zeros(m)
    for i in range(m):
        others = [j for j in range(m) if j != i]
        for r in range(0, m):
            for S in itertools.combinations(others, r):
                mask = 0
                for j in S:
                    mask |= 1 << j
                w = factorial(r) * factorial(m - r - 1) / factorial(m)
                shap[i] += w * (acc_by_mask[mask | (1 << i)] - acc_by_mask[mask])
    res["shapley"] = sorted([{"name": names[i], "shapley_acc": float(shap[i])}
                             for i in range(m)], key=lambda d: -d["shapley_acc"])

    # ---------- 5. 嵌套诚实估计：挑选最优子集（含 5/6 成员） ----------
    nested = []
    pick_hist = {}
    for fi, (_, va) in enumerate(folds):
        tr_idx = np.setdiff1d(np.arange(n), va)
        best, best_acc, best_d = None, -1, None
        for d in subsets:
            a = float((O[list(d["idx"])][:, tr_idx].mean(0).argmax(1) == y[tr_idx]).mean())
            if a > best_acc:
                best_acc, best, best_d = a, d, d
        nested.append(float((O[list(best_d["idx"])][:, va].mean(0).argmax(1) == y[va]).mean()))
        pick_hist[best_d["name"]] = pick_hist.get(best_d["name"], 0) + 1
    res["nested_subset_selection"] = {"mean_acc": float(np.mean(nested)),
                                      "folds": [round(v, 6) for v in nested],
                                      "picks": pick_hist,
                                      "selection_bias": float(full["acc"] - np.mean(nested))}

    # 只在 5 成员子集里挑（6 成员基准固定参与）
    nested5 = []
    for fi, (_, va) in enumerate(folds):
        tr_idx = np.setdiff1d(np.arange(n), va)
        best_acc = -1
        best_c = None
        for c in itertools.combinations(range(m), 5):
            a = float((O[list(c)][:, tr_idx].mean(0).argmax(1) == y[tr_idx]).mean())
            if a > best_acc:
                best_acc, best_c = a, c
        nested5.append(float((O[list(best_c)][:, va].mean(0).argmax(1) == y[va]).mean()))
    res["nested_best5"] = {"mean_acc": float(np.mean(nested5)),
                           "folds": [round(v, 6) for v in nested5],
                           "selection_bias": float(full["acc"] - np.mean(nested5))}

    # ---------- 6. 两两多样性 ----------
    pair_rows = []
    for i in range(m):
        for j in range(i + 1, m):
            pi, pj = O[i].argmax(1), O[j].argmax(1)
            agree = float((pi == pj).mean())
            # 概率相关系数（三类均值）
            cors = [float(np.corrcoef(O[i][:, k], O[j][:, k])[0, 1]) for k in range(3)]
            # 双模收益
            acc2 = float((((O[i] + O[j]) / 2).argmax(1) == y).mean())
            best_single = max(float((pi == y).mean()), float((pj == y).mean()))
            pair_rows.append({"a": names[i], "b": names[j],
                              "pred_agree": round(agree, 4),
                              "corr": round(float(np.mean(cors)), 4),
                              "two_blend_acc": round(acc2, 6),
                              "two_blend_gain_vs_best": round(acc2 - best_single, 6),
                              "two_blend_gain_vs_worse": round(acc2 - float((pi == y).mean()) - float((pj == y).mean()) + acc2, 6)})
    pd.DataFrame(pair_rows).to_csv(os.path.join(OUT, "pairs.csv"), index=False)
    res["pairs_mean_agreement"] = float(np.mean([r["pred_agree"] for r in pair_rows]))
    res["pairs_mean_corr"] = float(np.mean([r["corr"] for r in pair_rows]))
    res["pairs_most_diverse"] = sorted(pair_rows, key=lambda r: r["corr"])[:5]
    res["pairs_least_diverse"] = sorted(pair_rows, key=lambda r: -r["corr"])[:5]

    # ---------- 7. 互补性 / 独有正确 / 独有错误 ----------
    correct = np.stack([O[i].argmax(1) == y for i in range(m)])  # (6,n)
    blended_pred = O.mean(0).argmax(1)
    blend_ok = blended_pred == y
    cnt_correct = correct.sum(0)
    comp = []
    for i, nm in enumerate(names):
        uni_ok = int((correct[i] & (cnt_correct == 1)).sum())
        uni_bad = int(((~correct[i]) & (cnt_correct == m - 1)).sum())
        # 该成员独立正确但融合错
        fix = int((correct[i] & ~blend_ok).sum())
        harm = int(((~correct[i]) & blend_ok).sum())
        comp.append({"name": nm, "unique_correct": uni_ok, "unique_wrong": uni_bad,
                     "own_right_blend_wrong": fix, "own_wrong_blend_right": harm,
                     "net_fix": fix - harm})
    res["complementarity"] = sorted(comp, key=lambda d: -d["net_fix"])

    # 每行正确成员数分布
    hist = {int(k): int((cnt_correct == k).sum()) for k in range(m + 1)}
    res["correct_count_hist"] = hist
    res["vote_shares"] = {str(k): round(v / n, 6) for k, v in hist.items()}
    res["unanimous_correct"] = hist.get(m, 0)
    res["unanimous_wrong"] = hist.get(0, 0)
    # 多数投票 vs 等权概率融合
    votes = np.stack([O[i].argmax(1) for i in range(m)])
    maj_pred = np.array([np.bincount(votes[:, i], minlength=3).argmax() for i in range(n)])
    res["majority_vote_acc"] = float((maj_pred == y).mean())

    # ---------- 8. 误差预算（融合结果） ----------
    cm = confusion_matrix(y, blended_pred, labels=[0, 1, 2])
    res["confusion"] = cm.tolist()
    err = blended_pred != y
    res["n_errors"] = int(err.sum())
    err_types = {}
    for t in range(3):
        for p_ in range(3):
            if t != p_:
                err_types["true%d_pred%d" % (t + 1, p_ + 1)] = int(((y == t) & (blended_pred == p_)).sum())
    res["error_types"] = err_types
    # 误差中：全能修（至少一个成员对该行正确）占比
    res["err_fixable_by_some_member"] = int((err & (cnt_correct > 0)).sum())
    res["err_unanimous"] = int((err & (cnt_correct == 0)).sum())
    # oracle：任取一个成员正确即修好
    res["oracle_any_member_acc"] = float((~err | (cnt_correct > 0)).mean())
    # oracle 2v3 修正上界：只允许改判 2<->3（真 1 不动）
    mask23 = (y > 0)
    res["oracle_2v3_acc"] = float((blended_pred[~mask23] == y[~mask23]).sum() + mask23.sum()) / n

    # ---------- 9. 置信度与校准 ----------
    conf = O.mean(0).max(1)
    bins = [(0.0, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
    calib = []
    for lo, hi in bins:
        sel = (conf >= lo) & (conf < hi)
        if sel.sum() == 0:
            continue
        calib.append({"bin": "%0.1f-%0.1f" % (lo, hi), "n": int(sel.sum()),
                      "share": round(float(sel.mean()), 4),
                      "acc": round(float((blended_pred[sel] == y[sel]).mean()), 4),
                      "err_share": round(float((~blend_ok[sel]).sum() / max(1, (~blend_ok).sum())), 4)})
    res["confidence_bins"] = calib
    res["conf"] = {"mean": float(conf.mean()),
                   "p10": float(np.quantile(conf, 0.1)), "p50": float(np.quantile(conf, 0.5)),
                   "p90": float(np.quantile(conf, 0.9))}

    # ---------- 10. 测试侧一致性 ----------
    Tmean = T.mean(0)
    tpred = Tmean.argmax(1)
    res["test"] = {"pred_dist": [float((tpred == k).mean()) for k in range(3)],
                   "train_dist": [float((y == k).mean()) for k in range(3)],
                   "member_pred_dist": [[float((T[i].argmax(1) == k).mean()) for k in range(3)] for i in range(m)],
                   "pairwise_agree": [[round(float((T[i].argmax(1) == T[j].argmax(1)).mean()), 4)
                                       for j in range(m)] for i in range(m)]}
    # 提交文件与复算是否一致
    sub = pd.read_csv(os.path.join(ROOT, "..", "core6r7-package", "results", "submission.csv"))
    fmt = pd.read_csv(os.path.join(DATA, "submission_format.csv"))
    same = bool((sub.sort_values("building_id").reset_index(drop=True)["damage_grade"].values ==
                 fmt.sort_values("building_id").reset_index(drop=True)["damage_grade"].values).all())
    res["submission_matches_recompute"] = bool(
        (fmt["building_id"].values == test["building_id"].values).all() and
        (sub["building_id"].values == test["building_id"].values).all())

    # 训练/测试单成员预测分布漂移
    res["dist_shift"] = [{"name": nm, "max_abs": float(np.max(np.abs(
        np.array([(T[i].argmax(1) == k).mean() for k in range(3)]) -
        np.array([(O[i].argmax(1) == k).mean() for k in range(3)]))))} for i, nm in enumerate(names)]

    json.dump(res, open(os.path.join(OUT, "diagnose.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    # ---------- 控制台摘要 ----------
    print("=" * 78)
    print("单成员")
    print("%-14s %8s %8s %8s %8s %8s" % ("name", "acc", "logloss", "F1_1", "F1_2", "F1_3"))
    for s in single:
        print("%-14s %8.5f %8.5f %8.4f %8.4f %8.4f" % (s["name"], s["acc"], s["logloss"],
                                                        s["f1_1"], s["f1_2"], s["f1_3"]))
    print("\n全 6 成员 acc=%.5f logloss=%.5f folds=%s" %
          (full["acc"], full["ll"], np.round(full["fold"], 5)))
    print("\n留一消融（按 d_acc 升序，负=该成员有正贡献）")
    for d in res["leave_one_out"]:
        print("  -%-14s acc=%.5f  d=%+.5f  dll=%+.5f  5折全降=%d" %
              (d["removed"], d["acc"], d["d_acc"], d["d_logloss"], d["fold_all_better"]))
    print("\nShapley(accuracy)")
    for d in res["shapley"]:
        print("  %-14s %+.6f" % (d["name"], d["shapley_acc"]))
    print("\nTop 子集")
    for d in res["top_subsets"]:
        print("  %.5f k=%d %s" % (d["acc"], d["k"], d["name"]))
    print("\n嵌套挑选最优子集: %.5f (偏差 %.5f) picks=%s" %
          (res["nested_subset_selection"]["mean_acc"],
           res["nested_subset_selection"]["selection_bias"],
           res["nested_subset_selection"]["picks"]))
    print("嵌套挑选最优 5 成员: %.5f (偏差 %.5f)" %
          (res["nested_best5"]["mean_acc"], res["nested_best5"]["selection_bias"]))
    print("\n多样性: 平均预测一致率=%.4f 平均概率相关=%.4f" %
          (res["pairs_mean_agreement"], res["pairs_mean_corr"]))
    print("最不相关对:", [(r["a"], r["b"], r["corr"]) for r in res["pairs_most_diverse"]])
    print("\n互补性")
    for d in res["complementarity"]:
        print("  %-14s 独对=%5d 独错=%5d 他错它对=%6d 它对他错=%6d net=%+6d" %
              (d["name"], d["unique_correct"], d["unique_wrong"],
               d["own_right_blend_wrong"], d["own_wrong_blend_right"], d["net_fix"]))
    print("\n每行正确成员数分布:", hist)
    print("多数投票 acc=%.5f" % res["majority_vote_acc"])
    print("\n误差=%d 类型=%s" % (res["n_errors"], err_types))
    print("误差中可由某成员修好=%d 全员错=%d oracle_any=%.5f oracle_2v3=%.5f" %
          (res["err_fixable_by_some_member"], res["err_unanimous"],
           res["oracle_any_member_acc"], res["oracle_2v3_acc"]))
    print("\n置信度分箱")
    for c in calib:
        print("  %s n=%6d share=%.3f acc=%.4f err_share=%.3f" %
              (c["bin"], c["n"], c["share"], c["acc"], c["err_share"]))
    print("\n提交复算一致:", res["submission_matches_recompute"], "| 测试分布:", res["test"]["pred_dist"])
    print("=" * 78)


def _auc(y_true, score):
    """秩公式 AUC，O(n log n)。"""
    y_true = np.asarray(y_true, dtype=bool)
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    # 处理并列
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    n1 = y_true.sum()
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    return float((ranks[y_true].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


if __name__ == "__main__":
    main()
