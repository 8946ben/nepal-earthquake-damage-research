#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""core6r7 第三步：测试侧影响量化 + 提交复算一致性。

回答："换成员后提交到底会变多少行？已有成绩的差异是不是噪声？"
"""
import os
import json
import itertools

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.join(ROOT, "probs")
OUT = os.path.join(ROOT, "out")
DATA = os.path.join(os.path.dirname(ROOT), "nepal-earthquake-damage-agent-task", "data")

CORE = ["f1__hill9", "f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__r7"]


def norm(a):
    a = np.nan_to_num(a.astype(np.float64))
    a = np.clip(a, 0.0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return a / s


def load_t(key):
    return norm(np.load(os.path.join(PROB, key + "__test.npy")))


def main():
    test = pd.read_csv(os.path.join(DATA, "test_values.csv"))
    T = np.stack([load_t(k) for k in CORE])
    Tm = T.mean(0)
    pred = Tm.argmax(1)
    sub = pd.read_csv(os.path.join(ROOT, "..", "core6r7-package", "results", "submission.csv"))
    same = bool((sub["building_id"].values == test["building_id"].values).all())
    label_same = bool((sub["damage_grade"].values == pred + 1).all())
    print("building_id 顺序一致:", same, "| 标签与重算一致:", label_same,
          "| 不一致行数:", int((sub["damage_grade"].values != pred + 1).sum()))

    # 成员间在测试侧的投票分布
    votes = np.stack([T[i].argmax(1) for i in range(6)])
    agree_all = (votes == votes[0]).all(0)
    print("测试集 6 成员完全一致行数: %d / %d = %.2f%%" %
          (agree_all.sum(), len(pred), 100 * agree_all.mean()))

    # 各子集相对当前提交的改动行数
    rows = []
    for r in range(1, 7):
        for c in itertools.combinations(range(6), r):
            p = T[list(c)].mean(0).argmax(1)
            ch = int((p != pred).sum())
            rows.append({"subset": "+".join(CORE[j] for j in c), "k": r, "changed_test": ch})
    df = pd.DataFrame(rows).sort_values("changed_test")
    df.to_csv(os.path.join(OUT, "test_changed_subsets.csv"), index=False)
    print("\n改动测试集最少的 10 个子集:")
    print(df.head(10).to_string(index=False))
    print("\n全 6 成员改动=0；5 成员改动:")
    print(df[df.k == 5].to_string(index=False))

    # 换成员（最佳 swap）的测试改动
    acc_o = {k: norm(np.load(os.path.join(PROB, k + "__oof.npy"))) for k in CORE}
    y = pd.read_csv(os.path.join(DATA, "train_labels.csv"))
    tr = pd.read_csv(os.path.join(DATA, "train_values.csv"))
    yv = y.set_index("building_id").reindex(tr["building_id"])["damage_grade"].values.astype(int) - 1
    base = np.mean([acc_o[k] for k in CORE], 0).argmax(1)
    swaps = []
    for slot in range(6):
        keep = [j for j in range(6) if j != slot]
        for cand in sorted(f[:-len("__oof.npy")] for f in os.listdir(PROB)
                           if f.endswith("__oof.npy")):
            if cand in CORE:
                continue
            o = norm(np.load(os.path.join(PROB, cand + "__oof.npy")))
            a = np.mean([acc_o[CORE[j]] for j in keep] + [o], 0).argmax(1)
            t = np.mean([T[j] for j in keep] + [load_t(cand)], 0).argmax(1)
            swaps.append({"slot": CORE[slot], "new": cand,
                          "oof_acc": float((a == yv).mean()),
                          "d_acc": float((a == yv).mean() - (base == yv).mean()),
                          "changed_test": int((t != pred).sum()),
                          "changed_oof": int((a != base).sum())})
    sw = pd.DataFrame(swaps).sort_values("d_acc", ascending=False)
    sw.to_csv(os.path.join(OUT, "swap_test_effect.csv"), index=False)
    print("\nOOF 增益前 10 的替换，对测试集的改动行数:")
    print(sw.head(10).to_string(index=False))
    print("\n测试改动最少的替换（前 10）:")
    print(sw.sort_values("changed_test").head(10).to_string(index=False))

    json.dump({"submission_label_match": label_same,
               "test_unanimous_share": float(agree_all.mean()),
               "five_member_changes": df[df.k == 5].to_dict("records"),
               "best_swaps": sw.head(10).to_dict("records")},
              open(os.path.join(OUT, "phase4.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
