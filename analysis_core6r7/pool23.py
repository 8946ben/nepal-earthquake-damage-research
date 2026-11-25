#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""页面 23 条目口径的全等权实验（使用从 v100 鱼群工作区捞回的真实矩阵）。

不计入 ③（与 ② 的 ff75_82 同源）和 ⑤（与 ④ 的 xgb 同源）。
输入：probs/*.npy（本地已有）+ probs_raw/（v100 捞回）+ data/
输出：out/pool23.json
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


def norm(a):
    a = np.nan_to_num(a.astype(np.float64))
    a = np.clip(a, 0.0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return a / s


def main():
    train = pd.read_csv(os.path.join(DATA, "train_values.csv"))
    labels = pd.read_csv(os.path.join(DATA, "train_labels.csv"))
    test = pd.read_csv(os.path.join(DATA, "test_values.csv"))
    y = labels.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int) - 1

    def load_std(key):
        return (norm(np.load(os.path.join(PROB, key + "__oof.npy"))),
                norm(np.load(os.path.join(PROB, key + "__test.npy"))))

    def load_raw(path):
        return norm(np.load(os.path.join(RAW, path)))

    def score(o):
        return (float(f1_score(y, o.argmax(1), average="micro")),
                float(log_loss(y, o, labels=[0, 1, 2])))

    # (显示名, 槽位, 页面 CV, 加载器, 是否融合体)
    SPEC = [
        ("lgb_deep", "①", 0.75499, lambda: load_std("b__lgb_deep"), False),
        ("xgb_d9", "①", 0.75490, lambda: load_std("b__xgb_d9"), False),
        ("xgb(d8)", "①", 0.75457, lambda: load_std("b__xgb"), False),
        ("f3_ensemble", "①", 0.75531, lambda: load_std("b__f3ens"), True),
        ("f3_v2_et", "①", 0.75455, lambda: load_std("b__f3v2et"), False),
        ("f4_final", "①", 0.75265, lambda: load_std("b__f4final"), True),

        ("v3_ff75_82", "②", 0.75593, lambda: (load_raw("oof_probs_v3et_tegeo_ff75_82.npy"),
                                               load_raw("tests_probs_v3et_tegeo_ff75_82.npy")), False),
        ("v3_lr03_81", "②", 0.75591, lambda: (load_raw("oof_probs_v3et_tegeo_lr03_81.npy"),
                                              load_raw("tests_probs_v3et_tegeo_lr03_81.npy")), False),
        ("v3_l128_83", "②", 0.75556, lambda: (load_raw("oof_probs_v3et_tegeo_l128_83.npy"),
                                              load_raw("tests_probs_v3et_tegeo_l128_83.npy")), False),
        ("v3_tegeo_80", "②", 0.75538, lambda: (load_raw("oof_probs_v3et_tegeo_80.npy"),
                                              load_raw("tests_probs_v3et_tegeo_80.npy")), False),
        ("v3_l192_85", "②", 0.75532, lambda: (load_raw("oof_probs_v3et_tegeo_l192_85.npy"),
                                              load_raw("tests_probs_v3et_tegeo_l192_85.npy")), False),
        ("v3et_77", "②", 0.75528, lambda: (load_raw("oof_probs_v3et_77.npy"),
                                          load_raw("tests_probs_v3et_77.npy")), False),
        ("v3et_te_77", "②", 0.75477, lambda: (load_raw("oof_probs_v3et_te_77.npy"),
                                             load_raw("tests_probs_v3et_te_77.npy")), False),
        ("v3ova_51", "②", 0.75414, lambda: (load_raw("oof_probs_v3ova_51.npy"),
                                           load_raw("tests_probs_v3ova_51.npy")), False),
        ("v3ord_11", "②", 0.75401, lambda: (load_raw("oof_probs_v3ord_11.npy"),
                                           load_raw("tests_probs_v3ord_11.npy")), False),

        ("c3", "④", 0.75365, lambda: (load_raw("artifacts/lgbm_c3_oof_probs.npy"),
                                      load_raw("artifacts/lgbm_c3_test_probs.npy")), False),
        ("xgb(s42)", "④", 0.75429, lambda: load_std("f4__xgb"), False),
        ("xgb_s7", "④", 0.75423, lambda: load_std("f4__xgb2"), False),
        ("xgb_small", "④", 0.75316, lambda: load_std("f4__xgb3"), False),
        ("r2_blend", "④", 0.75265, lambda: (load_raw("artifacts/final_oof_probs.npy"),
                                            load_raw("artifacts/final_test_probs.npy")), True),

        ("champion4", "⑥", 0.75253, lambda: load_std("f2__final4"), True),
        ("lgbm_fine_te", "⑥", None, lambda: (load_raw("runs/oof_proba_lgbm_fine_te.npy"),
                                             load_raw("runs/test_proba_lgbm_fine_te.npy")), False),
        ("lgbm_v2_w20", "⑥", None, lambda: load_std("f1__w20"), False),
    ]

    print(f"{'name':16s} {'slot':4s} {'CV':>9s} {'页面':>9s} {'Δ':>9s}")
    members = []
    for name, slot, cv_page, loader, is_fusion in SPEC:
        o, t = loader()
        assert o.shape[0] == len(y), (name, o.shape)
        assert t.shape[0] == len(test), (name, t.shape)
        f1, ll = score(o)
        d = "" if cv_page is None else f"{f1 - cv_page:+.5f}"
        flag = "  [融合体]" if is_fusion else ""
        print(f"{name:16s} {slot:4s} {f1:.5f} {cv_page if cv_page else '   —':>9} {d:>9}{flag}")
        members.append(dict(name=name, slot=slot, cv=round(f1, 6),
                            page_cv=cv_page, fusion=is_fusion, o=o, t=t))

    base_o = np.mean([load_std(k)[0] for k in
                      ["f1__hill9", "f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__r7"]], 0)
    base_f1, base_ll = score(base_o)

    pools = {
        "all23": members,
        "atom19": [m for m in members if not m["fusion"]],
    }
    res = {}
    print()
    for pname, pool in pools.items():
        o = np.mean([m["o"] for m in pool], 0)
        f1, ll = score(o)
        res[pname] = dict(n=len(pool), cv_f1=round(f1, 6), cv_ll=round(ll, 6),
                          d_vs_base=round(f1 - base_f1, 6),
                          members=[m["name"] for m in pool])
        print(f"[{pname:7s} n={len(pool):2d}]  F1={f1:.5f}  LL={ll:.5f}  Δ={f1-base_f1:+.5f}")

    print(f"\n[BASE core6r7] F1={base_f1:.5f} LL={base_ll:.5f}")

    # 分折 + argmax 差异
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    o23 = np.mean([m["o"] for m in members], 0)
    fb, fa = [], []
    print("\nfold   base_f1   all23_f1   base_ll  all23_ll")
    for i, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        b1 = f1_score(y[va], base_o[va].argmax(1), average="micro")
        a1 = f1_score(y[va], o23[va].argmax(1), average="micro")
        bl = log_loss(y[va], base_o[va], labels=[0, 1, 2])
        al = log_loss(y[va], o23[va], labels=[0, 1, 2])
        fb.append(b1); fa.append(a1)
        print(f"  {i}   {b1:.5f}   {a1:.5f}    {bl:.5f}   {al:.5f}")
    print(f"all23 better on {sum(a > b for a, b in zip(fa, fb))}/5 folds")
    diff = int((base_o.argmax(1) != o23.argmax(1)).sum())
    print(f"argmax differs on {diff} / {len(y)} rows ({diff/len(y)*100:.3f}%)")

    res["base"] = dict(cv_f1=round(base_f1, 6), cv_ll=round(base_ll, 6))
    res["fold_check"] = dict(base=[round(v, 6) for v in fb], all23=[round(v, 6) for v in fa],
                             wins=sum(a > b for a, b in zip(fa, fb)),
                             argmax_diff=diff)
    res["singles"] = [dict(name=m["name"], slot=m["slot"], cv=m["cv"], page_cv=m["page_cv"],
                           fusion=m["fusion"]) for m in members]
    json.dump(res, open(os.path.join(OUT, "pool23.json"), "w"), indent=2, ensure_ascii=False)
    print("\nwrote", os.path.join(OUT, "pool23.json"))


if __name__ == "__main__":
    main()
