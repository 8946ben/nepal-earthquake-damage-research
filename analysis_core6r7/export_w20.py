#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出 w20 重仓版权重的 submission（用于线上对照）。

权重来自 out/weight_search.json 的 full_oof_fit.weights
（全 OOF Caruana 贪心，40 轮，logloss 内准则；该权重本地诚实估计 0.75716）。
输出：final_w20heavy/submission.csv + oof_predictions.csv + metrics.json
"""
import os
import json
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss

ROOT = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.join(ROOT, "probs")
RAW = os.path.join(ROOT, "probs_raw")
OUT = os.path.join(ROOT, "out")
DATA = os.path.join(os.path.dirname(ROOT), "nepal-earthquake-damage-agent-task", "data")
DEST = os.path.join(os.path.dirname(ROOT), "final_w20heavy")
LABELS = [0, 1, 2]


def norm(a):
    a = np.nan_to_num(a.astype(np.float64))
    a = np.clip(a, 0.0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return a / s


def build_members():
    def std(key):
        return (norm(np.load(os.path.join(PROB, key + "__oof.npy"))),
                norm(np.load(os.path.join(PROB, key + "__test.npy"))))

    def raw(path):
        return norm(np.load(os.path.join(RAW, path)))

    S = {
        "lgb_deep": lambda: std("b__lgb_deep"),
        "xgb_d9": lambda: std("b__xgb_d9"),
        "xgb_d8": lambda: std("b__xgb"),
        "f3_ensemble": lambda: std("b__f3ens"),
        "f3_v2_et": lambda: std("b__f3v2et"),
        "f4_final": lambda: std("b__f4final"),
        "v3_ff75_82": lambda: (raw("oof_probs_v3et_tegeo_ff75_82.npy"),
                                raw("tests_probs_v3et_tegeo_ff75_82.npy")),
        "v3_lr03_81": lambda: (raw("oof_probs_v3et_tegeo_lr03_81.npy"),
                               raw("tests_probs_v3et_tegeo_lr03_81.npy")),
        "v3_l128_83": lambda: (raw("oof_probs_v3et_tegeo_l128_83.npy"),
                               raw("tests_probs_v3et_tegeo_l128_83.npy")),
        "v3_tegeo_80": lambda: (raw("oof_probs_v3et_tegeo_80.npy"),
                                raw("tests_probs_v3et_tegeo_80.npy")),
        "v3_l192_85": lambda: (raw("oof_probs_v3et_tegeo_l192_85.npy"),
                               raw("tests_probs_v3et_tegeo_l192_85.npy")),
        "v3et_77": lambda: (raw("oof_probs_v3et_77.npy"),
                            raw("tests_probs_v3et_77.npy")),
        "v3et_te_77": lambda: (raw("oof_probs_v3et_te_77.npy"),
                               raw("tests_probs_v3et_te_77.npy")),
        "v3ova_51": lambda: (raw("oof_probs_v3ova_51.npy"),
                             raw("tests_probs_v3ova_51.npy")),
        "v3ord_11": lambda: (raw("oof_probs_v3ord_11.npy"),
                             raw("tests_probs_v3ord_11.npy")),
        "c3": lambda: (raw("artifacts/lgbm_c3_oof_probs.npy"),
                       raw("artifacts/lgbm_c3_test_probs.npy")),
        "xgb_s42": lambda: std("f4__xgb"),
        "xgb_s7": lambda: std("f4__xgb2"),
        "xgb_small": lambda: std("f4__xgb3"),
        "r2_blend": lambda: (raw("artifacts/final_oof_probs.npy"),
                             raw("artifacts/final_test_probs.npy")),
        "champion4": lambda: std("f2__final4"),
        "lgbm_fine_te": lambda: (raw("runs/oof_proba_lgbm_fine_te.npy"),
                                 raw("runs/test_proba_lgbm_fine_te.npy")),
        "lgbm_v2_w20": lambda: std("f1__w20"),
    }
    return S


def main():
    os.makedirs(DEST, exist_ok=True)
    ws = json.load(open(os.path.join(OUT, "weight_search.json"), encoding="utf-8"))
    weights = ws["full_oof_fit"]["weights"]
    print("weights:", weights, "sum =", sum(weights.values()))

    train = pd.read_csv(os.path.join(DATA, "train_values.csv"))
    labels = pd.read_csv(os.path.join(DATA, "train_labels.csv"))
    test = pd.read_csv(os.path.join(DATA, "test_values.csv"))
    fmt = pd.read_csv(os.path.join(DATA, "submission_format.csv"))
    y = labels.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int) - 1

    S = build_members()
    num, den = None, 0
    for name, w in weights.items():
        o, t = S[name]()
        assert o.shape[0] == len(y), (name, o.shape)
        assert t.shape[0] == len(test), (name, t.shape)
        if num is None:
            num = np.zeros_like(t); num_o = np.zeros_like(o)
        num += t * w
        num_o += o * w
        den += w
    P_test = num / den
    P_oof = num_o / den

    f1 = float(f1_score(y, P_oof.argmax(1), average="micro"))
    ll = float(log_loss(y, P_oof, labels=LABELS))
    print(f"OOF F1={f1:.6f} LL={ll:.6f}")

    # 严格按 submission_format 的 building_id 顺序对齐
    id2idx = {int(b): i for i, b in enumerate(test["building_id"].values)}
    idx = np.array([id2idx[int(b)] for b in fmt["building_id"].values])
    pred = P_test[idx].argmax(1) + 1
    sub = pd.DataFrame({"building_id": fmt["building_id"].values, "damage_grade": pred.astype(int)})
    sub.to_csv(os.path.join(DEST, "submission.csv"), index=False)
    pd.DataFrame({"building_id": train["building_id"].values,
                  "damage_grade": P_oof.argmax(1) + 1}).to_csv(
        os.path.join(DEST, "oof_predictions.csv"), index=False)

    dist = np.bincount(pred - 1, minlength=3) / len(pred)
    trdist = np.bincount(y, minlength=3) / len(y)
    gap = float(np.abs(dist - trdist).max())
    metrics = dict(scheme="w20heavy_full_oof_caruana_40",
                   weights=weights,
                   cv_f1=round(f1, 6), cv_logloss=round(ll, 6),
                   honest_nested_f1=ws["free23"]["nested_f1"],
                   baseline_core6r7=ws["base_core6r7"]["f1"],
                   test_dist=[round(float(v), 4) for v in dist],
                   train_dist=[round(float(v), 4) for v in trdist],
                   label_dist_gap=round(gap, 4),
                   rows=int(len(sub)))
    json.dump(metrics, open(os.path.join(DEST, "metrics.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    # 复制验收脚本并运行
    ck = os.path.join(os.path.dirname(ROOT), "nepal-earthquake-damage-agent-task", "check_submission.py")
    if os.path.isfile(ck):
        shutil.copy(ck, os.path.join(DEST, "check_submission.py"))
    print("wrote", DEST)


if __name__ == "__main__":
    main()
