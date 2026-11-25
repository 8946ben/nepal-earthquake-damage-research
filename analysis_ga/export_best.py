#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出 GA 探索中全 OOF 成绩最好的单次基因组，留档用（非当前最佳提交）。"""
import os
import json
import shutil

import numpy as np
import pandas as pd

import ga_lib as L


def main():
    pool = json.load(open(os.path.join(L.OUT, "pool.json"), encoding="utf-8"))
    names = [g["name"] for g in pool["genes"]]
    st = json.load(open(os.path.join(L.OUT, "stability.json"), encoding="utf-8"))
    best = st["single_best"]
    w = np.array(best["w"], dtype=np.float64)
    assert len(w) == len(names) and w.sum() > 0

    O = np.load(os.path.join(L.CACHE, "oof.npy"))
    T = np.load(os.path.join(L.CACHE, "test.npy"))
    y = L.load_labels()
    train = pd.read_csv(os.path.join(L.DATA, "train_values.csv"))
    test = pd.read_csv(os.path.join(L.DATA, "test_values.csv"))
    fmt = pd.read_csv(os.path.join(L.DATA, "submission_format.csv"))

    P_oof = np.tensordot(w.astype(np.float32), O, axes=(0, 0)) / w.sum()
    P_test = np.tensordot(w.astype(np.float32), T, axes=(0, 0)) / w.sum()
    f1, ll = L.score(y, P_oof)

    dest = os.path.join(L.ROOT, "final_ga")
    os.makedirs(dest, exist_ok=True)
    name = f"submission_ga_best_{f1:.6f}.csv"

    id2idx = {int(b): i for i, b in enumerate(test["building_id"].values)}
    idx = np.array([id2idx[int(b)] for b in fmt["building_id"].values])
    pred = P_test[idx].argmax(1) + 1
    sub = pd.DataFrame({"building_id": fmt["building_id"].values,
                        "damage_grade": pred.astype(int)})
    sub.to_csv(os.path.join(dest, name), index=False)
    pd.DataFrame({"building_id": train["building_id"].values,
                  "damage_grade": P_oof.argmax(1) + 1}).to_csv(
        os.path.join(dest, "oof_predictions.csv"), index=False)

    genome = {names[i]: int(v) for i, v in enumerate(w) if v > 0}
    metrics = dict(file=name, scheme="GA 20-run single best (full OOF)",
                   oof_f1=round(f1, 6), oof_logloss=round(ll, 6),
                   baseline_core6r7=0.757234,
                   delta_vs_core6r7=round(f1 - 0.757234, 6),
                   honest_procedure_delta=-0.000019,
                   genome=genome, weights_sum=int(w.sum()), rows=int(len(sub)),
                   note="全 OOF 拟合，含选择偏差；诚实评估未通过提交门槛，仅留档")
    json.dump(metrics, open(os.path.join(dest, "metrics.json"), "w"),
              indent=2, ensure_ascii=False)

    ck = os.path.join(L.BASE, "nepal-earthquake-damage-agent-task", "check_submission.py")
    if os.path.isfile(ck):
        shutil.copy(ck, os.path.join(dest, "check_submission.py"))

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("\nabsolute path:", os.path.join(dest, name))


if __name__ == "__main__":
    main()
