# -*- coding: utf-8 -*-
"""B 结构强化版提交文件（test 侧与 OOF 同口径：纯四划分折内袋装）。"""
import json
import os

import numpy as np
import pandas as pd

A = "/workspace/r16_assets"
DATA = "/workspace/data"


def norm(a):
    a = np.clip(np.nan_to_num(a.astype(np.float64)), 0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return a / s


def load(n):
    return norm(np.load(os.path.join(A, n)))


te = pd.read_csv(f"{DATA}/test_values.csv", usecols=["building_id"])
fmt = pd.read_csv(f"{DATA}/submission_format.csv", usecols=["building_id"])
SLOTS = ["p1_hill9", "p2_final9", "p3_ff75", "p4_blend4", "p5_xgb", "p6_chirui_r7"]
T = {s: norm(np.load(f"/workspace/baseline/probs/{s}_test.npy")) for s in SLOTS}
S = ["", "_s2024", "_s7", "_s11"]
fwd_t = norm(np.mean([load(f"test_probs_fwd{s}.npy") for s in S], 0))
clw_t = norm(np.mean([load(f"test_probs_clw{s}.npy") for s in S], 0))


def build(repl):
    Q = dict(T)
    Q.update(repl)
    return norm(np.mean([Q[s] for s in SLOTS], 0))


cands = {
    "B3": build({"p4_blend4": clw_t, "p5_xgb": clw_t, "p6_chirui_r7": fwd_t}),
    "B4": build({"p3_ff75": fwd_t, "p4_blend4": clw_t, "p6_chirui_r7": fwd_t}),
    "B1": build({"p4_blend4": clw_t, "p6_chirui_r7": fwd_t}),
}
meta = {}
for name, p in cands.items():
    df = pd.DataFrame({"building_id": te.building_id, "damage_grade": p.argmax(1) + 1})
    assert len(df) == 86868 and np.array_equal(df.building_id.to_numpy(), fmt.building_id.to_numpy())
    assert set(df.damage_grade.unique()) <= {1, 2, 3}
    df.to_csv(f"/workspace/r16_assets/sub_{name}.csv", index=False)
    meta[name] = {"rows": len(df), "share": np.bincount(p.argmax(1), minlength=3).tolist()}
    print(name, meta[name])
print("B3 vs B1 argmax agree", float((cands["B3"].argmax(1) == cands["B1"].argmax(1)).mean()))
print("B3 vs E argmax agree", float((cands["B3"].argmax(1) == load("test_probs_E.npy").argmax(1)).mean()) if os.path.exists(os.path.join(A, "test_probs_E.npy")) else "n/a")
json.dump(meta, open(os.path.join(A, "bplus_subs.json"), "w"), indent=1)
