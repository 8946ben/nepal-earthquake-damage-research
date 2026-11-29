# -*- coding: utf-8 -*-
"""B 结构强化：保留等权六槽，只把被替换的槽升级为四划分袋装。"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

A = "/workspace/r16_assets"
DATA = "/workspace/data"
BASE_CV = 0.7572342393160425


def norm(a):
    a = np.clip(np.nan_to_num(a.astype(np.float64)), 0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return a / s


def load(n):
    return norm(np.load(os.path.join(A, n)))


tr = pd.read_csv(f"{DATA}/train_values.csv", usecols=["building_id"])
lb = pd.read_csv(f"{DATA}/train_labels.csv")
y = lb.set_index("building_id").reindex(tr.building_id).damage_grade.to_numpy() - 1
SLOTS = ["p1_hill9", "p2_final9", "p3_ff75", "p4_blend4", "p5_xgb", "p6_chirui_r7"]
P = {s: norm(np.load(f"/workspace/baseline/probs/{s}_oof.npy")) for s in SLOTS}
core_o = norm(np.mean([P[s] for s in SLOTS], 0))
S = ["", "_s2024", "_s7", "_s11"]
fwd_o = norm(np.mean([load(f"oof_probs_fwd{s}.npy") for s in S], 0))
clw_o = norm(np.mean([load(f"oof_probs_clw{s}.npy") for s in S], 0))
meta_o = load("oof_meta.npy")

fold = np.zeros(len(y), np.int8)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
    fold[va] = k
base_ok = core_o.argmax(1) == y


def rep(p, name, boot=600):
    ok = p.argmax(1) == y
    per = [int(ok[fold == k].sum() - base_ok[fold == k].sum()) for k in range(5)]
    rng = np.random.default_rng(7)
    d = []
    pv = p.argmax(1)
    for _ in range(boot):
        idx = rng.integers(0, len(y), len(y))
        d.append((pv[idx] == y[idx]).sum() - (core_o.argmax(1)[idx] == y[idx]).sum())
    d = np.array(d)
    return {"name": name, "cv": float(f1_score(y, pv, average="micro")),
            "net": int(ok.sum() - base_ok.sum()), "fold_net": per,
            "pos": int(sum(1 for v in per if v > 0)),
            "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def build(repl, extra=None):
    Q = dict(P)
    Q.update(repl)
    L = [Q[s] for s in SLOTS]
    if extra is not None:
        L.append(extra)
    return norm(np.mean(L, 0))


rows = []
rows.append(rep(build({}), "core6_baseline"))
rows.append(rep(build({"p4_blend4": clw_o, "p6_chirui_r7": fwd_o}), "B_bag4"))
rows.append(rep(build({"p4_blend4": clw_o, "p6_chirui_r7": fwd_o, "p2_final9": fwd_o}), "B2_p2p4p6"))
rows.append(rep(build({"p4_blend4": clw_o, "p6_chirui_r7": fwd_o, "p5_xgb": clw_o}), "B3_p4p5p6"))
rows.append(rep(build({"p4_blend4": clw_o, "p6_chirui_r7": fwd_o, "p3_ff75": fwd_o}), "B4_p3p4p6"))
rows.append(rep(build({"p4_blend4": clw_o, "p6_chirui_r7": fwd_o}, extra=meta_o), "B_add7_meta"))
rows.append(rep(build({"p4_blend4": clw_o, "p6_chirui_r7": fwd_o}, extra=clw_o), "B_add7_clw"))
rows.append(rep(build({"p4_blend4": clw_o, "p6_chirui_r7": fwd_o}, extra=fwd_o), "B_add7_fwd"))
# 混合 meta 的软融合（不新增席位）
for wm in (0.10, 0.20, 0.30):
    B = build({"p4_blend4": clw_o, "p6_chirui_r7": fwd_o})
    rows.append(rep(norm((1 - wm) * B + wm * meta_o), f"B_mixmeta{wm:.2f}"))

rows.sort(key=lambda r: -r["cv"])
json.dump(rows, open(os.path.join(A, "bplus.json"), "w"), indent=1)
for r in rows:
    print(f'{r["name"]:18s} cv={r["cv"]:.8f} net={r["net"]:+5d} folds={r["fold_net"]} pos={r["pos"]} ci=[{r["ci"][0]:.0f},{r["ci"][1]:.0f}]')
