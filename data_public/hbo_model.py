#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""层级双因子有序模型 v2（HBO-2）。

logit_k = alpha_k + theta_v + Interact(v, building) + MLP(x)
- theta_v：村庄（geo3）潜在烈度，向父级 geo2 层级收缩
- building 表示：8 个类别字段独立嵌入 + 结构位掩码嵌入，经小 MLP 压到 d 维
- Interact = u_v · W·building（村庄×建筑低秩交互，捕捉"这个村的这类房子特别脆"）
- MLP(x)：5 个数值特征
- 有序输出：P(y>=2)、P(y>=3) 共享 base，间隔 softplus 保证单调

用法：
  python3 hbo_model.py --data-dir /content/data --out-dir /content/out [--quick]
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer

CATS = ["land_surface_condition", "foundation_type", "roof_type", "ground_floor_type",
        "other_floor_type", "position", "plan_configuration", "legal_ownership_status"]
NUM = ["age_clean", "area_percentage", "height_percentage", "count_floors_pre_eq", "count_families"]


def norm_p(p):
    p = np.clip(np.nan_to_num(p), 1e-9, None)
    return p / p.sum(1, keepdims=True)


def load(data_dir):
    tr = pd.read_csv(f"{data_dir}/train_values.csv")
    te = pd.read_csv(f"{data_dir}/test_values.csv")
    lb = pd.read_csv(f"{data_dir}/train_labels.csv")
    y = lb.set_index("building_id").reindex(tr.building_id).damage_grade.to_numpy() - 1
    return tr, te, y


def build(tr, te):
    ntr = len(tr)
    full = pd.concat([tr, te], ignore_index=True)
    sup_cols = [c for c in tr.columns if c.startswith("has_superstructure")]
    struct = (full[sup_cols].to_numpy().astype(np.int64) * (1 << np.arange(len(sup_cols)))).sum(1)
    struct = pd.factorize(struct)[0]
    cats = [pd.factorize(full[c])[0] for c in CATS]
    cards = [int(c.max()) + 1 for c in cats]
    g3 = pd.factorize(full.geo_level_3_id.to_numpy())[0]
    g2 = pd.factorize(full.geo_level_2_id.to_numpy())[0]
    age = full.age.to_numpy().astype(np.float64)
    age = np.where(age > 100, 60.0, age)
    area = full.area_percentage.to_numpy().astype(np.float64)
    height = full.height_percentage.to_numpy().astype(np.float64)
    floors = full.count_floors_pre_eq.to_numpy().astype(np.float64)
    fam = full.count_families.to_numpy().astype(np.float64)
    sup = full[sup_cols].to_numpy().astype(np.float32)
    sec_cols = [c for c in tr.columns if c.startswith("has_secondary_use")]
    sec = full[sec_cols].to_numpy().astype(np.float32) if sec_cols else np.zeros((len(full), 1), np.float32)
    extra = np.column_stack([
        area / np.maximum(height, 1), height / np.maximum(floors, 1),
        area * floors / 100.0, fam / np.maximum(floors, 1),
        (age == 0).astype(np.float64), (area >= 100).astype(np.float64),
    ])
    X = np.column_stack([age, area, height, floors, fam, extra, sup, sec])
    X = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                            random_state=42).fit_transform(X).astype(np.float32)
    parent = np.zeros(g3.max() + 1, dtype=np.int64)
    parent[g3] = g2
    s = slice(0, ntr)
    out = {
        "v_tr": g3[s], "p_tr": g2[s], "cats_tr": [c[s] for c in cats], "st_tr": struct[s], "x_tr": X[s],
        "v_te": g3[ntr:], "p_te": g2[ntr:], "cats_te": [c[ntr:] for c in cats], "st_te": struct[ntr:], "x_te": X[ntr:],
        "n3": int(g3.max()) + 1, "n2": int(g2.max()) + 1, "n_struct": int(struct.max()) + 1,
        "parent": parent, "cards": cards, "ntr": ntr, "nte": len(te), "sup_n": len(sup_cols),
    }
    return out


class HBO(nn.Module):
    def __init__(self, n3, n2, n_struct, cards, n_num, r=8, d=16, pdrop=0.1):
        super().__init__()
        self.theta = nn.Embedding(n3, 1)
        self.theta2 = nn.Embedding(n2, 1)
        self.cat_emb = nn.ModuleList([nn.Embedding(c, d) for c in cards])
        self.st_emb = nn.Embedding(n_struct, d)
        self.bld = nn.Sequential(nn.Linear(d * (len(cards) + 1), 64), nn.ReLU(),
                                 nn.Dropout(pdrop), nn.Linear(64, d), nn.ReLU())
        self.u = nn.Embedding(n3, r)
        self.w = nn.Linear(d, r)
        self.mlp = nn.Sequential(nn.Linear(n_num, 128), nn.ReLU(), nn.Dropout(pdrop),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Dropout(pdrop),
                                 nn.Linear(64, 1))
        self.c = nn.Parameter(torch.zeros(1))
        self.dsep = nn.Parameter(torch.zeros(1))
        for e in (self.theta, self.theta2, self.u):
            nn.init.normal_(e.weight, 0, 0.01)

    def forward(self, v, cats, st, x):
        e = torch.cat([emb(c) for emb, c in zip(self.cat_emb, cats)] + [self.st_emb(st)], 1)
        b = self.bld(e)
        inter = (self.u(v) * self.w(b)).sum(1, keepdim=True)
        base = self.theta(v) + inter + self.mlp(x)
        gap = F.softplus(self.dsep) + 1e-3
        p_ge2 = torch.sigmoid(self.c + gap + base)
        p_ge3 = torch.sigmoid(self.c - gap + base)
        return torch.cat([1 - p_ge2, p_ge2 - p_ge3, p_ge3], 1)

    def hier_reg(self, parent_t):
        return ((self.theta.weight.squeeze(1) - self.theta2.weight[parent_t].squeeze(1)) ** 2).mean()


def run(data_dir, out_dir, quick=False, epochs=40, lam=0.01, rank=8, lr=2e-3, bs=4096):
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, te, y = load(data_dir)
    B = build(tr, te)
    ntr, nte = B["ntr"], B["nte"]
    print(f"device={dev} n3={B['n3']} n2={B['n2']} n_struct={B['n_struct']} cards={B['cards']}", flush=True)

    def T(arr, dt=torch.long):
        return torch.tensor(arr, device=dev, dtype=dt)

    v_tr, st_tr, x_tr = T(B["v_tr"]), T(B["st_tr"]), T(B["x_tr"], torch.float32)
    c_tr = [T(c) for c in B["cats_tr"]]
    yt = T(y)
    v_te, st_te, x_te = T(B["v_te"]), T(B["st_te"]), T(B["x_te"], torch.float32)
    c_te = [T(c) for c in B["cats_te"]]
    parent_t = T(B["parent"])
    x_num = x_tr.shape[1]

    oof = np.zeros((ntr, 3), np.float64)
    test_acc = np.zeros((nte, 3), np.float64)
    fold_f1, fold_auc, fold_best = [], [], []
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    nfold = 1 if quick else 5
    for k, (itr, iva) in enumerate(skf.split(np.zeros(ntr), y)):
        if k >= nfold:
            break
        t0 = time.time()
        model = HBO(B["n3"], B["n2"], B["n_struct"], B["cards"], x_num, rank).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        it = T(itr); iv = T(iva)
        best_acc, best_pv, best_ep = -1, None, -1
        for ep in range(epochs):
            model.train()
            perm = it[torch.randperm(len(it), device=dev)]
            for s in range(0, len(perm), bs):
                b = perm[s:s + bs]
                p = model(v_tr[b], [c[b] for c in c_tr], st_tr[b], x_tr[b])
                loss = F.nll_loss(torch.log(p + 1e-9), yt[b]) + lam * model.hier_reg(parent_t)
                opt.zero_grad(); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                pv = model(v_tr[iv], [c[iv] for c in c_tr], st_tr[iv], x_tr[iv]).cpu().numpy()
            acc = float((pv.argmax(1) == y[iva]).mean())
            if acc > best_acc:
                best_acc, best_pv, best_ep = acc, pv.copy(), ep
        with torch.no_grad():
            pte_k = model(v_te, [c for c in c_te], st_te, x_te).cpu().numpy()
        oof[iva] = norm_p(best_pv)
        test_acc += norm_p(pte_k)
        m23 = np.isin(y[iva], [1, 2])
        try:
            auc = roc_auc_score((y[iva][m23] == 2).astype(int),
                                best_pv[m23, 2] / np.maximum(best_pv[m23, 1] + best_pv[m23, 2], 1e-9))
        except Exception:
            auc = float("nan")
        fold_f1.append(float(f1_score(y[iva], best_pv.argmax(1), average="micro")))
        fold_auc.append(float(auc)); fold_best.append(best_ep)
        print(f"fold{k} acc={best_acc:.6f} auc23={auc:.4f} best_ep={best_ep} {time.time()-t0:.0f}s", flush=True)

    mask = np.ones(ntr, bool) if not quick else (oof.sum(1) > 0)
    cv = float(f1_score(y[mask], oof[mask].argmax(1), average="micro"))
    res = {"model": "HBO-2", "n3": B["n3"], "n2": B["n2"], "n_struct": B["n_struct"],
           "cards": B["cards"], "rank": rank, "epochs": epochs, "lam": lam,
           "hbo_cv": cv, "fold_f1": fold_f1, "fold_auc23": fold_auc, "best_epochs": fold_best, "quick": quick}
    if not quick:
        np.save(os.path.join(out_dir, "oof_probs_hbo.npy"), norm_p(oof).astype(np.float32))
        np.save(os.path.join(out_dir, "test_probs_hbo.npy"), norm_p(test_acc / 5).astype(np.float32))
    json.dump(res, open(os.path.join(out_dir, "hbo_metrics.json"), "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/content/data")
    ap.add_argument("--out-dir", default="/content/out")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--rank", type=int, default=8)
    a = ap.parse_args()
    run(a.data_dir, a.out_dir, a.quick, a.epochs, a.lam, a.rank)
