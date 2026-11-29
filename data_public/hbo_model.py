#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""层级双因子有序模型（Hierarchical Bilinear Ordinal, HBO）。

结构：logit = alpha_k + theta_v + beta_a + u_v·w_a + MLP(x)
- theta_v：村庄（geo3）潜在烈度，向父级 geo2 做层级收缩
- beta_a：建筑原型易损性（类别组合 + 结构位掩码 + 楼层分箱）
- u_v·w_a：村庄×原型的低秩交互（捕捉"这个村的这类房子特别脆"）
- MLP(x)：5 个数值特征的建筑级残差
- 有序输出：P(y>=2)、P(y>=3) 共用 base，间隔由 softplus 保证单调

用法（Colab / 本地通用）：
  python3 hbo_model.py --data-dir /content/data --out-dir /content/out
  python3 hbo_model.py ... --quick          # 只跑 fold0 门控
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
    bit = (full[sup_cols].to_numpy().astype(np.int64) * (1 << np.arange(len(sup_cols)))).sum(1)
    arch_key = (full[CATS].astype(str).agg("|".join, axis=1) + "|b" + pd.Series(bit).astype(str)
                + "|f" + full.count_floors_pre_eq.clip(1, 9).astype(str))
    arch = pd.factorize(arch_key)[0]
    g3 = full.geo_level_3_id.to_numpy().astype(np.int64)
    g2 = full.geo_level_2_id.to_numpy().astype(np.int64)
    g3 = pd.factorize(g3)[0]
    g2 = pd.factorize(g2)[0]
    # 数值
    age = full.age.to_numpy().astype(np.float64)
    age = np.where(age > 100, 60.0, age)
    X = np.column_stack([age, full.area_percentage.to_numpy(), full.height_percentage.to_numpy(),
                         full.count_floors_pre_eq.to_numpy(), full.count_families.to_numpy()])
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=42)
    X = qt.fit_transform(np.vstack([X[:ntr], X[ntr:]])).astype(np.float32)
    # geo3 -> geo2 父索引
    parent = np.zeros(g3.max() + 1, dtype=np.int64)
    for v in range(len(g3)):
        parent[g3[v]] = g2[v]
    return (g3[:ntr], g2[:ntr], arch[:ntr], X[:ntr],
            g3[ntr:], g2[ntr:], arch[ntr:], X[ntr:],
            int(g3.max()) + 1, int(g2.max()) + 1, int(arch.max()) + 1, parent, len(tr), len(te))


class HBO(nn.Module):
    def __init__(self, n3, n2, na, n_num, r=4):
        super().__init__()
        self.theta = nn.Embedding(n3, 1)
        self.theta2 = nn.Embedding(n2, 1)
        self.beta = nn.Embedding(na, 1)
        self.u = nn.Embedding(n3, r)
        self.w = nn.Embedding(na, r)
        self.mlp = nn.Sequential(nn.Linear(n_num, 64), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.c = nn.Parameter(torch.zeros(1))
        self.d = nn.Parameter(torch.zeros(1))
        for e in (self.theta, self.theta2, self.beta, self.u, self.w):
            nn.init.normal_(e.weight, 0, 0.01)

    def forward(self, v, p2, a, x):
        base = self.theta(v) + self.beta(a) + (self.u(v) * self.w(a)).sum(1, keepdim=True) + self.mlp(x)
        gap = F.softplus(self.d) + 1e-3
        p_ge2 = torch.sigmoid(self.c + gap + base)
        p_ge3 = torch.sigmoid(self.c - gap + base)
        return torch.cat([1 - p_ge2, p_ge2 - p_ge3, p_ge3], 1)

    def hier_reg(self, parent_t):
        return ((self.theta.weight.squeeze(1) - self.theta2.weight[parent_t].squeeze(1)) ** 2).mean()


def run(data_dir, out_dir, quick=False, epochs=30, lam=0.01, r=4, lr=2e-3, bs=4096):
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, te, y = load(data_dir)
    (v_tr, p_tr, a_tr, x_tr, v_te, p_te, a_te, x_te, n3, n2, na, parent, ntr, nte) = build(tr, te)
    print(f"device={dev} n3={n3} n2={n2} na={na} ntr={ntr}", flush=True)

    vt = torch.tensor(v_tr, device=dev); pt = torch.tensor(p_tr, device=dev)
    at = torch.tensor(a_tr, device=dev); xt = torch.tensor(x_tr, device=dev)
    yt = torch.tensor(y, device=dev)
    vte = torch.tensor(v_te, device=dev); pte = torch.tensor(p_te, device=dev)
    ate = torch.tensor(a_te, device=dev); xte = torch.tensor(x_te, device=dev)
    parent_t = torch.tensor(parent, device=dev)

    oof = np.zeros((ntr, 3), np.float64)
    test_acc = np.zeros((nte, 3), np.float64)
    fold_f1, fold_auc = [], []
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    nfold = 1 if quick else 5
    for k, (itr, iva) in enumerate(skf.split(np.zeros(ntr), y)):
        if k >= nfold:
            break
        t0 = time.time()
        model = HBO(n3, n2, na, len(NUM), r).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        it = torch.tensor(itr, device=dev); iv = torch.tensor(iva, device=dev)
        best = None
        for ep in range(epochs):
            model.train()
            perm = it[torch.randperm(len(it), device=dev)]
            tot = 0.0
            for s in range(0, len(perm), bs):
                b = perm[s:s + bs]
                p = model(vt[b], pt[b], at[b], xt[b])
                loss = F.nll_loss(torch.log(p + 1e-9), yt[b]) + lam * model.hier_reg(parent_t)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss) * len(b)
            model.eval()
            with torch.no_grad():
                pv = model(vt[iv], pt[iv], at[iv], xt[iv]).cpu().numpy()
            acc = float((pv.argmax(1) == y[iva]).mean())
            if best is None or acc > best[0]:
                best = (acc, pv.copy(), model.state_dict())
        with torch.no_grad():
            pte_k = model(vte, pte, ate, xte).cpu().numpy()
        oof[iva] = norm_p(best[1])
        test_acc += norm_p(pte_k)
        f1k = f1_score(y[iva], best[1].argmax(1), average="micro")
        m23 = np.isin(y[iva], [1, 2])
        try:
            auc = roc_auc_score((y[iva][m23] == 2).astype(int),
                                best[1][m23, 2] / np.maximum(best[1][m23, 1] + best[1][m23, 2], 1e-9))
        except Exception:
            auc = float("nan")
        fold_f1.append(float(f1k)); fold_auc.append(float(auc))
        print(f"fold{k} acc={acc:.6f} f1={f1k:.6f} auc23={auc:.4f} {time.time()-t0:.0f}s", flush=True)
    mask = np.zeros(ntr, bool)
    mask[:] = (oof.sum(1) > 0) if quick else True
    cv = float(f1_score(y[mask], oof[mask].argmax(1), average="micro"))
    res = {"model": "HBO", "n3": n3, "n2": n2, "na": na, "rank": r, "epochs": epochs, "lam": lam,
           "hbo_cv": cv, "fold_f1": fold_f1, "fold_auc23": fold_auc,
           "fold_f1_mean": float(np.mean(fold_f1)), "quick": quick}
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
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--rank", type=int, default=4)
    a = ap.parse_args()
    run(a.data_dir, a.out_dir, a.quick, a.epochs, a.lam, a.rank)
