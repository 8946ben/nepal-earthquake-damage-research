#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全新成员：v3 特征 + MLP（不同模型族，验证神经网络能否提供可迁移的增量）。

- 特征：feat_select 的 v3 缓存（201 列，无目标编码，避免折外泄漏）；
- 模型：PyTorch MLP（无嵌入，纯数值）；
- 折划分：StratifiedKFold(5, shuffle=True, random_state=42)。
"""
import os
import json
import time
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold

import ga_lib as L

CACHE = os.path.join(L.BASE, "experiments", "core6r7_uplift", "feat_select",
                     "out", "cache_v3.pkl")


class MLP(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(128, 3),
        )

    def forward(self, x):
        return self.net(x)


def to_matrix(df, cols):
    """数值列直取；类别列 one-hot；geo 原始 id 已在调用方剔除。"""
    parts = []
    for c in cols:
        s = df[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            codes = s.cat.codes.to_numpy()
            card = len(s.cat.categories)
            oh = np.zeros((len(df), card), dtype=np.float32)
            m = codes >= 0
            oh[np.arange(len(df))[m], codes[m]] = 1.0
            parts.append(oh)
        else:
            parts.append(s.to_numpy(dtype=np.float32)[:, None])
    a = np.concatenate(parts, 1)
    a[~np.isfinite(a)] = np.nan
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tag", default="nn_v3")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = pd.read_pickle(CACHE)
    X, Xt, y = d["X"], d["Xt"], d["y"].astype(int)
    assert np.array_equal(y, L.load_labels()), "cache y 与 train_labels 顺序不一致"
    cols = [c for c in d["cols"]
            if c not in ("geo_level_1_id", "geo_level_2_id", "geo_level_3_id")]
    A = to_matrix(X, cols)
    At = to_matrix(Xt, cols)
    print(f"features={A.shape[1]} train={A.shape[0]} test={At.shape[0]} device={dev} "
          f"nan_ratio={np.isnan(A).mean():.4f}")

    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    oof = np.zeros((len(y), 3), dtype=np.float32)
    test_p = np.zeros((len(At), 3), dtype=np.float64)
    metrics = {"tag": args.tag, "epochs": args.epochs, "batch": args.batch,
               "lr": args.lr, "n_features": int(A.shape[1]),
               "fold_f1": [], "fold_ll": []}

    t0 = time.time()
    for fi, (itr, iva) in enumerate(folds):
        torch.manual_seed(42 + fi)
        med = np.nanmedian(A[itr], axis=0)
        med[~np.isfinite(med)] = 0.0
        Atr = np.where(np.isnan(A), med, A)
        Ate = np.where(np.isnan(At), med, At)
        mu = Atr[itr].mean(0)
        sd = Atr[itr].std(0) + 1e-6
        Xtr = ((Atr - mu) / sd).astype(np.float32)
        Xte = ((Ate - mu) / sd).astype(np.float32)

        tt = torch.from_numpy(Xtr).to(dev)
        tt_te = torch.from_numpy(Xte).to(dev)
        yt = torch.from_numpy(y).to(dev)
        itr_t = torch.from_numpy(itr).to(dev)
        iva_t = torch.from_numpy(iva).to(dev)

        model = MLP(A.shape[1]).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        lossf = nn.CrossEntropyLoss()

        best_ll, best_state, stall = 1e9, None, 0
        for ep in range(args.epochs):
            model.train()
            perm = itr_t[torch.randperm(len(itr_t), device=dev)]
            for s in range(0, len(perm), args.batch):
                b = perm[s:s + args.batch]
                opt.zero_grad()
                loss = lossf(model(tt[b]), yt[b])
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                pv = torch.softmax(model(tt[iva_t]), 1).cpu().numpy()
            ll = float(-np.mean(np.log(np.clip(pv[np.arange(len(iva)), y[iva]], 1e-15, 1))))
            f1 = float((pv.argmax(1) == y[iva]).mean())
            if ll < best_ll - 1e-5:
                best_ll, stall = ll, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stall += 1
            if ep % 5 == 0 or ep == args.epochs - 1:
                print(f"  fold {fi} ep {ep:2d} valLL={ll:.5f} valF1={f1:.5f} best={best_ll:.5f}")
            if stall >= args.patience:
                break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pv = torch.softmax(model(tt[iva_t]), 1).cpu().numpy()
            pt = np.zeros((len(At), 3), dtype=np.float32)
            for s in range(0, len(At), 8192):
                pt[s:s + 8192] = torch.softmax(model(tt_te[s:s + 8192]), 1).cpu().numpy()
        oof[iva] = pv
        test_p += pt / len(folds)
        f1 = float((pv.argmax(1) == y[iva]).mean())
        ll = float(-np.mean(np.log(np.clip(pv[np.arange(len(iva)), y[iva]], 1e-15, 1))))
        metrics["fold_f1"].append(round(f1, 6))
        metrics["fold_ll"].append(round(ll, 6))
        print(f"[fold {fi}] F1={f1:.5f} LL={ll:.5f} ({time.time()-t0:.0f}s)")

    f1_all, ll_all = L.score(y, oof)
    metrics.update(oof_f1=round(f1_all, 6), oof_ll=round(ll_all, 6),
                   elapsed_sec=round(time.time() - t0, 1))
    dest = os.path.join(L.OUT, "new_members")
    os.makedirs(dest, exist_ok=True)
    np.save(os.path.join(dest, args.tag + "_oof.npy"), oof)
    np.save(os.path.join(dest, args.tag + "_test.npy"), test_p.astype(np.float32))
    json.dump(metrics, open(os.path.join(dest, args.tag + "_metrics.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"OOF F1={f1_all:.5f} LL={ll_all:.5f}")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
