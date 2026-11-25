#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""混合神经网络成员：v3 特征 + geo 嵌入 + 缺失指示（最强形态的 NN 探测）。

目的：在“模型族不同”的前提下尽量把单模强度推到接近树模型，再检验融合增量。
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
from new_member_nn_v3 import CACHE, to_matrix

GEO = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]


class MixNet(nn.Module):
    def __init__(self, cards, d_num):
        super().__init__()
        dims = [min(16, max(4, int(round(c ** 0.3)))) for c in cards]
        self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cards, dims)])
        d_in = sum(dims) + d_num
        self.net = nn.Sequential(
            nn.Linear(d_in, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(128, 3),
        )

    def forward(self, xc, xn):
        e = [emb(xc[:, i]) for i, emb in enumerate(self.embs)]
        return self.net(torch.cat(e + [xn], dim=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tag", default="nn_mix")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = pd.read_pickle(CACHE)
    X, Xt, y = d["X"], d["Xt"], d["y"].astype(int)
    assert np.array_equal(y, L.load_labels())

    tr = pd.read_csv(os.path.join(L.DATA, "train_values.csv"))
    te = pd.read_csv(os.path.join(L.DATA, "test_values.csv"))
    full = pd.concat([tr[GEO], te[GEO]], axis=0)
    cards, ct, ce = [], [], []
    for c in GEO:
        cats = pd.Categorical(full[c]).categories
        cards.append(len(cats))
        ct.append(np.clip(pd.Categorical(tr[c], categories=cats).codes, 0, None))
        ce.append(np.clip(pd.Categorical(te[c], categories=cats).codes, 0, None))
    Xc = np.stack(ct, 1).astype(np.int64)
    Xc_te = np.stack(ce, 1).astype(np.int64)

    cols = [c for c in d["cols"] if c not in GEO]
    A = to_matrix(X, cols)
    At = to_matrix(Xt, cols)
    nan_cols = np.where(np.isnan(np.vstack([A, At])).any(0))[0]
    M = np.isnan(A)[:, nan_cols].astype(np.float32)
    Mt = np.isnan(At)[:, nan_cols].astype(np.float32)
    A = np.concatenate([A, M], 1)
    At = np.concatenate([At, Mt], 1)
    print(f"num_features={A.shape[1]} (missing_ind={len(nan_cols)}) geo_cards={cards} device={dev}")

    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    oof = np.zeros((len(y), 3), dtype=np.float32)
    test_p = np.zeros((len(At), 3), dtype=np.float64)
    metrics = {"tag": args.tag, "n_features": int(A.shape[1]), "geo_cards": cards,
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

        tc = torch.from_numpy(Xc).to(dev)
        tn = torch.from_numpy(Xtr).to(dev)
        tc_te = torch.from_numpy(Xc_te).to(dev)
        tn_te = torch.from_numpy(Xte).to(dev)
        yt = torch.from_numpy(y).to(dev)
        itr_t = torch.from_numpy(itr).to(dev)
        iva_t = torch.from_numpy(iva).to(dev)

        model = MixNet(cards, A.shape[1]).to(dev)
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
                loss = lossf(model(tc[b], tn[b]), yt[b])
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                pv = torch.softmax(model(tc[iva_t], tn[iva_t]), 1).cpu().numpy()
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
            pv = torch.softmax(model(tc[iva_t], tn[iva_t]), 1).cpu().numpy()
            pt = np.zeros((len(At), 3), dtype=np.float32)
            for s in range(0, len(At), 8192):
                pt[s:s + 8192] = torch.softmax(model(tc_te[s:s + 8192], tn_te[s:s + 8192]), 1).cpu().numpy()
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
