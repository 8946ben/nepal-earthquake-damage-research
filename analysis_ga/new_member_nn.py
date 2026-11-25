#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全新成员：原始特征 + 类别嵌入的神经网络（与现有 GBDT/树模型族不同）。

- 特征体系：不使用 v3 聚合特征，仅原始 39 列 + 少量物理派生量；
- 模型族：categorical embedding + MLP（PyTorch）；
- 折划分：StratifiedKFold(5, shuffle=True, random_state=42)，与全项目一致。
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

CAT = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id",
       "land_surface_condition", "foundation_type", "roof_type",
       "ground_floor_type", "other_floor_type", "position",
       "plan_configuration", "legal_ownership_status"]
NUM_RAW = ["count_floors_pre_eq", "age", "area_percentage",
           "height_percentage", "count_families"]
BIN = [c for c in pd.read_csv(os.path.join(L.DATA, "train_values.csv"), nrows=1).columns
       if c.startswith("has_superstructure") or c.startswith("has_secondary_use")]


def add_physics(df):
    out = pd.DataFrame(index=df.index)
    out["floors"] = df["count_floors_pre_eq"]
    out["age"] = df["age"]
    out["area"] = df["area_percentage"]
    out["height"] = df["height_percentage"]
    out["families"] = df["count_families"]
    out["volume"] = df["area_percentage"] * df["height_percentage"] * df["count_floors_pre_eq"] / 100.0
    out["aspect"] = df["area_percentage"] / (df["height_percentage"] + 1.0)
    out["age_x_area"] = df["age"] * df["area_percentage"] / 100.0
    out["log_age"] = np.log1p(df["age"])
    out["floors_x_height"] = df["count_floors_pre_eq"] * df["height_percentage"]
    out["super_count"] = df[[c for c in BIN if "superstructure" in c]].sum(1)
    out["sec_count"] = df[[c for c in BIN if "secondary_use" in c]].sum(1)
    return out.astype(np.float32)


class EmbMLP(nn.Module):
    def __init__(self, cards, n_num, n_bin):
        super().__init__()
        dims = [min(16, max(4, int(round(c ** 0.3)))) for c in cards]
        self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cards, dims)])
        d_in = sum(dims) + n_num + n_bin
        self.net = nn.Sequential(
            nn.Linear(d_in, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.05),
            nn.Linear(64, 3),
        )

    def forward(self, xc, xn, xb):
        e = [emb(xc[:, i]) for i, emb in enumerate(self.embs)]
        x = torch.cat(e + [xn, xb], dim=1)
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--tag", default="nn_emb")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr = pd.read_csv(os.path.join(L.DATA, "train_values.csv"))
    te = pd.read_csv(os.path.join(L.DATA, "test_values.csv"))
    labels = pd.read_csv(os.path.join(L.DATA, "train_labels.csv"))
    y = labels.set_index("building_id").reindex(tr["building_id"])["damage_grade"].values.astype(int) - 1

    full = pd.concat([tr[CAT], te[CAT]], axis=0)
    cards, ct, ce = [], [], []
    for c in CAT:
        cats = pd.Categorical(full[c]).categories
        cards.append(len(cats))
        ct.append(np.clip(pd.Categorical(tr[c], categories=cats).codes, 0, None))
        ce.append(np.clip(pd.Categorical(te[c], categories=cats).codes, 0, None))
    Xc = np.stack(ct, 1).astype(np.int64)
    Xc_te = np.stack(ce, 1).astype(np.int64)

    tr_num = add_physics(tr).values.astype(np.float32)
    te_num = add_physics(te).values.astype(np.float32)
    Xb = tr[BIN].values.astype(np.float32)
    Xb_te = te[BIN].values.astype(np.float32)
    print(f"cat cards={cards}\nnum={tr_num.shape[1]} bin={Xb.shape[1]} "
          f"train={len(tr)} test={len(te)} device={dev}")

    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    oof = np.zeros((len(y), 3), dtype=np.float32)
    test_p = np.zeros((len(te), 3), dtype=np.float64)
    metrics = {"tag": args.tag, "epochs": args.epochs, "batch": args.batch,
               "lr": args.lr, "cards": cards, "fold_f1": [], "fold_ll": []}

    t0 = time.time()
    for fi, (itr, iva) in enumerate(folds):
        torch.manual_seed(42 + fi)
        mu = tr_num[itr].mean(0)
        sd = tr_num[itr].std(0) + 1e-6
        xn = (tr_num - mu) / sd
        xn_te = (te_num - mu) / sd

        tc = torch.from_numpy(Xc).to(dev)
        tn = torch.from_numpy(xn).to(dev)
        tb = torch.from_numpy(Xb).to(dev)
        yt = torch.from_numpy(y).to(dev)
        tc_te = torch.from_numpy(Xc_te).to(dev)
        tn_te = torch.from_numpy(xn_te).to(dev)
        tb_te = torch.from_numpy(Xb_te).to(dev)

        itr_t = torch.from_numpy(itr).to(dev)
        iva_t = torch.from_numpy(iva).to(dev)
        model = EmbMLP(cards, tr_num.shape[1], Xb.shape[1]).to(dev)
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
                loss = lossf(model(tc[b], tn[b], tb[b]), yt[b])
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                pv = torch.softmax(model(tc[iva_t], tn[iva_t], tb[iva_t]), 1).cpu().numpy()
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
            pv = torch.softmax(model(tc[iva_t], tn[iva_t], tb[iva_t]), 1).cpu().numpy()
            pt = np.zeros((len(te), 3), dtype=np.float32)
            for s in range(0, len(te), 8192):
                pt[s:s + 8192] = torch.softmax(
                    model(tc_te[s:s + 8192], tn_te[s:s + 8192], tb_te[s:s + 8192]), 1).cpu().numpy()
        oof[iva] = pv
        test_p += pt / len(folds)
        f1 = float((pv.argmax(1) == y[iva]).mean())
        ll = float(-np.mean(np.log(np.clip(pv[np.arange(len(iva)), y[iva]], 1e-15, 1))))
        metrics["fold_f1"].append(round(f1, 6))
        metrics["fold_ll"].append(round(ll, 6))
        print(f"[fold {fi}] F1={f1:.5f} LL={ll:.5f}  ({time.time()-t0:.0f}s)")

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
