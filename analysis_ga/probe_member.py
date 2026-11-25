#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评估一个候选新成员相对 core6r7 的多样性与固定比例融合增量。"""
import os
import json
import argparse

import numpy as np

import ga_lib as L


def norm(a):
    a = np.nan_to_num(np.asarray(a, dtype=np.float64))
    a = np.clip(a, 0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1
    return (a / s).astype(np.float32)


def base_blend():
    keys = ["f1__hill9", "f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__r7"]
    os_ = [norm(np.load(os.path.join(L.PROB, k + "__oof.npy"))) for k in keys]
    ts = [norm(np.load(os.path.join(L.PROB, k + "__test.npy"))) for k in keys]
    return np.mean(os_, 0), np.mean(ts, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--test", required=True)
    args = ap.parse_args()

    y = L.load_labels()
    base_o, _ = base_blend()
    o = norm(np.load(args.oof))
    assert o.shape == base_o.shape, (o.shape, base_o.shape)

    f1, ll = L.score(y, o)
    b1, b2 = L.score(y, base_o)
    err_m = (o.argmax(1) != y).astype(np.float64)
    err_b = (base_o.argmax(1) != y).astype(np.float64)
    err_corr = float(np.corrcoef(err_m, err_b)[0, 1])
    agree = float((o.argmax(1) == base_o.argmax(1)).mean())
    # 概率相关（抽样）
    sub = slice(None, None, 10)
    pm = o[sub].ravel().astype(np.float64)
    pb = base_o[sub].ravel().astype(np.float64)
    prob_corr = float(np.corrcoef(pm, pb)[0, 1])

    print(f"[{args.name}] single F1={f1:.5f} LL={ll:.5f} | base F1={b1:.5f}")
    print(f"  prob_corr={prob_corr:.4f} err_corr={err_corr:.4f} argmax_agree={agree:.4f}")

    folds = L.folds_for(y, 5, 42)
    rows = []
    for a in [0.02, 0.05, 0.08, 0.10, 0.15, 0.20]:
        p = (1 - a) * base_o + a * o
        f, l = L.score(y, p)
        d = []
        for _, va in folds:
            fb, _ = L.score(y[va], base_o[va])
            fp, _ = L.score(y[va], p[va])
            d.append(fp - fb)
        rows.append(dict(alpha=a, f1=round(f, 6), delta=round(f - b1, 6),
                         fold_delta=[round(x, 6) for x in d],
                         wins=int(sum(x > 0 for x in d))))
        print(f"  alpha={a:.2f}  F1={f:.6f}  delta={f-b1:+.6f}  wins={sum(x>0 for x in d)}/5  "
              f"folds={[round(x,5) for x in d]}")

    out = dict(name=args.name, single=dict(f1=round(f1, 6), ll=round(ll, 6)),
               base=dict(f1=round(b1, 6), ll=round(b2, 6)),
               prob_corr=round(prob_corr, 6), err_corr=round(err_corr, 6),
               argmax_agree=round(agree, 6), blends=rows)
    os.makedirs(os.path.join(L.OUT, "probe"), exist_ok=True)
    path = os.path.join(L.OUT, "probe", args.name + ".json")
    json.dump(out, open(path, "w"), indent=2, ensure_ascii=False)
    print("wrote", path)


if __name__ == "__main__":
    main()
