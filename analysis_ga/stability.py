#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GA 稳定性分析：多次独立搜索，统计成员入选率与权重分布，生成共识基因组。"""
import os
import json
import time
import argparse

import numpy as np

import ga_lib as L
import search as S


def blend(w, O):
    return np.tensordot(w.astype(np.float32), O, axes=(0, 0)) / w.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--gens", type=int, default=60)
    args = ap.parse_args()

    pool = json.load(open(os.path.join(L.OUT, "pool.json"), encoding="utf-8"))
    names = [g["name"] for g in pool["genes"]]
    O = np.load(os.path.join(L.CACHE, "oof.npy"))
    y = L.load_labels()
    n = len(names)
    seeds = S.make_seeds(names, pool)

    anchors = [i for i, g in enumerate(pool["genes"]) if g["kind"] == "anchor"]
    w_base = np.zeros(n, dtype=np.int64)
    w_base[anchors] = 1
    f1_base, ll_base = L.score(y, blend(w_base, O))
    print(f"[core6r7] F1={f1_base:.6f} LL={ll_base:.6f}")

    t0 = time.time()
    recs = []
    for i in range(args.runs):
        fs = [42, 7, 2024][i % 3]
        ev = S.Eval(O, y, L.folds_for(y, 5, fs))
        r = S.run_ga(ev, n, args.pop, args.gens, seed=1000 + i,
                     seeds=[w for _, w in seeds], patience=20)
        w = r["best_ll_w"]
        f1, ll = L.score(y, blend(w, O))
        genome = {names[j]: int(v) for j, v in enumerate(w) if v > 0}
        recs.append(dict(run=i, run_seed=1000 + i, fold_seed=fs, full_f1=round(f1, 6),
                         full_ll=round(ll, 6), genome=genome, w=[int(v) for v in w]))
        print(f"  run {i:2d} seed={fs:4d} fullF1={f1:.5f} LL={ll:.5f} "
              f"active={len(genome)} top={sorted(genome.items(), key=lambda kv: -kv[1])[:3]}")

    # 成员稳定性
    freq = {k: 0 for k in names}
    vals = {k: [] for k in names}
    for r in recs:
        for k, v in r["genome"].items():
            freq[k] += 1
            vals[k].append(v)
    stable = []
    for k in names:
        if freq[k] >= 0.6 * args.runs:
            arr = np.array(vals[k])
            stable.append(dict(name=k, freq=freq[k], freq_ratio=round(freq[k] / args.runs, 3),
                               w_median=float(np.median(arr)), w_mean=round(float(arr.mean()), 2),
                               w_std=round(float(arr.std()), 2)))
    stable.sort(key=lambda d: (-d["freq_ratio"], -d["w_median"]))

    print("\n=== 成员入选稳定性（>=60%）===")
    for d in stable:
        print(f"  {d['name']:18s} freq={d['freq_ratio']:.2f} "
              f"w={d['w_median']:.1f} (mean {d['w_mean']:.2f} ± {d['w_std']:.2f})")

    # 共识基因组
    w_cons = np.zeros(n, dtype=np.int64)
    for d in stable:
        w_cons[names.index(d["name"])] = int(round(d["w_median"]))
    w_cons = S.project(w_cons)
    f1_cons, ll_cons = L.score(y, blend(w_cons, O))
    cons_genome = {names[j]: int(v) for j, v in enumerate(w_cons) if v > 0}
    print(f"\n[共识基因组] F1={f1_cons:.6f} LL={ll_cons:.6f} -> {cons_genome}")

    # GA 集成：20 次运行的解等权平均
    P = np.zeros((len(y), 3), dtype=np.float64)
    for r in recs:
        P += blend(np.array(r["w"]), O).astype(np.float64)
    P /= len(recs)
    f1_bag, ll_bag = L.score(y, P.astype(np.float32))
    print(f"[GA 集成 20 解] F1={f1_bag:.6f} LL={ll_bag:.6f}")

    # 单次最优（按全 OOF F1）
    best = max(recs, key=lambda r: r["full_f1"])
    print(f"[单次最优] run {best['run']} F1={best['full_f1']:.6f} {best['genome']}")

    out = dict(n_runs=args.runs, pop=args.pop, gens=args.gens,
               baseline=dict(f1=round(f1_base, 6), ll=round(ll_base, 6)),
               runs=recs, stable_members=stable,
               consensus=dict(f1=round(f1_cons, 6), ll=round(ll_cons, 6), genome=cons_genome),
               ga_bag=dict(f1=round(f1_bag, 6), ll=round(ll_bag, 6)),
               single_best=best,
               elapsed_sec=round(time.time() - t0, 1))
    json.dump(out, open(os.path.join(L.OUT, "stability.json"), "w"), indent=2, ensure_ascii=False)
    np.save(os.path.join(L.OUT, "consensus_weights.npy"), w_cons)
    print("wrote", os.path.join(L.OUT, "stability.json"))


if __name__ == "__main__":
    main()
