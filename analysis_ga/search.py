#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GA 成员-权重联合搜索 + 外层诚实评估。

用法：
  python search.py --mode smoke     # pop24/gen20，1 个折种子，2 个外层折
  python search.py --mode full      # pop64/gen60，3 个折种子 × 5 外层折
"""
import os
import json
import time
import argparse

import numpy as np

import ga_lib as L

MAX_ACTIVE = 12
MIN_ACTIVE = 3
SUM_MIN = 20
SUM_MAX = 40
MAX_W = 8
SHARE_MAX = 0.30
EQ_MIN = 4
EQ_MAX = 12
WEIGHT_MODE = "free"      # free | equal


# ---------------- 基因组约束 ----------------

def project(w, rng=None):
    """把任意实数向量投影到合法整数权重。"""
    rng = rng or np.random.default_rng(0)
    if WEIGHT_MODE == "equal":
        w = (np.asarray(w) > 0).astype(np.int64)
        if w.sum() > EQ_MAX:
            keep = rng.choice(np.where(w > 0)[0], size=EQ_MAX, replace=False)
            m = np.zeros_like(w)
            m[keep] = 1
            w = w * m
        while w.sum() < EQ_MIN:
            w[rng.integers(0, len(w))] = 1
        return w
    w = np.clip(np.round(np.asarray(w, dtype=np.float64)), 0, MAX_W).astype(np.int64)
    if (w > 0).sum() > MAX_ACTIVE:
        keep = np.argsort(-w)[:MAX_ACTIVE]
        m = np.zeros_like(w)
        m[keep] = 1
        w = w * m
    while (w > 0).sum() < MIN_ACTIVE:
        w[rng.integers(0, len(w))] = 1
    if w.sum() < SUM_MIN:
        nz = np.where(w > 0)[0]
        while w.sum() < SUM_MIN:
            w[nz[rng.integers(0, len(nz))]] += 1
    if w.sum() > SUM_MAX:
        while w.sum() > SUM_MAX:
            nz = np.where(w > 0)[0]
            w[nz[rng.integers(0, len(nz))]] -= 1
    s = w.sum()
    for i in np.where(w > SHARE_MAX * s)[0]:
        w[i] = int(np.floor(SHARE_MAX * s))
    if (w > 0).sum() > MAX_ACTIVE:
        return project(w, rng)
    return w


def random_genome(n, rng):
    if WEIGHT_MODE == "equal":
        k = int(rng.integers(EQ_MIN, EQ_MAX + 1))
        w = np.zeros(n, dtype=np.int64)
        w[rng.choice(n, size=k, replace=False)] = 1
        return w
    k = int(rng.integers(MIN_ACTIVE, MAX_ACTIVE + 1))
    idx = rng.choice(n, size=k, replace=False)
    w = np.zeros(n, dtype=np.int64)
    w[idx] = rng.integers(1, 7, size=k)
    w = np.round(w * 30.0 / max(w.sum(), 1)).astype(np.int64)
    return project(w, rng)


# ---------------- 适应度 ----------------

class Eval:
    def __init__(self, P, y, folds):
        self.n, self.N, _ = P.shape
        self.Pf = P.reshape(self.n, -1)          # (n, N*3)
        self.y = y
        self.folds = [(np.asarray(va), y[np.asarray(va)]) for _, va in folds]
        self.cache = {}

    @staticmethod
    def _one(W, Pf, N, folds):
        """W: (m, n) float32，返回 m 个 (f1, ll)。"""
        S = W.sum(1, keepdims=True)
        S[S <= 0] = 1.0
        B = (W @ Pf) / S
        B = B.reshape(len(W), N, 3)
        out = []
        for k in range(len(W)):
            accs, lls = [], []
            for va, yy in folds:
                pp = B[k, va]
                accs.append(float((pp.argmax(1) == yy).mean()))
                lls.append(float(-np.mean(np.log(np.clip(pp[np.arange(len(yy)), yy], 1e-15, 1.0)))))
            out.append((float(np.mean(accs)), float(np.mean(lls))))
        return out

    def evaluate(self, genomes, chunk=16):
        keys = [g.tobytes() for g in genomes]
        need, seen = [], set()
        for i, k in enumerate(keys):
            if k not in self.cache and k not in seen:
                need.append(i)
                seen.add(k)
        for s in range(0, len(need), chunk):
            part = [genomes[i] for i in need[s:s + chunk]]
            W = np.stack(part).astype(np.float32)
            vals = self._one(W, self.Pf, self.N, self.folds)
            for i, v in zip(need[s:s + chunk], vals):
                self.cache[keys[i]] = v
        return [self.cache[k] for k in keys]

    def __call__(self, w):
        return self.evaluate([w])[0]


def tournament(pop, fits, k, rng):
    idx = rng.integers(0, len(pop), size=k)
    best = min(idx, key=lambda i: fits[i][1])
    return pop[best]


def run_ga(ev, n, pop_size=64, gens=60, seed=0, seeds=None, patience=20, verbose=False):
    rng = np.random.default_rng(seed)
    pop = []
    if seeds:
        pop += [project(np.asarray(s, dtype=np.float64), rng) for s in seeds]
    while len(pop) < pop_size:
        pop.append(random_genome(n, rng))
    pop = pop[:pop_size]

    fits = ev.evaluate(pop)
    archive_ll, archive_f1 = {}, {}
    for w, f in zip(pop, fits):
        archive_ll[w.tobytes()] = (f[1], f[0], w.copy())

    best_ll = min(f[1] for f in fits)
    stall = 0
    for gen in range(gens):
        order = np.argsort([f[1] for f in fits])
        pop = [pop[i] for i in order]
        fits = [fits[i] for i in order]
        for w, f in zip(pop, fits):
            archive_ll[w.tobytes()] = (f[1], f[0], w.copy())
            archive_f1[w.tobytes()] = (f[0], f[1], w.copy())

        elite_n = max(4, pop_size // 10)
        newpop = [w.copy() for w in pop[:elite_n]]
        while len(newpop) < pop_size:
            p1 = tournament(pop, fits, 3, rng)
            p2 = tournament(pop, fits, 3, rng)
            mask = rng.random(n) < 0.5
            child = np.where(mask, p1, p2)
            if rng.random() < 0.85:
                for _ in range(int(rng.integers(1, 4))):
                    j = int(rng.integers(0, n))
                    if WEIGHT_MODE == "equal":
                        child[j] = 1 - child[j]
                        continue
                    op = rng.random()
                    if op < 0.4:
                        child[j] = max(0, child[j] - 1)
                    elif op < 0.8:
                        child[j] = min(MAX_W, child[j] + 1)
                    else:
                        child[j] = int(rng.integers(0, MAX_W + 1))
            newpop.append(project(child, rng))
        pop = newpop
        fits = ev.evaluate(pop)

        cur = min(f[1] for f in fits)
        if cur < best_ll - 1e-7:
            best_ll = cur
            stall = 0
        else:
            stall += 1
            if stall >= patience:
                break
        if verbose and (gen % 10 == 0 or gen == gens - 1):
            bestf1 = max(f[0] for f in fits)
            print(f"    gen {gen:2d}  bestLL={cur:.5f} bestF1={bestf1:.5f}")

    best_by_ll = min(archive_ll.values(), key=lambda t: t[0])
    best_by_f1 = max(archive_f1.values(), key=lambda t: t[0])
    return dict(best_ll_ll=best_by_ll[0], best_ll_f1=best_by_ll[1], best_ll_w=best_by_ll[2],
                best_f1=best_by_f1[0], best_f1_ll=best_by_f1[1], best_f1_w=best_by_f1[2],
                evals=len(ev.cache), gens_run=gen + 1)


# ---------------- 种子基因组 ----------------

def make_seeds(names, pool):
    n = len(names)
    idx = {k: i for i, k in enumerate(names)}
    seeds = []

    anchors = [i for i, g in enumerate(pool["genes"]) if g["kind"] == "anchor"]
    w = np.zeros(n, dtype=np.int64)
    w[anchors] = 7
    w[anchors[-1]] = 6
    w[anchors[-2]] = 6
    seeds.append(("core6r7", project(w)))

    w = np.zeros(n, dtype=np.int64)
    w[anchors] = 5
    w[idx["lgbm_v2_w20"]] = 10
    seeds.append(("core6r7+w20", project(w)))

    w = np.zeros(n, dtype=np.int64)
    w[anchors] = 5
    w[idx["lgbm_v2_w20"]] = 6
    w[idx["stack_noise_best"]] = 4
    seeds.append(("core6r7+w20+noise", project(w)))

    # w20 重仓版（取自 final_w20heavy/metrics.json）
    heavy = {"lgbm_v2_w20": 7, "v3_ff75_82": 4, "xgb_d9": 3, "xgb_d8": 3,
             "v3_lr03_81": 3, "v3ord_11": 3, "xgb_s42": 3, "xgb_s7": 3,
             "lgb_deep": 2, "v3_l192_85": 2, "v3et_77": 2, "v3et_te_77": 2,
             "c3": 2, "v3_l128_83": 1}
    alias = {"v3_ff75_82": "A3_ff75_82", "xgb_s42": "A5_xgb"}
    w = np.zeros(n, dtype=np.int64)
    for k, v in heavy.items():
        w[idx[alias.get(k, k)]] = v
    seeds.append(("w20heavy", project(w)))

    w = np.zeros(n, dtype=np.int64)
    w[[idx[k] for k in ["et", "fam", "rf", "cat", "cb_d6_2000", "cb_d8_800",
                        "sgd", "fs_top60", "v3ova_51", "xgb_small", "f4_final", "lgbm_fine_te"]]] = 3
    seeds.append(("diverse12", project(w)))
    return seeds


# ---------------- 主流程 ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--pop", type=int)
    ap.add_argument("--gens", type=int)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--outer_limit", type=int, default=0)
    ap.add_argument("--shuffle_null", action="store_true")
    ap.add_argument("--null_mode", choices=["global", "strat"], default="global")
    ap.add_argument("--weight_mode", choices=["free", "equal"], default="free")
    args = ap.parse_args()

    global WEIGHT_MODE
    WEIGHT_MODE = args.weight_mode

    pop_size = args.pop or (24 if args.mode == "smoke" else 64)
    gens = args.gens or (20 if args.mode == "smoke" else 60)
    fold_seeds = [int(s) for s in args.seeds.split(",")]
    outer_limit = args.outer_limit or (2 if args.mode == "smoke" else 5)

    pool = json.load(open(os.path.join(L.OUT, "pool.json"), encoding="utf-8"))
    names = [g["name"] for g in pool["genes"]]
    O = np.load(os.path.join(L.CACHE, "oof.npy"))
    y = L.load_labels()
    assert O.shape == (len(names), len(y), 3), (O.shape, len(y))
    n = len(names)
    print(f"基因 {n} 个，训练 {len(y)} 行；pop={pop_size} gens={gens} "
          f"fold_seeds={fold_seeds} outer={outer_limit}")

    seed_genomes = make_seeds(names, pool)
    if WEIGHT_MODE == "equal":
        seed_genomes = [(k, project(w)) for k, w in seed_genomes]

    # 基线 core6r7
    anchors = [i for i, g in enumerate(pool["genes"]) if g["kind"] == "anchor"]
    w_base = np.zeros(n, dtype=np.int64)
    w_base[anchors] = 1
    f1_base, ll_base = L.score(y, np.tensordot(w_base.astype(np.float32), O, axes=(0, 0)) / w_base.sum())
    print(f"[core6r7 全OOF] F1={f1_base:.6f} LL={ll_base:.6f}")

    print("\n种子基因组（全 OOF，含选择偏差，仅作参考）：")
    for name, w in seed_genomes:
        p = np.tensordot(w.astype(np.float32), O, axes=(0, 0)) / w.sum()
        f1, ll = L.score(y, p)
        act = {names[i]: int(v) for i, v in enumerate(w) if v > 0}
        print(f"  {name:20s} F1={f1:.5f} LL={ll:.5f} active={len(act)} sum={int(w.sum())}")

    results = {"mode": args.mode, "pop": pop_size, "gens": gens,
               "n_genes": n, "fold_seeds": fold_seeds, "outer_limit": outer_limit,
               "baseline": dict(f1=round(f1_base, 6), ll=round(ll_base, 6)),
               "seeds": {name: {names[i]: int(v) for i, v in enumerate(w) if v > 0}
                         for name, w in seed_genomes},
               "runs": []}

    if args.shuffle_null:
        rng = np.random.default_rng(0)
        if args.null_mode == "global":
            yy = rng.permutation(y)
            print("\n[NULL-global] 全局打乱标签（含边际分布可利用空间）")
        else:
            p_base = np.tensordot(w_base.astype(np.float32), O, axes=(0, 0)) / w_base.sum()
            am = p_base.argmax(1)
            yy = y.copy()
            for c in range(3):
                idx = np.where(am == c)[0]
                yy[idx] = rng.permutation(y[idx])
            print("\n[NULL-strat] 按基线预测类别分层打乱标签（消除边际分布增益）")
    else:
        yy = y

    t0 = time.time()
    for fs in fold_seeds:
        outer = L.folds_for(yy, 5, fs)
        for fi, (tr, va) in enumerate(outer[:outer_limit]):
            P_tr = O[:, tr, :]
            inner = L.folds_for(yy[tr], 5, fs + 100 + fi)
            ev = Eval(P_tr, yy[tr], inner)
            r = run_ga(ev, n, pop_size, gens, seed=fs * 100 + fi,
                       seeds=[w for _, w in seed_genomes], patience=args.patience,
                       verbose=True)
            # 外层留出评估（诚实）：分别看 logloss 准则选出的解与 F1 准则选出的解
            p_b = np.tensordot(w_base.astype(np.float32), O[:, va, :], axes=(0, 0)) / w_base.sum()
            b1, b2 = L.score(yy[va], p_b)
            rec = dict(fold_seed=fs, fold=fi, base_f1=round(b1, 6), base_ll=round(b2, 6),
                       evals=r["evals"], gens_run=r["gens_run"])
            for tag, w in [("ll", r["best_ll_w"]), ("f1", r["best_f1_w"])]:
                p_va = np.tensordot(w.astype(np.float32), O[:, va, :], axes=(0, 0)) / w.sum()
                f1_va, ll_va = L.score(yy[va], p_va)
                rec[tag] = dict(honest_f1=round(f1_va, 6), honest_ll=round(ll_va, 6),
                                delta=round(f1_va - b1, 6),
                                genome={names[i]: int(v) for i, v in enumerate(w) if v > 0})
            results["runs"].append(rec)
            print(f"  [seed {fs} fold {fi}] base {b1:.5f} | LL解 {rec['ll']['honest_f1']:.5f} "
                  f"({rec['ll']['delta']:+.5f}) | F1解 {rec['f1']['honest_f1']:.5f} "
                  f"({rec['f1']['delta']:+.5f}) | {r['gens_run']} gens")
            print(f"      LL权重: {rec['ll']['genome']}")

    deltas = [r["ll"]["delta"] for r in results["runs"]]
    f1s = [r["ll"]["honest_f1"] for r in results["runs"]]
    deltas_f1 = [r["f1"]["delta"] for r in results["runs"]]
    results["summary"] = dict(mean_honest_f1=round(float(np.mean(f1s)), 6),
                              mean_delta=round(float(np.mean(deltas)), 6),
                              wins=int(sum(d > 0 for d in deltas)), n=len(deltas),
                              mean_delta_f1genome=round(float(np.mean(deltas_f1)), 6),
                              wins_f1genome=int(sum(d > 0 for d in deltas_f1)),
                              elapsed_sec=round(time.time() - t0, 1))
    print(f"\n[SUMMARY] LL解 honest delta={np.mean(deltas):+.6f} "
          f"(wins {sum(d > 0 for d in deltas)}/{len(deltas)}) | "
          f"F1解 delta={np.mean(deltas_f1):+.6f} "
          f"(wins {sum(d > 0 for d in deltas_f1)}/{len(deltas_f1)}) | {time.time()-t0:.0f}s")

    suffix = f"null_{args.null_mode}" if args.shuffle_null else \
        (args.mode if WEIGHT_MODE == "free" else args.mode + "_eq")
    out = os.path.join(L.OUT, f"ga_{suffix}.json")
    json.dump(results, open(out, "w"), indent=2, ensure_ascii=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
