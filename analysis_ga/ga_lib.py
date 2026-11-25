#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GA 融合搜索的公共库：成员注册、加载、标准化、折评估。

基因池 = 42 个原子矩阵 + 6 个 core6r7 槽位锚点，去重后进入 GA。
"""
import os
import json

import numpy as np
import pandas as pd


ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(ROOT)
CORE = os.path.join(BASE, "analysis_core6r7")
PROB = os.path.join(CORE, "probs")
RAW = os.path.join(CORE, "probs_raw")
EXP = os.path.join(BASE, "experiments", "core6r7_uplift")
DATA = os.path.join(BASE, "nepal-earthquake-damage-agent-task", "data")
OUT = os.path.join(ROOT, "out")
CACHE = os.path.join(OUT, "cache")

LABELS = [0, 1, 2]


def norm(a):
    a = np.nan_to_num(np.asarray(a, dtype=np.float64))
    a = np.clip(a, 0.0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return (a / s).astype(np.float32)


def _std(key):
    return (norm(np.load(os.path.join(PROB, key + "__oof.npy"))),
            norm(np.load(os.path.join(PROB, key + "__test.npy"))))


def _pair(oof_path, test_path):
    return norm(np.load(oof_path)), norm(np.load(test_path))


def registry():
    """返回全部原始基因（未去重），anchor 优先。"""
    g = []

    def add(name, kind, group, fusion, fn):
        g.append(dict(name=name, kind=kind, group=group, fusion=fusion, load=fn))

    # ---- 6 个 core6r7 槽位锚点（也是复合基因）----
    add("A1_hill9", "anchor", "①", True, lambda: _std("f1__hill9"))
    add("A2_final9", "anchor", "②", True, lambda: _std("f3__final9"))
    add("A3_ff75_82", "anchor", "③", False, lambda: _std("f3__ff75_82"))
    add("A4_blend4", "anchor", "④", True, lambda: _std("f4__blend4"))
    add("A5_xgb", "anchor", "⑤", False, lambda: _std("f4__xgb"))
    add("A6_r7", "anchor", "⑥", True, lambda: _std("f2__r7"))

    # ---- 23 个已验证原子/融合体 ----
    add("lgb_deep", "atom", "①", False, lambda: _std("b__lgb_deep"))
    add("xgb_d9", "atom", "①", False, lambda: _std("b__xgb_d9"))
    add("xgb_d8", "atom", "①", False, lambda: _std("b__xgb"))
    add("f3_ensemble", "atom", "①", True, lambda: _std("b__f3ens"))
    add("f3_v2_et", "atom", "①", False, lambda: _std("b__f3v2et"))
    add("f4_final", "atom", "①", True, lambda: _std("b__f4final"))
    add("v3_ff75_82", "atom", "②", False, lambda: _pair(
        os.path.join(RAW, "oof_probs_v3et_tegeo_ff75_82.npy"),
        os.path.join(RAW, "tests_probs_v3et_tegeo_ff75_82.npy")))
    add("v3_lr03_81", "atom", "②", False, lambda: _pair(
        os.path.join(RAW, "oof_probs_v3et_tegeo_lr03_81.npy"),
        os.path.join(RAW, "tests_probs_v3et_tegeo_lr03_81.npy")))
    add("v3_l128_83", "atom", "②", False, lambda: _pair(
        os.path.join(RAW, "oof_probs_v3et_tegeo_l128_83.npy"),
        os.path.join(RAW, "tests_probs_v3et_tegeo_l128_83.npy")))
    add("v3_tegeo_80", "atom", "②", False, lambda: _pair(
        os.path.join(RAW, "oof_probs_v3et_tegeo_80.npy"),
        os.path.join(RAW, "tests_probs_v3et_tegeo_80.npy")))
    add("v3_l192_85", "atom", "②", False, lambda: _pair(
        os.path.join(RAW, "oof_probs_v3et_tegeo_l192_85.npy"),
        os.path.join(RAW, "tests_probs_v3et_tegeo_l192_85.npy")))
    add("v3et_77", "atom", "②", False, lambda: _pair(
        os.path.join(RAW, "oof_probs_v3et_77.npy"),
        os.path.join(RAW, "tests_probs_v3et_77.npy")))
    add("v3et_te_77", "atom", "②", False, lambda: _pair(
        os.path.join(RAW, "oof_probs_v3et_te_77.npy"),
        os.path.join(RAW, "tests_probs_v3et_te_77.npy")))
    add("v3ova_51", "atom", "②", False, lambda: _pair(
        os.path.join(RAW, "oof_probs_v3ova_51.npy"),
        os.path.join(RAW, "tests_probs_v3ova_51.npy")))
    add("v3ord_11", "atom", "②", False, lambda: _pair(
        os.path.join(RAW, "oof_probs_v3ord_11.npy"),
        os.path.join(RAW, "tests_probs_v3ord_11.npy")))
    add("c3", "atom", "④", False, lambda: _pair(
        os.path.join(RAW, "artifacts", "lgbm_c3_oof_probs.npy"),
        os.path.join(RAW, "artifacts", "lgbm_c3_test_probs.npy")))
    add("xgb_s42", "atom", "④", False, lambda: _std("f4__xgb"))
    add("xgb_s7", "atom", "④", False, lambda: _std("f4__xgb2"))
    add("xgb_small", "atom", "④", False, lambda: _std("f4__xgb3"))
    add("r2_blend", "atom", "④", True, lambda: _pair(
        os.path.join(RAW, "artifacts", "final_oof_probs.npy"),
        os.path.join(RAW, "artifacts", "final_test_probs.npy")))
    add("champion4", "atom", "⑥", True, lambda: _std("f2__final4"))
    add("lgbm_fine_te", "atom", "⑥", False, lambda: _pair(
        os.path.join(RAW, "runs", "oof_proba_lgbm_fine_te.npy"),
        os.path.join(RAW, "runs", "test_proba_lgbm_fine_te.npy")))
    add("lgbm_v2_w20", "atom", "⑥", False, lambda: _std("f1__w20"))

    # ---- 19 个 experiments 额外矩阵 ----
    for name, path in [
        ("cat", "catboost/probs/cat"),
        ("cb_d6_2000", "catboost/probs/cb_d6_2000"),
        ("cb_d8_800", "catboost/probs/cb_d8_800"),
        ("et", "non_gbdt/probs/et"),
        ("fam", "non_gbdt/probs/fam"),
        ("rf", "non_gbdt/probs/rf"),
        ("sgd", "non_gbdt/probs/sgd"),
        ("geo_base_m8", "geo_pool/probs/base_m8"),
        ("geo_best", "geo_pool/probs/best"),
        ("geo_cl128_m20", "geo_pool/probs/cl128_m20"),
        ("geo_cl256_m20", "geo_pool/probs/cl256_m20"),
        ("geo_cx128_m20", "geo_pool/probs/cx128_m20"),
        ("fs_base", "feat_select/probs/base"),
        ("fs_best", "feat_select/probs/best"),
        ("fs_corrdedup", "feat_select/probs/corrdedup"),
        ("fs_top150", "feat_select/probs/top150"),
        ("fs_top60", "feat_select/probs/top60"),
        ("fs_top90", "feat_select/probs/top90"),
        ("stack_noise_best", "stack_noise/probs/best"),
    ]:
        add(name, "atom", "X", False, lambda p=path: _pair(
            os.path.join(EXP, p + "_oof.npy"), os.path.join(EXP, p + "_test.npy")))
    return g


def load_labels():
    train = pd.read_csv(os.path.join(DATA, "train_values.csv"))
    labels = pd.read_csv(os.path.join(DATA, "train_labels.csv"))
    y = labels.set_index("building_id").reindex(train["building_id"])["damage_grade"].values
    return y.astype(int) - 1


def score(y, p):
    """返回 (micro-F1, logloss)。单标签多分类下 micro-F1 == accuracy。"""
    yhat = p.argmax(1)
    f1 = float((yhat == y).mean())
    ll = float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.0))))
    return f1, ll


def folds_for(y, n_splits=5, seed=42):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def build_cache(verbose=True):
    """加载全部基因，去重，落盘 out/pool.json + out/cache/{oof,test}.npy。"""
    os.makedirs(CACHE, exist_ok=True)
    y = load_labels()
    regs = registry()

    oofs, tests, meta = [], [], []
    for i, r in enumerate(regs):
        o, t = r["load"]()
        assert o.shape == (len(y), 3), (r["name"], o.shape, len(y))
        assert t.shape[0] == 86868, (r["name"], t.shape)
        assert abs(float(o.sum(1).min()) - 1) < 1e-4, (r["name"], "oof not normalized")
        assert abs(float(t.sum(1).min()) - 1) < 1e-4, (r["name"], "test not normalized")
        f1, ll = score(y, o)
        oofs.append(o)
        tests.append(t)
        meta.append(dict(name=r["name"], kind=r["kind"], group=r["group"],
                         fusion=r["fusion"], cv_f1=round(f1, 6), cv_ll=round(ll, 6)))
        if verbose:
            print(f"  {i:02d} {r['name']:18s} {r['kind']:6s} F1={f1:.5f} LL={ll:.5f}")

    O = np.stack(oofs).astype(np.float32)
    T = np.stack(tests).astype(np.float32)

    # 去重：只合并近似完全相同的矩阵（概率最大绝对差 < 1e-6）。
    # 不用相关性阈值——所有成员相关性都在 0.99 以上，会误伤 w20 这类独立强成员。
    sub = slice(None, None, 5)
    Os = O[:, sub, :]
    order = sorted(range(len(meta)), key=lambda i: (meta[i]["kind"] != "anchor", -meta[i]["cv_f1"]))
    reps, merged = [], {}
    for i in order:
        hit = next((j for j in reps
                    if float(np.abs(Os[i] - Os[j]).max()) < 1e-6), None)
        if hit is None:
            reps.append(i)
        else:
            merged[meta[i]["name"]] = meta[hit]["name"]
    reps = sorted(reps)

    pool = dict(train_rows=int(len(y)), test_rows=int(T.shape[1]),
                dedup_rule="max_abs_prob_diff < 1e-6",
                genes=[meta[i] for i in reps],
                merged=merged)
    json.dump(pool, open(os.path.join(OUT, "pool.json"), "w"), indent=2, ensure_ascii=False)
    np.save(os.path.join(CACHE, "oof.npy"), O[reps])
    np.save(os.path.join(CACHE, "test.npy"), T[reps])
    if verbose:
        print(f"\n基因数 {len(meta)} -> 去重后 {len(reps)}；并入 {len(merged)} 个")
        for k, v in merged.items():
            print(f"  {k} -> {v}")
    return pool, O[reps], T[reps], y


if __name__ == "__main__":
    build_cache()
