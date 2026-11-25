# -*- coding: utf-8 -*-
"""LightGBM 多分类 GBDT：调参优化 + 过拟合观察实验。

用法:
    python gbdt_experiment.py timing
    python gbdt_experiment.py screen feature
    python gbdt_experiment.py screen leaves
    python gbdt_experiment.py screen minleaf
    python gbdt_experiment.py screen lr
    python gbdt_experiment.py screen reg
    python gbdt_experiment.py final

统一约定:
  * 折划分: StratifiedKFold(5, shuffle=True, random_state=42)
  * 扫描阶段只用第 0 折，最终阶段跑 5 折
  * 过拟合观察: 关闭 early stopping，固定轮数，同时记录 train / valid 的 micro-F1
"""
import argparse
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

DATA = "data"
RESULT_CSV = "tuning_results.csv"

GEO_COLS = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]
CAT_COLS = [
    "land_surface_condition", "foundation_type", "roof_type",
    "ground_floor_type", "other_floor_type", "position",
    "plan_configuration", "legal_ownership_status",
]
NUM_COLS = ["count_floors_pre_eq", "age", "area_percentage",
            "height_percentage", "count_families"]

BASE = dict(
    objective="multiclass",
    num_class=3,
    metric=["multi_logloss", "multi_error"],
    learning_rate=0.05,
    num_leaves=31,
    min_data_in_leaf=20,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    max_bin=255,
    num_threads=0,
    verbose=-1,
    deterministic=True,
    force_col_wise=True,
    seed=42,
)


def load(feature_mode="cat"):
    """feature_mode: num | cat | cat_no_geo3"""
    tr = pd.read_csv(f"{DATA}/train_values.csv")
    te = pd.read_csv(f"{DATA}/test_values.csv")
    lb = pd.read_csv(f"{DATA}/train_labels.csv")

    y = lb["damage_grade"].values.astype(int) - 1  # 0/1/2
    tr = tr.drop(columns=["building_id"])
    te = te.drop(columns=["building_id"])

    feat_cols = [c for c in tr.columns]
    if feature_mode == "num":
        cats = []
    elif feature_mode == "cat":
        cats = GEO_COLS + CAT_COLS
    elif feature_mode == "cat_no_geo3":
        cats = ["geo_level_1_id", "geo_level_2_id"] + CAT_COLS
    else:
        raise ValueError(feature_mode)

    # 字符串列统一编码为整数（train/test 共用同一套编码）；
    # 是否按类别使用由 categorical_feature 决定，编码本身不改变语义
    for c in tr.columns:
        if not pd.api.types.is_numeric_dtype(tr[c]):
            both = pd.concat([tr[c], te[c]]).astype("category")
            cats_all = both.cat.categories
            tr[c] = pd.Categorical(tr[c], categories=cats_all).codes.astype("int32")
            te[c] = pd.Categorical(te[c], categories=cats_all).codes.astype("int32")

    return tr[feat_cols], y, te[feat_cols], cats


def get_fold(X, y, fold=0, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    tr_idx, va_idx = list(skf.split(X, y))[fold]
    return tr_idx, va_idx


def micro_f1(y_true, y_prob):
    return f1_score(y_true, y_prob.argmax(axis=1), average="micro")


def train_one(X_tr, y_tr, X_va, y_va, cats, params, num_round=500, tag=""):
    p = dict(BASE)
    p.update(params)
    t0 = time.time()
    dtr = lgb.Dataset(X_tr, y_tr, categorical_feature=cats, free_raw_data=False)
    dva = lgb.Dataset(X_va, y_va, reference=dtr, categorical_feature=cats, free_raw_data=False)

    evals = {}
    booster = lgb.train(
        p, dtr, num_boost_round=num_round,
        valid_sets=[dtr, dva], valid_names=["train", "valid"],
        callbacks=[lgb.record_evaluation(evals)],
    )
    dt = time.time() - t0

    tr_err = np.array(evals["train"]["multi_error"])
    va_err = np.array(evals["valid"]["multi_error"])
    tr_f1, va_f1 = 1.0 - tr_err, 1.0 - va_err

    best_i = int(np.argmax(va_f1))
    prob = booster.predict(X_va, num_iteration=best_i + 1)
    res = dict(
        tag=tag,
        params={k: v for k, v in params.items()},
        rounds=num_round,
        time_s=round(dt, 1),
        best_iter=best_i + 1,
        valid_f1=round(float(va_f1[best_i]), 5),
        train_f1_at_best=round(float(tr_f1[best_i]), 5),
        gap_at_best=round(float(tr_f1[best_i] - va_f1[best_i]), 5),
        train_f1_final=round(float(tr_f1[-1]), 5),
        valid_f1_final=round(float(va_f1[-1]), 5),
        gap_final=round(float(tr_f1[-1] - va_f1[-1]), 5),
        valid_f1_pred=round(float(micro_f1(y_va, prob)), 5),
    )
    res["curve"] = {
        "iters": list(range(1, num_round + 1, max(1, num_round // 30))),
        "train_f1": [round(float(tr_f1[i]), 5) for i in range(0, num_round, max(1, num_round // 30))],
        "valid_f1": [round(float(va_f1[i]), 5) for i in range(0, num_round, max(1, num_round // 30))],
    }
    return res, booster


def save(res, group):
    res = dict(res)
    res.pop("curve", None)
    res["group"] = group
    line = pd.json_normalize(res, sep="_")
    if os.path.isfile(RESULT_CSV):
        old = pd.read_csv(RESULT_CSV)
        line = pd.concat([old, line], ignore_index=True)
    line.to_csv(RESULT_CSV, index=False)


def show(res):
    print(f"[{res['tag']}] time={res['time_s']}s best_iter={res['best_iter']}/{res['rounds']}")
    print(f"  valid_f1={res['valid_f1']:.5f}  train_f1@best={res['train_f1_at_best']:.5f}  "
          f"gap@best={res['gap_at_best']:.5f}")
    print(f"  末轮: train={res['train_f1_final']:.5f} valid={res['valid_f1_final']:.5f} "
          f"gap={res['gap_final']:.5f}")


# ---------------------------------------------------------------- 各组实验

def exp_timing():
    X, y, _, cats = load("cat")
    tri, vai = get_fold(X, y, 0)
    res, _ = train_one(X.iloc[tri], y[tri], X.iloc[vai], y[vai], cats,
                       {}, num_round=200, tag="timing")
    show(res)


def exp_feature():
    for mode in ["num", "cat_no_geo3", "cat"]:
        X, y, _, cats = load(mode)
        tri, vai = get_fold(X, y, 0)
        res, _ = train_one(X.iloc[tri], y[tri], X.iloc[vai], y[vai], cats,
                           {}, num_round=600, tag=f"feat_{mode}")
        show(res)
        save(res, "feature")


def exp_curve():
    """长轮数学习曲线：观察 train/valid 分离的全过程。"""
    X, y, _, cats = load("cat")
    tri, vai = get_fold(X, y, 0)
    res, _ = train_one(X.iloc[tri], y[tri], X.iloc[vai], y[vai], cats,
                       dict(num_leaves=127, learning_rate=0.1),
                       num_round=1800, tag="curve_nl127_lr0.1")
    show(res)
    with open("curve_nl127_lr0.1.json", "w") as f:
        json.dump(res["curve"], f)
    save(res, "curve")
    for i, it in enumerate(res["curve"]["iters"]):
        print(f"  iter={it:>5d} train={res['curve']['train_f1'][i]:.5f} "
              f"valid={res['curve']['valid_f1'][i]:.5f}")


def exp_refine():
    """在 nl=127 + l2=20 附近精调，并尝试针对高基数类别列的正则。"""
    X, y, _, cats = load("cat")
    tri, vai = get_fold(X, y, 0)
    cfgs = [
        ("nl63_l2_20", dict(num_leaves=63, lambda_l2=20.0)),
        ("nl255_l2_20", dict(num_leaves=255, lambda_l2=20.0)),
        ("nl127_l2_50", dict(num_leaves=127, lambda_l2=50.0)),
        ("nl127_l2_20_cs50", dict(num_leaves=127, lambda_l2=20.0,
                                  cat_smooth=50, min_data_per_group=200)),
        ("nl127_l2_20_cs100", dict(num_leaves=127, lambda_l2=20.0,
                                   cat_smooth=100, min_data_per_group=500,
                                   max_cat_threshold=16)),
        ("nl127_l2_20_ff06", dict(num_leaves=127, lambda_l2=20.0, feature_fraction=0.6)),
    ]
    for tag, p in cfgs:
        res, _ = train_one(X.iloc[tri], y[tri], X.iloc[vai], y[vai], cats,
                           p, num_round=400, tag=tag)
        show(res)
        save(res, "refine")


def exp_leaves():
    X, y, _, cats = load("cat")
    tri, vai = get_fold(X, y, 0)
    for nl in [15, 31, 63, 127, 255]:
        res, _ = train_one(X.iloc[tri], y[tri], X.iloc[vai], y[vai], cats,
                           dict(num_leaves=nl), num_round=600, tag=f"leaves_{nl}")
        show(res)
        save(res, "leaves")


def exp_minleaf():
    X, y, _, cats = load("cat")
    tri, vai = get_fold(X, y, 0)
    for m in [5, 20, 50, 100, 200]:
        res, _ = train_one(X.iloc[tri], y[tri], X.iloc[vai], y[vai], cats,
                           dict(num_leaves=127, min_data_in_leaf=m),
                           num_round=600, tag=f"minleaf_{m}")
        show(res)
        save(res, "minleaf")


def exp_lr():
    X, y, _, cats = load("cat")
    tri, vai = get_fold(X, y, 0)
    for lr, nr in [(0.2, 300), (0.1, 600), (0.05, 1200), (0.02, 2000)]:
        res, _ = train_one(X.iloc[tri], y[tri], X.iloc[vai], y[vai], cats,
                           dict(learning_rate=lr), num_round=nr, tag=f"lr_{lr}_{nr}")
        show(res)
        save(res, "lr")


def exp_reg():
    X, y, _, cats = load("cat")
    tri, vai = get_fold(X, y, 0)
    for ff, l2 in [(0.8, 1.0), (0.5, 1.0), (0.8, 20.0), (0.5, 20.0)]:
        res, _ = train_one(X.iloc[tri], y[tri], X.iloc[vai], y[vai], cats,
                           dict(num_leaves=127, feature_fraction=ff, lambda_l2=l2),
                           num_round=600, tag=f"reg_ff{ff}_l2{l2}")
        show(res)
        save(res, "reg")


def exp_final():
    """最优配置 5 折，输出 oof 与 submission（固定轮数，不在验证折上挑轮）。"""
    name = os.environ.get("FINAL_PARAMS")
    params = json.loads(name) if name else dict(num_leaves=127, learning_rate=0.05,
                                                feature_fraction=0.8, bagging_fraction=0.8,
                                                lambda_l2=20.0)
    rounds = int(os.environ.get("FINAL_ROUNDS", "200"))

    X, y, Xte, cats = load("cat")
    tr_ids = pd.read_csv(f"{DATA}/train_values.csv")["building_id"].values
    te_ids = pd.read_csv(f"{DATA}/test_values.csv")["building_id"].values

    oof_prob = np.zeros((len(X), 3))
    test_prob = np.zeros((len(Xte), 3))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    for f, (tri, vai) in enumerate(skf.split(X, y)):
        p = dict(BASE)
        p.update(params)
        dtr = lgb.Dataset(X.iloc[tri], y[tri], categorical_feature=cats)
        dva = lgb.Dataset(X.iloc[vai], y[vai], reference=dtr, categorical_feature=cats)
        b = lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dtr, dva],
                      valid_names=["train", "valid"])
        oof_prob[vai] = b.predict(X.iloc[vai])
        test_prob += b.predict(Xte) / 5
        s = f1_score(y[vai], oof_prob[vai].argmax(1), average="micro")
        scores.append(s)
        print(f"  fold{f}: valid_f1={s:.5f}  best_iter_on_fold={b.best_iteration}")

    oof = oof_prob.argmax(1) + 1
    cv = f1_score(y + 1, oof, average="micro")
    print(f"\n5-fold OOF micro-F1 = {cv:.5f}  folds={[round(s, 5) for s in scores]}")

    pd.DataFrame({"building_id": tr_ids, "damage_grade": oof.astype(int)}) \
        .to_csv("oof_predictions.csv", index=False)
    pd.DataFrame({"building_id": te_ids, "damage_grade": (test_prob.argmax(1) + 1).astype(int)}) \
        .to_csv("submission.csv", index=False)
    print("已写出 oof_predictions.csv / submission.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("group", nargs="?")
    a = ap.parse_args()
    {"timing": exp_timing, "feature": exp_feature, "curve": exp_curve,
     "refine": exp_refine, "leaves": exp_leaves,
     "minleaf": exp_minleaf, "lr": exp_lr, "reg": exp_reg, "final": exp_final}[a.group or a.stage]()
