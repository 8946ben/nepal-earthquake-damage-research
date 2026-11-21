"""阶段 4：LightGBM。验证工程优化兑现了什么。

对比三件事：
1. leaf-wise 生长 —— 同样叶子预算下损失是否更低
2. 叶子数的收益曲线
3. 与 sklearn HistGradientBoosting 的速度差（同为直方图 GBDT）
"""
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split

DATA = r"C:\Users\ben\Desktop\数据挖掘2026\大作业\myWork\nepal-earthquake-damage-agent-task\data"

tr = pd.read_csv(f"{DATA}\\train_values.csv")
y = pd.read_csv(f"{DATA}\\train_labels.csv")["damage_grade"].to_numpy() - 1
X = tr.drop(columns=["building_id"])
for c in X.columns:
    if not pd.api.types.is_numeric_dtype(X[c]):
        X[c] = X[c].factorize()[0]

Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"train={Xtr.shape} val={Xva.shape}")

base = dict(
    objective="multiclass", num_class=3, metric="multi_logloss",
    learning_rate=0.05, min_data_in_leaf=20,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
    verbose=-1, num_threads=8, seed=42,
)

rows = []
for tag, extra in [
    ("leaf-wise leaves=8", {"num_leaves": 8, "max_depth": -1}),
    ("leaf-wise leaves=31", {"num_leaves": 31, "max_depth": -1}),
    ("leaf-wise leaves=127", {"num_leaves": 127, "max_depth": -1}),
    ("level-wise depth=7", {"num_leaves": 128, "max_depth": 7}),
]:
    t0 = time.time()
    params = {**base, **extra}
    dtr = lgb.Dataset(Xtr, label=ytr)
    dva = lgb.Dataset(Xva, label=yva, reference=dtr)
    booster = lgb.train(
        params, dtr, num_boost_round=1500,
        valid_sets=[dva], valid_names=["val"],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    pred = booster.predict(Xva, num_iteration=booster.best_iteration)
    rows.append({
        "config": tag,
        "best_iter": int(booster.best_iteration),
        "val_f1": round(accuracy_score(yva, pred.argmax(1)), 4),
        "val_logloss": round(log_loss(yva, pred, labels=[0, 1, 2]), 5),
        "sec": round(time.time() - t0, 1),
    })
    print(rows[-1], flush=True)

# sklearn 直方图 GBDT：同为直方图 + level-wise，用于速度对照
t0 = time.time()
hgb = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
    early_stopping=True, validation_fraction=0.1, random_state=42,
)
hgb.fit(Xtr, ytr)
p = hgb.predict_proba(Xva)
rows.append({
    "config": "sklearn HistGB 300轮",
    "best_iter": int(hgb.n_iter_),
    "val_f1": round(accuracy_score(yva, p.argmax(1)), 4),
    "val_logloss": round(log_loss(yva, p, labels=[0, 1, 2]), 5),
    "sec": round(time.time() - t0, 1),
})
print(rows[-1], flush=True)

json.dump(rows, open(r"C:\Users\ben\Desktop\数据挖掘2026\大作业\myWork\learn\stage4_result.json", "w"), indent=2)
