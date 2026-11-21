"""阶段 2：随机森林 / ExtraTrees。观察随机化如何降低方差。

两个实验：
A. 方差实验 —— 用不同 bootstrap 种子训 10 棵深树，看验证精度的波动；
   再对比 splitter='best'（普通树）与 splitter='random'（ExtraTrees 式随机阈值）。
B. 集成规模 —— 树的数量从 1 增到 100，看验证精度如何收敛。
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

DATA = r"C:\Users\ben\Desktop\数据挖掘2026\大作业\myWork\nepal-earthquake-damage-agent-task\data"

tr = pd.read_csv(f"{DATA}\\train_values.csv")
y = pd.read_csv(f"{DATA}\\train_labels.csv")["damage_grade"].to_numpy()
X = tr.drop(columns=["building_id"])
for c in X.columns:
    if not pd.api.types.is_numeric_dtype(X[c]):
        X[c] = X[c].factorize()[0]

Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
n = len(Xtr)
rng = np.random.default_rng(0)

# ---------- A. 方差实验 ----------
var_rows = []
for splitter in ["best", "random"]:
    accs = []
    for seed in range(10):
        idx = rng.integers(0, n, size=n)          # 手写 bootstrap
        clf = DecisionTreeClassifier(
            max_depth=20, splitter=splitter, random_state=seed,
            max_features=0.5 if splitter == "random" else None,
        )
        clf.fit(Xtr.iloc[idx], ytr[idx])
        accs.append(accuracy_score(yva, clf.predict(Xva)))
    var_rows.append({
        "variant": "普通树 best" if splitter == "best" else "随机阈值 random",
        "mean": round(float(np.mean(accs)), 4),
        "std": round(float(np.std(accs)), 4),
        "min": round(float(np.min(accs)), 4),
        "max": round(float(np.max(accs)), 4),
    })
    print(var_rows[-1], flush=True)

# ---------- B. 集成规模 ----------
curve = []
for name, cls in [("RandomForest", RandomForestClassifier), ("ExtraTrees", ExtraTreesClassifier)]:
    model = cls(
        n_estimators=1, warm_start=True, max_depth=20,
        max_features=0.5, n_jobs=-1, random_state=42,
    )
    for k in [1, 5, 10, 25, 50, 100]:
        model.set_params(n_estimators=k)
        model.fit(Xtr, ytr)
        acc = accuracy_score(yva, model.predict(Xva))
        curve.append({"model": name, "n_trees": k, "val_acc": round(acc, 4)})
        print(curve[-1], flush=True)

json.dump({"variance": var_rows, "curve": curve},
          open(r"C:\Users\ben\Desktop\数据挖掘2026\大作业\myWork\learn\stage2_result.json", "w"), indent=2)
