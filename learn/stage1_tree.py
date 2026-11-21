"""阶段 1：单棵决策树。观察 depth 如何控制偏差-方差，以及过拟合。

数据：项目原始数据，不做任何特征工程。
验证：固定 80/20 分层 hold-out，所有阶段共用同一个划分。
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

DATA = r"C:\Users\ben\Desktop\数据挖掘2026\大作业\myWork\nepal-earthquake-damage-agent-task\data"

tr = pd.read_csv(f"{DATA}\\train_values.csv")
y = pd.read_csv(f"{DATA}\\train_labels.csv")["damage_grade"].to_numpy()
X = tr.drop(columns=["building_id"])

# 类别列统一转成整数编码（对树而言等价，只是方便 sklearn 处理）
for c in X.columns:
    if not pd.api.types.is_numeric_dtype(X[c]):
        X[c] = X[c].factorize()[0]

Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"train={Xtr.shape} val={Xva.shape}")

rows = []
for depth in [2, 4, 6, 8, 12, 20, None]:
    t0 = time.time()
    clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
    clf.fit(Xtr, ytr)
    tr_pred = clf.predict(Xtr)
    va_pred = clf.predict(Xva)
    rows.append({
        "max_depth": "None" if depth is None else depth,
        "n_leaves": int(clf.get_n_leaves()),
        "train_acc": round(accuracy_score(ytr, tr_pred), 4),
        "val_acc": round(accuracy_score(yva, va_pred), 4),
        "val_f1": round(f1_score(yva, va_pred, average="micro"), 4),
        "gap": round(accuracy_score(ytr, tr_pred) - accuracy_score(yva, va_pred), 4),
        "sec": round(time.time() - t0, 1),
    })
    print(rows[-1], flush=True)

json.dump(rows, open(r"C:\Users\ben\Desktop\数据挖掘2026\大作业\myWork\learn\stage1_result.json", "w"), indent=2)
