"""偏差-方差分解的实证。

对同一个验证集，用 25 次不同的 bootstrap 训练集重训模型，得到 25 组预测概率。
Brier 分数可以严格分解（多分类 one-hot 下）：
    E[||p_hat - y||²] = ||E[p_hat] - y||² + E[||p_hat - E[p_hat]||²]
                         偏差²            方差

A. 树深度扫描：看偏差²与方差如何此消彼长
B. 相同深度下，特征子采样 / 随机阈值各自贡献多少偏差和方差
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

DATA = r"C:\Users\ben\Desktop\数据挖掘2026\大作业\myWork\nepal-earthquake-damage-agent-task\data"
N_RUNS = 25

tr = pd.read_csv(f"{DATA}\\train_values.csv")
y = pd.read_csv(f"{DATA}\\train_labels.csv")["damage_grade"].to_numpy()
X = tr.drop(columns=["building_id"])
for c in X.columns:
    if not pd.api.types.is_numeric_dtype(X[c]):
        X[c] = X[c].factorize()[0]

Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
Y = np.eye(3)[yva - 1]           # one-hot，列顺序对应类别 1/2/3
n = len(Xtr)
rng = np.random.default_rng(0)
boots = [rng.integers(0, n, size=n) for _ in range(N_RUNS)]


def decompose(cfg):
    P = []
    for b in boots:
        clf = DecisionTreeClassifier(random_state=0, **cfg)
        clf.fit(Xtr.iloc[b], ytr[b])
        P.append(clf.predict_proba(Xva))
    P = np.array(P)               # (runs, n_val, 3)
    mp = P.mean(0)
    bias2 = float(((mp - Y) ** 2).sum(1).mean())
    var = float(((P - mp) ** 2).sum(2).mean())
    acc = float((mp.argmax(1) + 1 == yva).mean())   # argmax 是 0/1/2，标签是 1/2/3
    return {"acc": round(acc, 4), "bias2": round(bias2, 4),
            "var": round(var, 4), "brier": round(bias2 + var, 4)}


print("=== A. 深度扫描（25 次 bootstrap 的平均） ===")
rows = []
for depth in [2, 4, 8, 12, 20, None]:
    cfg = {"max_depth": depth}
    r = {"max_depth": "None" if depth is None else depth, **decompose(cfg)}
    rows.append(r)
    print(r, flush=True)

print("\n=== B. 深度固定为无限，拆开两个随机化来源 ===")
rows2 = []
for tag, cfg in [
    ("确定性分裂（最优阈值）", {"max_depth": None}),
    ("仅特征子采样 0.5", {"max_depth": None, "max_features": 0.5}),
    ("特征 + 随机阈值", {"max_depth": None, "max_features": 0.5, "splitter": "random"}),
]:
    r = {"config": tag, **decompose(cfg)}
    rows2.append(r)
    print(r, flush=True)

json.dump({"depth": rows, "splitter": rows2},
          open(r"C:\Users\ben\Desktop\数据挖掘2026\大作业\myWork\learn\stage8_bias_var.json", "w"), indent=2)
