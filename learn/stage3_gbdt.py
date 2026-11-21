"""阶段 3：手写 GBDT，验证 Friedman (2001) 的核心思想。

不是调库，而是把梯度提升的每一步显式写出来：
    1. 当前模型输出得分 F
    2. 算 softmax 概率 p
    3. 负梯度（伪残差） r = onehot(y) - p
    4. 用回归树拟合 r
    5. F += lr * 新树预测      <- shrinkage

对照三组超参，观察学习率与深度对收敛/过拟合的影响。
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

DATA = r"C:\Users\ben\Desktop\数据挖掘2026\大作业\myWork\nepal-earthquake-damage-agent-task\data"
K = 3


def softmax(F):
    F = F - F.max(axis=1, keepdims=True)
    E = np.exp(F)
    return E / E.sum(axis=1, keepdims=True)


def gbdt_fit(Xtr, ytr, Xva, yva, n_rounds, lr, depth, seed=0):
    """最小 GBDT：多分类 + softmax 负梯度 + 回归树。"""
    Y = np.eye(K)[ytr]
    F_tr = np.zeros((len(Xtr), K))
    F_va = np.zeros((len(Xva), K))
    hist = []

    for m in range(1, n_rounds + 1):
        P = softmax(F_tr)
        for k in range(K):
            resid = Y[:, k] - P[:, k]            # 负梯度 = 伪残差
            tree = DecisionTreeRegressor(max_depth=depth, random_state=seed, min_samples_leaf=20)
            tree.fit(Xtr, resid)
            F_tr[:, k] += lr * tree.predict(Xtr)  # shrinkage
            F_va[:, k] += lr * tree.predict(Xva)

        if m in (1, 2, 5, 10, 20, 30, 50, 75, 100):
            hist.append({
                "round": m,
                "train_loss": round(log_loss(ytr, softmax(F_tr), labels=[0, 1, 2]), 5),
                "val_loss": round(log_loss(yva, softmax(F_va), labels=[0, 1, 2]), 5),
                "val_acc": round(accuracy_score(yva, F_va.argmax(1)), 4),
            })
    return hist


if __name__ == "__main__":
    tr = pd.read_csv(f"{DATA}\\train_values.csv")
    y = pd.read_csv(f"{DATA}\\train_labels.csv")["damage_grade"].to_numpy() - 1
    X = tr.drop(columns=["building_id"])
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].factorize()[0]

    # 260k 全量手写循环太慢，抽 60k 训练；验证集固定为同一批 52k
    Xtr_full, Xva, ytr_full, yva = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    Xtr, ytr = Xtr_full.iloc[:60000], ytr_full[:60000]
    print(f"train={Xtr.shape} val={Xva.shape}")

    configs = [
        ("lr=0.3 depth=3", 0.3, 3),
        ("lr=0.1 depth=3", 0.1, 3),
        ("lr=0.1 depth=6", 0.1, 6),
    ]
    out = {}
    for name, lr, depth in configs:
        t0 = time.time()
        out[name] = gbdt_fit(Xtr, ytr, Xva, yva, 100, lr, depth)
        print(name, f"{time.time()-t0:.1f}s")
        for h in out[name]:
            print("   ", h, flush=True)

    json.dump(out, open(r"C:\Users\ben\Desktop\数据挖掘2026\大作业\myWork\learn\stage3_result.json", "w"), indent=2)
