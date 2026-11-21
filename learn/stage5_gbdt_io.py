"""回放 GBDT 的中间过程：看清每棵树收到什么、吐出什么。

同时统计随机森林单棵树实际用到的特征数，纠正"一棵树只看一个特征"的误解。
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor

DATA = r"C:\Users\ben\Desktop\数据挖掘2026\大作业\myWork\nepal-earthquake-damage-agent-task\data"
K = 3
np.set_printoptions(precision=3, suppress=True)

tr = pd.read_csv(f"{DATA}\\train_values.csv")
y_all = pd.read_csv(f"{DATA}\\train_labels.csv")["damage_grade"].to_numpy() - 1
FEATS = ["area_percentage", "height_percentage"]

rng = np.random.default_rng(0)
idx = rng.choice(len(tr), 300, replace=False)
X = tr.loc[idx, FEATS].to_numpy(float)
y = y_all[idx]

print("=== 数据 ===")
print(f"n={len(X)}  特征={FEATS}")
print(f"类别分布: {np.bincount(y, minlength=3).tolist()}")

Y = np.eye(K)[y]
prior = np.bincount(y, minlength=3) / len(y)
F = np.log(prior)[None, :].repeat(len(X), axis=0)   # 常数起点 = 对数先验


def softmax(A):
    A = A - A.max(axis=1, keepdims=True)
    E = np.exp(A)
    return E / E.sum(axis=1, keepdims=True)


print("\n=== 第 0 轮：常数起点 ===")
print(f"F0 = log(先验) = {np.log(prior)}")
print(f"p0 = softmax(F0) = {prior}  (所有样本相同)")

# ---------- 两轮提升 ----------
lr = 1.0
for m in range(1, 3):
    P = softmax(F)
    R = Y - P                                   # 负梯度 / 伪残差
    print(f"\n=== 第 {m} 轮 ===")
    print(f"残差矩阵形状: {R.shape}  <- 与 X 同形状，逐样本逐类别")
    for s in [0, 1, 2]:
        print(f"  样本 #{s:3d}: y={y[s]+1}  p={P[s]}  r=y-p={R[s]}")

    # 每类训练一棵回归树
    F_new = F.copy()
    for k in range(K):
        tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=15, random_state=0)
        tree.fit(X, R[:, k])
        leaf_vals = tree.tree_.value[:, 0, 0]
        leaf_n = tree.tree_.n_node_samples
        leaves = [(round(float(v), 3), int(n)) for v, n in zip(leaf_vals, leaf_n)
                  if True]
        # 只打印叶子节点
        is_leaf = tree.tree_.children_left == -1
        info = [(round(float(v), 3), int(n)) for v, n in zip(leaf_vals[is_leaf], leaf_n[is_leaf])]
        print(f"  类别 {k+1} 的回归树: {is_leaf.sum()} 个叶子, (叶子值, 样本数) = {info}")
        F_new[:, k] += lr * tree.predict(X)
    F = F_new

P = softmax(F)
acc = (P.argmax(1) == y).mean()
print(f"\n=== 两轮后的类别概率（前 3 个样本） ===")
for s in [0, 1, 2]:
    print(f"  样本 #{s}: y={y[s]+1}  F={F[s]}  p={P[s]}  pred={P[s].argmax()+1}")
print(f"训练集 micro-F1 = {acc:.4f}")

# ---------- 残差是否在收缩 ----------
R1 = Y - softmax(np.log(prior)[None, :].repeat(len(X), axis=0))
print(f"\n第 1 轮残差平均绝对值: {np.abs(R1).mean():.4f}")
print(f"第 2 轮残差平均绝对值应更小：这棵新树是在把上一轮的误差打薄")

# ---------- 随机森林：单棵树到底用了几个特征 ----------
print("\n=== 随机森林的单棵树用了多少特征 ===")
X38 = tr.drop(columns=["building_id"]).copy()
for c in X38.columns:
    if not pd.api.types.is_numeric_dtype(X38[c]):
        X38[c] = X38[c].factorize()[0]
rf = RandomForestClassifier(n_estimators=20, max_features="sqrt", max_depth=8,
                            random_state=0, n_jobs=-1)
rf.fit(X38, y_all)
used = []
for est in rf.estimators_:
    f = est.tree_.feature
    used.append(len(set(f[f >= 0].tolist())))
print(f"每棵树用到的不同特征数: 平均 {np.mean(used):.1f} 最少 {min(used)} 最多 {max(used)}  (总特征 38)")
