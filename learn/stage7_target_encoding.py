"""验证 geo_level_3_id 为什么不能直接喂树，以及目标编码为什么必须折内做。

A. 编号检验：geo_level_3_id 的数值是否带地理顺序
B. 直接喂 ID：树只能做阈值切分，切出来的"ID 区间"有没有意义
C. 三种编码方式的 CV 对比：直接喂 / 折内 OOF 编码 / 全量编码（泄漏）
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

DATA = r"C:\Users\ben\Desktop\数据挖掘2026\大作业\myWork\nepal-earthquake-damage-agent-task\data"
COL = "geo_level_3_id"
K = 3

tr = pd.read_csv(f"{DATA}\\train_values.csv")
y = pd.read_csv(f"{DATA}\\train_labels.csv")["damage_grade"].to_numpy() - 1
X = tr.drop(columns=["building_id"])
for c in X.columns:
    if not pd.api.types.is_numeric_dtype(X[c]):
        X[c] = X[c].factorize()[0]

# ---------------- A. 编号检验 ----------------
print("=== A. geo_level_3_id 的编号规律 ===")
print(f"取值数={X[COL].nunique()}  样本数={len(X)}")
sizes = X[COL].value_counts()
print(f"每区样本数：中位数={sizes.median():.0f}  最小={sizes.min()}  最大={sizes.max()}")
print(f"样本数<10 的区占比={(sizes < 10).mean():.1%}")

# 同一 geo_level_2 下的 geo_level_3，ID 是否连成区间
grp = X.groupby("geo_level_2_id")[COL].agg(["min", "max", "nunique"])
span_ratio = (grp["max"] - grp["min"] + 1) / grp["nunique"]
print(f"\n同一 geo_level_2 内，ID 跨度/实际区数：中位数={span_ratio.median():.1f}")
print("（≈1 表示 ID 按地理连续编号；远大于 1 表示编号与位置无关）")

# ---------------- B. 直接喂 ID：阈值切分 ----------------
print("\n=== B. 单棵 depth=1 树在 geo_level_3_id 上的切分 ===")
clf = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X[[COL]], y)
left, right = clf.tree_.children_left[0], clf.tree_.children_right[0]
print(f"分裂阈值 < {clf.tree_.threshold[0]:.0f}")
print(f"左侧样本={clf.tree_.n_node_samples[left]:6d}（区数={X.loc[X[COL] <= clf.tree_.threshold[0], COL].nunique()}）")
print(f"右侧样本={clf.tree_.n_node_samples[right]:6d}（区数={X.loc[X[COL] > clf.tree_.threshold[0], COL].nunique()}）")
print(f"训练精度={clf.score(X[[COL]], y):.4f}  （多数类基线={np.bincount(y).max()/len(y):.4f}）")

# ---------------- C. 三种编码的 CV 对比 ----------------
print("\n=== C. 5 折 CV：micro-F1（仅用 geo_level_3_id 这一个特征） ===")
prior = np.bincount(y, minlength=K) / len(y)


def encode(train_ids, train_y, apply_ids, alpha=20.0):
    """平滑目标编码：p_k = (n_k + alpha*prior_k) / (n + alpha)"""
    out = np.tile(prior, (len(apply_ids), 1))
    df = pd.DataFrame({"id": train_ids, "y": train_y})
    for k in range(K):
        cnt = df.assign(hit=(df.y == k).astype(float)).groupby("id").agg(n=("hit", "size"), nk=("hit", "sum"))
        p = ((cnt["nk"] + alpha * prior[k]) / (cnt["n"] + alpha)).to_dict()
        out[:, k] = pd.Series(apply_ids).map(p).fillna(prior[k]).to_numpy()
    return out


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
res = {"raw_id": [], "oof_te": [], "leaky_te": []}
params = dict(objective="multiclass", num_class=3, learning_rate=0.1,
              num_leaves=31, min_data_in_leaf=40, verbose=-1, num_threads=8, seed=42)

for fold, (itr, iva) in enumerate(skf.split(X, y)):
    ids = X[COL].to_numpy()

    # 1) 直接喂 ID
    b = lgb.train(params, lgb.Dataset(ids[itr].reshape(-1, 1), label=y[itr]), num_boost_round=150)
    res["raw_id"].append(f1_score(y[iva], b.predict(ids[iva].reshape(-1, 1)).argmax(1), average="micro"))

    # 2) 折内 OOF 编码：统计量只来自本折训练部分
    tr_enc = encode(ids[itr], y[itr], ids[itr])
    va_enc = encode(ids[itr], y[itr], ids[iva])
    b = lgb.train(params, lgb.Dataset(tr_enc, label=y[itr]), num_boost_round=150)
    res["oof_te"].append(f1_score(y[iva], b.predict(va_enc).argmax(1), average="micro"))

    # 3) 泄漏编码：用 train+valid 全体统计，验证集信息被学进去了
    all_enc = encode(ids, y, ids)
    b = lgb.train(params, lgb.Dataset(all_enc[itr], label=y[itr]), num_boost_round=150)
    res["leaky_te"].append(f1_score(y[iva], b.predict(all_enc[iva]).argmax(1), average="micro"))

for k, v in res.items():
    print(f"{k:10s} mean={np.mean(v):.4f}  folds={[round(x, 4) for x in v]}")
