"""验证：sklearn 与 LightGBM 的树结构到底是 CART 还是 ID3/C4.5。"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

DATA = r"C:\Users\ben\Desktop\数据挖掘2026\大作业\myWork\nepal-earthquake-damage-agent-task\data"

tr = pd.read_csv(f"{DATA}\\train_values.csv").head(20000)
y = pd.read_csv(f"{DATA}\\train_labels.csv")["damage_grade"].to_numpy()[:20000]
X = tr.drop(columns=["building_id"])
for c in X.columns:
    if not pd.api.types.is_numeric_dtype(X[c]):
        X[c] = X[c].factorize()[0]

print("=== 分类树：每个节点的子节点数 ===")
for crit in ["gini", "entropy", "log_loss"]:
    clf = DecisionTreeClassifier(max_depth=2, criterion=crit, random_state=0).fit(X, y)
    t = clf.tree_
    widths = []
    for node in range(t.node_count):
        widths.append(int(t.children_left[node] != -1) + int(t.children_right[node] != -1))
    print(f"{crit:9s} node_count={t.node_count:3d} 每个节点子节点数={sorted(set(widths))} "
          f"内部节点分裂方式=阈值比较")

print("\n=== 回归树：目标就是残差，输出是叶子均值 ===")
reg = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X, y.astype(float))
print(f"criterion={reg.criterion} node_count={reg.tree_.node_count} "
      f"叶子值类型={type(reg.tree_.value[0][0][0]).__name__}")

print("\n=== LightGBM 的树：内部节点字段 ===")
booster = lgb.train(
    dict(objective="multiclass", num_class=3, num_leaves=8, verbose=-1, num_threads=4),
    lgb.Dataset(X, label=y - 1), num_boost_round=3,
)
dump = booster.dump_model()["tree_info"][0]["tree_structure"]
print("节点字段:", sorted(dump.keys()))
print("split_feature:", dump.get("split_feature"), "threshold:", dump.get("threshold"))
print("左子叶:", dump["left_child"].get("leaf_value"), "右子叶:", dump["right_child"].get("leaf_value"))
