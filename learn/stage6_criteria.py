"""三种分裂准则的数值验证。

A. 小例子手算：同一组数据上，信息增益 / 增益率 / Gini 下降 / MSE 下降
B. 随机 ID 实验：为什么 ID3 的信息增益会被多取值特征骗，C4.5 如何用增益率修正
C. 真实数据：三种准则选出的最佳阈值是否一致
"""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

DATA = r"C:\Users\ben\Desktop\数据挖掘2026\大作业\myWork\nepal-earthquake-damage-agent-task\data"
np.random.seed(0)


def ent(y):
    p = np.bincount(y) / len(y)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def gini(y):
    p = np.bincount(y) / len(y)
    return float(1 - (p ** 2).sum())


def mse(y):
    return float(((y - y.mean()) ** 2).mean())


# ---------------- A. 小例子 ----------------
print("=== A. 5 个样本 [1,1,0,0,0]，特征 A 分成 [1,1,0] / [0,0] ===")
y = np.array([1, 1, 0, 0, 0])
D1, D2 = np.array([1, 1, 0]), np.array([0, 0])
n1, n2, n = len(D1), len(D2), len(y)

print(f"父节点 Ent={ent(y):.4f}  Gini={gini(y):.4f}")
print(f"子 D1  Ent={ent(D1):.4f}  Gini={gini(D1):.4f}")
print(f"子 D2  Ent={ent(D2):.4f}  Gini={gini(D2):.4f}")

gain = ent(y) - n1 / n * ent(D1) - n2 / n * ent(D2)
iv = -(n1 / n * np.log2(n1 / n) + n2 / n * np.log2(n2 / n))
print(f"信息增益 Gain={gain:.4f}")
print(f"固有值   IV={iv:.4f}")
print(f"增益率   Gain_ratio={gain / iv:.4f}")

gini_idx = n1 / n * gini(D1) + n2 / n * gini(D2)
print(f"Gini_index={gini_idx:.4f}  Gini 下降={gini(y) - gini_idx:.4f}")

yr = np.array([10.0, 12.0, 20.0, 22.0, 26.0])
r1, r2 = yr[:3], yr[3:]
mse_idx = len(r1) / 5 * mse(r1) + len(r2) / 5 * mse(r2)
print(f"MSE 父={mse(yr):.2f}  加权子={mse_idx:.2f}  下降={mse(yr) - mse_idx:.2f}")

# ---------------- B. 随机 ID 实验 ----------------
print("\n=== B. 1000 个样本，标签与特征完全无关 ===")
n = 1000
yy = np.random.randint(0, 2, n)
ent_y = ent(yy)
print(f"父节点熵 Ent(D)={ent_y:.4f} bit")

# 纯随机 ID：每个样本一个取值，多叉分裂后每个子节点纯度为 0 熵
iv_id = np.log2(n)
print(f"ID 多叉分裂: 信息增益={ent_y:.4f}（拿满！）  IV={iv_id:.4f}  增益率={ent_y / iv_id:.4f}")

# 有真实信号的特征：15% 标签翻转噪声
f = yy.copy()
flip = np.random.rand(n) < 0.15
f[flip] = 1 - f[flip]
p1 = f.mean()
g_real = ent_y - p1 * ent(yy[f == 1]) - (1 - p1) * ent(yy[f == 0])
iv_real = -(p1 * np.log2(p1) + (1 - p1) * np.log2(1 - p1))
print(f"有信号特征(15%噪声): 信息增益={g_real:.4f}  IV={iv_real:.4f}  增益率={g_real / iv_real:.4f}")

# ---------------- C. 真实数据：阈值是否一致 ----------------
print("\n=== C. 真实数据：三种准则选出的最佳二分阈值 ===")
tr = pd.read_csv(f"{DATA}\\train_values.csv").head(30000)
y3 = pd.read_csv(f"{DATA}\\train_labels.csv")["damage_grade"].to_numpy()[:30000] - 1
X = tr.drop(columns=["building_id"])
for c in X.columns:
    if not pd.api.types.is_numeric_dtype(X[c]):
        X[c] = X[c].factorize()[0]


def best_split(x, y, crit):
    ths = np.unique(np.quantile(x, np.linspace(0.05, 0.95, 19)))
    best = (-1, None)
    for t in ths:
        l, r = y[x <= t], y[x > t]
        if len(l) < 50 or len(r) < 50:
            continue
        if crit == "gini":
            s = gini(y) - (len(l) / len(y) * gini(l) + len(r) / len(y) * gini(r))
        else:
            g = ent(y) - (len(l) / len(y) * ent(l) + len(r) / len(y) * ent(r))
            iv = -(len(l) / len(y) * np.log2(len(l) / len(y))
                   + len(r) / len(y) * np.log2(len(r) / len(y)))
            s = g / iv if crit == "gain_ratio" else g
        if s > best[0]:
            best = (s, t)
    return best


for col in ["count_floors_pre_eq", "area_percentage", "geo_level_3_id"]:
    x = X[col].to_numpy(float)
    line = f"{col:22s} nunique={X[col].nunique():6d}"
    for crit in ["gain", "gain_ratio", "gini"]:
        s, t = best_split(x, y3, crit)
        line += f" | {crit}: t={t:>7.1f} s={s:.4f}"
    print(line)
