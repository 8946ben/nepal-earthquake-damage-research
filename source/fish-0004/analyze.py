"""Error analysis on final OOF predictions -> artifacts/error_analysis.md"""
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from train import load_data

tr, _ = load_data()
oof = pd.read_csv("oof_predictions.csv")
df = tr.merge(oof, on="building_id", suffixes=("_true", "_pred"))
y, p = df.damage_grade_true.values, df.damage_grade_pred.values

lines = ["# 错误分析（基于 5 折 OOF）", ""]
lines.append("## 混淆矩阵（行=真实，列=预测）")
cm = confusion_matrix(y, p, labels=[1, 2, 3])
lines.append(pd.DataFrame(cm, index=[1, 2, 3], columns=[1, 2, 3]).to_string())
lines.append("")
lines.append("## 分类报告")
lines.append("```")
lines.append(classification_report(y, p, digits=4))
lines.append("```")

for col in ["foundation_type", "geo_level_1_id", "count_floors_pre_eq"]:
    g = df.assign(ok=(y == p)).groupby(col)["ok"].agg(["mean", "count"])
    g = g[g["count"] >= 500].sort_values("mean")
    lines.append(f"## 按 {col} 的准确率（样本数>=500）")
    lines.append(g.round(4).to_string())
    lines.append("")

df["age_bin"] = pd.cut(df.age, [-1, 10, 20, 30, 50, 100, 1000])
g = df.assign(ok=(y == p)).groupby("age_bin", observed=True)["ok"].agg(["mean", "count"])
lines.append("## 按房龄分箱的准确率")
lines.append(g.round(4).to_string())

open("artifacts/error_analysis.md", "w").write("\n".join(lines))
print("\n".join(lines[:30]))