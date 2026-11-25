# -*- coding: utf-8 -*-
"""快速 EDA：字段类型、标签分布、类别基数、缺失情况。"""
import pandas as pd

DATA = "data"

tr = pd.read_csv(f"{DATA}/train_values.csv")
te = pd.read_csv(f"{DATA}/test_values.csv")
lb = pd.read_csv(f"{DATA}/train_labels.csv")

print("train_values", tr.shape, "test_values", te.shape, "labels", lb.shape)
print("\n列名:", list(tr.columns))

print("\n标签分布:")
vc = lb.damage_grade.value_counts().sort_index()
for k, v in vc.items():
    print(f"  {k}: {v:>7d}  {v/len(lb):.4f}")

y = lb.damage_grade
t = tr.drop(columns=["building_id"])
print("\n唯一值与缺失:")
for c in t.columns:
    nuniq = t[c].nunique()
    nmiss = int(t[c].isna().sum())
    print(f"  {c:<34} nunique={nuniq:<6d} missing={nmiss}")

print("\n类别特征的取值:")
cat_cols = ["land_surface_condition", "foundation_type", "roof_type",
            "ground_floor_type", "other_floor_type", "position",
            "plan_configuration", "legal_ownership_status"]
for c in cat_cols:
    print(f"  {c:<26}", sorted(t[c].unique().tolist()))

print("\n数值特征描述:")
num_cols = ["count_floors_pre_eq", "age", "area_percentage", "height_percentage", "count_families"]
print(t[num_cols].describe().round(2).to_string())

print("\n各等级下 area/height 均值:")
tmp = t.copy()
tmp["y"] = y.values
print(tmp.groupby("y")[["area_percentage", "height_percentage", "age", "count_floors_pre_eq"]].mean().round(2).to_string())

print("\ntrain/test 的 geo_level_3 覆盖差异:")
tr3, te3 = set(t.geo_level_3_id), set(te.geo_level_3_id)
print("  train geo3:", len(tr3), " test geo3:", len(te3), " test 中不在 train 的:", len(te3 - tr3))
