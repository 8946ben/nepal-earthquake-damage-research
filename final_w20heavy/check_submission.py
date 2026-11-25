#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立验收脚本（由主 agent 提供，放在只读 /seed 中运行，不使用鱼自己写的校验逻辑）。

检查内容：
  1. /workspace/submission.csv 存在、列名与行数符合 data/submission_format.csv
  2. damage_grade 全部为整数 1/2/3，且 building_id 与模板一一对应（顺序无关）
  3. /workspace/oof_predictions.csv 存在，能按 building_id 与 train_labels.csv 对齐
  4. 用 OOF 预测重算 micro-averaged F1（不采信鱼的自我报告）

输出最后一行：FG_RESULT {...}
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

WS = os.environ.get("FG_WORKSPACE", "/workspace")


def find_data_dir(ws):
    cand = [os.path.join(ws, "data")]
    for name in sorted(os.listdir(ws)):
        p = os.path.join(ws, name)
        if os.path.isdir(p) and os.path.isfile(os.path.join(p, "train_labels.csv")):
            cand.append(p)
    for c in cand:
        if os.path.isfile(os.path.join(c, "train_labels.csv")):
            return c
    return None


def fail(msg, metrics=None):
    print("FG_RESULT " + json.dumps({
        "passed": False,
        "metrics": metrics or {},
        "notes": msg,
    }, ensure_ascii=False))
    sys.exit(0)


def main():
    data = find_data_dir(WS)
    if not data:
        fail("找不到 data/train_labels.csv")

    fmt_path = os.path.join(data, "submission_format.csv")
    sub_path = os.path.join(WS, "submission.csv")
    oof_path = os.path.join(WS, "oof_predictions.csv")

    if not os.path.isfile(sub_path):
        fail("缺少 /workspace/submission.csv")

    fmt = pd.read_csv(fmt_path)
    sub = pd.read_csv(sub_path)
    if list(sub.columns) != ["building_id", "damage_grade"]:
        fail("submission.csv 列必须恰好是 building_id,damage_grade，实际 %s" % list(sub.columns))
    if len(sub) != len(fmt):
        fail("submission.csv 行数 %d != 模板 %d" % (len(sub), len(fmt)))
    if sub["building_id"].duplicated().any():
        fail("submission.csv 存在重复 building_id")
    if set(sub["building_id"]) != set(fmt["building_id"]):
        fail("submission.csv 的 building_id 集合与模板不一致")
    grades = sub["damage_grade"]
    if not np.issubdtype(grades.dtype, np.integer):
        fail("damage_grade 必须是整数类型，实际 dtype=%s" % grades.dtype)
    bad = set(pd.unique(grades)) - {1, 2, 3}
    if bad:
        fail("damage_grade 出现非法取值 %s" % sorted(bad))

    if not os.path.isfile(oof_path):
        fail("缺少 /workspace/oof_predictions.csv（交叉验证 OOF 预测，无法验证 CV 分数）")

    oof = pd.read_csv(oof_path)
    cols = {c.lower(): c for c in oof.columns}
    if "building_id" not in cols or "damage_grade" not in cols:
        fail("oof_predictions.csv 需包含 building_id 与 damage_grade 两列，实际 %s" % list(oof.columns))
    oof = oof.rename(columns={cols["building_id"]: "building_id", cols["damage_grade"]: "damage_grade"})

    labels = pd.read_csv(os.path.join(data, "train_labels.csv"))
    m = labels.merge(oof[["building_id", "damage_grade"]], on="building_id", how="inner",
                     suffixes=("_true", "_pred"))
    if len(m) != len(labels):
        fail("OOF 覆盖 %d / %d 条训练样本，覆盖率不足" % (len(m), len(labels)))
    if not np.issubdtype(m["damage_grade_pred"].dtype, np.integer):
        fail("OOF 的 damage_grade 必须是整数")

    cv_f1 = float(f1_score(m["damage_grade_true"], m["damage_grade_pred"], average="micro"))

    dist = sub["damage_grade"].value_counts(normalize=True).sort_index()
    train_dist = labels["damage_grade"].value_counts(normalize=True).sort_index()
    max_gap = float(max(abs(dist.get(k, 0) - train_dist.get(k, 0)) for k in (1, 2, 3)))

    notes = "OOF micro-F1=%.5f（%d 行）；提交分布与训练分布最大偏差 %.4f" % (cv_f1, len(m), max_gap)
    metrics = {"cv_f1": round(cv_f1, 5), "label_dist_gap": round(max_gap, 4)}
    print("FG_RESULT " + json.dumps({"passed": True, "metrics": metrics, "notes": notes},
                                    ensure_ascii=False))


if __name__ == "__main__":
    main()
