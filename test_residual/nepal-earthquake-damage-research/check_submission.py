#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立验收脚本（随任务包提供，不依赖任何 agent 自己写的校验逻辑）。

用法（在本目录内）：
    python check_submission.py
    # 或指定其他工作目录：
    WS_DIR=/path/to/work python check_submission.py
    # Windows PowerShell: $env:WS_DIR="D:\\work"; python check_submission.py

检查内容：
  1. submission.csv 存在、列名与行数符合 data/submission_format.csv
  2. damage_grade 全部为整数 1/2/3，building_id 与模板一一对应（顺序无关）
  3. 若提供 oof_predictions.csv，则按 building_id 与 train_labels.csv 对齐，
     用 OOF 预测重算 micro-averaged F1（不采信自我报告）
  4. 提交的标签分布与训练集分布的最大偏差（参考值）

最后一行输出：FG_RESULT {json}
退出码恒为 0（结果以 FG_RESULT 为准），便于流水线收集。
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

WS = os.environ.get("WS_DIR") or os.path.dirname(os.path.abspath(__file__))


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


def done(passed, notes, metrics=None):
    print("FG_RESULT " + json.dumps({
        "passed": bool(passed),
        "metrics": metrics or {},
        "notes": notes,
    }, ensure_ascii=False))
    sys.exit(0)


def main():
    data = find_data_dir(WS)
    if not data:
        done(False, "在 %s 下找不到 data/train_labels.csv" % WS)

    fmt_path = os.path.join(data, "submission_format.csv")
    sub_path = os.path.join(WS, "submission.csv")
    oof_path = os.path.join(WS, "oof_predictions.csv")

    if not os.path.isfile(sub_path):
        done(False, "缺少 %s" % sub_path)

    fmt = pd.read_csv(fmt_path)
    sub = pd.read_csv(sub_path)
    if list(sub.columns) != ["building_id", "damage_grade"]:
        done(False, "submission.csv 列必须恰好是 building_id,damage_grade，实际 %s" % list(sub.columns))
    if len(sub) != len(fmt):
        done(False, "submission.csv 行数 %d != 模板 %d" % (len(sub), len(fmt)))
    if sub["building_id"].duplicated().any():
        done(False, "submission.csv 存在重复 building_id")
    if set(sub["building_id"]) != set(fmt["building_id"]):
        done(False, "submission.csv 的 building_id 集合与模板不一致")
    grades = sub["damage_grade"]
    if not np.issubdtype(grades.dtype, np.integer):
        done(False, "damage_grade 必须是整数类型，实际 dtype=%s（不要写成 1.0/2.0/3.0）" % grades.dtype)
    bad = set(pd.unique(grades)) - {1, 2, 3}
    if bad:
        done(False, "damage_grade 出现非法取值 %s" % sorted(bad))

    labels = pd.read_csv(os.path.join(data, "train_labels.csv"))
    dist = sub["damage_grade"].value_counts(normalize=True).sort_index()
    train_dist = labels["damage_grade"].value_counts(normalize=True).sort_index()
    max_gap = float(max(abs(dist.get(k, 0) - train_dist.get(k, 0)) for k in (1, 2, 3)))

    if not os.path.isfile(oof_path):
        done(True,
             "提交格式检查通过（%d 行）；未提供 oof_predictions.csv，CV 分数未复核；"
             "提交分布与训练分布最大偏差 %.4f" % (len(sub), max_gap),
             {"label_dist_gap": round(max_gap, 4)})

    oof = pd.read_csv(oof_path)
    cols = {c.lower(): c for c in oof.columns}
    if "building_id" not in cols or "damage_grade" not in cols:
        done(False, "oof_predictions.csv 需包含 building_id 与 damage_grade 两列，实际 %s" % list(oof.columns))
    oof = oof.rename(columns={cols["building_id"]: "building_id", cols["damage_grade"]: "damage_grade"})

    m = labels.merge(oof[["building_id", "damage_grade"]], on="building_id", how="inner",
                     suffixes=("_true", "_pred"))
    if len(m) != len(labels):
        done(False, "OOF 覆盖 %d / %d 条训练样本，覆盖率不足" % (len(m), len(labels)))
    if not np.issubdtype(m["damage_grade_pred"].dtype, np.integer):
        done(False, "OOF 的 damage_grade 必须是整数")

    cv_f1 = float(f1_score(m["damage_grade_true"], m["damage_grade_pred"], average="micro"))
    done(True,
         "OOF micro-F1=%.5f（%d 行）；提交分布与训练分布最大偏差 %.4f" % (cv_f1, len(m), max_gap),
         {"cv_f1": round(cv_f1, 5), "label_dist_gap": round(max_gap, 4)})


if __name__ == "__main__":
    main()
