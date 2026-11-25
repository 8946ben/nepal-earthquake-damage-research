#!/usr/bin/env python3
"""
core6r7 复现脚本：6 个概率矩阵固定等权（各 1/6）→ argmax。

用法：
    python3 assemble_core6r7.py --data-dir ./data --members-dir ./members --out-dir ./out

要求：
    data/            train_values.csv, train_labels.csv, test_values.csv, submission_format.csv
    members/         members.json + 6 组 oof/test .npy（按 members.json 里的文件名）

members.json 格式：
{
  "slots": [
    {"name": "hill9",    "oof": "p1_hill9_oof.npy",    "test": "p1_hill9_test.npy"},
    {"name": "final9",   "oof": "p2_final9_oof.npy",   "test": "p2_final9_test.npy"},
    {"name": "ff75",     "oof": "p3_ff75_oof.npy",     "test": "p3_ff75_test.npy"},
    {"name": "blend4",   "oof": "p4_blend4_oof.npy",   "test": "p4_blend4_test.npy"},
    {"name": "xgb",      "oof": "p5_xgb_oof.npy",      "test": "p5_xgb_test.npy"},
    {"name": "chirui_r7","oof": "p6_chirui_r7_oof.npy","test": "p6_chirui_r7_test.npy"}
  ]
}

所有矩阵形状：OOF = (260601, 3)，test = (86868, 3)，每行和为 1。
"""
import os
import json
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss


def sanitize(a):
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    a = np.clip(a, 0.0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return a / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--members-dir", default="./members")
    ap.add_argument("--out-dir", default="./out")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train = pd.read_csv(os.path.join(args.data_dir, "train_values.csv"))
    labels = pd.read_csv(os.path.join(args.data_dir, "train_labels.csv"))
    test = pd.read_csv(os.path.join(args.data_dir, "test_values.csv"))
    y = labels.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int) - 1
    n, ntest = len(train), len(test)

    cfg = json.load(open(os.path.join(args.members_dir, "members.json"), encoding="utf-8"))
    slots = cfg["slots"]
    if len(slots) != 6:
        raise SystemExit("core6r7 需要恰好 6 个槽位，当前 %d" % len(slots))

    oofs, tests, table = [], [], []
    for s in slots:
        o = sanitize(np.load(os.path.join(args.members_dir, s["oof"])).astype(np.float64))
        t = sanitize(np.load(os.path.join(args.members_dir, s["test"])).astype(np.float64))
        if o.shape != (n, 3) or t.shape != (ntest, 3):
            raise SystemExit("%s 形状不对: oof=%s test=%s" % (s["name"], o.shape, t.shape))
        f1 = f1_score(y, o.argmax(1), average="micro")
        table.append((s["name"], f1))
        print("  %-12s OOF F1 = %.5f" % (s["name"], f1))
        oofs.append(o)
        tests.append(t)

    P = np.mean(oofs, axis=0)
    T = np.mean(tests, axis=0)
    P /= P.sum(1, keepdims=True)
    T /= T.sum(1, keepdims=True)

    cv = f1_score(y, P.argmax(1), average="micro")
    ll = log_loss(y, P, labels=[0, 1, 2])
    print("\ncore6r7  OOF micro-F1 = %.5f   logloss = %.5f" % (cv, ll))

    sub = pd.DataFrame({"building_id": test["building_id"].values,
                        "damage_grade": T.argmax(1) + 1})
    sub.to_csv(os.path.join(args.out_dir, "submission.csv"), index=False)
    pd.DataFrame({"building_id": train["building_id"].values,
                  "damage_grade": P.argmax(1) + 1}).to_csv(
        os.path.join(args.out_dir, "oof_predictions.csv"), index=False)

    dist = np.bincount(sub["damage_grade"].values - 1, minlength=3) / len(sub)
    trdist = np.bincount(y, minlength=3) / n
    gap = float(np.abs(dist - trdist).max())
    metrics = dict(scheme="core6r7", members=[s["name"] for s in slots],
                   cv_f1=float(cv), cv_logloss=float(ll),
                   label_dist_gap=round(gap, 4),
                   member_cv={name: float(f) for name, f in table})
    json.dump(metrics, open(os.path.join(args.out_dir, "metrics.json"), "w"), indent=2, ensure_ascii=False)
    print("分布偏差 = %.4f" % gap)
    print("已写出:", os.path.join(args.out_dir, "submission.csv"))


if __name__ == "__main__":
    main()
