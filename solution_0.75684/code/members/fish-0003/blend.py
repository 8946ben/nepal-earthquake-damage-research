#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Blend two LightGBM probability sets (lr=0.08 and lr=0.04) using OOF micro-F1.

Reads oof_probs_base.npy / tests_probs_base.npy (lr=0.08 run) and
oof_probs_hood_cat23.npy / tests_probs_hood_cat23.npy (lr=0.04 run),
searches the mixing weight on OOF, then writes submission.csv,
oof_predictions.csv and .fishgroup/metrics.json.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

labels = pd.read_csv("data/train_labels.csv")
y = labels["damage_grade"].to_numpy() - 1
p1 = np.load("oof_probs_base.npy")
p2 = np.load("oof_probs_hood_cat23.npy")
t1 = np.load("tests_probs_base.npy")
t2 = np.load("tests_probs_hood_cat23.npy")
assert p1.shape == p2.shape == (len(y), 3)

f_base = f1_score(y, p1.argmax(1), average="micro")
f_lr04 = f1_score(y, p2.argmax(1), average="micro")

best_f, best_w = -1.0, 1.0
for w in np.arange(0.0, 1.0001, 0.02):
    f = f1_score(y, (w * p2 + (1 - w) * p1).argmax(1), average="micro")
    if f > best_f:
        best_f, best_w = f, w

oof_prob = best_w * p2 + (1 - best_w) * p1
test_prob = best_w * t2 + (1 - best_w) * t1

pd.DataFrame({"building_id": labels["building_id"],
              "damage_grade": oof_prob.argmax(1) + 1}) \
    .to_csv("oof_predictions.csv", index=False)

fmt = pd.read_csv("data/submission_format.csv")
pd.DataFrame({"building_id": fmt["building_id"],
              "damage_grade": test_prob.argmax(1) + 1}) \
    .to_csv("submission.csv", index=False)

os.makedirs(".fishgroup", exist_ok=True)
with open(".fishgroup/metrics.json", "w") as fh:
    json.dump({"cv_f1": round(float(best_f), 5),
               "blend_w_lr04": float(best_w),
               "base_lr08": round(float(f_base), 5),
               "lr04": round(float(f_lr04), 5)},
              fh, indent=2)

print(f"base(lr .08)={f_base:.5f}  lr04={f_lr04:.5f}  "
      f"blend={best_f:.5f} @ w_lr04={best_w:.2f}")
print("wrote submission.csv, oof_predictions.csv, .fishgroup/metrics.json")
