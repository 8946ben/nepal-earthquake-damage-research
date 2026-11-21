#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-2 final blender: fixed equal-weight average of four diverse models.

Selected on the shared 5-fold OOF (differences between reasonable subsets are
~1e-4; heavy weight search was rejected because a held-out check showed it
overfits: 0.7542 vs 0.7546 for fixed weights).

  v2_et  : extra-trees LightGBM, v2 features, 160 leaves  (0.75455)
  v2_et2 : extra-trees LightGBM, v2 features,  96 leaves  (0.75365)
  v2_te  : multiclass LightGBM + in-fold geo target encoding (0.75352)
  ord_a  : ordinal two-threshold binary LightGBM (0.75243)

Writes submission.csv, oof_predictions.csv and .fishgroup/metrics.json.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

MODELS = [
    ("v2_et", "oof_probs_v2_et.npy", "tests_probs_v2_et.npy"),
    ("v2_et2", "oof_probs_v2_et2.npy", "tests_probs_v2_et2.npy"),
    ("v2_te", "oof_probs_v2_te.npy", "tests_probs_v2_te.npy"),
    ("ord_a", "oof_probs_ord_a.npy", "tests_probs_ord_a.npy"),
]


def main():
    labels = pd.read_csv("data/train_labels.csv")
    y = labels["damage_grade"].to_numpy() - 1
    fmt = pd.read_csv("data/submission_format.csv")

    oofs, tests, names, individual = [], [], [], {}
    for name, po, pt in MODELS:
        p = np.load(po)
        t = np.load(pt)
        assert p.shape == (len(y), 3), (name, p.shape)
        assert t.shape == (len(fmt), 3), (name, t.shape)
        p = p / p.sum(1, keepdims=True)
        t = t / t.sum(1, keepdims=True)
        oofs.append(p)
        tests.append(t)
        names.append(name)
        individual[name] = round(float(f1_score(y, p.argmax(1), average="micro")), 5)

    oof = np.mean(oofs, axis=0)
    test = np.mean(tests, axis=0)
    pred0 = oof.argmax(1)
    cv = f1_score(y, pred0, average="micro")

    pd.DataFrame({"building_id": labels["building_id"],
                  "damage_grade": pred0 + 1}).to_csv("oof_predictions.csv", index=False)
    sub = pd.DataFrame({"building_id": fmt["building_id"],
                        "damage_grade": test.argmax(1) + 1})
    sub.to_csv("submission.csv", index=False)
    np.save("oof_probs_ensemble.npy", oof)
    np.save("tests_probs_ensemble.npy", test)

    os.makedirs(".fishgroup", exist_ok=True)
    with open(".fishgroup/metrics.json", "w") as fh:
        json.dump({"cv_f1": round(float(cv), 5),
                   "blend": {n: round(1.0 / len(names), 4) for n in names},
                   "individual": individual,
                   "cv_scheme": "StratifiedKFold(5, shuffle=True, random_state=42)"},
                  fh, indent=2)

    print("individual:", individual)
    print(f"equal-weight blend OOF micro-F1 = {cv:.5f}")
    print("test pred dist:", np.round(
        np.bincount(sub.damage_grade, minlength=4)[1:] / len(sub), 4))
    print("train dist:    ", np.round(
        np.bincount(y, minlength=3) / len(y), 4))


if __name__ == "__main__":
    main()
