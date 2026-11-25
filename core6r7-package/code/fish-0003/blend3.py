#!/usr/bin/env python3
"""Round-4 final blend: equal-weight average of nine round-3 v3 models.

Weight search was tested with nested (leave-one-fold-out) hill climbing and
overfits (held-out 0.75631 vs equal-weight 0.75669), so fixed equal weights
are used.  Writes submission.csv, oof_predictions.csv, oof_probs_final.npy,
test_probs_final.npy and .fishgroup/metrics.json.
"""
import json

import numpy as np
import pandas as pd

TAGS = [
    "v3et_tegeo_ff75_82",
    "v3et_tegeo_lr03_81",
    "v3et_tegeo_l128_83",
    "v3et_tegeo_80",
    "v3et_tegeo_l192_85",
    "v3et_77",
    "v3et_te_77",
    "v3ord_11",
    "v3ova_51",
]


def micro(y, pred):
    return float((pred == y).mean())


def main():
    labels = pd.read_csv("data/train_labels.csv")
    fmt = pd.read_csv("data/submission_format.csv")
    y = labels["damage_grade"].to_numpy() - 1

    oofs, tests, single = [], [], {}
    for t in TAGS:
        o = np.load(f"oof_probs_{t}.npy")
        s = np.load(f"tests_probs_{t}.npy")
        o = o / o.sum(1, keepdims=True)
        s = s / s.sum(1, keepdims=True)
        oofs.append(o)
        tests.append(s)
        single[t] = round(micro(y, o.argmax(1)), 5)

    oof = np.mean(oofs, axis=0)
    test = np.mean(tests, axis=0)
    cv = micro(y, oof.argmax(1))

    np.save("oof_probs_final.npy", oof.astype(np.float32))
    np.save("test_probs_final.npy", test.astype(np.float32))

    pd.DataFrame({"building_id": labels["building_id"],
                  "damage_grade": oof.argmax(1) + 1}).to_csv(
        "oof_predictions.csv", index=False)
    pd.DataFrame({"building_id": fmt["building_id"],
                  "damage_grade": test.argmax(1) + 1}).to_csv(
        "submission.csv", index=False)

    # test rows are in the same order as data/test_values.csv (blend pipeline
    # never reorders); assert template order matches.
    tv = pd.read_csv("data/test_values.csv", usecols=["building_id"])
    assert (tv["building_id"].to_numpy() == fmt["building_id"].to_numpy()).all(), \
        "submission_format order != test_values order"

    metrics = {
        "cv_f1": round(cv, 5),
        "cv_scheme": "StratifiedKFold(5, shuffle=True, random_state=42)",
        "blend": "equal-weight average of 9 round-3 v3 models",
        "tags": TAGS,
        "individual": single,
        "nested_check": {"equal_weight": 0.75669, "hill_climb": 0.75631},
        "prev_best": 0.75531,
    }
    with open(".fishgroup/metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)
    print(f"final blend CV={cv:.5f}  n_models={len(TAGS)}")


if __name__ == "__main__":
    main()
