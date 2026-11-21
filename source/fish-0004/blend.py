"""Blend OOF/test probabilities from several models, pick weights by OOF
micro-F1, and write final oof_predictions.csv / submission.csv / metrics.json.

Usage: python3 blend.py --tags lgbm_loo catboost_s42 xbg_s42
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from train import DATA, OUT, load_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out-prefix", default="final")
    args = ap.parse_args()

    tr, te = load_data()
    y = tr.damage_grade.values
    fold_seeds = set()
    for t in args.tags:
        meta = json.loads((OUT / f"{t}_meta.json").read_text())
        fold_seeds.add(meta.get("fold_seed", meta["seed"]))
    if len(fold_seeds) != 1:
        raise SystemExit(f"refusing to blend OOF from different fold splits: {fold_seeds}")
    oofs, tests = [], []
    for t in args.tags:
        oofs.append(np.load(OUT / f"{t}_oof_probs.npy"))
        tests.append(np.load(OUT / f"{t}_test_probs.npy"))
    oofs, tests = np.stack(oofs), np.stack(tests)

    singles = {t: float(f1_score(y, o.argmax(axis=1) + 1, average="micro"))
               for t, o in zip(args.tags, oofs)}
    print("single-model OOF F1:", json.dumps(singles, indent=2))

    best = (-1, None)
    n = len(args.tags)
    # weight grid in steps of 0.1 over the simplex
    for w in itertools.product(range(11), repeat=n):
        if sum(w) != 10:
            continue
        w = np.array(w) / 10.0
        p = np.tensordot(w, oofs, axes=1)
        s = f1_score(y, p.argmax(axis=1) + 1, average="micro")
        if s > best[0]:
            best = (s, w)
    # refine around best with 0.05 steps
    s0, w0 = best
    for w in itertools.product(range(-2, 3), repeat=n):
        ww = w0 + np.array(w) * 0.05
        if np.any(ww < -1e-9) or abs(ww.sum() - 1) > 1e-9:
            continue
        p = np.tensordot(ww, oofs, axes=1)
        s = f1_score(y, p.argmax(axis=1) + 1, average="micro")
        if s > best[0]:
            best = (s, ww)
    cv, w = best
    print("best weights:", dict(zip(args.tags, w.tolist())), "OOF F1=%.5f" % cv)

    oof_pred = np.tensordot(w, oofs, axes=1).argmax(axis=1) + 1
    test_pred = np.tensordot(w, tests, axes=1).argmax(axis=1) + 1

    pd.DataFrame({"building_id": tr.building_id.values, "damage_grade": oof_pred}) \
        .to_csv("oof_predictions.csv", index=False)
    fmt = pd.read_csv(DATA / "submission_format.csv")
    sub = pd.DataFrame({"building_id": te.building_id.values, "damage_grade": test_pred})
    sub = fmt[["building_id"]].merge(sub, on="building_id", validate="1:1")
    sub.to_csv("submission.csv", index=False)

    cm = confusion_matrix(y, oof_pred, labels=[1, 2, 3])
    per_class = f1_score(y, oof_pred, average=None, labels=[1, 2, 3])
    metrics = {
        "cv_f1": round(float(cv), 5),
        "cv_scheme": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "blend_weights": dict(zip(args.tags, [round(float(x), 3) for x in w])),
        "single_model_cv_f1": {k: round(v, 5) for k, v in singles.items()},
        "per_class_f1": {str(k): round(float(v), 5) for k, v in zip([1, 2, 3], per_class)},
        "confusion_matrix": cm.tolist(),
    }
    Path(".fishgroup").mkdir(exist_ok=True)
    Path(".fishgroup/metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()