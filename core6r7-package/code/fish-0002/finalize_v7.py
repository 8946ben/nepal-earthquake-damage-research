#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-7 finalize: class-1-weighted members + nested p1*k calibration.

Procedure (honest, no validation-set tuning):
  * Pre-defined fixed ensemble candidates (no greedy weight search on full OOF).
  * For every candidate, apply p1 -> p1*k scaling (rows renormalised), k in
    [0.90, 1.10] step 0.01.
  * Full-OOF score uses best k on all OOF rows (OOF is honest per row).
  * Nested score: for each outer fold f, choose k on the OTHER 4 folds, then
    score on fold f. Mean over 5 folds estimates the generalization of the
    calibration/selection procedure.
  * Replace the round-5 champion ONLY if nested improvement >= 0.0002 and the
    full-OOF score is not below the champion's.

Outputs: submission.csv, oof_predictions.csv, oof_probs_final.npy,
test_probs_final.npy, .fishgroup/metrics.json, calibration report JSON.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

from train import load_data, RUNS, OUT, FG, OUTER_SPLITS, OUTER_SEED

BASE = ["lgbm_v2", "lgbm_allfull", "xgb_g7", "lgbm_extra_s100"]
KGRID = np.round(np.arange(0.90, 1.1001, 0.01), 4)


def load(tag, kind="oof"):
    p = os.path.join(RUNS, f"{kind}_proba_{tag}.npy")
    return np.load(p) if os.path.isfile(p) else None


def cal(p, k):
    q = np.asarray(p, dtype="float64").copy()
    q[:, 0] *= k
    return q / q.sum(axis=1, keepdims=True)


def f1(p, y, idx=None):
    if idx is None:
        idx = slice(None)
    return float(f1_score(y[idx], p[idx].argmax(axis=1) + 1, average="micro"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--min-gain", type=float, default=0.0002)
    args = ap.parse_args()

    df, y, test_v, fmt = load_data()
    skf = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=OUTER_SEED)
    folds = list(skf.split(np.zeros(len(y)), y))
    masks = []
    for _, va in folds:
        m = np.zeros(len(y), dtype=bool); m[va] = True; masks.append(m)

    oof, tst = {}, {}
    alltags = set(BASE)
    for t in ["lgbm_v2_w15", "lgbm_v2_w20", "lgbm_extra_w15", "lgbm_extra_w20",
              "catboost_w15", "catboost_w20", "lgbm_fine_te"]:
        if load(t, "oof") is not None and load(t, "test") is not None:
            alltags.add(t)
    for t in sorted(alltags):
        oof[t], tst[t] = load(t, "oof"), load(t, "test")

    def meanof(o, tags, kind):
        src = o if kind == "oof" else tst
        return np.mean([src[t] for t in tags], axis=0)

    # ---- pre-defined candidates: (name, component tags) ----
    cand = {"champion_r5": BASE}
    avail = lambda *t: all(x in oof for x in t)
    if avail("lgbm_v2_w15"): cand["v2w15_swap"] = ["lgbm_v2_w15"] + BASE[1:]
    if avail("lgbm_v2_w20"): cand["v2w20_swap"] = ["lgbm_v2_w20"] + BASE[1:]
    if avail("lgbm_extra_w15"): cand["exw15_swap"] = BASE[:3] + ["lgbm_extra_w15"]
    if avail("lgbm_extra_w20"): cand["exw20_swap"] = BASE[:3] + ["lgbm_extra_w20"]
    if avail("lgbm_v2_w20", "lgbm_extra_w20"):
        cand["bothw20_swap"] = ["lgbm_v2_w20"] + BASE[1:3] + ["lgbm_extra_w20"]
        cand["champ_plus_v2w20"] = BASE + ["lgbm_v2_w20"]
        cand["champ_plus_exw20"] = BASE + ["lgbm_extra_w20"]
        cand["champ_plus_bothw20"] = BASE + ["lgbm_v2_w20", "lgbm_extra_w20"]
        cand["w075champ_025w20"] = None  # handled below
    if avail("lgbm_v2_w15", "lgbm_extra_w15"):
        cand["bothw15_swap"] = ["lgbm_v2_w15"] + BASE[1:3] + ["lgbm_extra_w15"]
    if avail("catboost_w20"):
        cand["champ_plus_catw20"] = BASE + ["catboost_w20"]
    if avail("lgbm_fine_te"):
        cand["champ_plus_finete"] = BASE + ["lgbm_fine_te"]
        cand["swap_v2_by_finete"] = ["lgbm_fine_te"] + BASE[1:]
        if avail("lgbm_v2_w20"):
            cand["champ_plus_finete_v2w20"] = BASE + ["lgbm_fine_te", "lgbm_v2_w20"]
            cand["w08champ_01finete_01v2w20"] = None
        cand["w085champ_015finete"] = None

    def assemble(name, kind):
        o, t = oof, tst
        base_p = meanof(o if kind == "oof" else t, BASE, kind)
        if name == "w075champ_025w20":
            return 0.75 * base_p + 0.25 * meanof(o if kind == "oof" else t,
                                                 ["lgbm_v2_w20", "lgbm_extra_w20"], kind)
        if name == "w085champ_015finete":
            return 0.85 * base_p + 0.15 * meanof(o if kind == "oof" else t,
                                                 ["lgbm_fine_te"], kind)
        if name == "w08champ_01finete_01v2w20":
            return (0.80 * base_p + 0.10 * meanof(o if kind == "oof" else t,
                                                  ["lgbm_fine_te"], kind)
                    + 0.10 * meanof(o if kind == "oof" else t, ["lgbm_v2_w20"], kind))
        return meanof(o if kind == "oof" else t, cand[name], kind)

    # ---- evaluate ----
    results = {}
    for name in cand:
        P = assemble(name, "oof")
        base_f1 = f1(P, y)
        scored = [(f1(cal(P, k), y), k) for k in KGRID]
        best_f1, best_k = max(scored)
        nested = []
        for m in masks:
            tr = ~m
            k_f = max(((f1(cal(P, k), y, tr), k) for k in KGRID))[1]
            nested.append(f1(cal(P, k_f), y, m))
        results[name] = {"base_f1": round(base_f1, 6), "cal_f1": round(best_f1, 6),
                         "best_k": float(best_k), "nested_f1": round(float(np.mean(nested)), 6),
                         "nested_folds": [round(x, 6) for x in nested]}

    champ = results["champion_r5"]
    print(f"{'candidate':22s} {'base':>9s} {'cal':>9s} {'k':>5s} {'nested':>9s} {'dNested':>9s}")
    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["nested_f1"]):
        print(f"{name:22s} {r['base_f1']:9.6f} {r['cal_f1']:9.6f} {r['best_k']:5.2f} "
              f"{r['nested_f1']:9.6f} {r['nested_f1']-champ['nested_f1']:+9.6f}")

    best_name = max(results, key=lambda n: results[n]["nested_f1"])
    gain = results[best_name]["nested_f1"] - champ["nested_f1"]
    replace = (best_name != "champion_r5" and gain >= args.min_gain
               and results[best_name]["cal_f1"] >= champ["cal_f1"] - 1e-9)
    chosen = best_name if replace else "champion_r5"
    print(f"\nDECISION: best_nested={best_name} gain={gain:+.6f} "
          f"replace={replace} chosen={chosen}")

    Po = assemble(chosen, "oof")
    Pt = assemble(chosen, "test")
    best_k = results[chosen]["best_k"]
    Po_c, Pt_c = cal(Po, best_k), cal(Pt, best_k)
    pred = Po_c.argmax(axis=1) + 1
    test_pred = Pt_c.argmax(axis=1) + 1
    cv = f1_score(y, pred, average="micro")
    print(f"FINAL {chosen}: k={best_k} OOF micro-F1={cv:.6f}")
    print("per-class F1:", dict(zip([1, 2, 3], np.round(
        f1_score(y, pred, average=None, labels=[1, 2, 3]), 4))))
    print("confusion:\n", confusion_matrix(y, pred, labels=[1, 2, 3]))

    report = {"champion": champ, "candidates": results, "decision": {
        "best_nested": best_name, "nested_gain": round(gain, 6),
        "replace": bool(replace), "chosen": chosen,
        "chosen_k": float(best_k), "chosen_full_oof_f1": round(float(cv), 6)}}
    with open(os.path.join(RUNS, "calibration_v7.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if args.write:
        np.save(os.path.join(OUT, "oof_probs_final.npy"), Po_c.astype("float32"))
        np.save(os.path.join(OUT, "test_probs_final.npy"), Pt_c.astype("float32"))
        pd.DataFrame({"building_id": df["building_id"].values,
                      "damage_grade": pred.astype(int)}).to_csv(
            os.path.join(OUT, "oof_predictions.csv"), index=False)
        sub = fmt[["building_id"]].merge(
            pd.DataFrame({"building_id": test_v["building_id"].values,
                          "damage_grade": test_pred.astype(int)}),
            on="building_id", how="left", validate="one_to_one")
        sub["damage_grade"] = sub["damage_grade"].astype(int)
        sub.to_csv(os.path.join(OUT, "submission.csv"), index=False)
        metrics = {
            "cv_f1": round(float(cv), 6), "cv_accuracy": round(float(accuracy_score(y, pred)), 6),
            "per_class_f1": {str(k): round(float(v), 6) for k, v in zip(
                [1, 2, 3], f1_score(y, pred, average=None, labels=[1, 2, 3]))},
            "model": "round7: class-1-weighted members + nested p1*k calibration",
            "blend": chosen, "p1_scale_k": float(best_k),
            "nested_cv_honest_f1": results[chosen]["nested_f1"],
            "nested_gain_vs_champion": round(gain, 6),
            "champion_nested_f1": champ["nested_f1"],
            "fold_accuracies": [round(float(f1_score(y[m], pred[m], average="micro")), 6)
                                for m in masks],
        }
        with open(os.path.join(FG, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print("WROTE final deliverables + metrics.json")


if __name__ == "__main__":
    main()
