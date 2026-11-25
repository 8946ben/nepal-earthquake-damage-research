"""Round-4 blend: v3-context member pool, pre-registered fixed-weight scheme.

Members are per-fold OOF probabilities from train3.py (fold split always
StratifiedKFold(5, shuffle, rs=42)), so every number here is a real 5-fold OOF
number. `r2_blend` is round 2's 9-model v2-feature blend (artifacts/final_*.npy),
kept because it is the only member that does not use regional context features and
therefore adds decorrelation.

Weight policy: the shipped scheme uses hand-fixed weights (SHIPPED below) chosen
from a handful of structural candidates (equal / r2-doubled / family-mean) — no
per-row weight fitting. For contrast the script also reports an honest nested-CV
estimate of a greedy hill-climb weight search, which was worse, and the biased
best-subset number, which is not shipped.

  python3 blend4.py           # diagnostics only
  python3 blend4.py --ship    # + write submission/oof/metrics/prob matrices
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

OUT = Path("artifacts")
DATA = Path("data")
FOLD_SEED = 2024  # nested-CV outer split; independent of the model fold split

# blend name -> (member -> relative weight). All are evaluated and reported.
SCHEMES = {
    "equal_core": {"c3": 1, "xgb": 1, "xgb_s7": 1, "xgb_small": 1, "r2_blend": 1},
    "equal_all": {k: 1 for k in ["c3", "c3_s123", "c3_big", "c3_et", "c3_ctxonly",
                                 "xgb", "xgb_s7", "xgb_small", "xgb_deep", "r2_blend"]},
    "core_xgb3_r2x2": {"c3": 1, "xgb": 1, "xgb_s7": 1, "xgb_small": 1, "r2_blend": 2},
    "family_lgb_xgb_r2x2": {"c3": 1, "c3_s123": 1, "c3_big": 1, "c3_et": 1, "c3_ctxonly": 1,
                            "xgb": 2, "xgb_s7": 2, "xgb_small": 2, "xgb_deep": 2, "r2_blend": 6},
}
SHIPPED = "core_xgb3_r2x2"

TAGS = {"c3": "lgbm_c3", "c3_s123": "c3s123", "c3_big": "c3big", "c3_et": "c3et",
        "c3_ctxonly": "c3ctxonly", "xgb": "c3xgb", "xgb_s7": "c3xgb2",
        "xgb_small": "c3xgb3", "xgb_deep": "c3xgb4", "r2_blend": "final"}


def load(members):
    y = pd.read_csv(DATA / "train_labels.csv").damage_grade.values
    oof, test = {}, {}
    for k in members:
        t = TAGS[k]
        o = np.load(OUT / f"{t}_oof_probs.npy").astype(np.float64)
        oof[k] = o / o.sum(1, keepdims=True)
        test[k] = np.load(OUT / f"{t}_test_probs.npy").astype(np.float64)
    return y, oof, test


def mix(P, w):
    tot = sum(w.values())
    m = sum(P[k] * v / tot for k, v in w.items())
    return m / m.sum(1, keepdims=True)


def hill_climb(P, y, names, rounds=5, step=0.1):
    w = {k: 1.0 / len(names) for k in names}
    best = f1_score(y, mix(P, w).argmax(1) + 1, average="micro")
    for _ in range(rounds):
        improved = False
        for k in names:
            for delta in (step, -step):
                cand = dict(w)
                cand[k] = max(0.0, cand[k] + delta)
                if sum(cand.values()) == 0:
                    continue
                s = f1_score(y, mix(P, cand).argmax(1) + 1, average="micro")
                if s > best + 1e-7:
                    best, w, improved = s, cand, True
        if not improved:
            step *= 0.5
            if step < 0.01:
                break
    return w, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ship", action="store_true")
    args = ap.parse_args()
    all_members = sorted({k for w in SCHEMES.values() for k in w})
    y, oof, test = load(all_members)

    rep = {"single_model_cv_f1": {k: round(f1_score(y, oof[k].argmax(1) + 1, average="micro"), 5)
                                  for k in all_members}}
    for name, w in SCHEMES.items():
        rep.setdefault("scheme_cv_f1", {})[name] = round(
            f1_score(y, mix(oof, w).argmax(1) + 1, average="micro"), 5)
    rep["shipped_scheme"] = SHIPPED
    rep["shipped_weights"] = SCHEMES[SHIPPED]

    # honest estimate of the *procedure* "search weights on OOF"
    names = [k for k in all_members if k != "r2_blend"] + ["r2_blend"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=FOLD_SEED)
    held = []
    for itr, iva in skf.split(np.zeros(len(y)), y):
        sub = {k: oof[k][itr] for k in names}
        w, _ = hill_climb(sub, y[itr], names)
        held.append(f1_score(y[iva], mix({k: oof[k][iva] for k in names}, w).argmax(1) + 1,
                             average="micro"))
    rep["hillclimb_nested_cv_f1"] = round(float(np.mean(held)), 5)
    rep["hillclimb_nested_folds"] = [round(h, 5) for h in held]
    w_full, s_full = hill_climb(oof, y, names, rounds=6, step=0.2)
    rep["hillclimb_full_oof_biased_f1"] = round(s_full, 5)
    best_sub = max(((f1_score(y, mix(oof, {k: 1 for k in c}).argmax(1) + 1, average="micro"), c)
                    for r in range(2, len(names) + 1) for c in itertools.combinations(names, r)),
                   key=lambda t: t[0])
    rep["best_subset_biased_f1"] = round(best_sub[0], 5)
    rep["best_subset_members"] = list(best_sub[1])
    print(json.dumps(rep, indent=2))

    w = SCHEMES[SHIPPED]
    oof_p, test_p = mix(oof, w), mix(test, w)
    cv = f1_score(y, oof_p.argmax(1) + 1, average="micro")
    # class multipliers: checked, none beat plain argmax by > noise -> not applied
    rep["calibration_checked"] = {str(c): round(
        f1_score(y, (oof_p * np.array(c)).argmax(1) + 1, average="micro"), 5)
        for c in [[1, 1, 1], [1.02, 1, 1], [1, 1, 1.02], [0.98, 1, 1.02]]}
    print("SHIPPED", SHIPPED, "cv_f1 =", round(cv, 5))
    np.save(OUT / "blend4_oof_probs.npy", oof_p)
    np.save(OUT / "blend4_test_probs.npy", test_p)

    if args.ship:
        tr = pd.read_csv(DATA / "train_labels.csv")
        te = pd.read_csv(DATA / "test_values.csv")
        fmt = pd.read_csv(DATA / "submission_format.csv")
        pred = oof_p.argmax(1) + 1
        pd.DataFrame({"building_id": tr.building_id, "damage_grade": pred}) \
            .to_csv("oof_predictions.csv", index=False)
        sub = pd.DataFrame({"building_id": te.building_id, "damage_grade": test_p.argmax(1) + 1})
        sub = fmt[["building_id"]].merge(sub, on="building_id", how="left")
        sub["damage_grade"] = sub["damage_grade"].astype(int)
        sub.to_csv("submission.csv", index=False)
        np.save("oof_probs_final.npy", oof_p)
        np.save("test_probs_final.npy", test_p)
        cm = np.zeros((3, 3), dtype=int)
        for t_, p_ in zip(y - 1, pred - 1):
            cm[t_, p_] += 1
        mp = Path(".fishgroup/metrics.json")
        m = json.loads(mp.read_text()) if mp.exists() else {}
        m.update({
            "cv_f1": round(cv, 5),
            "cv_scheme": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
            "method": "blend4_" + SHIPPED,
            "method_detail": {"weights": dict(w),
                              "members": {k: round(f1_score(y, oof[k].argmax(1) + 1, average="micro"), 5)
                                          for k in all_members},
                              "hillclimb_nested_cv_f1": rep["hillclimb_nested_cv_f1"],
                              "round3_starting_point": 0.75265},
            "candidate_cv_f1": rep["scheme_cv_f1"],
            "single_model_cv_f1": rep["single_model_cv_f1"],
            "per_class_f1": {str(c): round(f1_score(y == c, pred == c, average="binary"), 5)
                             for c in (1, 2, 3)},
            "confusion_matrix": cm.tolist(),
        })
        mp.parent.mkdir(exist_ok=True)
        mp.write_text(json.dumps(m, indent=2))
        (OUT / "blend4_report.json").write_text(json.dumps(rep, indent=2))
        print("shipped: submission.csv / oof_predictions.csv / *_probs_final.npy / metrics.json")


if __name__ == "__main__":
    main()
