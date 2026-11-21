# -*- coding: utf-8 -*-
"""Variant: nested-CV hill climb over ALL staged model pairs (not top3/fish)."""
import os, json, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
BASE = "/workspace"
IN = os.path.join(BASE, "blend", "in")

train = pd.read_csv(os.path.join(BASE, "data", "train_values.csv"))
labels = pd.read_csv(os.path.join(BASE, "data", "train_labels.csv"))
test = pd.read_csv(os.path.join(BASE, "data", "test_values.csv"))
y = labels.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int) - 1
n, ntest = len(train), len(test)

files = sorted(f for f in os.listdir(IN) if f.endswith(".npy"))
pairs = {}
for f in files:
    if f.startswith("f1_oof_"):
        pairs["f1_" + f[7:-4]] = (f, "f1_test_" + f[7:])
    elif f.startswith("f3_oof_probs_"):
        key = "f3_" + f[len("f3_oof_probs_"):-4]
        pairs[key] = (f, "f3_tests_probs_" + f[len("f3_oof_probs_"):])
    elif f.startswith("f4_") and f.endswith("_oof_probs.npy"):
        base = f[len("f4_"):-len("_oof_probs.npy")]
        pairs["f4_" + base] = (f, "f4_%s_test_probs.npy" % base)


def sanitize(a):
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    a = np.clip(a, 0.0, None)
    s = a.sum(1, keepdims=True); s[s <= 0] = 1.0
    return a / s


models = {}
for key, (fo, ft) in pairs.items():
    fp_t = os.path.join(IN, ft)
    if not os.path.exists(fp_t):
        continue
    o = np.load(os.path.join(IN, fo)).astype(np.float64)
    t = np.load(fp_t).astype(np.float64)
    if o.shape != (n, 3) or t.shape != (ntest, 3):
        continue
    if o.min() < 0 or np.abs(o.sum(1) - 1).max() > 1e-3 or t.min() < 0 or np.abs(t.sum(1) - 1).max() > 1e-3:
        o, t = sanitize(o), sanitize(t)
    models[key] = (o, t)

keys = sorted(models)
print(f"{len(keys)} models in pool")
O = np.stack([models[k][0] for k in keys])
T = np.stack([models[k][1] for k in keys])
m = len(keys)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(np.zeros(n), y))


def hill_weights(oof, yy, iters=40):
    w = np.zeros(m)
    best = np.full((len(yy), 3), 1 / 3)
    cur_ll = log_loss(yy, best, labels=[0, 1, 2])
    for _ in range(iters):
        cand, cand_ll = None, cur_ll
        tot = w.sum()
        for i in range(m):
            if tot > 0:
                p = (oof[i] + best * tot) / (tot + 1.0)
            else:
                p = oof[i]
            ll = log_loss(yy, p, labels=[0, 1, 2])
            if ll < cand_ll - 1e-9:
                cand, cand_ll = i, ll
        if cand is None:
            break
        w[cand] += 1.0
        tot = w.sum()
        best = (oof * w[:, None, None]).sum(0) / tot
        cur_ll = cand_ll
    return w / tot if w.sum() > 0 else w, best


oof_blend = np.zeros((n, 3))
for tr, va in folds:
    w, _ = hill_weights(O[:, tr, :], y[tr])
    oof_blend[va] = (O[:, va, :] * w[:, None, None]).sum(0)
f1_all = f1_score(y, oof_blend.argmax(1), average="micro")
ll_all = log_loss(y, oof_blend, labels=[0, 1, 2])
w_full, _ = hill_weights(O, y)
print("ALL-pool nested hill f1=%.5f ll=%.5f" % (f1_all, ll_all))
print("weights(full):", {keys[i]: round(float(w_full[i]), 3) for i in range(m) if w_full[i] > 0})

np.save(os.path.join(BASE, "blend", "out", "oof_hill_all.npy"), oof_blend)
np.save(os.path.join(BASE, "blend", "out", "test_hill_all.npy"), (T * w_full[:, None, None]).sum(0))
json.dump({"f1_all": float(f1_all), "ll_all": float(ll_all),
           "weights": {keys[i]: float(w_full[i]) for i in range(m) if w_full[i] > 0}},
          open(os.path.join(BASE, "blend", "out", "hill_all_metrics.json"), "w"), indent=2)
