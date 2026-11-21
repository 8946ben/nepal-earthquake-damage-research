import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold

BASE = "/workspace"
IN = os.path.join(BASE, "r5", "in")
OUT = os.path.join(BASE, "r5", "out_r7")
os.makedirs(OUT, exist_ok=True)

train = pd.read_csv(os.path.join(BASE, "data", "train_values.csv"))
labels = pd.read_csv(os.path.join(BASE, "data", "train_labels.csv"))
test = pd.read_csv(os.path.join(BASE, "data", "test_values.csv"))
y = labels.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int) - 1
n, ntest = len(train), len(test)


def load(key):
    o = np.load(os.path.join(IN, key + "__oof.npy")).astype(np.float64)
    t = np.load(os.path.join(IN, key + "__test.npy")).astype(np.float64)
    o = np.nan_to_num(o); t = np.nan_to_num(t)
    o = np.clip(o, 0, None); t = np.clip(t, 0, None)
    o /= o.sum(1, keepdims=True); t /= t.sum(1, keepdims=True)
    return o, t


def sc(o):
    return f1_score(y, o.argmax(1), average="micro"), log_loss(y, o, labels=[0, 1, 2])


core_rest = ["f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__final4"]
rest_o = np.mean([load(k)[0] for k in core_rest], 0)
rest_t = np.mean([load(k)[1] for k in core_rest], 0)

old_o, old_t = load("f1__hill9")
new_o, new_t = load("f1__w20")
print("f1 old CV=%.5f   f1 new CV=%.5f" % (sc(old_o)[0], sc(new_o)[0]))


def mix(h_o, h_t):
    k = len(core_rest)
    return (h_o + rest_o * k) / (k + 1), (h_t + rest_t * k) / (k + 1)


cands = {}
cands["core6_old"] = mix(old_o, old_t)
cands["core6_new"] = mix(new_o, new_t)
cands["core6_both"] = mix((old_o + new_o) / 2, (old_t + new_t) / 2)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(np.zeros(n), y))
pool = ["f1__w20", "f1__hill9", "f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__final4"]
O = np.stack([load(k)[0] for k in pool])
T = np.stack([load(k)[1] for k in pool])
m = len(pool)


def hill(oof, yy, iters=40):
    w = np.zeros(m)
    best = np.full((len(yy), 3), 1 / 3.0)
    cur = log_loss(yy, best, labels=[0, 1, 2])
    for _ in range(iters):
        cand, cl = None, cur
        tot = w.sum()
        for i in range(m):
            p = oof[i] if tot == 0 else (oof[i] + best * tot) / (tot + 1.0)
            ll = log_loss(yy, p, labels=[0, 1, 2])
            if ll < cl:
                cand, cl = i, ll
        if cand is None:
            break
        w[cand] += 1
        tot = w.sum()
        best = (oof * w[:, None, None]).sum(0) / tot
        cur = cl
    return w / w.sum()


oof_h = np.zeros((n, 3))
for tr, va in folds:
    w = hill(O[:, tr, :], y[tr])
    oof_h[va] = (O[:, va, :] * w[:, None, None]).sum(0)
cands["hill7"] = (oof_h, None)
print("hill7 nested CV=%.5f" % sc(oof_h)[0])

for name, (o, _) in cands.items():
    f1, ll = sc(o)
    print("%-12s CV=%.5f ll=%.5f" % (name, f1, ll))

best = max(cands, key=lambda k: sc(cands[k][0])[0])
best_f1 = sc(cands[best][0])[0]
print("best:", best, best_f1)

if best_f1 > 0.757119 + 1e-6:
    if best == "hill7":
        w = hill(O, y)
        tp = (T * w[:, None, None]).sum(0)
        js = {pool[i]: round(float(w[i]), 3) for i in range(m) if w[i] > 0}
    else:
        o, tp = cands[best]
        js = None
    sub = pd.DataFrame({"building_id": test["building_id"].values, "damage_grade": tp.argmax(1) + 1})
    sub.to_csv(os.path.join(OUT, "submission.csv"), index=False)
    pd.DataFrame({"building_id": train["building_id"].values,
                  "damage_grade": cands[best][0].argmax(1) + 1}).to_csv(os.path.join(OUT, "oof_predictions.csv"), index=False)
    json.dump(dict(scheme=best, cv_f1=float(best_f1), weights=js), open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
    print("wrote submission")
else:
    print("no improvement")
