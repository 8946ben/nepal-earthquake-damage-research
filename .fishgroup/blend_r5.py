import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold

BASE = "/workspace"
IN = os.path.join(BASE, "r5", "in")
OUT = os.path.join(BASE, "r5", "out")
os.makedirs(OUT, exist_ok=True)

train = pd.read_csv(os.path.join(BASE, "data", "train_values.csv"))
labels = pd.read_csv(os.path.join(BASE, "data", "train_labels.csv"))
test = pd.read_csv(os.path.join(BASE, "data", "test_values.csv"))
y = labels.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int) - 1
n, ntest = len(train), len(test)


def sanitize(a):
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    a = np.clip(a, 0.0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return a / s


models = {}
for f in sorted(os.listdir(IN)):
    if not f.endswith("__oof.npy"):
        continue
    key = f[: -len("__oof.npy")]
    tf = key + "__test.npy"
    o = np.load(os.path.join(IN, f)).astype(np.float64)
    t = np.load(os.path.join(IN, tf)).astype(np.float64)
    if o.shape != (n, 3) or t.shape != (ntest, 3):
        print("skip", key, o.shape, t.shape)
        continue
    o, t = sanitize(o), sanitize(t)
    models[key] = (o, t)
    print("%-18s oofF1=%.5f ll=%.5f" % (key, f1_score(y, o.argmax(1), average="micro"),
                                        log_loss(y, o, labels=[0, 1, 2])))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(np.zeros(n), y))


def hill(oof, yy, iters=25):
    m = oof.shape[0]
    w = np.zeros(m)
    best = np.full((len(yy), 3), 1 / 3.0)
    cur = log_loss(yy, best, labels=[0, 1, 2])
    for _ in range(iters):
        cand, cand_ll = None, cur
        tot = w.sum()
        for i in range(m):
            p = oof[i] if tot == 0 else (oof[i] + best * tot) / (tot + 1.0)
            ll = log_loss(yy, p, labels=[0, 1, 2])
            if ll < cand_ll:
                cand, cand_ll = i, ll
        if cand is None:
            break
        w[cand] += 1.0
        tot = w.sum()
        best = (oof * w[:, None, None]).sum(0) / tot
        cur = cand_ll
    return w / w.sum(), best


def nested(pool):
    O = np.stack([models[k][0] for k in pool])
    ob = np.zeros((n, 3))
    for tr, va in folds:
        w, _ = hill(O[:, tr, :], y[tr])
        ob[va] = (O[:, va, :] * w[:, None, None]).sum(0)
    return (f1_score(y, ob.argmax(1), average="micro"),
            log_loss(y, ob, labels=[0, 1, 2]), ob)


def equal(pool):
    O = np.stack([models[k][0] for k in pool]).mean(0)
    return f1_score(y, O.argmax(1), average="micro")


pools = {
    "P1_finals4": ["f1__hill9", "f3__final9", "f4__blend4", "f2__final4"],
    "P2_all": list(models.keys()),
    "P3_core6": ["f1__hill9", "f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__final4"],
    "P4_core9": ["f1__hill9", "f3__final9", "f3__ff75_82", "f3__lr03_81", "f3__l128_83",
                 "f4__blend4", "f4__xgb", "f4__xgb3", "f2__final4"],
}
res = {}
for name, pool in pools.items():
    f1, ll, ob = nested(pool)
    ef = equal(pool)
    res[name] = dict(f1=f1, ll=ll, equal_f1=ef, members=pool)
    print("%-12s nested=%.5f ll=%.5f equal=%.5f" % (name, f1, ll, ef))

BEST = 0.7568352
best_name = max(res, key=lambda k: res[k]["f1"])
print("best pool:", best_name, res[best_name]["f1"])

json.dump(res, open(os.path.join(OUT, "r5_pools.json"), "w"), indent=2, ensure_ascii=False)

if res[best_name]["f1"] > BEST + 1e-6:
    pool = pools[best_name]
    O = np.stack([models[k][0] for k in pool])
    T = np.stack([models[k][1] for k in pool])
    w, _ = hill(O, y)
    tp = (T * w[:, None, None]).sum(0)
    sub = pd.DataFrame({"building_id": test["building_id"].values,
                        "damage_grade": tp.argmax(1) + 1})
    sub.to_csv(os.path.join(OUT, "submission.csv"), index=False)
    json.dump(dict(pool=best_name, members=pool,
                   weights={pool[i]: round(float(w[i]), 4) for i in range(len(pool)) if w[i] > 0},
                   cv_f1=res[best_name]["f1"], cv_logloss=res[best_name]["ll"]),
              open(os.path.join(OUT, "r5_metrics.json"), "w"), indent=2, ensure_ascii=False)
    print("wrote submission")
else:
    print("no improvement over %.5f" % BEST)
