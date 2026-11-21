import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold

BASE = "/workspace"
IN = os.path.join(BASE, "r5", "in")
OUT = os.path.join(BASE, "r5", "out_r8")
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


pool = ["f1__w20", "f1__hill9", "f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__final4"]
O = np.stack([load(k)[0] for k in pool])
T = np.stack([load(k)[1] for k in pool])
m = len(pool)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(np.zeros(n), y))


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
base_f1 = f1_score(y, oof_h.argmax(1), average="micro")
print("hill7 OOF CV=%.5f" % base_f1)


def apply_k(p, k):
    q = p.copy()
    q[:, 0] *= k
    q /= q.sum(1, keepdims=True)
    return q


ks = np.arange(0.90, 1.101, 0.005)
cal = np.zeros((n, 3))
chosen = []
for tr, va in folds:
    best_k, best_f1 = 1.0, -1
    for k in ks:
        s = f1_score(y[tr], apply_k(oof_h[tr], k).argmax(1), average="micro")
        if s > best_f1:
            best_f1, best_k = s, k
    cal[va] = apply_k(oof_h[va], best_k)
    chosen.append(float(best_k))
cal_f1 = f1_score(y, cal.argmax(1), average="micro")
print("p1xk nested calibration CV=%.5f ks=%s" % (cal_f1, chosen))

# p2 scaling as well
cal2 = np.zeros((n, 3))
chosen2 = []
for tr, va in folds:
    best_k, best_f1 = 1.0, -1
    for k in ks:
        p = oof_h[tr].copy(); p[:, 1] *= k; p /= p.sum(1, keepdims=True)
        s = f1_score(y[tr], p.argmax(1), average="micro")
        if s > best_f1:
            best_f1, best_k = s, k
    p = oof_h[va].copy(); p[:, 1] *= best_k; p /= p.sum(1, keepdims=True)
    cal2[va] = p
    chosen2.append(float(best_k))
print("p2xk nested calibration CV=%.5f ks=%s" % (f1_score(y, cal2.argmax(1), average="micro"), chosen2))

cands = {"hill7": (oof_h, None), "hill7_p1k": (cal, chosen), "hill7_p2k": (cal2, chosen2)}
best = max(cands, key=lambda kk: f1_score(y, cands[kk][0].argmax(1), average="micro"))
bf1 = f1_score(y, cands[best][0].argmax(1), average="micro")
print("best:", best, bf1)

if bf1 > base_f1 + 1e-6:
    if best == "hill7_p1k":
        k_mean = float(np.mean(chosen))
        tp = apply_k((T * hill(O, y)[:, None, None]).sum(0), k_mean)
    elif best == "hill7_p2k":
        k_mean = float(np.mean(chosen2))
        p = (T * hill(O, y)[:, None, None]).sum(0)
        p[:, 1] *= k_mean; p /= p.sum(1, keepdims=True); tp = p
    else:
        tp = (T * hill(O, y)[:, None, None]).sum(0)
    sub = pd.DataFrame({"building_id": test["building_id"].values, "damage_grade": tp.argmax(1) + 1})
    sub.to_csv(os.path.join(OUT, "submission.csv"), index=False)
    json.dump(dict(scheme=best, cv_f1=float(bf1)), open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
    print("wrote submission")
else:
    print("no improvement")
