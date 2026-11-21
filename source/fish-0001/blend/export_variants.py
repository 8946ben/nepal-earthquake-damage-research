import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

BASE = "/workspace"
IN = os.path.join(BASE, "blend", "in")
OUT = os.path.join(BASE, "blend", "summit")
os.makedirs(OUT, exist_ok=True)

train = pd.read_csv(os.path.join(BASE, "data", "train_values.csv"))
labels = pd.read_csv(os.path.join(BASE, "data", "train_labels.csv"))
test = pd.read_csv(os.path.join(BASE, "data", "test_values.csv"))
fmt = pd.read_csv(os.path.join(BASE, "data", "submission_format.csv"))
y = labels.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int) - 1
n, ntest = len(train), len(test)
print("test order == fmt order:", (test["building_id"].values == fmt["building_id"].values).all())

files = [f for f in sorted(os.listdir(IN)) if f.endswith(".npy")]
pairs = {}
for f in files:
    if f.startswith("f1_oof_"):
        pairs[f[7:-4]] = (f, "f1_test_" + f[7:])
    elif f.startswith("f1_test_"):
        continue
    elif f.startswith("f3_oof_probs_"):
        pairs["f3_" + f[len("f3_oof_probs_"):-4]] = (f, "f3_tests_probs_" + f[len("f3_oof_probs_"):])
    elif f.startswith("f3_tests_"):
        continue
    elif f.startswith("f4_") and f.endswith("_oof_probs.npy"):
        b = f[len("f4_"):-len("_oof_probs.npy")]
        pairs["f4_" + b] = (f, "f4_%s_test_probs.npy" % b)
    elif f.startswith("f4_") and f.endswith("_test_probs.npy"):
        continue

def sanitize(a):
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    a = np.clip(a, 0.0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return a / s

models = {}
for k, (fo, ft) in pairs.items():
    if not os.path.exists(os.path.join(IN, ft)):
        continue
    o = np.load(os.path.join(IN, fo)).astype(np.float64)
    t = np.load(os.path.join(IN, ft)).astype(np.float64)
    if o.shape != (n, 3) or t.shape != (ntest, 3):
        continue
    if o.min() < 0 or np.abs(o.sum(1) - 1).max() > 1e-3 or t.min() < 0 or np.abs(t.sum(1) - 1).max() > 1e-3:
        o, t = sanitize(o), sanitize(t)
    models[k] = (o, t)

def fish_of(k):
    return "f3" if k.startswith("f3_") else ("f4" if k.startswith("f4_") else "f1")

per_fish = {}
for k in models:
    per_fish.setdefault(fish_of(k), []).append(k)
top = []
for fish, ks in per_fish.items():
    ks = sorted(ks, key=lambda k: -f1_score(y, models[k][0].argmax(1), average="micro"))[:3]
    top += ks
O = np.stack([models[k][0] for k in top])
T = np.stack([models[k][1] for k in top])
m = len(top)

def hill_weights(oof, yy, iters=25):
    w = np.zeros(m)
    best = np.full((len(yy), 3), 1 / 3)
    cur = log_loss(yy, best, labels=[0, 1, 2])
    for _ in range(iters):
        pick, pl = None, cur
        tot = w.sum()
        for i in range(m):
            p = oof[i] if tot == 0 else (oof[i] + best * tot) / (tot + 1.0)
            ll = log_loss(yy, p, labels=[0, 1, 2])
            if ll < pl:
                pick, pl = i, ll
        if pick is None:
            break
        w[pick] += 1.0
        best = (oof * w[:, None, None]).sum(0) / w.sum()
        cur = pl
    return w / w.sum()

w = hill_weights(O, y)
hill_test = (T * w[:, None, None]).sum(0)

X = np.concatenate([O[i] for i in range(m)], axis=1)
Xt = np.concatenate([T[i] for i in range(m)], axis=1)
lr = LogisticRegression(max_iter=2000, C=1.0).fit(X, y)
lr_test = lr.predict_proba(Xt)

params = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=15,
              min_data_in_leaf=200, feature_fraction=0.9, bagging_fraction=0.9,
              bagging_freq=1, verbose=-1, num_threads=16)
booster = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=300)
gbm_test = booster.predict(Xt)

def write_sub(name, probs, note):
    df = pd.DataFrame({"building_id": test["building_id"].values,
                       "damage_grade": probs.argmax(1) + 1})
    df = df.set_index("building_id").reindex(fmt["building_id"].values).reset_index()
    df["damage_grade"] = df["damage_grade"].astype("int64")
    assert (df.columns == fmt.columns).all()
    assert len(df) == len(fmt)
    assert (df["building_id"].values == fmt["building_id"].values).all()
    assert df["damage_grade"].isin([1, 2, 3]).all()
    assert df["damage_grade"].dtype.kind == "i"
    p = os.path.join(OUT, name)
    df.to_csv(p, index=False)
    print("OK", name, note)
    return p

write_sub("blend_hill_0.75684.csv", hill_test, "hill-climb 6-model weighted")
write_sub("blend_lgbm_stack_0.75654.csv", gbm_test, "LightGBM stacking")
write_sub("blend_lr_stack_0.75599.csv", lr_test, "LogisticRegression stacking")

# single-fish bests
fish_files = {
    "fish_gemini_0.75539.csv": "/disk3/zhangben/program/dataMining26/fish/fish-0001/workspace/submission.csv",
}
for name, path in fish_files.items():
    print("skip host path inside container:", path)
print("done")

