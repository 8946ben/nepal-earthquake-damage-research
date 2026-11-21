import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss

BASE = "/workspace"
IN = os.path.join(BASE, "r5", "in")
OUT = os.path.join(BASE, "r5", "out_r6")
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


def score(o):
    return f1_score(y, o.argmax(1), average="micro"), log_loss(y, o, labels=[0, 1, 2])


# rebuild hill9 from its 6 bottom members (equal weights, per report)
bottom = ["b__lgb_deep", "b__xgb_d9", "b__xgb", "b__f3ens", "b__f3v2et", "b__f4final"]
hill9 = np.mean([load(k)[0] for k in bottom], 0)
print("rebuilt hill9 CV=%.5f" % score(hill9)[0])

# bag replacement variant
bottom_b = ["b__lgbdeep_bag3", "b__xgbd9_bag3", "b__xgb", "b__f3ens", "b__f3v2et", "b__f4final"]
hill9b = np.mean([load(k)[0] for k in bottom_b], 0)
print("rebuilt hill9(bag) CV=%.5f" % score(hill9b)[0])

f1_hill = load("f1__hill9")[0]
print("stored hill9 CV=%.5f  argmax diff vs rebuilt=%d" %
      (score(f1_hill)[0], int((f1_hill.argmax(1) != hill9.argmax(1)).sum())))

core_keys = ["f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__final4"]
core_rest = np.mean([load(k)[0] for k in core_keys], 0)


def combo(h):
    o = (h + core_rest * len(core_keys)) / (1 + len(core_keys))
    return o


variants = {
    "core6": combo(f1_hill),
    "core6_rebuild": combo(hill9),
    "core6_bagreplace": combo(hill9b),
    "core6_hill9bags": combo(load("b__hill9_bags")[0]),
}
for name, o in variants.items():
    f1, ll = score(o)
    print("%-20s CV=%.5f ll=%.5f" % (name, f1, ll))

best_name = max(variants, key=lambda k: score(variants[k])[0])
best_f1 = score(variants[best_name])[0]
print("best:", best_name, best_f1)

if best_f1 > 0.757119 + 1e-6:
    if best_name == "core6_bagreplace":
        T = (np.mean([load(k)[1] for k in bottom_b], 0) + np.mean([load(k)[1] for k in core_keys], 0) * len(core_keys)) / (1 + len(core_keys))
    elif best_name == "core6_hill9bags":
        T = (load("b__hill9_bags")[1] + np.mean([load(k)[1] for k in core_keys], 0) * len(core_keys)) / (1 + len(core_keys))
    elif best_name == "core6_rebuild":
        T = (np.mean([load(k)[1] for k in bottom], 0) + np.mean([load(k)[1] for k in core_keys], 0) * len(core_keys)) / (1 + len(core_keys))
    else:
        T = (load("f1__hill9")[1] + np.mean([load(k)[1] for k in core_keys], 0) * len(core_keys)) / (1 + len(core_keys))
    sub = pd.DataFrame({"building_id": test["building_id"].values, "damage_grade": T.argmax(1) + 1})
    sub.to_csv(os.path.join(OUT, "submission.csv"), index=False)
    json.dump(dict(scheme=best_name, cv_f1=float(best_f1)), open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
    print("wrote submission ->", os.path.join(OUT, "submission.csv"))
else:
    print("no improvement")
