import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold

BASE = "/workspace"
IN = os.path.join(BASE, "r5", "in")
OUT = os.path.join(BASE, "r5", "out_r5b")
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
    models[key] = (sanitize(o), sanitize(t))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(np.zeros(n), y))


def blend(keys, weights=None):
    O = np.stack([models[k][0] for k in keys])
    T = np.stack([models[k][1] for k in keys])
    w = np.ones(len(keys)) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    oof = (O * w[:, None, None]).sum(0)
    tp = (T * w[:, None, None]).sum(0)
    return oof, tp


def fold_scores(probs):
    return np.array([f1_score(y[va], probs[va].argmax(1), average="micro") for tr, va in folds])


def report(name, keys, weights=None):
    oof, tp = blend(keys, weights)
    f1 = f1_score(y, oof.argmax(1), average="micro")
    fs = fold_scores(oof)
    print("%-26s CV=%.5f folds=%s" % (name, f1, np.round(fs, 5)))
    return dict(name=name, keys=list(keys), weights=None if weights is None else list(weights),
                cv=float(f1), folds=[float(v) for v in fs], ll=float(log_loss(y, oof, labels=[0, 1, 2]))), oof, tp, fs


core = ["f1__hill9", "f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__final4"]
base_rec, base_oof, _, base_fs = report("core6", core)

extra = [k for k in models if k not in core]
print("\n=== 逐个增量（base+cand 等权） ===")
inc = {}
for k in extra:
    rec, oof, _, fs = report("core6+" + k, core + [k])
    d = fs - base_fs
    inc[k] = dict(cv=rec["cv"], mean_delta=float(d.mean()), gain_folds=int((d > 0).sum()),
                  folds=[float(v) for v in d])
    print("   -> mean_delta=%+.5f  gain_folds=%d/5" % (d.mean(), (d > 0).sum()))

print("\n=== 权重变体（固定权重，无拟合） ===")
variants = []
rec, _, _, _ = report("family_equal4", ["f1__hill9", "f3__final9", "f4__blend4", "f2__final4"],
                      [1, 1, 1, 1])
variants.append(rec)
rec, _, _, _ = report("core6_f2x0.5", core, [1, 1, 1, 1, 1, 0.5])
variants.append(rec)
rec, _, _, _ = report("core6_f1x1.5", core, [1.5, 1, 1, 1, 1, 1])
variants.append(rec)
rec, _, _, _ = report("core6_f3x1.5", core, [1, 1.5, 1.5, 1, 1, 1])
variants.append(rec)

# 贪心增量：只接受 4/5 折提升且 CV 提升的成员
print("\n=== 贪心增量筛选（>=4/5 折提升） ===")
pool = list(core)
cur_rec, cur_oof, cur_tp, cur_fs = report("start", pool)
kept = []
remaining = sorted(extra, key=lambda k: -inc[k]["mean_delta"])
while True:
    best = None
    for k in remaining:
        rec, oof, tp, fs = report("try+" + k, pool + [k])
        d = fs - cur_fs
        ok = (d > 0).sum() >= 4 and rec["cv"] > cur_rec["cv"]
        if ok and (best is None or rec["cv"] > best[0]):
            best = (rec["cv"], k, rec, oof, tp, fs)
    if best is None:
        break
    _, k, cur_rec, cur_oof, cur_tp, cur_fs = best
    pool.append(k)
    kept.append(k)
    remaining.remove(k)
    print("ACCEPT %s -> CV %.5f" % (k, cur_rec["cv"]))
print("kept:", kept)

summary = dict(base=base_rec, increments=inc, variants=variants,
               greedy=dict(keys=pool, cv=float(cur_rec["cv"]), kept=kept))
json.dump(summary, open(os.path.join(OUT, "r5b_report.json"), "w"), indent=2, ensure_ascii=False)

# 最终方案选择：贪心结果若比 core6 高则用，否则用 core6
if cur_rec["cv"] > base_rec["cv"] + 1e-6:
    keys, oof, tp, cv = pool, cur_oof, cur_tp, cur_rec["cv"]
    scheme = "greedy_increment"
else:
    oof, tp = blend(core)
    cv = base_rec["cv"]
    keys, scheme = core, "core6"
sub = pd.DataFrame({"building_id": test["building_id"].values, "damage_grade": tp.argmax(1) + 1})
sub.to_csv(os.path.join(OUT, "submission.csv"), index=False)
pd.DataFrame({"building_id": train["building_id"].values,
              "damage_grade": oof.argmax(1) + 1}).to_csv(os.path.join(OUT, "oof_predictions.csv"), index=False)
json.dump(dict(scheme=scheme, members=keys, cv_f1=float(cv)), open(os.path.join(OUT, "metrics.json"), "w"),
          indent=2, ensure_ascii=False)
print("\nFINAL:", scheme, cv, keys)
