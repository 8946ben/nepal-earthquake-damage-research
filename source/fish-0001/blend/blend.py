import os, json, itertools, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
BASE = "/workspace"
IN = os.path.join(BASE, "blend", "in")
OUT = os.path.join(BASE, "blend", "out")
os.makedirs(OUT, exist_ok=True)

train = pd.read_csv(os.path.join(BASE, "data", "train_values.csv"))
labels = pd.read_csv(os.path.join(BASE, "data", "train_labels.csv"))
test = pd.read_csv(os.path.join(BASE, "data", "test_values.csv"))
y = labels.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int) - 1
n, ntest = len(train), len(test)

# ---------- pair oof/test files ----------
files = [f for f in sorted(os.listdir(IN)) if f.endswith(".npy")]
pairs = {}
for f in files:
    if f.startswith("f1_oof_"):
        pairs[f[7:-4]] = (f, "f1_test_" + f[7:])
    elif f.startswith("f1_test_"):
        continue
    elif f.startswith("f3_oof_probs_"):
        key = "f3_" + f[len("f3_oof_probs_"):-4]
        pairs[key] = (f, "f3_tests_probs_" + f[len("f3_oof_probs_"):])
    elif f.startswith("f3_tests_"):
        continue
    elif f.startswith("f4_") and f.endswith("_oof_probs.npy"):
        base = f[len("f4_"):-len("_oof_probs.npy")]
        pairs["f4_" + base] = (f, "f4_%s_test_probs.npy" % base)
    elif f.startswith("f4_") and f.endswith("_test_probs.npy"):
        continue

def sanitize(a):
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    a = np.clip(a, 0.0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return a / s

models = {}
skipped = []
sanitized = []
for key, (fo, ft) in pairs.items():
    if not os.path.exists(os.path.join(IN, ft)):
        skipped.append((key, "test missing"))
        continue
    o = np.load(os.path.join(IN, fo)).astype(np.float64)
    t = np.load(os.path.join(IN, ft)).astype(np.float64)
    if o.shape != (n, 3) or t.shape != (ntest, 3):
        skipped.append((key, "shape %s %s" % (o.shape, t.shape)))
        continue
    if o.min() < 0 or np.abs(o.sum(1) - 1).max() > 1e-3 or t.min() < 0 or np.abs(t.sum(1) - 1).max() > 1e-3:
        o, t = sanitize(o), sanitize(t)
        sanitized.append(key)
    models[key] = (o, t)
print("sanitized:", sanitized)

rows = []
for k, (o, t) in models.items():
    p = o.argmax(1)
    rows.append(dict(model=k, cv_f1=round(f1_score(y, p, average="micro"), 5),
                     logloss=round(log_loss(y, o, labels=[0, 1, 2]), 5),
                     test_mean=round(float(t.mean()), 4), oof_mean=round(float(o.mean()), 4)))
scores = pd.DataFrame(rows).sort_values(["cv_f1"], ascending=False)
print("=== single model scores ===")
print(scores.to_string(index=False))
if skipped:
    print("skipped:", skipped)

# ---------- top3 per fish ----------
per_fish = {}
def fish_of(k):
    if k.startswith("f3_"):
        return "f3"
    if k.startswith("f4_"):
        return "f4"
    return "f1"
for k in models:
    per_fish.setdefault(fish_of(k), []).append(k)
top = []
for fish, ks in per_fish.items():
    ks = sorted(ks, key=lambda k: -f1_score(y, models[k][0].argmax(1), average="micro"))[:3]
    top += ks
print("\nselected:", top)

O = np.stack([models[k][0] for k in top])   # (m, n, 3)
T = np.stack([models[k][1] for k in top])
m = len(top)

# pairwise argmax agreement
agree = []
for i in range(m):
    for j in range(i + 1, m):
        agree.append(float((O[i].argmax(1) == O[j].argmax(1)).mean()))
print("mean pairwise agreement: %.4f  min: %.4f" % (np.mean(agree), np.min(agree)))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(np.zeros(n), y))

# ---------- Caruana hill-climb evaluated by nested CV ----------
def hill_weights(oof, yy, iters=25):
    w = np.zeros(m)
    best = np.full((len(yy), 3), 1 / 3)
    cur_ll = log_loss(yy, best, labels=[0, 1, 2])
    for _ in range(iters):
        cand, cand_ll = None, cur_ll
        tot = w.sum()
        for i in range(m):
            p = (oof[i] * 1.0 + (best * tot if tot > 0 else 0)) / (tot + 1.0) if tot > 0 else oof[i]
            ll = log_loss(yy, p, labels=[0, 1, 2])
            if ll < cand_ll:
                cand, cand_ll = i, ll
        if cand is None:
            break
        w[cand] += 1.0
        tot = w.sum()
        best = (oof * w[:, None, None]).sum(0) / tot
        cur_ll = cand_ll
    return w / w.sum(), best

oof_blend = np.zeros((n, 3))
for tr, va in folds:
    w, _ = hill_weights(O[:, tr, :], y[tr])
    oof_blend[va] = (O[:, va, :] * w[:, None, None]).sum(0)
f1_blend = f1_score(y, oof_blend.argmax(1), average="micro")
ll_blend = log_loss(y, oof_blend, labels=[0, 1, 2])
w_full, _ = hill_weights(O, y)
print("\nhill-climb nested CV f1=%.5f logloss=%.5f" % (f1_blend, ll_blend))
print("weights(full):", {top[i]: round(float(w_full[i]), 3) for i in range(m) if w_full[i] > 0})

# ---------- LR stacking ----------
X = np.concatenate([O[i] for i in range(m)], axis=1)
Xt = np.concatenate([T[i] for i in range(m)], axis=1)
oof_lr = np.zeros((n, 3))
for tr, va in folds:
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(X[tr], y[tr])
    oof_lr[va] = clf.predict_proba(X[va])
f1_lr = f1_score(y, oof_lr.argmax(1), average="micro")
ll_lr = log_loss(y, oof_lr, labels=[0, 1, 2])
print("LR stacking nested CV f1=%.5f logloss=%.5f" % (f1_lr, ll_lr))

# ---------- LGBM stacking ----------
try:
    import lightgbm as lgb
    oof_gbm = np.zeros((n, 3))
    for tr, va in folds:
        ds = lgb.Dataset(X[tr], label=y[tr])
        params = dict(objective="multiclass", num_class=3, learning_rate=0.05,
                      num_leaves=15, min_data_in_leaf=200, feature_fraction=0.9,
                      bagging_fraction=0.9, bagging_freq=1, verbose=-1, num_threads=16)
        booster = lgb.train(params, ds, num_boost_round=300)
        oof_gbm[va] = booster.predict(X[va])
    f1_gbm = f1_score(y, oof_gbm.argmax(1), average="micro")
    ll_gbm = log_loss(y, oof_gbm, labels=[0, 1, 2])
    print("LGBM stacking nested CV f1=%.5f logloss=%.5f" % (f1_gbm, ll_gbm))
except Exception as e:
    print("LGBM stacking failed:", e)
    f1_gbm, ll_gbm, oof_gbm = 0, 9, None

# ---------- choose ----------
BASE_BEST = 0.75539
cands = [("hill", f1_blend, ll_blend, oof_blend),
         ("lr", f1_lr, ll_lr, oof_lr)]
if oof_gbm is not None:
    cands.append(("lgbm", f1_gbm, ll_gbm, oof_gbm))
cands.sort(key=lambda c: (-c[1], c[2]))
name, f1_best, ll_best, oof_best = cands[0]

if f1_best <= BASE_BEST:
    print("\nNo improvement over %.5f; keep single-fish best." % BASE_BEST)
    sub = pd.read_csv(os.path.join(BASE, "submission.csv"))
    oof_df = pd.read_csv(os.path.join(BASE, "oof_predictions.csv"))
    decision = "keep_single_best"
else:
    # fit chosen method on full OOF, predict test
    if name == "hill":
        test_probs = (T * w_full[:, None, None]).sum(0)
    elif name == "lr":
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(X, y)
        test_probs = clf.predict_proba(Xt)
    else:
        ds = lgb.Dataset(X, label=y)
        params = dict(objective="multiclass", num_class=3, learning_rate=0.05,
                      num_leaves=15, min_data_in_leaf=200, feature_fraction=0.9,
                      bagging_fraction=0.9, bagging_freq=1, verbose=-1, num_threads=16)
        booster = lgb.train(params, ds, num_boost_round=300)
        test_probs = booster.predict(Xt)
    sub = pd.DataFrame({"building_id": test["building_id"].values,
                        "damage_grade": test_probs.argmax(1) + 1})
    oof_df = pd.DataFrame({"building_id": train["building_id"].values,
                           "damage_grade": oof_best.argmax(1) + 1})
    decision = "use_blend"

sub.to_csv(os.path.join(OUT, "submission.csv"), index=False)
oof_df.to_csv(os.path.join(OUT, "oof_predictions.csv"), index=False)

dist = np.bincount(sub["damage_grade"].values - 1, minlength=3) / len(sub)
train_dist = np.bincount(y, minlength=3) / n
gap = float(np.abs(dist - train_dist).max())

metrics = dict(cv_f1=float(f1_best), cv_logloss=float(ll_best),
               decision=decision, method=name, label_dist_gap=round(gap, 4),
               nested=dict(hill=f1_blend, lr=f1_lr, lgbm=f1_gbm if oof_gbm is not None else None),
               base_best_single=BASE_BEST)
json.dump(metrics, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)

with open(os.path.join(OUT, "report.md"), "w") as f:
    f.write("# 跨鱼融合报告\n\n")
    f.write("## 单模型成绩\n\n```\n%s\n```\n\n" % scores.to_string(index=False))
    f.write("## 选中模型\n\n%s\n\n" % ", ".join(top))
    f.write("## 鱼间平均一致性\n\n%.4f\n\n" % np.mean(agree))
    f.write("## 融合结果（同一 5 折嵌套 CV）\n\n")
    f.write("| 方法 | micro-F1 | logloss |\n|---|---|---|\n")
    for nm, f1v, llv in [("hill-climb", f1_blend, ll_blend), ("LR stacking", f1_lr, ll_lr)] + ([("LGBM stacking", f1_gbm, ll_gbm)] if oof_gbm is not None else []):
        f.write("| %s | %.5f | %.5f |\n" % (nm, f1v, llv))
    f.write("\n单鱼最佳：%.5f；最终决策：%s（%s）\n" % (BASE_BEST, decision, name))
    f.write("\n## hill-climb 权重\n\n```\n%s\n```\n" % json.dumps({top[i]: round(float(w_full[i]), 3) for i in range(m) if w_full[i] > 0}, ensure_ascii=False, indent=2))

print("\nRESULT", json.dumps({k: v for k, v in metrics.items() if k != "nested"}, ensure_ascii=False))
print("nested", json.dumps(metrics["nested"], ensure_ascii=False))

