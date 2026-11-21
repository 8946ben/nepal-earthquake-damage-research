import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss

BASE = "/workspace"
IN = os.path.join(BASE, "r5", "in")
OUT = os.path.join(BASE, "r5", "out_eq")
os.makedirs(OUT, exist_ok=True)

train = pd.read_csv(os.path.join(BASE, "data", "train_values.csv"))
labels = pd.read_csv(os.path.join(BASE, "data", "train_labels.csv"))
test = pd.read_csv(os.path.join(BASE, "data", "test_values.csv"))
y = labels.set_index("building_id").reindex(train["building_id"])["damage_grade"].values.astype(int) - 1

pool = ["f1__hill9", "f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__final4"]

O = np.stack([np.load(os.path.join(IN, k + "__oof.npy")).astype(np.float64) for k in pool])
T = np.stack([np.load(os.path.join(IN, k + "__test.npy")).astype(np.float64) for k in pool])
oof = O.mean(0)
oof /= oof.sum(1, keepdims=True)
tp = T.mean(0)
tp /= tp.sum(1, keepdims=True)

f1 = f1_score(y, oof.argmax(1), average="micro")
ll = log_loss(y, oof, labels=[0, 1, 2])
per_class = f1_score(y, oof.argmax(1), average=None, labels=[0, 1, 2])

sub = pd.DataFrame({"building_id": test["building_id"].values, "damage_grade": tp.argmax(1) + 1})
sub.to_csv(os.path.join(OUT, "submission.csv"), index=False)
pd.DataFrame({"building_id": train["building_id"].values,
              "damage_grade": oof.argmax(1) + 1}).to_csv(os.path.join(OUT, "oof_predictions.csv"), index=False)

dist = np.bincount(sub["damage_grade"].values - 1, minlength=3) / len(sub)
trdist = np.bincount(y, minlength=3) / len(y)
gap = float(np.abs(dist - trdist).max())

metrics = dict(cv_f1=float(f1), cv_logloss=float(ll), scheme="equal_weight_core6",
               members=pool, per_class_f1=[round(float(v), 5) for v in per_class],
               test_dist=[round(float(v), 4) for v in dist],
               train_dist=[round(float(v), 4) for v in trdist],
               label_dist_gap=round(gap, 4))
json.dump(metrics, open(os.path.join(OUT, "metrics.json"), "w"), indent=2, ensure_ascii=False)
print(json.dumps(metrics, indent=2, ensure_ascii=False))
