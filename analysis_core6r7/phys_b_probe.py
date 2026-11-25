#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立特征视图 B（物理属性 + 全量训练）+ 路由 实验。

与 hard_b_probe.py 的区别：
  - B 用「独立特征视图」：去掉 geo_level_1/2/3，只保留 35 个物理属性列；
  - B 在**全量**训练数据上训练（不再只用错行），因此它与 core 的分歧带有独立信息；
  - 检验三条路线：
      (a) 直接把 B 当第 7 个成员等权平均；
      (b) 嵌套标量权重 w（core 与 B 加权）；
      (c) 特征 router：只在“core 错但 B 对”的行切换到 B。

统一 5 折 StratifiedKFold(5, shuffle=True, random_state=42)。
输出：out/phys_b_probe.json / out/phys_b_probe.log
"""
import os
import json

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.join(ROOT, "probs")
OUT = os.path.join(ROOT, "out")
BDIR = os.path.join(OUT, "phys_b")
DATA = os.path.join(os.path.dirname(ROOT), "nepal-earthquake-damage-agent-task", "data")
os.makedirs(BDIR, exist_ok=True)

CORE = ["f1__hill9", "f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__r7"]
GEO = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]

LOG = []


def log(msg):
    print(msg)
    LOG.append(msg)


def norm(a):
    a = np.nan_to_num(a.astype(np.float64))
    a = np.clip(a, 0.0, None)
    s = a.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return a / s


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-9, 1))).sum(1)


def margin(p):
    s = np.sort(p, axis=1)
    return s[:, -1] - s[:, -2]


def main():
    tr = pd.read_csv(os.path.join(DATA, "train_values.csv"))
    lab = pd.read_csv(os.path.join(DATA, "train_labels.csv"))
    y = lab.set_index("building_id").reindex(tr["building_id"])["damage_grade"].values.astype(int) - 1
    n = len(y)

    O = np.stack([norm(np.load(os.path.join(PROB, k + "__oof.npy"))) for k in CORE])
    P = O.mean(0)
    core_pred = P.argmax(1)
    core_ok = core_pred == y
    core_acc = float(core_ok.mean())
    log("core acc=%.5f  errors=%d" % (core_acc, (~core_ok).sum()))

    # 独立特征视图：去掉 geo，只留物理属性
    X = tr.drop(columns=["building_id"] + GEO).copy()
    for c in X.select_dtypes(include=["object", "category"]).columns:
        X[c] = X[c].astype("category").cat.codes
    X = X.astype(np.float32)
    log("B 特征视图：%d 列（已去掉 %s）" % (X.shape[1], ",".join(GEO)))

    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(n), y))

    # ---------- 1. 训练独立视图 B（5 折 OOF） ----------
    b_oof = np.zeros((n, 3))
    params = dict(objective="multiclass", num_class=3, learning_rate=0.05,
                  num_leaves=63, min_child_samples=100, feature_fraction=0.9,
                  bagging_fraction=0.9, bagging_freq=1, reg_lambda=2.0,
                  n_jobs=24, verbose=-1)
    for f, (tr_idx, va_idx) in enumerate(folds):
        ds = lgb.Dataset(X.iloc[tr_idx], label=y[tr_idx])
        dv = lgb.Dataset(X.iloc[va_idx], label=y[va_idx], reference=ds)
        m = lgb.train(params, ds, num_boost_round=1500,
                      valid_sets=[dv], callbacks=[lgb.early_stopping(60, verbose=False)])
        b_oof[va_idx] = m.predict(X.iloc[va_idx])
        log("  B fold %d: best_iter=%d  acc=%.5f" %
            (f, m.best_iteration, float((b_oof[va_idx].argmax(1) == y[va_idx]).mean())))

    b_pred = b_oof.argmax(1)
    b_ok = b_pred == y
    b_acc = float(b_ok.mean())
    corr = float(np.corrcoef(b_oof[:, 0], P[:, 0])[0, 1])
    agree = float((b_pred == core_pred).mean())
    log("\nB 独立视图：acc=%.5f | 与 core 预测一致率=%.4f | 类别1相关=%.4f"
        % (b_acc, agree, corr))
    log("B 各类 F1：%s" % np.round(f1_score(y, b_pred, average=None), 4).tolist())
    # 错误相关：双方都错的比例 / 条件概率
    both_err = float(((~b_ok) & (~core_ok)).mean())
    log("错误重叠：P(都错)=%.5f  P(B错|core错)=%.3f  P(core错|B错)=%.3f"
        % (both_err, (~b_ok)[~core_ok].mean(), (~core_ok)[~b_ok].mean()))

    # ---------- 2. 分歧行上的相互正确率（无路由，零泄漏诊断） ----------
    dis = b_pred != core_pred
    log("\n分歧行 %d（%.2f%%）：core 对 %.4f | B 对 %.4f"
        % (int(dis.sum()), 100 * dis.mean(),
           float(core_ok[dis].mean()), float(b_ok[dis].mean())))
    fix = int((dis & (~core_ok) & b_ok).sum())
    harm = int((dis & core_ok & (~b_ok)).sum())
    log("全部切到 B：修对 %d，误伤 %d，净 %+d（全局 %+.5f）"
        % (fix, harm, fix - harm, (fix - harm) / n))

    # ---------- 3. 等权第 7 成员 ----------
    EB = (P + b_oof) / 2
    acc_eq = float((EB.argmax(1) == y).mean())
    log("\n(a) core+B 等权：acc=%.5f  Δ=%+.5f" % (acc_eq, acc_eq - core_acc))

    # ---------- 4. 嵌套标量权重 ----------
    grid = np.arange(0.0, 0.65, 0.05)
    oof_w = np.zeros(n)
    ws = []
    for tr_idx, va_idx in folds:
        best = (-1, None)
        for w in grid:
            p = (1 - w) * P[tr_idx] + w * b_oof[tr_idx]
            a = float((p.argmax(1) == y[tr_idx]).mean())
            if a > best[0]:
                best = (a, w)
        w = best[1]
        ws.append(float(w))
        oof_w[va_idx] = ((1 - w) * P[va_idx] + w * b_oof[va_idx]).argmax(1)
    acc_w = float((oof_w == y).mean())
    log("(b) 嵌套权重 w：acc=%.5f  Δ=%+.5f  每折 w=%s" % (acc_w, acc_w - core_acc, ws))

    # ---------- 5. 特征 router ----------
    log("\n(c) 路由：目标 = core 错且 B 对")
    pos = int(((~core_ok) & b_ok).sum())
    log("  oracle 可修复 = %d（%.3f%%），并集上限 = %.5f"
        % (pos, 100 * pos / n, float((core_ok | b_ok).mean())))

    feat = pd.concat([
        X.reset_index(drop=True),
        pd.DataFrame(P, columns=["core_p1", "core_p2", "core_p3"]),
        pd.DataFrame(b_oof, columns=["B_p1", "B_p2", "B_p3"]),
        pd.DataFrame({
            "core_conf": P.max(1), "core_margin": margin(P), "core_ent": entropy(P),
            "B_conf": b_oof.max(1), "B_margin": margin(b_oof), "B_ent": entropy(b_oof),
            "agree": (b_pred == core_pred).astype(np.float32),
            "l1": np.abs(P - b_oof).sum(1),
        }),
    ], axis=1)

    target = ((~core_ok) & b_ok).astype(int)
    prm = dict(objective="binary", learning_rate=0.04, num_leaves=63,
               min_child_samples=120, feature_fraction=0.8, bagging_fraction=0.8,
               bagging_freq=1, reg_lambda=5.0, n_jobs=24, verbose=-1)

    oof_pred = np.zeros(n, dtype=int)
    rows = []
    for f, (tr_idx, va_idx) in enumerate(folds):
        inner = StratifiedKFold(5, shuffle=True, random_state=300 + f)
        parts = list(inner.split(np.zeros(len(tr_idx)), target[tr_idx]))
        rtr = tr_idx[parts[0][0]]
        rth = tr_idx[parts[1][1]]
        ds = lgb.Dataset(feat.iloc[rtr], label=target[rtr])
        dv = lgb.Dataset(feat.iloc[rth], label=target[rth], reference=ds)
        Rm = lgb.train(prm, ds, num_boost_round=700,
                       valid_sets=[dv], callbacks=[lgb.early_stopping(50, verbose=False)])
        r_th = Rm.predict(feat.iloc[rth])
        # 阈值段选 t：直接最大化最终 acc
        best = (-1, None)
        base_th = core_pred[rth]
        diff_th = b_pred[rth] != base_th
        y_th = y[rth]
        for t in np.arange(0.05, 0.96, 0.01):
            pred = base_th.copy()
            sw = (r_th >= t) & diff_th
            pred[sw] = b_pred[rth][sw]
            a = float((pred == y_th).mean())
            if a > best[0]:
                best = (a, t)
        t = best[1]
        r_va = Rm.predict(feat.iloc[va_idx])
        sw = (r_va >= t) & (b_pred[va_idx] != core_pred[va_idx])
        pred = core_pred[va_idx].copy()
        pred[sw] = b_pred[va_idx][sw]
        oof_pred[va_idx] = pred
        acc = float((pred == y[va_idx]).mean())
        fx = int((sw & (~core_ok[va_idx]) & b_ok[va_idx]).sum())
        br = int((sw & core_ok[va_idx] & (~b_ok[va_idx])).sum())
        rows.append({"fold": f, "t": float(t), "acc": acc,
                     "core_acc": float(core_ok[va_idx].mean()),
                     "switch": int(sw.sum()), "fix": fx, "break": br})
        log("  fold%d t=%.2f switch=%d fix=%d break=%d acc=%.5f (core %.5f)"
            % (f, t, int(sw.sum()), fx, br, acc, rows[-1]["core_acc"]))

    acc_r = float((oof_pred == y).mean())
    npos_folds = sum(1 for r in rows if r["acc"] > r["core_acc"])
    log("\n路由逐折均值=%.5f  Δ=%+.5f  正折数=%d/5  切换总数=%d 修对=%d 误伤=%d"
        % (acc_r, acc_r - core_acc, npos_folds,
           sum(r["switch"] for r in rows), sum(r["fix"] for r in rows),
           sum(r["break"] for r in rows)))

    adopted = bool(acc_r - core_acc >= 0.0005 and npos_folds >= 4)
    log("采纳线 Δ≥+0.0005 且 ≥4/5 -> %s" % ("通过" if adopted else "未通过，止损"))

    report = {"core_acc": core_acc, "b_acc": b_acc, "b_corr_c1": corr, "b_agree": agree,
              "disagree": {"n": int(dis.sum()), "core_right": float(core_ok[dis].mean()),
                           "b_right": float(b_ok[dis].mean()),
                           "fix_all": fix, "harm_all": harm},
              "equal_blend": acc_eq, "nested_w": {"acc": acc_w, "ws": ws},
              "router": {"acc": acc_r, "delta": acc_r - core_acc,
                         "pos_folds": npos_folds, "adopted": adopted, "folds": rows},
              "oracle_union": float((core_ok | b_ok).mean())}
    json.dump(report, open(os.path.join(OUT, "phys_b_probe.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    open(os.path.join(OUT, "phys_b_probe.log"), "w", encoding="utf-8").write("\n".join(LOG))
    log("\nwrote out/phys_b_probe.json")


if __name__ == "__main__":
    main()
