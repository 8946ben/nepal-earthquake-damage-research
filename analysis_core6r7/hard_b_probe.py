#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""困难行专家 B + 路由实验。

与 router_probe.py 的差别：
  - 那里的 B 来自已有概率池（在全量数据上训练）；
  - 这里新训 B，训练集仅包含「core6r7 OOF 预测错误」的行（约 63k，占 24.3%），
    检验「B 只在当前版本预测错误的数据上训练」+ 路由 能否超过 0.75723。

协议：
  - 统一 5 折 StratifiedKFold(5, shuffle=True, random_state=42)；
  - 每个外折内再做 5 折内 CV，得到 B 对训练行的 out-of-sample 预测，用于训练 router；
  - router 阈值在内层留出段上选，外折只用于最终评估；
  - 无任何标签泄漏（hard 行选择只用训练段的 core OOF 与训练标签）。

输出：out/hard_b_probe.json、out/hard_b_probe.log
"""
import os
import json

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.join(ROOT, "probs")
OUT = os.path.join(ROOT, "out")
DATA = os.path.join(os.path.dirname(ROOT), "nepal-earthquake-damage-agent-task", "data")
os.makedirs(OUT, exist_ok=True)

CORE = ["f1__hill9", "f3__final9", "f3__ff75_82", "f4__blend4", "f4__xgb", "f2__r7"]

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
    order = np.argsort(-P, axis=1)
    core_second = order[:, 1]
    second_ok = core_second == y

    log("core acc=%.5f  errors=%d (%.2f%%)" % (core_acc, (~core_ok).sum(), 100 * (~core_ok).mean()))
    log("在 core 错误行上：真实类=第2名 的比例 %.4f（这正是 rerank 的 oracle 上界来源）"
        % float(second_ok[~core_ok].mean()))
    log("在 core 错误行上：第2名若直接替换可修正 %d 行（全局 oracle +%.5f）"
        % (int(second_ok[~core_ok].sum()), float(second_ok[~core_ok].mean() * (~core_ok).mean())))

    raw = tr.drop(columns=["building_id"]).copy()
    for c in raw.select_dtypes(include=["object", "category"]).columns:
        raw[c] = raw[c].astype("category").cat.codes
    raw = raw.astype(np.float32)

    # B 的特征：原始特征 + core 概率/置信度（让 B 知道 core 的判断，学“如何纠正”）
    Pdf = pd.DataFrame(P, columns=["core_p1", "core_p2", "core_p3"])
    extra = pd.DataFrame({
        "core_conf": P.max(1), "core_margin": margin(P), "core_ent": entropy(P),
        "core_second_p": np.take_along_axis(P, core_second[:, None], 1)[:, 0],
        "core_gap": np.take_along_axis(P, order[:, :1], 1)[:, 0]
                    - np.take_along_axis(P, order[:, 1:2], 1)[:, 0],
    })
    XB = pd.concat([raw, Pdf, extra], axis=1)

    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(n), y))

    def train_b(idx):
        params = dict(objective="multiclass", num_class=3, learning_rate=0.05,
                      num_leaves=31, min_child_samples=60, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=1, reg_lambda=2.0,
                      n_jobs=24, verbose=-1)
        ds = lgb.Dataset(XB.iloc[idx], label=y[idx])
        return lgb.train(params, ds, num_boost_round=300)

    rows = []
    oof_switch = np.zeros(n, dtype=bool)

    for f, (tr_idx, va_idx) in enumerate(folds):
        hard_tr = tr_idx[~core_ok[tr_idx]]
        log("\n=== fold %d  train=%d  hard_train=%d (%.2f%%) ===" %
            (f, len(tr_idx), len(hard_tr), 100 * len(hard_tr) / len(tr_idx)))

        # ---- 内层 5 折：得到 B 对训练行的 out-of-sample 预测 ----
        inner = StratifiedKFold(5, shuffle=True, random_state=200 + f)
        b_inner = np.zeros((len(tr_idx), 3))
        pos = {v: i for i, v in enumerate(tr_idx)}
        for itr, iva in inner.split(np.zeros(len(tr_idx)), y[tr_idx]):
            sub_hard = tr_idx[itr][~core_ok[tr_idx[itr]]]
            if len(sub_hard) < 200:
                continue
            m = train_b(sub_hard)
            b_inner[iva] = m.predict(XB.iloc[tr_idx[iva]])
        b_inner_pred = b_inner.argmax(1)

        # ---- 最终 B：用本折全部 hard 行训练 ----
        Bm = train_b(hard_tr)
        b_va = Bm.predict(XB.iloc[va_idx])
        b_va_pred = b_va.argmax(1)

        # 诊断：B 在 val 的 hard 行 / easy 行上表现
        vhard = ~core_ok[va_idx]
        b_acc_hard = float((b_va_pred[vhard] == y[va_idx][vhard]).mean()) if vhard.sum() else float("nan")
        b_acc_easy = float((b_va_pred[~vhard] == y[va_idx][~vhard]).mean()) if (~vhard).sum() else float("nan")
        log("  B 在 val：hard行 acc=%.5f（core=0）| easy行 acc=%.5f | 全局 acc=%.5f"
            % (b_acc_hard, b_acc_easy, float((b_va_pred == y[va_idx]).mean())))

        # ---- router：特征 = 原始 + core 概率/置信度 + B 概率/置信度 ----
        def router_feats(pidx, bsub):
            d = pd.DataFrame({
                "B_p1": bsub[:, 0], "B_p2": bsub[:, 1], "B_p3": bsub[:, 2],
                "B_conf": bsub.max(1), "B_ent": entropy(bsub), "B_margin": margin(bsub),
                "agree": (bsub.argmax(1) == core_pred[pidx]).astype(np.float32),
                "l1": np.abs(P[pidx] - bsub).sum(1),
            })
            return pd.concat([XB.iloc[pidx].reset_index(drop=True),
                              d.reset_index(drop=True)], axis=1)

        # router 训练段 / 阈值段（只用训练折内部）
        r_inner = StratifiedKFold(5, shuffle=True, random_state=300 + f)
        parts = list(r_inner.split(np.zeros(len(tr_idx)), core_ok[tr_idx].astype(int)))
        rtr, rth = tr_idx[parts[0][0]], tr_idx[parts[1][1]]

        # 目标：该行 core 错 且 B 对（切换到 B 才划算）
        target_tr = ((~core_ok[tr_idx]) & (b_inner_pred == y[tr_idx])).astype(int)
        tgt = pd.Series(target_tr, index=tr_idx)

        Xr_tr = router_feats(rtr, b_inner[parts[0][0]])
        Xr_th = router_feats(rth, b_inner[parts[1][1]])
        Xr_va = router_feats(va_idx, b_va)

        params_r = dict(objective="binary", learning_rate=0.04, num_leaves=63,
                        min_child_samples=120, feature_fraction=0.8,
                        bagging_fraction=0.8, bagging_freq=1, reg_lambda=5.0,
                        n_jobs=24, verbose=-1)
        ds = lgb.Dataset(Xr_tr, label=tgt.loc[rtr].values)
        dv = lgb.Dataset(Xr_th, label=tgt.loc[rth].values, reference=ds)
        Rm = lgb.train(params_r, ds, num_boost_round=600,
                       valid_sets=[dv], callbacks=[lgb.early_stopping(40, verbose=False)])
        r_th = Rm.predict(Xr_th)
        r_va = Rm.predict(Xr_va)

        # 在阈值段上选 t：最大化最终 acc（core 与 B 预测不同的行才可能变化）
        best = (-1, None)
        base_pred_th = core_pred[rth]
        diff_th = b_inner_pred[parts[1][1]] != base_pred_th
        y_th = y[rth]
        for t in np.arange(0.05, 0.96, 0.01):
            pred = base_pred_th.copy()
            sw = (r_th >= t) & diff_th
            pred[sw] = b_inner_pred[parts[1][1]][sw]
            a = float((pred == y_th).mean())
            if a > best[0]:
                best = (a, t)
        t = best[1]

        sw_va = (r_va >= t) & (b_va_pred != core_pred[va_idx])
        pred_va = core_pred[va_idx].copy()
        pred_va[sw_va] = b_va_pred[sw_va]
        oof_switch[va_idx] = sw_va
        acc_va = float((pred_va == y[va_idx]).mean())
        fixed = int((sw_va & vhard & (b_va_pred == y[va_idx])).sum())
        broke = int((sw_va & (~vhard) & (b_va_pred != y[va_idx])).sum())
        try:
            auc = float(roc_auc_score((~core_ok[va_idx]) & (b_va_pred == y[va_idx]), r_va))
        except ValueError:
            auc = float("nan")
        log("  router: t=%.2f  switch=%d  fix=%d  break=%d  val acc=%.5f (core %.5f)  routerAUC=%.4f"
            % (t, int(sw_va.sum()), fixed, broke, acc_va,
               float(core_ok[va_idx].mean()), auc))

        rows.append({"fold": f, "core_acc": float(core_ok[va_idx].mean()),
                     "router_acc": acc_va, "t": float(t),
                     "switched": int(sw_va.sum()), "fixed": fixed, "broke": broke,
                     "b_acc_hard": b_acc_hard, "b_acc_easy": b_acc_easy,
                     "b_acc_all": float((b_va_pred == y[va_idx]).mean())})

    core_mean = float(np.mean([r["core_acc"] for r in rows]))
    router_mean = float(np.mean([r["router_acc"] for r in rows]))
    log("\n===== 汇总 =====")
    log("core 逐折均值 = %.5f" % core_mean)
    log("困难行专家+路由 逐折均值 = %.5f   Δ = %+.5f" % (router_mean, router_mean - core_mean))
    log("5 折中路由更好的折数 = %d/5" % sum(1 for r in rows if r["router_acc"] > r["core_acc"]))
    log("总切换 %d 行（占 %.3f%%），修对 %d，误伤 %d，净 %+d"
        % (sum(r["switched"] for r in rows), 100 * oof_switch.mean(),
           sum(r["fixed"] for r in rows), sum(r["broke"] for r in rows),
           sum(r["fixed"] - r["broke"] for r in rows)))
    log("B 在 hard 行的平均 acc = %.5f（core 在同一批行为 0）"
        % float(np.nanmean([r["b_acc_hard"] for r in rows])))

    # 采纳判定
    adopted = bool(router_mean - core_mean >= 0.0005 and
                   sum(1 for r in rows if r["router_acc"] > r["core_acc"]) >= 4)
    log("采纳线 Δ≥+0.0005 且 ≥4/5 折为正 -> %s" % ("通过" if adopted else "未通过，止损"))

    report = {"core_acc": core_mean, "router_acc": router_mean,
              "delta": router_mean - core_mean, "adopted": adopted, "folds": rows,
              "switched_total": int(oof_switch.sum()),
              "fixed_total": sum(r["fixed"] for r in rows),
              "broke_total": sum(r["broke"] for r in rows)}
    json.dump(report, open(os.path.join(OUT, "hard_b_probe.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    open(os.path.join(OUT, "hard_b_probe.log"), "w", encoding="utf-8").write("\n".join(LOG))
    log("\nwrote out/hard_b_probe.json")


if __name__ == "__main__":
    main()
