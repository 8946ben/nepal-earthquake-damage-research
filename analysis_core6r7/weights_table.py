#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""core6r7 各成员的有效权重（逐层相乘）与同源合并。"""
slots = [
    ("① hill9", 1 / 6, [("lgb_deep", 1 / 6), ("xgb_d9", 1 / 6), ("xgb(d8)", 1 / 6),
                        ("f3_ensemble", 1 / 6), ("f3_v2_et", 1 / 6), ("f4_final", 1 / 6)]),
    ("② final9", 1 / 6, [("v3et_tegeo_ff75_82", 1 / 9), ("v3et_tegeo_lr03_81", 1 / 9),
                         ("v3et_tegeo_l128_83", 1 / 9), ("v3et_tegeo_80", 1 / 9),
                         ("v3et_tegeo_l192_85", 1 / 9), ("v3et_77", 1 / 9),
                         ("v3et_te_77", 1 / 9), ("v3ova_51", 1 / 9), ("v3ord_11", 1 / 9)]),
    ("③ ff75_82", 1 / 6, [("ff75_82 (单模)", 1.0)]),
    ("④ blend4", 1 / 6, [("c3", 1 / 6), ("xgb (s42)", 1 / 6), ("xgb_s7", 1 / 6),
                         ("xgb_small", 1 / 6), ("r2_blend", 2 / 6)]),
    ("⑤ xgb", 1 / 6, [("xgb (s42，单模)", 1.0)]),
    ("⑥ chirui_r7", 1 / 6, [("champion4", 0.80), ("lgbm_fine_te", 0.10), ("lgbm_v2_w20", 0.10)]),
]

rows, total = [], 0.0
for sname, sw, mem in slots:
    for m, mw in mem:
        w = sw * mw
        total += w
        rows.append((sname, m, mw, w))

print(f"{'slot':12s} {'member':22s} {'in-slot':>8s} {'eff':>10s} {'pct':>7s}")
print("-" * 64)
for s, m, mw, w in rows:
    print(f"{s:12s} {m:22s} {mw:8.4f} {w:10.6f} {w*100:6.2f}%")
print("-" * 64)
print(f"sum = {total:.6f}  entries = {len(rows)}")

print("\n=== 同源合并（同一概率矩阵实际被加了几次）===")
merged = {
    "xgb (depth9, s42)": 1 / 6 + 1 / 36,          # ⑤ + ④内
    "ff75_82": 1 / 6 + 1 / 54,                    # ③ + ②内
    "r2_blend": 1 / 18,
    "champion4": 1 / 6 * 0.8,
    "lgb_deep": 1 / 36,
    "xgb_d9": 1 / 36,
    "xgb (depth8)": 1 / 36,
    "f3_ensemble": 1 / 36,
    "f3_v2_et": 1 / 36,
    "f4_final": 1 / 36,
    "c3": 1 / 36,
    "xgb_s7": 1 / 36,
    "xgb_small": 1 / 36,
    "final9 其余 8 个 (各)": 8 * (1 / 54),
    "lgbm_fine_te": 1 / 60,
    "lgbm_v2_w20": 1 / 60,
}
for k, v in sorted(merged.items(), key=lambda kv: -kv[1]):
    print(f"{k:24s} {v:.6f}  {v*100:5.2f}%")
print(f"sum = {sum(merged.values()):.6f}")
