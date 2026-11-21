# 第五轮（青鳞）：多 seed bagging + 旧实验重组合

## 先读
`/workspace/PROGRESS.md`、`/workspace/REPORT.md`、`.fishgroup/metrics.json`、`best/`、
`artifacts/r3/`、`artifacts/r4/`（R3/R4 的五折概率都在里面）。

## 本轮方向（按此执行，不要另起方向）
1. **多 seed bagging**：对最强两个模型各做 3 个 seed（同折划分，只变模型种子）：
   - LGB_Deep319（原 seed=7042+fold）
   - XGB_Hist_D9（原 seed=8042+fold）
   每个 seed 单独训练并保存 OOF/test 概率，最后按 seed 等权平均。
2. **旧实验重组合**：把 R3 的 lgb_et_a / lgb_et_b / lgb_dart 与 R1/R2 旧模型一起，
   在**族内等权**（每个模型 1/n）下评估；再用嵌套 CV 判断是否需要分组权重。
   注意：不要在完整 OOF 上贪心搜权重后直接用。
3. 对比：你的旧 baseline hill9（0.75684） vs 本轮新融合。**只有 nested 提升才替换交付**。

## 硬性约束
1. 禁止后台执行（`&`/`nohup`/`setsid`/`disown`）；长训练按折拆，单条命令 ≤10 分钟。
2. 整轮预算 2 小时 20 分；接近预算先收尾、导出概率、写报告。
3. 起点保护：动手前把 submission.csv / oof_predictions.csv / metrics.json / 概率矩阵复制到 `best/`。
4. 交付物（路径不变）：
   - `/workspace/submission.csv`、`/workspace/oof_predictions.csv`
   - `/workspace/oof_probs_final.npy`（260601×3）、`/workspace/test_probs_final.npy`（86868×3）
   - 可复现代码、`.fishgroup/metrics.json`（含 cv_f1）、`.fishgroup/summary.md`、`REPORT.md`
5. 验收：`python3 /seed/*/check_submission.py` 必须 `"passed": true`
6. 交付并验收后立即结束回合。

## CV 口径
`StratifiedKFold(5, shuffle=True, random_state=42)`，micro-F1，不要改折划分。
