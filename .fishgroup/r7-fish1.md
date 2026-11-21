# 第七轮（青鳞）：继续做类 1，把 w20 方案推广开

## 先读
`/workspace/REPORT.md`、`.fishgroup/metrics.json`、`best/`、`artifacts/r6/`（本轮权重实验与两阶段模型）。

## 背景
你第六轮用「类 1 权重 2.0 的 LGB_Deep319 + 严格嵌套 p1×k 校准」把单鱼推到 0.75710，
是四鱼里唯一突破平台期的方向。本轮继续沿这条线，不要回去做 seed/特征。

## 方向
1. **把类 1 权重推广到其他成员**：XGB_Hist_D9（w=1.5/2.0）、CatBoost_D7（若时间允许），
   分别替换各自单 seed 成员，看 hill9 变体的 nested CV。
2. **两阶段模型并入**：把你第六轮的 stage A（1 vs {2,3}）+ stage B（{2,3}）概率单独作为一个成员，
   加入自有融合池，用嵌套 CV 判断。
3. **按地区校准 p1**：在 p1×k 的全局校准之外，试按 geo1 分组选 k（每组在训练折内选），
   严格嵌套评估；过拟合就放弃。
4. 有余力再试类 2/3 边界（p2×k2），同样严格嵌套。

## 判定
- 只有嵌套 CV 提升 ≥0.0002 才替换交付；否则保留 0.75710。
- 必须导出最终方案的 `oof_probs_final.npy` / `test_probs_final.npy`（供主控跨鱼融合）。

## 硬性约束
1. 禁止后台执行；按折拆命令，单条 ≤10 分钟。
2. 整轮预算 2 小时 20 分；接近预算先收尾导出。
3. 起点保护：动手前复制交付四件套到 `best/`。
4. 交付物：`submission.csv`、`oof_predictions.csv`、概率矩阵、`.fishgroup/metrics.json`、
   `.fishgroup/summary.md`、`REPORT.md`。
5. 验收：`python3 /seed/*/check_submission.py` 必须 `"passed": true`。
6. 交付并验收后立即结束回合。允许自行查阅方法思路，但不得引入外部数据。

## CV 口径
`StratifiedKFold(5, shuffle=True, random_state=42)`，micro-F1，不要改折划分。
