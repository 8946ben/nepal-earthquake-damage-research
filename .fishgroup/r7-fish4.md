# 第七轮（墨尾）：类 1 定向 + 校准，向 0.756 进发

## 先读
`/workspace/REPORT.md`、`.fishgroup/metrics.json`、`best/`、`train3.py`、`blend5.py`。

## 背景
你第四轮用 v3 跨算法池到 0.75549，第五轮 CatBoost 与 XGB 多 seed 没有提升。
青鳞用「类 1 样本权重 2.0 + 严格嵌套 p1×k 校准」把单鱼从 0.75684 推到 0.75710。

## 方向
1. **类 1 权重**：对最强成员 XGBoost depth9（c3xgb）与 CatBoost（c3cat）在类 1 权重
   1.5 / 2.0 下重训 5 折（折内加权），替换对应成员。
2. **p1×k 嵌套校准**：对最终固定权重融合结果做类 1 缩放，k 只在内层 4 折选，外层打分。
3. **伪标签（可选，严格验证）**：conf≥0.95 的测试样本加入训练（折内），必须用嵌套 CV 与
   无伪标签版本对比，提升 <0.0002 就放弃。
4. 若都无提升，可自行探索其他方向，但避免重复「再加 seed」和「再加同分布特征」。

## 判定
- 只有嵌套 CV 提升 ≥0.0002 才替换交付；否则保留 0.75549。
- 必须导出最终 `oof_probs_final.npy` / `test_probs_final.npy`。

## 硬性约束
1. 禁止后台执行；按折拆命令，单条 ≤10 分钟。
2. 整轮预算 2 小时 20 分；接近预算先收尾导出。
3. 起点保护：动手前复制交付四件套到 `best/`。
4. 交付物：`submission.csv`、`oof_predictions.csv`、概率矩阵、`.fishgroup/metrics.json`、
   `.fishgroup/summary.md`、`REPORT.md`。
5. 验收：`python3 /seed/*/check_submission.py` 必须 `"passed": true`。
6. 交付并验收后立即结束回合。

## CV 口径
`StratifiedKFold(5, shuffle=True, random_state=42)`，micro-F1，不要改折划分。
