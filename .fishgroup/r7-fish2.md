# 第七轮（赤鳍）：移植类 1 定向方案

## 先读
`/workspace/REPORT.md`、`.fishgroup/metrics.json`、`best/`、`models_v3.py`、`cat_v4.py`。

## 背景
青鳞用「类 1 样本权重 2.0 + 严格嵌套 p1×k 校准」把单鱼从 0.75684 推到 0.75710，
其模型族与你的 lgbm_v2 / lgbm_extra 同源。你当前 0.75253，是四鱼最弱，但方向可以平移。

## 方向
1. **类 1 权重**：对 `lgbm_v2`、`lgbm_extra`、CatBoost 分别在类 1 样本权重 1.5 / 2.0 下重训 5 折
   （折内加权，不改折划分），产出 OOF/test 概率。
2. **p1×k 嵌套校准**：对最终融合概率做 k∈[0.90,1.10] 的 p1 缩放；k 只能在内层折选，
   外层留出折打分，避免用验证集调参。
3. **重新融合**：新成员与旧成员等权/固定权重的候选都评估，只有嵌套提升 ≥0.0002 才替换。
4. 若类 1 权重无收益，可自行探索其他方向（例如更细的 geo3×age 折内 TE），但不要重复 seed bagging。

## 硬性约束
1. 禁止后台执行；按折拆命令，单条 ≤10 分钟。
2. 整轮预算 2 小时 20 分；接近预算先收尾导出。
3. 起点保护：动手前复制交付四件套到 `best/`。
4. 交付物：`submission.csv`、`oof_predictions.csv`、`oof_probs_final.npy`、`test_probs_final.npy`、
   `.fishgroup/metrics.json`、`.fishgroup/summary.md`、`REPORT.md`。
5. 验收：`python3 /seed/*/check_submission.py` 必须 `"passed": true`。
6. 交付并验收后立即结束回合。

## CV 口径
`StratifiedKFold(5, shuffle=True, random_state=42)`，micro-F1，不要改折划分。
