# 第七轮（银梭）：把类 1 定向移植到 v3，并自行找新方向

## 先读
`/workspace/REPORT.md`、`.fishgroup/metrics.json`、`best/`、`train3.py`、`train5.py`。

## 背景
你 v3 九模型等权 0.75669，v4 邻域特征与模型族多样性（R6）都没有突破。
青鳞用「类 1 样本权重 2.0 + 严格嵌套 p1×k 校准」突破到 0.75710，方向可平移。

## 方向
1. **类 1 权重**：对最强的 `v3et_tegeo_ff75_82` 配置，用 LightGBM 的样本权重给类 1 赋 1.5 / 2.0，
   5 折重训，替换池中对应成员，嵌套评估。
2. **两阶段层级**：stage A = 1 vs {2,3}、stage B = {2,3} 二分类，用 v3 特征训练，
   概率合成 3 类，作为新成员加入九模型池。
3. **p1×k 嵌套校准**：对最终融合概率做类 1 缩放，k 只在内层折选。
4. 以上都无提升时，可自行调研方向（例如 Focal 型加权损失、按类别的分位数校准），
   但不要重复「加同分布聚合特征」和「多种子平均」。

## 判定
- 只有嵌套 CV 提升 ≥0.0002 才替换交付；否则保留 0.75669。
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
