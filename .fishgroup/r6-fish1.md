# 第六轮（青鳞）：类 1 定向优化

## 先读
`/workspace/REPORT.md`、`.fishgroup/metrics.json`、`best/`、`artifacts/r5/`（多 seed 概率）、
`blend/`（跨鱼融合候选池）。

## 背景
当前你的最佳是 hill9 = 0.75684，单鱼已连续两轮平台期。误差分析显示：
类 1 的 F1 只有约 0.625，类 1↔类 2 边界是最大错误来源（训练集中类 1 只占 9.6%）。
本轮只做**类 1 定向**，不要再堆同类特征或再加 seed。

## 方向（按优先级）
1. **代价敏感 / 样本加权**：给类 1 样本更高权重（如 1.5 / 2.0 / 3.0 三档），
   在 LGB_Deep319 与 XGB_Hist_D9 上各跑一遍，看 OOF micro-F1 与类 1 F1 的变化。
   注意：micro-F1 下盲目提升类 1 召回可能整体下降，要以 micro-F1 为准。
2. **两阶段/层级模型**：先训 1 vs {2,3} 二分类，再在 {2,3} 内训一个二分类，
   两阶段概率组合成 3 类概率。这是当前池里没有的信息结构。
3. **决策校准**：在固定概率下，只调整 `p1` 与 `p2` 的相对尺度（如 p1×k，k∈[0.9,1.1]），
   用嵌套 CV 判断是否稳定提升；不稳定就不要采用。
4. 若以上都无提升，尝试类 1 的上采样（折内 1.5~2 倍），同样以 micro-F1 判定。

## 硬性约束
1. 禁止后台执行；按折拆命令，单条 ≤10 分钟。
2. 整轮预算 2 小时 20 分；接近预算先收尾导出。
3. 起点保护：动手前把交付四件套复制到 `best/`；最终不如 baseline 就回滚。
4. 必须导出本轮最佳方案的 `/workspace/oof_probs_final.npy` 与 `/workspace/test_probs_final.npy`
   （如果最终仍是 baseline，则保持 best/ 的版本不动，并在报告里说明）。
5. 交付物：`submission.csv`、`oof_predictions.csv`、`.fishgroup/metrics.json`、
   `.fishgroup/summary.md`、`REPORT.md`。
6. 验收：`python3 /seed/*/check_submission.py` 必须 `"passed": true`。
7. 交付并验收后立即结束回合。

## CV 口径
`StratifiedKFold(5, shuffle=True, random_state=42)`，micro-F1，不要改折划分。
