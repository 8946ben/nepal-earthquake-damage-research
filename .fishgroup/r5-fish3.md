# 第五轮（银梭）：v4 特征 —— geo3 邻域图 + geo×年代交叉

## 先读
`/workspace/PROGRESS.md`、`/workspace/REPORT.md`、`.fishgroup/metrics.json`、`best/`、
`frags/`（v3 各折片段）、`train3.py`。

## 本轮方向（按此执行）
在 v3 基础上做 v4 特征，用你最强的 `v3et_tegeo_ff75_82` 配置（extra_trees、ff=0.75、geo TE）训练：

1. **geo3 邻域图特征**（重点）：
   - 同 geo3 内建筑物密度、geo3 面积代理（lat/lon 不可用，用组内样本数/计数）
   - 组内数值特征的 KNN 距离均值（在标准化后的 area/height/age 空间，k=5/10）
   - 邻域材料一致性：同 geo3 内该建筑结构组合出现的频率
2. **geo × 年代交叉**：geo2/geo3 × age 分箱的组内均值、分位数、偏差
3. **组内偏差**：每栋建筑的 area/height/age 相对其 geo3 中位数的偏离、百分位
4. 新特征只加到 v4，v3 保持不动；每折训练后保存 OOF/test 概率。

## 交付与对比
- 将 v4 单模与 v3 单模（0.75593）在同一折上对比
- 若 v4 更强，用 v3+v4 的等权融合（或嵌套 CV 验证的分组等权）作为最终方案
- 只有 nested 提升才替换交付

## 硬性约束
1. 禁止后台执行；按折拆命令，单条 ≤10 分钟（v3 单折 2~5 分钟，v4 预计相近）。
2. 整轮预算 2 小时 20 分；接近预算先收尾导出。
3. 起点保护：动手前复制当前最佳到 `best/`。
4. 交付物：
   - `/workspace/submission.csv`、`/workspace/oof_predictions.csv`
   - `/workspace/oof_probs_final.npy`、`/workspace/test_probs_final.npy`
   - 可复现代码、`.fishgroup/metrics.json`、`.fishgroup/summary.md`、`REPORT.md`
5. 验收：`python3 /seed/*/check_submission.py` 必须 `"passed": true`
6. 交付并验收后立即结束回合。

## CV 口径
`StratifiedKFold(5, shuffle=True, random_state=42)`，micro-F1，不要改折划分。
