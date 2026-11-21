# 第四轮：接着上一轮干，把结果落地

## 先读
1. `/workspace/PROGRESS.md`（成绩表、已尝试方法、失败教训）
2. 自己的 `/workspace/REPORT.md`、`.fishgroup/metrics.json`、`best/`
3. 上一轮遗留物：`artifacts/r3/`、`runs/`、`r3_*.py`、`train*.py`、`models_v3.py` 等

## 第一件事：保住可用产物（最多花 5 分钟）
把当前最佳方案的概率矩阵确认落盘到 `/workspace/oof_probs_final.npy`（260601×3）与
`/workspace/test_probs_final.npy`（86868×3）。如果上一轮没导出，就用现有最佳模型/融合补导。
这样即使本轮超时，主控也能用它做跨鱼融合。

## 本轮目标
在上一轮基础上继续提升。若上一轮有**跑到一半的实验**（例如某些折已训练完、剩余折没跑），
优先把它跑完并评估，而不是从零换方向：

- 已完成折的产物在 `artifacts/` 里，直接复用，只补剩余折
- 全部折齐了再做融合评估（固定权重或嵌套 CV，禁止在 OOF 上贪心搜权重后直接用）

若上一轮实验已完整结束且无提升，再自由选择新方向（特征 / 模型 / 损失 / 重采样 / 多 seed / 融合）。

## 硬性约束
1. **禁止后台执行**：不许 `&`、`nohup`、`setsid`、`disown`。长训练按折拆成多次前台命令，每条命令控制在 10 分钟以内。
2. **时间预算**：整轮最多 2 小时 20 分。接近预算就先收尾：用已有产物做融合、导出概率矩阵、写报告。
3. **起点保护**：动手前把 `submission.csv`、`oof_predictions.csv`、`.fishgroup/metrics.json`、概率矩阵复制到 `best/`。最终分数低于当前最佳就回滚并说明。
4. **交付物**（路径不变）：
   - `/workspace/submission.csv`（86,868 行，行序同 `data/submission_format.csv`，整数 1/2/3）
   - `/workspace/oof_predictions.csv`（260,601 行，真实 5 折 OOF）
   - `/workspace/oof_probs_final.npy`、`/workspace/test_probs_final.npy`
   - 可复现代码（一条命令可从零复跑本轮最终方案）
   - `/workspace/.fishgroup/metrics.json`（含 `cv_f1`）
   - `/workspace/.fishgroup/summary.md`、`/workspace/REPORT.md`（本轮尝试、结果、失败、下一步）
5. **验收**：`python3 /seed/*/check_submission.py` 必须 `"passed": true`
6. 交付并验收通过后**立即结束回合**，不要写额外分析。

## CV 口径
`StratifiedKFold(5, shuffle=True, random_state=42)`，micro-F1，不要改折划分。
