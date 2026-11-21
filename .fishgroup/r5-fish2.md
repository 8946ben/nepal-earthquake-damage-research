# 第五轮（赤鳍）：CatBoost 多 seed + lgbm_extra 多 seed

## 先读
`/workspace/PROGRESS.md`、`/workspace/REPORT.md`、`.fishgroup/metrics.json`、`best/`、
`cat_v4.py`、`models_v3.py`。

## 本轮方向（按此执行）
你上一轮新增的 CatBoost（深度 8、原生类别 + 折内 TE）已在 80 线程下可跑，本轮做种子维度：

1. **CatBoost 多 seed**：在现有 `cat_v4.py` 上再跑 seed 7 / 2024 两个（同折、同超参），
   三个 seed 概率等权平均。
2. **lgbm_extra 多 seed**：已有 seed 0（原）与 seed_offset=100 的 `lgbm_extra_s100`，
   再加 seed_offset=200 一个，三 seed 平均。
3. 重新评估你的 4~6 个成员：等权 / 固定权重；用嵌套 CV 判断是否替换当前 0.75253。

## 硬性约束
1. 禁止后台执行；按折拆命令，单条 ≤10 分钟。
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
