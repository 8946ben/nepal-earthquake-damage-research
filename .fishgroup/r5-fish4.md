# 第五轮（墨尾）：CatBoost（v3 特征）+ XGB depth9 多 seed

## 先读
`/workspace/PROGRESS.md`、`/workspace/REPORT.md`、`.fishgroup/metrics.json`、`best/`、
`artifacts/`（v3 成员与 blend4 报告）、`train3.py`。

## 本轮方向（按此执行）
你当前最强单模是 XGBoost depth9（0.75429），本轮在 v3 特征上补两个方向：

1. **CatBoost**：原生类别特征 + 折内 OOF 目标编码，depth 8、lr 0.06、1500 轮、early stop 80。
   赤鳍在 80 线程下每折约 1~2 分钟，可按折拆命令前台跑。
2. **XGB depth9 多 seed**：在原配置上再做 seed 7 / seed 2024 两个，三 seed 概率等权平均。
3. 把新成员并入现有池，用固定权重方案（等权或 `core_xgb3_r2x2` 同型）对比，
   再用嵌套 CV 判断是否替换。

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
