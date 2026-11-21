# 第六轮（银梭）：模型族多样性，不再加同分布特征

## 先读
`/workspace/REPORT.md`、`.fishgroup/metrics.json`、`best/`、`train2.py`、`train3.py`、`frags/`。

## 背景
v3（201 列）九模型等权 = 0.75669，v4 邻域特征已证明无增益（geo3 组内样本仅约 28，
聚合统计噪声 > 信号）。本轮**停止加特征**，改做模型族与训练过程多样性。

## 方向（按优先级）
1. **LightGBM 结构变体**（环境可能只有 LightGBM，先确认可用库）：
   - `boosting_type=dart`（青鳞验证过单模 0.7547，且与其他模型相关性低）
   - `boosting_type=goss`
   - `linear_tree=True`
   - 不同 `max_bin`（63 / 511）、`min_data_in_leaf`（20 / 200）
   每个配置只跑 5 折，等权并入现有 v3 九模型池，看 nested CV 是否提升。
2. **目标函数变体**：`multiclassova` 已试，可再试类别加权（类 1 权重 2）的 multiclass。
3. **训练过程多样性**：同配置 3 seed 平均（你已有 v3 九模型，选其中最强的 2~3 个做 3 seed bag）。
4. 如果 sklearn 可用，补 `HistGradientBoosting`（原生类别）作为异族成员。

## 交付与判定
- 只有 nested CV（外层 5 折）提升才替换交付；提升 <0.0002 视为噪声，保留 0.75669。
- 必须导出最终方案的 `oof_probs_final.npy` / `test_probs_final.npy`。

## 硬性约束
1. 禁止后台执行；按折拆命令，单条 ≤10 分钟。
2. 整轮预算 2 小时 20 分；接近预算先收尾导出。
3. 起点保护：动手前复制当前最佳到 `best/`。
4. 交付物：`submission.csv`、`oof_predictions.csv`、`.fishgroup/metrics.json`、
   `.fishgroup/summary.md`、`REPORT.md`。
5. 验收：`python3 /seed/*/check_submission.py` 必须 `"passed": true`。
6. 交付并验收后立即结束回合。

## CV 口径
`StratifiedKFold(5, shuffle=True, random_state=42)`，micro-F1，不要改折划分。
