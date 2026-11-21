# 第九轮（赤鳍）：折种子 bagging（P0）

## 目标
让测试预测不依赖单一折划分。对 fold seed = 42 / 7 / 2024 各训一遍你的 final4 方案：
`lgbm_v2 + lgbm_allfull + xgb_g7 + lgbm_extra_s100` 四模型等权。

## 具体要求
1. 折划分 `StratifiedKFold(5, shuffle=True, random_state=s)`，模型 seed 保持原值。
2. 每个折种子导出：
   - `/workspace/p0_seed{s}_final4.npy`（86868×3，行归一化）
   - `/workspace/p0_seed{s}_final4_oof.npy`（260601×3）
   - 若你第七轮更细 TE 的版本（0.75289）在 seed42 下更强，也可以用它作为 final4 的成员，
     但三个折种子必须用完全相同的成员与权重。
3. 原有交付四件套保持 seed42 版本不变。
4. 只做 bagging，不要改超参、不要加新成员。

## 硬性约束
1. 禁止后台执行；按折拆命令，单条 ≤10 分钟。
2. 预算 3.5 小时；接近预算优先保证三套产物齐全。
3. 起点保护：动手前复制交付四件套到 `best/r9/`。
4. 验收：`python3 /seed/*/check_submission.py` 必须 `"passed": true`（seed42 版本）。
5. 交付并验收后立即结束回合。

## CV 口径
主口径仍是 `StratifiedKFold(5, shuffle=True, random_state=42)`。
