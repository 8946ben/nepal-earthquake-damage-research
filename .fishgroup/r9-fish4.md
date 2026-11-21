# 第九轮（墨尾）：折种子 bagging（P0）

## 目标
让测试预测不依赖单一折划分。对 fold seed = 42 / 7 / 2024 各训一遍你的第四轮方案：
`c3 + xgb + xgb_s7 + xgb_small` 各 1 份 + `r2_blend` 2 份（即 blend4 的固定权重）。

## 具体要求
1. 折划分 `StratifiedKFold(5, shuffle=True, random_state=s)`，模型 seed 保持原值。
2. 每个折种子导出：
   - `/workspace/p0_seed{s}_blend4.npy`（86868×3，行归一化）—— blend4 融合的测试概率
   - `/workspace/p0_seed{s}_xgb.npy`（86868×3）—— 单个 XGB depth9 成员的测试概率
   - `/workspace/p0_seed{s}_blend4_oof.npy`（260601×3）—— 对应 OOF
3. 原有交付四件套保持 seed42 版本不变。
4. 只做 bagging，不要改超参、不要加新成员。

## 注意
- `r2_blend` 是第二轮融合，尽量用你工作区里已有的等价脚本重新产出（同权重），
  不能直接复用 seed42 的矩阵（折划分不同）。
- 若时间紧张，优先保证 42 与 7 两套完整，2024 可只做 blend4。

## 硬性约束
1. 禁止后台执行；按折拆命令，单条 ≤10 分钟。
2. 预算 3.5 小时；接近预算优先保证三套产物齐全。
3. 起点保护：动手前复制交付四件套到 `best/r9/`。
4. 验收：`python3 /seed/*/check_submission.py` 必须 `"passed": true`（seed42 版本）。
5. 交付并验收后立即结束回合。

## CV 口径
主口径仍是 `StratifiedKFold(5, shuffle=True, random_state=42)`。
