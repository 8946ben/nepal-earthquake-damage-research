# 第九轮（银梭）：折种子 bagging（P0）+ geo3 超簇编码（P3）

## P0：折种子 bagging（优先）
对 fold seed = 42 / 7 / 2024 各训一遍你的 v3 方案：
- `StratifiedKFold(5, shuffle=True, random_state=s)`，模型 seed 保持原值（如 82）
- 需要两个成员的测试概率：
  1. `final9`：v3 九模型等权融合
  2. `ff75`：单个 `v3et_tegeo_ff75_82` 同配置模型
- 导出（s ∈ {42,7,2024}）：
  - `/workspace/p0_seed{s}_final9.npy`（86868×3）
  - `/workspace/p0_seed{s}_ff75.npy`（86868×3）
  - 对应的 OOF：`/workspace/p0_seed{s}_final9_oof.npy`（260601×3）
- 原有交付四件套保持 seed42 版本不变

## P3：geo3 超簇目标编码（P0 完成后做，时间不够跳过）
geo3 平均仅约 28 个样本，直接 TE 噪声大。做法：
1. 用**无标签**结构特征（面积/高度/房龄/结构组合）对 geo3 做聚类（KMeans 或层次聚类，k≈50~100），
   得到"超 geo3 簇"
2. 在超簇级别做折内目标编码/邻域统计（样本量提升一个数量级）
3. 加入 v3 特征训练单模，与 `ff75_82` 同折对比；提升 ≥0.0005 才报告有效

## 硬性约束
1. 禁止后台执行；按折拆命令，单条 ≤10 分钟。
2. 预算 3.5 小时；接近预算优先保证 P0 三套产物齐全。
3. 起点保护：动手前复制交付四件套到 `best/r9/`。
4. 验收：`python3 /seed/*/check_submission.py` 必须 `"passed": true`（seed42 版本）。
5. 交付并验收后立即结束回合。

## CV 口径
主口径仍是 `StratifiedKFold(5, shuffle=True, random_state=42)`。
