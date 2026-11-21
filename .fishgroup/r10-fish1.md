# 第十轮（青鳞）：2 vs 3 专门分类器

## 背景（主控的错误分析）
当前 core6 融合 CV 0.75723，总错误 63,265 条（24.3%），其中：
- **2↔3 边界占 73.2%**（46,323 条），真实 3 被误判为 2 的有 29,885 条
- 类 3 召回只有 0.651，预测占比 28.2% < 真实 33.5%
- 三分之二的错误是**高置信错判**（max prob ≥0.6），靠阈值校准无效

## 本轮任务：2 vs 3 专门分类器
1. 训练集只取真实标签 ≥2 的样本（148,259 + 87,218 = 235,477 条），
   目标是二分类 `y' = 1{y=3}`。
2. 用你现有的 260 列特征（cache_r6）训 2~3 个强模型（LGB_Deep 同档、XGB、CatBoost 任选），
   折划分仍用 `StratifiedKFold(5, shuffle=True, random_state=42)`，但**只在 ≥2 子集上切分**。
3. 融合方式（严格嵌套）：
   - 原三分类概率记为 (p1,p2,p3)，专家概率记为 q=P(3|≥2)
   - 重标定：p2' = (p2+p3)×(1−q)，p3' = (p2+p3)×q
   - 对比：直接用专家、只对 p3/p2 比值做线性插值（p3×α）
   - 评估统一在**全量 260,601 条**上算 micro-F1，且专家必须折内训练（外层折的 ≥2 子集），
     禁止用全量 OOF 拟合插值系数
4. 判定：全量 OOF 提升 ≥0.0005 才算有效；否则保留当前交付。

## 需额外导出（供主控跨鱼融合）
- `/workspace/p10_q2v3_oof.npy`（260601×1 或 ×3，说明形状）
- `/workspace/p10_q2v3_test.npy`（86868×1 或 ×3）
- 以及专家插值后的三分类概率 `p10_final_oof.npy` / `p10_final_test.npy`

## 硬性约束
1. 禁止后台执行；按折拆命令，单条 ≤10 分钟。
2. 预算 3.5 小时；接近预算先导出概率。
3. 起点保护：复制交付四件套到 `best/r10/`。
4. 交付物：`submission.csv`、`oof_predictions.csv`、`oof_probs_final.npy`、`test_probs_final.npy`、
   `.fishgroup/metrics.json`、`.fishgroup/summary.md`、`REPORT.md`。
5. 验收：`python3 /seed/*/check_submission.py` 必须 `"passed": true`。
6. 交付并验收后立即结束回合。

## CV 口径
`StratifiedKFold(5, shuffle=True, random_state=42)`，micro-F1。
