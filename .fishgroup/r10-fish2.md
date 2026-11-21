# 第十轮（赤鳍）：弱结构子群专家

## 背景（主控错误分析）
当前融合 CV 0.75723，全局错误率 24.3%，但子群差异明显：

| 子群 | 错误率 | 样本数 |
|---|---|---|
| 房龄未知（age=0） | 26.3% | 26,041 |
| 单层建筑（floors=1） | 27.5% | 40,441 |
| 面积最小档（≤5%） | 25.8% | 67,068 |

## 本轮任务
1. 针对 `age=0` 与 `floors=1` 两个子群，各训一个**子群专门模型**
   （你现有的 lgbm_v2 / lgbm_extra / CatBoost + 20 列组合 TE 即可），
   与全局 final4 在同一折上对比这两个子群的错误率。
2. 合并方式（严格嵌套，二选一或都试）：
   - 子群内用专门模型、子群外用全局模型
   - 全局概率与子群模型概率固定权重融合（如 0.5/0.5）
3. 判定：全量 OOF micro-F1 提升 ≥0.0005 才算有效；否则保留 0.75289。
4. 注意子群内样本 2.6 万 / 4 万，5 折足够；不要引入子群外标签。

## 需额外导出（供主控跨鱼融合）
- 若有效：`/workspace/p10_sub_oof.npy`（260601×3）、`p10_sub_test.npy`（86868×3）
- 以及你最终的 `oof_probs_final.npy` / `test_probs_final.npy`

## 硬性约束
1. 禁止后台执行；按折拆命令，单条 ≤10 分钟。
2. 预算 3.5 小时；接近预算先导出概率。
3. 起点保护：复制交付四件套到 `best/r10/`。
4. 交付物：`submission.csv`、`oof_predictions.csv`、概率矩阵、`.fishgroup/metrics.json`、
   `.fishgroup/summary.md`、`REPORT.md`。
5. 验收：`python3 /seed/*/check_submission.py` 必须 `"passed": true`。
6. 交付并验收后立即结束回合。

## CV 口径
`StratifiedKFold(5, shuffle=True, random_state=42)`，micro-F1。
