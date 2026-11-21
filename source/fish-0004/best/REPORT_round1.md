# 尼泊尔廓尔喀地震建筑受损等级预测 — 技术报告

**最终成绩：5 折 OOF micro-F1 = 0.75150**（StratifiedKFold, n_splits=5, shuffle=True, random_state=42）
提交文件 `submission.csv`（86,868 行，整数 1/2/3），OOF 文件 `oof_predictions.csv`（260,601 行）。
验收：`python3 /seed/*/check_submission.py` → `"passed": true`。

## 1. 思路

- 目标为有序三分类（1 轻 / 2 中 / 3 重），评估为 micro-F1（等价于 accuracy）。
- 主力模型 LightGBM 多分类（softmax），不用深度学习。
- 地理 id 是强信号但高基数：用「原始 id + 频次编码 + 折内平滑目标编码」三条路线分别实验，
  最终发现**无目标编码的 base 配置反而更好**（见 §4），以 base 双种子 + full 概率融合收尾。
- 所有 CV 折划分固定 random_state=42；模型随机种子与折种子解耦（`--fold-seed`），
  保证多种子 bagging 的 OOF 在同一划分上可加。

## 2. 关键发现

1. **地理特征主导**：gain 重要性前 7 位中 6 个是 geo 相关（geo_level_1/2/3 的原始 id 与频次）。
   震害有强烈地域聚集性（断层距、局部场地效应由 geo 层级代理）。
2. **泥砂浆-石结构是最强的结构信号**：`has_superstructure_mud_mortar_stone` 排名第 5，
   其与房龄的交互 `mud_stone_x_age` 也进前 10。
3. **折内目标编码（full）单独使用反而掉分**：0.74293 vs base 0.74842。TE 使验证 logloss
   很早触底（best_iter≈150–180，base≈920–1030），模型提前停止、欠拟合其余特征；
   但 TE 模型与 base 误差模式不同，以 0.3 权重融入后仍有 +0.003 贡献。
4. **多种子 bagging 有效但收益小**：seed 123 单独 0.74843，与 seed 42 融合约 +0.0005。
5. 标签分布不平衡（1:9.6% / 2:56.9% / 3:33.5%），micro-F1 下不加类别权重，直接优化多分类 logloss。

## 3. 特征工程（base 55 维 / full 65 维）

- 8 个混淆分类列 → category codes（LightGBM 原生处理）。
- 地理：3 个原始 id；geo_1_2 / geo_2_3 / geo_1_2_3 组合键；各键在 train+test 上的**频次编码**
  （只用特征、不用标签，无泄漏）。
- 结构计数：`n_superstructure`、`n_secondary_use`（0/1 标记求和）。
- 几何/物理代理：`area_x_height`、`area_per_floor`、`height_per_floor`、`volume_proxy`、
  `families_per_area`、`floors_x_age`、`age_bin`（房龄分箱）、`mud_stone_x_age`。
- full 额外：geo_level_1/2/3、geo_1_2、geo_2_3 的**折内平滑目标编码**（均值 + P(grade=3) 两路，
  smoothing=20；训练行用 leave-one-out 统计，验证/测试行用全组统计，先验兜底），杜绝标签泄漏。

Top-10 gain 重要性（base fold0，完整表见 `artifacts/feature_importance_base.csv`）：
geo_level_1_id_freq, geo_level_1_id, geo_level_2_id_freq, geo_level_2_id,
has_superstructure_mud_mortar_stone, geo_level_3_id, geo_level_3_id_freq, age,
mud_stone_x_age, volume_proxy。

## 4. 模型对比（同一 5 折划分，OOF micro-F1）

| 模型 | 配置 | CV F1 | 备注 |
|---|---|---|---|
| LightGBM base (s42) | 63 leaves, lr 0.08, ~970 iters | 0.74842 | 55 特征，无 TE |
| LightGBM base (s123) | 同上，折固定 42 | 0.74843 | bagging 成员 |
| LightGBM full (s42) | 127 leaves, lr 0.05, ~165 iters | 0.74293 | 65 特征，折内 TE |
| **融合 0.4·base42 + 0.3·base123 + 0.3·full** | 概率加权 | **0.75150** | 权重在 OOF 网格搜索（0.1→0.05 步长） |
| CatBoost | 默认深度，early 150 | 0.70605（仅 fold0） | 明显偏弱，中断放弃 |
| 早期 TE 变体 (lgbm_loo) | 旧版代码 | ~0.663（fold0/1） | best_iter≈10，严重欠拟合，失败弃用 |

失败尝试：上一轮把训练放后台导致进程被回收、交付缺失；本轮全部前台同步执行。
CatBoost 收敛慢且 fold0 即落后 4 个点，不再投入；XGBoost 未跑完（无产物），不计入对比。

## 5. 交叉验证口径与自证

- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`，按 damage_grade 分层。
- 每折报告 F1：base42 = [0.74797, 0.74685, 0.74960, 0.75067, 0.74701]，折间波动 <0.004，稳定。
- TE 只在训练折内拟合（训练行 LOO），验证折标签不参与任何特征统计。
- 频次编码只用 train+test 特征分布，无标签信息。
- 融合权重在 OOF 上选择，存在轻微选择偏差（网格仅 ~200 个组合、26 万样本，过拟合风险很小）；
  单模型 base 0.74842 可视为无偏下界。
- `cv_f1` 由独立验收脚本从 `oof_predictions.csv` 实算复核：0.75150，与自报一致。

## 6. 错误分析（基于最终 OOF，详见 artifacts/error_analysis.md）

混淆矩阵（行=真实，列=预测）：

|  | 1 | 2 | 3 |
|---|---|---|---|
| **1** | 13619 | 11114 | 391 |
| **2** | 5349 | 125852 | 17058 |
| **3** | 545 | 30302 | 56371 |

- 各类 F1：grade1=0.610，grade2=0.798，grade3=0.700。**grade1 召回最低（0.542）**：
  轻度损坏与中度损坏边界模糊，44% 的 grade1 被判成 2；跨两级错误（1↔3）极少（<0.5%），
  说明模型学到了有序结构。
- 按地基：foundation u/w 准确率 0.722/0.729，低于主流 r 类（0.756）。
- 按地区：geo_level_1 = 27/8/23/24 准确率最低（0.69–0.70），17 最高（0.853）——
  重灾区内部异质性大，是主要误差来源。
- 按楼层：单层建筑准确率最低（0.716），多为老旧乡土结构，特征区分度弱。
- 提交分布与训练分布最大偏差 0.074（grade2 略多预测），属 argmax 决策的正常偏移。

## 7. 复现

```bash
python3 run_all.py        # 前台阻塞，约 7 分钟：3 次训练 → 融合 → 错误分析 → 验收
python3 /seed/*/check_submission.py   # 独立验收，输出 "passed": true
```

产物：`submission.csv`、`oof_predictions.csv`、`.fishgroup/metrics.json`、
`artifacts/`（模型、OOF 概率、meta、错误分析、特征重要性）、`logs/`（全部训练日志）。