# 地震建筑受损等级预测 — 技术报告（第二轮最终版）

**fish-0001「青鳞」 · 交付 `submission.csv` CV micro-F1 = 0.75684（> 第一轮 0.75539）**

## 1. 思路

三分类（micro-F1）本质上是精度导向的指标，且类别分布不均衡（1:9.0%、2:56.9%、3:34.1%）。
策略主线：

1. **层级地理目标编码（TE）** 是最大杀器：`geo_level_3_id` 有 12k+ 取值，直接类别化模型学不透；
   按 geo3 → geo2 → geo1 层级、以 5 折 inner-CV 无泄漏地编码各类别概率及相邻层差分。
2. **重复建筑聚类**：同一特征完全相同的"孪生楼"在训练/测试中出现，构造 `exact_dup_id` 等
   聚类 ID 与簇大小特征，让模型借用同簇样本的信息。
3. **多架构集成**：LightGBM（原生类别 / 数值编码两套）、XGBoost hist、序数 LightGBM、
   第二轮再加深/多样化（LGB num_leaves=319 深树、XGB depth=9、CatBoost 对称树 depth=7）。
4. **第二轮融合**：对 R1+R2 共 7 个自有模型做加权融合，并参与主平台组织的跨鱼 OOF 概率融合
   （Caruana hill-climb，嵌套 CV 评估）。

## 2. 关键发现

- geo3 层级 TE 特征（`te3p_*`, `te3s_*`）在 gain 重要性上前 4 名，远超原始列。
- `age` 存在 995 等异常大值：clip + 与地理簇中位数的差值（`age_clean_diff_geo*`）更有效。
- 弱结构材料占比（土坯/泥砂浆）`weak_ratio_super` 是稳定的次重要特征。
- 模型间 argmax 一致性约 0.94，融合空间有限但稳定存在（约 +0.001~0.0015）。

## 3. 特征工程（fe_utils.py + exp_fe_f12.py）

- 清洗：`age` 截断（>995→中位数），`count_families`/`floors` 长尾截断。
- 组合类别：`found_roof_combo`、`floor_combo`、`struct_combo`、`super_bitmask`（11 位材料位掩码）。
- 聚类：`exact_dup_id / no_age_dup_id / no_age_fam_dup_id / geo3_struct_fl_id` + 簇计数。
- 层级 TE：geo3×{结构,floors,found_roof}、geo2×{super,struct} 等 6 组 key × {mean,p0,p1,p2} 
  + 相邻层差分 + m2/m8 平滑版本，共 ~40 个 TE 列；全部 inner 5 折无泄漏生成。
- SVD：对 geo3 结构 one-hot 矩阵做 TruncatedSVD 降维（10 维）。

## 4. 模型对比（同一 StratifiedKFold(5, shuffle, seed=42)，micro-F1）

| 模型 | R1 | R2 |
|---|---|---|
| LGB1（原生类别, leaves=255） | 0.75406 | — |
| LGB2（数值编码, leaves=159） | 0.75401 | — |
| LGB 序数回归 | 0.75399 | — |
| XGB hist d8 | 0.75457 | — |
| R1 四模型固定权重融合 | **0.75539** | — |
| LGB_Deep319（d14, leaves=319） | — | 0.75499 |
| XGB hist d9 | — | 0.75490 |
| CatBoost 对称树 d7 | — | 0.75405 |
| R1×0.45 + R2×0.55 融合 | — | 0.75589 |
| **跨鱼 hill-climb 融合（嵌套 CV）** | — | **0.75684** |

嵌套 CV 对照：LR stacking 0.75599、LGBM stacking 0.75654、hill-climb 0.75684（胜出）。
全模型池（26 个）hill-climb 复核 0.75683，与所选 9 模型池一致，未见过拟合性膨胀。

## 5. 错误分析（基于最终 OOF 混淆矩阵）

```
             pred1   pred2   pred3
true1        14143   10648     333
true2         5431  126477   16351
true3           554   30052   56612
```

- 类 1（轻度）F1=0.625 最弱：42% 的类 1 被误判为类 2 —— 类 1/2 边界模糊，是主要提升空间。
- 类 2/3 边界互混 ~46k 样本：与地理 TE 粒度、楼层/高度信息不足有关。
- 类 1 样本仅 9%，改类权重或阈值优化在 micro-F1 下收益甚微（曾试验，<±0.0005）。

## 6. 复现方式

```bash
cd /workspace
python3 train.py                 # R1: 4 模型 + 融合 (~19 min)
python3 train_r2_models.py       # R2: 3 新模型 5 折（或按折补跑 python3 train_r2_models.py 4）
python3 blend/blend.py           # 嵌套 CV 融合 + 生成最终提交（blend/out/）
cp blend/out/submission.csv submission.csv
cp blend/out/oof_predictions.csv oof_predictions.csv
python3 /seed/d1b10867-nepal-earthquake-damage-agent-task/check_submission.py
```

CV 口径：`StratifiedKFold(5, shuffle=True, random_state=42)`，micro-F1，全程未改动折划分。
`oof_predictions.csv` 为真实 5 折 OOF（底座模型 OOF 逐折预测 + 融合权重仅在其余 4 折上拟合）。
