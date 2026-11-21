# 尼泊尔廓尔喀地震建筑受损等级预测 — 技术报告（第二轮）

**最终成绩：5 折 OOF micro-F1 = 0.75265**（StratifiedKFold, n_splits=5, shuffle=True, random_state=42）
第一轮 0.75150 → 第二轮 **0.75265（+0.00115）**。
提交文件 `submission.csv`（86,868 行，整数 1/2/3），OOF 文件 `oof_predictions.csv`（260,601 行）。
验收：`python3 /seed/*/check_submission.py` → `"passed": true`（cv_f1=0.75265 实算一致）。
第一轮最佳产物已备份在 `best/`。

## 1. 思路

- 目标为有序三分类（1 轻 / 2 中 / 3 重），评估为 micro-F1（等价于 accuracy）。
- 主力模型 LightGBM 多分类（softmax）+ XGBoost 多样性成员，不用深度学习。
- 第二轮主线：**修复目标编码的泄漏式过拟合 → 交互特征 → 多模型多 seed 概率融合 +
  stacking 对比 + 类别阈值校准**。所有成员共享同一 5 折划分（random_state=42），OOF 可加。

## 2. 第二轮关键发现

1. **LOO 目标编码会被强 GBDT 当作"标签指纹"记忆**：对低基数列（foundation/roof，仅 5 类），
   LOO 编码 ≈ 自身标签的线性函数，训练 logloss 60 轮掉到 0.027、验证 logloss 飙升，
   best_iter=2、F1 崩到 0.569。高基数 geo 列的 LOO 同样可被 (编码值, 频次) 组合反推标签。
   **修复：所有 TE 列改为折内 5 折 out-of-fold 编码**（训练行的编码来自没见过它标签的内层折），
   早停恢复正常（~200–800 轮），TE 模型回到 0.747+。
2. **TE 模型单模仍略弱于无 TE 模型**（0.747–0.748 vs 0.7484），但误差模式不同，
   融合贡献稳定；降低 TE 学习率（0.02）可再涨 0.0005。
3. **交互特征有效**：6 组分类×分类组合键（foundation×roof 等）+ 面积/高度/房龄比值特征，
   无 TE 配置 0.74800，与 base 持平但相关性更低，是融合的第二主力。
4. **stacking 元学习器没有跑赢加权融合**：嵌套 5 折 CV 下 LR 元学习器 0.7518、
   小 LGBM 元学习器 0.7524，均低于融合 0.7526——基模型概率已高度共线，元学习器收益有限。
5. **类别乘子校准小幅有效**：grade1 概率 ×1.05 使 OOF +0.00004，grade1 召回 0.542→0.557。
6. CatBoost 依旧不可用：单折 1500 轮需 ~9 分钟且 fold0 仅 0.7336，放弃。

## 3. 特征工程

- 基础（第一轮，55 维）：8 个混淆分类列 codes；geo 三级 id + 组合键频次编码；
  结构/用途计数；面积×高度、每层面积/高度、体积代理、家庭密度、房龄分箱、泥砂浆石×房龄等。
- 第二轮新增（`train2.py`，68 维）：
  - 6 组分类交互键：foundation×roof、foundation×ground_floor、roof×other_floor、
    foundation×plan、land_surface×foundation、position×plan；
  - `area_div_height`、`families_per_floor`、`age_x_area`、`age_x_n_super`、
    `height_x_floors`、`stone_mud_flag`（泥砂浆石且无水泥砂浆石）、`rc_any`。
- TE（lgbm_v2 / xgb_v2 系列）：geo1/2/3、geo_1_2、geo_2_3、geo_1_2_3、foundation、roof
  共 8 键 × （均值 + P(grade=3)）= 16 列；平滑 20（s100 变体 100）；
  **训练行折内 OOF 编码，验证/测试行全折统计**，先验兜底，无标签泄漏。

## 4. 模型对比（同一 5 折划分，OOF micro-F1）

| 模型 | 配置 | CV F1 |
|---|---|---|
| lgbm_base (s42) | 63 leaves, lr .08, 无 TE | 0.74842 |
| lgbm_base_s123 | 同上，seed 123 | 0.74843 |
| lgbm_full | 127 leaves, lr .05, LOO TE（第一轮） | 0.74293 |
| lgbm_v2 | 127 leaves, lr .04, OOF TE + 交互 | 0.74728 |
| xgb_v2 | hist, depth 8, lr .05, OOF TE + 交互 | 0.74690 |
| lgbm_inter | v2 参数, 交互, 无 TE | 0.74800 |
| lgbm_v2s100 | v2 + TE 平滑 100 | 0.74710 |
| lgbm_inter_s123 | inter, seed 123 | 0.74834 |
| lgbm_v2lr02 | v2, lr .02 | 0.74780 |
| LR 元学习器（嵌套 CV） | 9 模型概率, C=1 | 0.75184 |
| LGBM 元学习器（嵌套 CV） | 9 模型概率, 15 leaves | 0.75236 |
| 7 模型融合（第一轮成员+inter+xgb） | 权重网格搜索 | 0.75261 |
| **9 模型融合 + grade1×1.05 校准** | 粗网格+坐标上升 | **0.75265** |

最终权重：base42 .125 / base123 .125 / full .20 / v2 .075 / inter .15 /
v2s100 .125 / inter_s123 .20（xgb_v2 与 v2lr02 权重 0，保留作对比记录）。

失败尝试（第二轮）：
- LOO TE 直接训练 → best_iter=2、F1 0.569（标签指纹记忆），改 OOF 编码修复；
- 仅对低基数列改 OOF、geo 保留 LOO → 仍 best_iter≈19、F1 0.663，全部改 OOF 才正常；
- TE 平滑 100 无提升（0.74710）；CatBoost 慢且弱（fold0 0.7336 / 9 分钟）弃用；
- LR / LGBM stacking 元学习器均不敌加权融合；阈值校准收益极小但为正，保留。

## 5. 交叉验证口径与自证

- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`，按 damage_grade 分层，两轮一致。
- TE 只在训练折内拟合（内层再 5 折 OOF），验证折标签不参与任何特征统计；
  频次编码只用特征分布。
- 元学习器用**嵌套 5 折**评估（内层折训练元模型），避免"OOF 上训 OOF 上评"的乐观偏差。
- 融合权重在 OOF 上搜索（粗网格 + 坐标上升，约 2000 次评估 / 26 万样本），
  存在轻微选择偏差；单模型 0.7484 可视为无偏下界，融合增益 +0.004 远超噪声。
- `cv_f1` 由独立验收脚本从 `oof_predictions.csv` 实算复核：0.75265，与自报一致。

## 6. 错误分析（基于最终 OOF，详见 artifacts/error_analysis.md）

混淆矩阵（行=真实，列=预测）：

|  | 1 | 2 | 3 |
|---|---|---|---|
| **1** | 13984 | 10797 | 343 |
| **2** | 5628 | 126211 | 16420 |
| **3** | 573 | 30698 | 55947 |

- 各类 F1：grade1=0.617（↑0.007），grade2=0.799，grade3=0.700。
  grade1 召回 0.542→0.557（校准 + 融合共同作用），仍是最大短板：
  43% 的 grade1 被判成 2，轻/中损坏边界本质模糊。
- 跨两级错误（1↔3）<0.4%，有序结构保持良好。
- 地基 u 类准确率最低（0.7245）；重灾区 geo1=27/8 内部异质性大；单层老旧建筑仍最难。
- 提交分布与训练分布最大偏差 0.0757（grade2 略多预测），argmax 决策的正常偏移。

## 7. 复现

```bash
python3 run_all.py        # 前台阻塞，约 25 分钟：9 次训练 → 融合+校准 → 错误分析 → 验收
python3 /seed/*/check_submission.py   # 独立验收，输出 "passed": true
```

产物：`submission.csv`、`oof_predictions.csv`、`.fishgroup/metrics.json`、
`artifacts/`（9 组模型、OOF/测试概率、meta、错误分析）、`logs/`（全部训练与融合日志）、
`best/`（第一轮最佳备份）。