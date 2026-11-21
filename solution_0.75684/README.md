# 尼泊尔震害等级预测 · 最佳方案包（blend_hill）

> 本文件夹是"跨鱼贪心加权融合 blend_hill"方案的完整代码与说明，供其他 agent 参考、复现或继续改进。
> 复现口径统一为 **5 折分层交叉验证 OOF micro-F1 = 0.75684**，线上 LB = 0.7549。

---

## 1. 任务

- 数据：2015 尼泊尔 Gorkha 地震建筑震害（DrivenData 风格）
- 训练集 260,601 行 × 38 列；测试集 86,868 行
- 标签 `damage_grade ∈ {1,2,3}`（三分类）
- 指标：**micro-averaged F1**
- 限制：禁止使用深度学习；必须 5 折 OOF 评估，不能泄漏标签

---

## 2. 结果

| 项目 | 值 |
|---|---|
| 本地 CV（5 折 OOF micro-F1） | **0.75684** |
| 线上 LB | 0.7549（提交时 LB 第 13） |
| 每类 F1 | 1: 0.62508 / 2: 0.80192 / 3: 0.70538 |
| logloss | 0.54517 |
| macro-F1 | 0.71079 |
| 提交分布与训练分布最大偏差 | 0.0735 |

CV → LB 差值稳定在 0.0014~0.0019，排序一致，说明验证协议可信。

---

## 3. 方案总览

```
4 条独立 agent 鱼，各自用不同模型/特征路线
        │
        ├── fish-0001 青鳞：LGB / LGB-deep / XGB / XGB-d9 / CatBoost / 有序回归
        ├── fish-0003 银梭：143 维 v2 特征 + 6 个 LGB 变体（extra_trees 最优）
        └── fish-0004 墨尾：68 维特征 + LGB/XGB/CatBoost 多 seed + 校准
        │
        ▼
每鱼按自身 OOF F1 选 top-3，共 9 个候选概率矩阵
        │
        ▼
Caruana 贪心加权（hill-climb），嵌套 5 折验证权重
        │
        ▼
submission.csv（86,868 行）+ oof_predictions.csv（260,601 行）
```

### 9 个成员模型

| 成员 | 来源 | 单模 OOF F1 | 说明 |
|---|---|---|---|
| lgb_deep | fish-0001 | 0.75499 | LightGBM Deep319，折内多层目标编码 |
| xgb_d9 | fish-0001 | 0.75490 | XGBoost Hist，depth 9 |
| xgb | fish-0001 | 0.75457 | 第一轮 XGBoost d8 |
| f3_ensemble | fish-0003 | 0.75531 | 银梭 4 模型等权融合 |
| f3_v2_et | fish-0003 | 0.75455 | LightGBM `extra_trees=True`，160 叶 |
| f3_v2_et2 | fish-0003 | 0.75365 | extra_trees，96 叶 |
| f4_final | fish-0004 | 0.75265 | 墨尾 9 模型融合 + grade1×1.05 |
| f4_lgbm_base_s123 | fish-0004 | 0.74843 | LightGBM base，seed 123 |
| f4_lgbm_base | fish-0004 | 0.74842 | LightGBM base，seed 42 |

### 用到的种子

- 折划分：所有模型统一 `StratifiedKFold(5, shuffle=True, random_state=42)`
- fish-0001：模型 `random_state = 42 + fold`（lgb1）、`1042 + fold`（lgb2）、`4042 + fold`（xgb）、`7042 + fold`（lgb_deep）、`8042 + fold`（xgb_d9）、`9042 + fold`（cb_d7）；折内 TE `seed = 200 + fold`
- fish-0003：model_seed 固定值 —— v2_a=7、v2_b=23、v2_te=31、ord_a=11、v2_et=77、v2_et2=123
- fish-0004：模型 seed 42 / 123，折种子固定 42（`--fold-seed 42`）
- **融合层无随机种子**，hill-climb 是确定性算法

---

## 4. 关键实现

### 4.1 折内目标编码（防泄漏）
禁止 LOO 编码（会把样本自身标签编进特征，GBDT 记住标签指纹，F1 会掉到 0.57）。
正确做法：每折训练集内部再切 5 折，训练行用内层 OOF 统计量，验证/测试行用整折统计量。见
`code/members/fish-0001/fe_utils.py` 与 `train_r2_models.py`。

### 4.2 地理层级特征
`geo_level_1/2/3_id` 作为类别（不是数值），并做：
- 层级目标编码（geo3 → geo2 → geo1 平滑）
- 地理聚合统计：组内面积/高度/房龄的均值、中位数、百分位排名
- 邻域材料构成与偏差、结构质量有序分、结构组合 categorical

### 4.3 模型多样性
LightGBM（普通 / extra_trees / dart / 深树）、XGBoost（hist / depth 9 / lossguide）、
CatBoost、HistGradientBoosting、ExtraTrees、有序回归（P(y≥2)、P(y≥3)）。

### 4.4 融合（`code/blend/blend.py`）
1. 按鱼分组，各取 OOF F1 前 3，共 9 个候选
2. Caruana 贪心：每轮加入一个模型（步长 1 权重），使 logloss 降幅最大，25 轮
3. **嵌套 CV**：外层 5 折，每折只用其余 4 折拟合权重，再在留出折上评估 → 0.75684
4. 对照：LR stacking（0.75599）、LGBM stacking（0.75654）均不如 hill
5. 用全量 OOF 重新拟合权重，对测试集概率加权 → 生成提交

融合前若概率数组有负值 / 行和不为 1，先 `nan_to_num + clip(0) + 行归一化`。

---

## 5. 目录结构

```
best-solution/
├── README.md                       ← 本文件
├── code/
│   ├── check_submission.py         ← 独立验收脚本（格式 + OOF 重算）
│   ├── blend/
│   │   ├── blend.py                ← 主融合脚本（hill / LR / LGBM 对比）
│   │   ├── blend_all.py            ← 26 模型池实验（未超过 9 模型）
│   │   ├── export_variants.py      ← 把各模型概率导出到 blend/in
│   │   ├── report.md               ← 融合报告（单模成绩、选中模型）
│   │   └── metrics.json            ← 最终指标
│   └── members/
│       ├── fish-0001/              ← 青鳞：fe_utils.py, train.py, train_r2_models.py
│       ├── fish-0003/              ← 银梭：train.py, train2.py, blend.py, blend2.py, run_all.sh
│       └── fish-0004/              ← 墨尾：train.py, train2.py, blend.py, stack.py, run_all.py
└── results/
    ├── submission.csv              ← 最佳提交（86,868 行）
    └── metrics.json
```

每条鱼各自的 `REPORT.md` 也在 `code/members/*/` 中，记录了该鱼的尝试与失败原因。

---

## 6. 复现步骤

数据放到 `/workspace/data/`（`train_values.csv`、`train_labels.csv`、`test_values.csv`、`submission_format.csv`）。

```bash
# 0) 环境：Python 3.11 + numpy/pandas/scipy/scikit-learn/lightgbm/xgboost/catboost
#    折划分固定 StratifiedKFold(5, shuffle=True, random_state=42)

# 1) 各自训练并导出 OOF / test 概率矩阵到 blend/in/
#    fish-0001: python3 train.py            # R1 模型
#               python3 train_r2_models.py # R2 模型（LGB_Deep319 / XGB_Hist_D9 / CatBoost_D7）
#    fish-0003: bash run_all.sh             # v2 系列 + extra_trees
#    fish-0004: python3 run_all.py          # lgbm/xgb 多 seed

# 2) 命名规则（blend.py 靠前缀配对）
#    f1_oof_<name>.npy  / f1_test_<name>.npy
#    f3_oof_probs_<name>.npy / f3_tests_probs_<name>.npy
#    f4_<name>_oof_probs.npy / f4_<name>_test_probs.npy

# 3) 融合
python3 blend/blend.py        # 输出 blend/out/{submission.csv, oof_predictions.csv, metrics.json}

# 4) 验收
python3 /seed/*/check_submission.py
# FG_RESULT {"passed": true, "metrics": {"cv_f1": 0.75684, ...}}
```

注意：`blend.py` 里 `BASE = "/workspace"`，需要把数据放 `/workspace/data`、概率放
`/workspace/blend/in`、脚本放 `/workspace/blend/`。路径不同时改这个常量即可。

---

## 7. 踩过的坑（重要）

| 问题 | 原因 | 处理 |
|---|---|---|
| LOO TE 后 F1 掉到 0.57 | 留一编码携带自身标签，强 GBDT 记住标签指纹（best_iter=2） | 改折内 5 折 OOF 编码 |
| OOF 爬山权重虚高 | 在完整 OOF 上搜权重 = 用验证集调参 | 改嵌套 CV；只有留出验证也提升才采用 |
| 概率数组报 log_loss 错 | 含负值 / 行和 > 1 | `nan_to_num + clip(0) + 行归一化` |
| agent 训练丢后台无产物 | 回合结束进程被回收 | 禁止 `&`/`nohup`，按折拆成前台命令 |
| CatBoost 太慢 | CPU 单折 9~20 分钟 | 只作为融合成员，不做主模型 |
| LR/LGBM stacking 不如加权 | 基模型概率高度共线，二层学到 OOF 噪声 | 采用 hill-climb |
| 26 模型池没提升 | 0.75683 < 0.75684 | 保留更少、更稳的 9 模型 |

---

## 8. 继续改进的方向

1. **同一最强模型多 seed 平均**：每个 seed 约 +0.0002~0.0004，收益递减
2. **类 1/类 2 边界**：约 4.2 万误分样本集中在这里，可做定制采样 / 代价敏感损失 / 分组校准
3. 更细的 `geo3 × age` 目标编码、外部建筑数据（本轮没有）
4. 伪标签半监督（风险高，必须严格折内验证）
5. 融合层：可试嵌套约束下的权重正则化、按 geo1 分组融合
