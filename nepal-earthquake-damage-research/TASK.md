# 任务：地震建筑受损等级预测（独立研究）

## 目标

基于建筑物的位置与结构特征，预测 2015 年尼泊尔廓尔喀（Gorkha）地震中每栋建筑的受损等级。
请**完全独立地**探索数据、设计特征、构建并评估模型，不要参考任何现成的该比赛解法、kernel 或 baseline 代码。

## 数据（位于 `data/`）

| 文件 | 说明 |
|---|---|
| `train_values.csv` | 训练集特征，260,601 栋建筑 × 38 个特征（+building_id） |
| `train_labels.csv` | 训练集标签 `damage_grade` |
| `test_values.csv` | 测试集特征，86,868 栋建筑（无标签） |
| `submission_format.csv` | 提交模板：building_id + damage_grade 两列 |

## 预测目标

`damage_grade` 为有序三分类变量：
- `1` = 轻度损坏
- `2` = 中度损坏
- `3` = 几乎完全损毁

## 评估指标

**Micro-averaged F1**，本地计算方式：

```python
from sklearn.metrics import f1_score
f1_score(y_true, y_pred, average='micro')
```

## 特征说明

- `geo_level_1_id`（0–30）、`geo_level_2_id`（0–1427）、`geo_level_3_id`（0–12567）：地理位置，由粗到细
- `count_floors_pre_eq`：震前楼层数；`age`：房龄（年）
- `area_percentage` / `height_percentage`：归一化占地面积 / 高度
- `count_families`：居住家庭数
- 分类特征（已用随机字母混淆，**不同列中相同字母不代表同一含义**）：
  `land_surface_condition`, `foundation_type`, `roof_type`, `ground_floor_type`,
  `other_floor_type`, `position`, `plan_configuration`, `legal_ownership_status`
- 11 个上部结构材料的 0/1 标记（`has_superstructure_*`）：土坯泥、泥砂浆-石、石、水泥砂浆-石、泥砂浆-砖、水泥砂浆-砖、木材、竹、非工程 RC、工程 RC、其他
- 9 个建筑二次用途的 0/1 标记（`has_secondary_use*`）：农业、酒店、出租、机构、学校、工业、卫生站、政府办公室、警察局、其他

## 交付要求

1. 一套可复现的代码（数据加载 → EDA → 特征工程 → 建模 → 交叉验证 → 生成提交文件）
2. 交叉验证方法需自证合理，并报告本地 CV 分数
3. 最终产出符合 `submission_format.csv` 格式的提交文件（damage_grade 必须为整数 1/2/3）
4. 一份简短技术报告：思路、关键发现、特征工程、模型对比、错误分析

## 约束

- 允许使用 LightGBM / XGBoost / CatBoost、sklearn 等常规机器学习库
- **不使用深度学习模型**（课程要求）
- 允许使用常规 Python 数据科学库（pandas、numpy、scipy、sklearn 等）

## 交付位置（均在本工作目录内）

| 文件 | 说明 |
|---|---|
| `submission.csv` | 必须：`building_id,damage_grade`，86868 行，整数 1/2/3 |
| `oof_predictions.csv` | 建议：`building_id,damage_grade`，覆盖全部训练样本，用于复核 CV 分数 |
| 训练/特征/建模代码 | 根目录，需可复现 |
| 技术报告 | 根目录，Markdown |

自检（根目录执行）：

```bash
python check_submission.py
```

最后一行输出 `FG_RESULT {...}`；`passed=true` 且 `metrics.cv_f1` 为你的 OOF micro-F1。
