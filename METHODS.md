# 方法探索记录（供 methods.html 扩展使用）

> 项目：DrivenData #57 Richter's Predictor（尼泊尔 2015 地震建筑震害等级预测）
> 指标：micro-F1（三分类，等价于准确率）
> 数据：训练 260,601 行、测试 86,868 行
> 约束：不使用深度学习
> 更新：2026-11-19

本文档汇总四条鱼（独立 Docker 探索）与主 agent（调度、融合、验收）尝试过的全部方法与实现位置。
本地源码已拉取到 `myWork/source/fish-000X/`，融合脚本在 `myWork/final/blend.py`，提交文件在 `myWork/summit/`。

---

## 1. 验证协议（所有方法共用）

| 项目 | 约定 |
|---|---|
| 主 CV | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` |
| 指标 | 折外（OOF）micro-F1；同时记录 logloss、macro-F1、各类 F1、label_dist_gap |
| 数据一致性 | 四条鱼 `train_values.csv` / `test_values.csv` 的 md5 完全一致，行序一致 |
| 防泄漏 | 目标编码必须在训练折内拟合；训练行使用内层 OOF 编码 |
| 独立验收 | 只读脚本 `/seed/*/check_submission.py` 重算 OOF F1，并校验 86,868 行、id 顺序、整数类型 |
| 融合评估 | 嵌套 CV：外层 5 折，权重/元模型只在训练折拟合，留出折打分 |

---

## 2. 方法索引总表

| # | 方法 | 原理 | 主要实现位置 | 代表分数 |
|---|---|---|---|---|
| 1 | 原始特征 GBDT 基线 | 直接把 38~39 列喂给 LightGBM，`geo_level_*` 作类别 | fish-0002 `train.py` | 0.7472~0.7502 |
| 2 | 地理目标编码（折内 OOF TE） | 用 geo 层级下类别占比作特征；折内拟合避免泄漏 | fish-0001 `fe_utils.compute_hierarchical_te_pair` | 0.7524~0.7546 |
| 3 | 频次/计数编码 | 统计 geo 组合出现次数，反映区域建筑密度，无泄漏 | fish-0003 `train2.py` | — |
| 4 | 地理聚合统计 | geo1/2/3 分组下面积、楼层、房龄等均值/分位数；把 ID 变成风险量 | fish-0001 `fe_utils.build_base_features` | +0.003 |
| 5 | 结构材料组合 | 15 个 `has_superstructure_*` 求和、位掩码、脆弱度加权；superstructure×foundation 组合键 | fish-0001 `fe_utils`、fish-0004 `train.py` | — |
| 6 | 数值变换与交互 | `area/height`、`floors×height`、房龄分箱、`age==995` 未知标记、log 变换 | 全部 | — |
| 7 | geo3 内百分位 / 邻域统计 | 每条样本在其 geo3 内的截面排名；同 geo3 邻域材料构成与偏差 | fish-0003 `train2.py`（143 列） | 0.7535 |
| 8 | SVD 降维 | 对高基数地理×结构组合做截断 SVD，压缩为稠密向量 | fish-0001 `exp_fe_f12.py` | — |
| 9 | LightGBM 多分类 | GBDT，叶子级 softmax 损失；原生类别特征 | 全部 | 0.7484~0.7549 |
| 10 | XGBoost `hist` | 直方图分裂 + 正则化，提供不同归纳偏置；depth 7~9 | fish-0001/0002/0004 | 0.7469~0.7549 |
| 11 | CatBoost | 对称树 + 有序提升，内置类别编码；CPU 训练极慢 | fish-0001/0004 | 0.7541 |
| 12 | ExtraTrees 变体（LGBM `extra_trees=True`） | 随机化分裂阈值，方差更低，单模最优 | fish-0003 `train2.py` | **0.75455** |
| 13 | 有序回归（ordinal） | 拆成 `P(y≥2)`、`P(y≥3)` 两个二分类，利用等级有序性 | fish-0001 `train.py`、fish-0003 | 0.7524~0.7540 |
| 14 | 多 seed bagging | 同结构不同 seed 多次训练平均，降低方差 | fish-0003/0004 | 0.7471~0.7483 |
| 15 | 样本加权 / 类别 log 概率偏移 | 少数类加权，或对输出概率乘类别系数再 argmax | fish-0002、fish-0004 | +0.0001~0.0002 |
| 16 | Soft voting（等权平均） | 多模型概率平均后 argmax | 三条鱼 | 0.7515~0.7554 |
| 17 | 贪心加权（Caruana hill-climb） | 每轮加入使 logloss 降幅最大的模型，权重步长 1，最后归一化 | `final/blend.py` | **0.75684** |
| 18 | LogisticRegression stacking | 各模型 OOF 概率作元特征训练多项 LR | `final/blend.py` | 0.75599 |
| 19 | LightGBM stacking | 浅层 GBDT 学习模型间的非线性组合 | `final/blend.py` | 0.75654 |
| 20 | 嵌套 CV 融合评估 | 权重/元模型只在训练折拟合，留出折打分，消除乐观偏差 | `final/blend.py` | — |
| 21 | 概率数组清洗 | 对上游未归一化的融合产物做 `clip(≥0)` + 按行归一化 | `final/blend.py` `sanitize()` | — |
| 22 | 提交格式重排与校验 | 按 `submission_format.csv` 重排 id、强制 int64、断言全部规则 | `source/fish-0001/blend/export_variants.py` | — |

---

## 3. 关键实现细节

### 3.1 折内目标编码（防泄漏）

```python
# 每折训练集内部再做 5 折，训练行用内层 OOF 编码，验证行用全训练折统计
def compute_hierarchical_te_pair(tr_df, va_df, y_tr, cols, inner_splits=5, seed=42):
    ...
```

- 错误做法：LOO（留一）编码会把自身标签带入 → 强 GBDT 直接记忆标签指纹
- 实测后果：墨尾使用 LOO TE 时 `best_iter=2`、F1 仅 0.569
- 修复后：改为折内 5 折 OOF 编码，恢复 0.747+ 水平

### 3.2 地理层级特征

- `geo_level_1/2/3_id` 作 **categorical** 而非数值（无序 ID 的伪顺序会误导分裂）
- 层级聚合：`geo3` 内面积/楼层均值、标准差、分位数；`geo3` 内百分位排名
- 邻域偏差：`样本面积 - 所在 geo3 均值`，捕捉"区域内异常建筑"

### 3.3 ExtraTrees 变体（银梭的单模最优）

```python
params = dict(objective="multiclass", num_class=3, num_leaves=160,
              extra_trees=True, feature_fraction=0.85, bagging_fraction=0.85,
              learning_rate=0.045, min_data_in_leaf=40)
```

随机化分裂点降低方差，比同参数标准 GBDT 高约 +0.001。

### 3.4 有序回归

```python
y_ge2 = (y >= 2).astype(int)   # 是否至少中度损伤
y_ge3 = (y == 3).astype(int)   # 是否完全倒塌
# P(y=1)=1-P(y>=2), P(y=2)=P(y>=2)-P(y>=3), P(y=3)=P(y>=3)
```

理论上利于少数类，但实测单模 0.7524~0.7540，未超过多分类；作为融合多样性成员仍有效。

### 3.5 贪心加权融合（最终方案）

```python
def hill_weights(oof, y, iters=25):
    w = np.zeros(m); best = np.full((len(y), 3), 1/3)
    for _ in range(iters):
        # 试加入每个模型，选 logloss 降幅最大者
        ...
        w[idx] += 1.0
        best = (oof * w[:, None, None]).sum(0) / w.sum()
    return w / w.sum()
```

- 候选池：每鱼按 OOF micro-F1 取 top-3，共 9 个
- 嵌套 CV 结果：**0.75684**，最终权重为 6 个模型各 1/6
- 选中的 6 个模型：`lgb_deep`、`xgb_d9`、`xgb`（青鳞）、`f3_ensemble`、`f3_v2_et`（银梭）、`f4_final`（墨尾）

### 3.6 融合前清洗

上游鱼自带的融合数组有 3 个不合格：

| 文件 | 问题 | 处理 |
|---|---|---|
| `f3_oof_probs_ensemble.npy` | 最小 -0.054 | clip + 行归一化 |
| `f3_oof_probs_ord_a.npy` | 最小 -0.392（有序差分产生负值） | clip + 行归一化 |
| `f4_final_oof_probs.npy` | 行和最大 1.049 | clip + 行归一化 |

清洗后三者 OOF 分数分别为 0.75531 / 0.75243 / 0.75265，与各鱼上报一致。

---

## 4. 四条鱼的技术路线

### fish-0001 青鳞（gemini-4-argon → zai-coding-plan/glm-5.3）

| 轮次 | 模型 | 单模 CV |
|---|---|---|
| R1 | LGB1 / LGB2 | 0.75406 / 0.75401 |
| R1 | LGB_Deep | 0.75499 |
| R1 | LGB Ordinal | 0.75399 |
| R1 | XGB / XGB_d9 | 0.75457 / 0.75490 |
| R1 | CatBoost_d7 | 0.75405 |
| R1 融合 | soft voting | 0.75539 |
| R2 | LGB_Deep319 / XGB_Hist_D9 / CatBoost_D7 | 0.75499 / 0.75490 / 0.75405 |
| R2 | 自有融合 R1×0.45 + R2×0.55 | 0.75589 |
| 最终 | 跨鱼 hill 融合 | **0.75684** |

特征：`fe_utils.build_base_features`（结构求和/位掩码/脆弱度）+ `exp_fe_f12`（增强上下文 + SVD + 多级 TE）。
代码：`source/fish-0001/{fe_utils.py, exp_fe_f12.py, train.py, train_r2_models.py}`。

### fish-0002 赤鳍（opencode-go/hy4-flash-free）

| 阶段 | 模型 | CV |
|---|---|---|
| R1 | LGBM + LOO TE | 0.75105 |
| R2 | lgbm_allfull（20 列 TE，mean/P1/P2/P3） | 0.75162 |
| R2 | xgb_g7 | 0.75002 |
| R2 融合 | 等权 + 类偏移 [0, 0.04, 0.03] | **0.75205** |

代码：`source/fish-0002/{train.py, models_v2.py, blend.py, optimize_blend.py}`。
未保存概率矩阵 → 未参与跨鱼软融合。

### fish-0003 银梭（qodercli / DeepSeek-Flash）

| 模型 | 配置 | CV |
|---|---|---|
| v2_a | multiclass，160 叶 | 0.75353 |
| v2_b | multiclass，64 叶 | 0.75256 |
| v2_te | 折内 geo TE | 0.75352 |
| ord_a | 有序二分类 | 0.75243 |
| **v2_et** | extra_trees，160 叶 | **0.75455** |
| v2_et2 | extra_trees，96 叶 | 0.75365 |
| 等权融合 | v2_et + v2_et2 + v2_te + ord_a | **0.75531** |

特征：143 列（geo 离散度/中位数/百分位、邻域材料构成、结构质量有序分、4 组组合 categorical）。
代码：`source/fish-0003/{train2.py, blend.py, blend2.py}`。

### fish-0004 墨尾（qodercli / qwen4-max）

| 模型 | 说明 | CV |
|---|---|---|
| lgbm_base / inter / v2 | 68 维特征，TE 变体 | 0.7469~0.7484 |
| 9 模型融合 | 7 个非零权重 + grade1 ×1.05 | **0.75265** |

关键贡献：定位 LOO TE 泄漏并修复；`stack.py` 对比加权融合与两层元学习器。
代码：`source/fish-0004/{train2.py, stack.py, blend.py, analyze.py}`。

---

## 5. 主 agent 的工作

| 环节 | 内容 |
|---|---|
| 环境 | 自建 `fishgroup/ds26:1.0` 镜像（opencode v2.3.2 + qodercli + Python 数据栈）；4 个独立容器与 git 工作区 |
| 调度 | worker 轮询 inbox，任务写 running，结果写 outbox；`collect` 导入 state |
| 契约 | 统一交付：`submission.csv`、`oof_predictions.csv`、可复现代码、`REPORT.md`、`metrics.json` |
| 验收 | 只读脚本重算分数 + 格式校验，不采信自报 |
| 融合 | 汇集 26 个模型概率，9 候选，hill / LR / LGBM 三种融合 |
| 打包 | 按模板重排 id、7 个版本逐一通过格式断言 |

融合脚本：`final/blend.py`；报告：`final/blend_report.md`；提交：`summit/*.csv`。

---

## 6. 失败与踩坑

| 问题 | 原因 | 处理 |
|---|---|---|
| LOO TE 后 F1 掉到 0.57 | 留一编码携带自身标签，GBDT 记住标签指纹 | 改折内 OOF 编码 |
| agent 提前结束、无提交 | 训练丢后台，回合结束后进程被回收 | 强制前台执行，长任务按折拆分 |
| 任务秒失败 ENOENT | 重置工作区删掉 `.fishgroup`，worker 写 PROMPT.md 失败 | 补建目录重发 |
| gemini 中断 | OpenCode Go 5 小时额度耗尽 | 切换 `zai-coding-plan/glm-5.3` |
| OOF 爬山权重虚高 | 在完整 OOF 上搜权重 = 用验证集调参 | 改嵌套 CV；银梭留出验证后主动放弃爬山 |
| CatBoost 太慢 | CPU 单折 9~20 分钟 | 仅作青鳞融合成员 |
| 全 26 模型池融合无提升 | 0.75683 < 0.75684 | 保留 9 模型方案 |
| LGBM/LR stacking 不如加权 | 基模型概率高度共线，二层易学噪声 | 采用 hill-climb |
| 青鳞 R3 训练超时 | lgb_dart 单折约 8.5 分钟，5 折 + 融合超 2.5 小时上限 | 未完成融合，保留原最佳；下轮按折拆分并先导出概率 |
| 银梭 / 墨尾 R3 中断 | qoder 侧网络超时（8.222.84.63:443、api.z.ai EAI_AGAIN） | 成绩不变，网络恢复后重发 |

---

## 7. 结果与提交

| 版本 | 本地 CV | 线上 LB | 状态 |
|---|---|---|---|
| core6 + 赤鳍R7 | 0.75723 | **0.7561** | 已上传，线上最佳 |
| core6 · 三折种子 bagging | 0.75723 | 0.7557 | 已上传，低于 core6r7 |
| blend_equal6（core6 等权） | 0.75712 | 0.7560 | 已上传，LB #3 |
| blend_hill7（7 成员加权） | 0.75725 | 0.7554 | 已上传，低于 core6 |
| blend_hill | 0.75684 | 0.7549 | 已上传，LB #13 |
| blend_lgbm_stack | 0.75654 | — | 未上传 |
| blend_lr_stack | 0.75599 | — | 未上传 |
| fish_gemini | 0.75539 | 0.7540 | 已上传 |
| fish_deepseek | 0.75531 | 0.7534 | 已上传 |
| fish_qwen4max | 0.75265 | — | 未上传 |
| fish_hy4flash | 0.75205 | — | 未上传 |

CV→LB 差值 0.0011~0.0019；四次提交的 LB 排序与 CV 排序一致，说明验证协议可信。
线上限额实际为每天 3 次（页面显示 "X of 3 submissions left today"）。

### 7.1 中间版本成绩（已记录在看板 `state.json → versions`）

| 方案 | 执行者 | 本地 CV | 说明 |
|---|---|---|---|
| 青鳞 26 模型池拼合（blend_all） | 青鳞 GLM-5.3 | 0.75683 | 未超过 9 模型方案 |
| 青鳞 R1+R2 自有融合 | 青鳞 GLM-5.3 | 0.75589 | 单鱼内部最优融合 |
| 青鳞 R2 LGB_Deep319 | 青鳞 GLM-5.3 | 0.75499 | R2 单模 |
| 青鳞 R2 XGB_Hist_D9 | 青鳞 GLM-5.3 | 0.75490 | R2 单模 |
| 青鳞 R2 CatBoost_D7 | 青鳞 GLM-5.3 | 0.75405 | R2 单模 |
| 银梭 单模最佳 v2_et | 银梭 DeepSeek | 0.75455 | extra_trees |
| 银梭 R1 最佳 | 银梭 DeepSeek | 0.75334 | 已被 R2 超过 |
| 赤鳍 lgbm_allfull | 赤鳍 hy4 | 0.75162 | 20 列组合 TE |
| 赤鳍 xgb_g7 | 赤鳍 hy4 | 0.75002 | 单模 |
| 墨尾 单模最佳 | 墨尾 qwen4 | 0.74843 | lgbm_base 系 |

### 7.2 第三轮（R3，11-19 傍晚）

| 鱼 | 本轮做法 | 结果 |
|---|---|---|
| 赤鳍 | 新增 `lgbm_extra`（extra_trees + 20 列 mean/P1/P2/P3 TE），与 lgbm_v2 / lgbm_allfull / xgb_g7 等权 | **0.75205 → 0.75237（+0.00032）**，并导出概率矩阵 |
| 青鳞 | `r3_train_new.py`：lgb_et_a / lgb_et_b / histgb / etskl / lgb_dart；单折 F1 0.752~0.7553 | 跑到 fold 2 被 2.5h 超时中断，未做最终融合，CV 维持 0.75684 |
| 银梭 | `train3.py` v3 特征 + extra_trees + geo TE | 网络中断，CV 维持 0.75531 |
| 墨尾 | 继续 9 模型融合方向 | qoder 连接超时，CV 维持 0.75265 |

R3 的教训：长折训练必须逐折拆命令；先落盘概率矩阵再做融合探索。

### 7.3 第四轮（R4，11-19 深夜）与跨鱼再融合

| 鱼 | 本轮做法 | 结果 |
|---|---|---|
| 银梭 | 补全 R3 的 v3 实验（v3 特征 = v2 + geo3 建造工艺画像/质量聚合/百分位/组合计数 + 折内 geo TE），9 个 v3 LGB extra_trees 等权 | **0.75531 → 0.75669（+0.00138）**，单模最佳 `v3et_tegeo_ff75_82` = 0.75593 |
| 墨尾 | v3 特征上扩到 XGB depth 7/9/10 多 seed + LGB 跨算法池，固定权重 `core_xgb3_r2x2` | **0.75265 → 0.75549（+0.00284）** |
| 青鳞 | 补跑 R3 的 dart 断点续训（300 轮×3 阶段），拼装 5 个新模型并入 hill 池对照 | 新模型 0.748~0.7547，加入后 nested F1 反而下降，保留 0.75684 |
| 赤鳍 | 新增 CatBoost（原生类别 + 折内 TE）+ lgbm_extra 第二 seed | 0.75237 → **0.75253** |

主控跨鱼再融合（`r5/blend_r5.py`，同样是 5 折嵌套）：

| 候选池 | nested F1 | 等权 F1 |
|---|---|---|
| 4 鱼最终融合 | 0.75683 | 0.75680 |
| 全部 9 个候选 | 0.75702 | 0.75694 |
| core6（f1 hill9 + f3 final9 + f3 ff75_82 + f4 blend4 + f4 xgb + f2 final4） | 0.75702 | **0.75712** |

最终采用 **core6 等权平均**（无拟合参数，OOF 即无偏估计）：CV **0.75712**，logloss 0.54467，
验收 `passed: true`，分布偏差 0.0727。提交文件 `summit/blend_equal6_0.75712.csv`。

**线上结果：0.7560，LB 第 3 名**（CV→LB 差值 0.0011，是目前最小的一次，说明融合后的概率更稳）。

融合层饱和验证（`r5/blend_r5b.py`）：对 5 个未入选候选（银梭 lr03/l128、墨尾 xgb2/xgb3/c3big）
做"逐折增量"测试，加入后只有 1~2/5 折提升，全部拒绝；权重微调（赤鳍×0.5、青鳞×1.5、银梭×1.5）
CV 变化 ≤0.00001，属噪声。结论：**core6 等权已是当前池的最优组合，增益只能来自新的单鱼模型**。

### 7.4 第五、六轮（11-20）与 hill7

| 鱼 | 本轮做法 | 结果 |
|---|---|---|
| 青鳞 R5 | LGB_Deep319 / XGB_Hist_D9 各 3 seed bag | 单模 +0.0004~0.0006，但与 baseline 高度冗余，融合无增益 |
| 青鳞 R6 | **类 1 定向**：样本权重 1.5/2.0/3.0、1 vs {2,3} 两阶段、p1×k 嵌套校准 | **0.75684 → 0.75710（首次突破平台期）** |
| 银梭 R5 | v4 邻域特征（geo3 KNN/密度/材料一致性/geo×年代） | 无提升（geo3 组内仅约 28 样本） |
| 银梭 R6 | 模型族多样性（dart/goss/linear_tree/max_bin/min_data 变体） | 无提升，维持 0.75669 |
| 墨尾 R5 | v3 上 CatBoost + XGB depth9 三 seed | 无提升，维持 0.75549 |
| 赤鳍 R5 | CatBoost 两新 seed + lgbm_extra 第三 seed | 无提升，维持 0.75253 |

主控用青鳞新概率矩阵重做融合（`r5/blend_r7.py`）：

| 方案 | CV | logloss |
|---|---|---|
| core6（f1 用旧 hill9） | 0.75712 | 0.54467 |
| core6（f1 换新 w20） | 0.75709 | 0.54462 |
| core6（两个 f1 各半） | 0.75718 | 0.54464 |
| **hill7（嵌套 CV）** | **0.75725** | **0.54401** |

hill7 权重：青鳞 w20 = 1/3，青鳞 hill9 = 1/6，银梭 final9 = 1/6，银梭 ff75_82 = 1/6，墨尾 xgb = 1/6；
墨尾 blend4、赤鳍 final4 被剔除。验收 `passed: true`，分布偏差 0.0717。
提交文件 `summit/blend_hill7_0.75725.csv`。

**线上结果：0.7554，低于 core6 的 0.7560。** 教训：CV 高 0.00013 但线上反向，
说明 7 成员权重拟合在真实测试集上并不稳定；**固定等权（core6）仍是线上最优，后续候选先看 LB**。
融合层再校准（p1×k / p2×k，嵌套）CV 最高 0.75729，k≈0.99，属噪声，不采用。

### 7.5 第八轮：折安全 KNN 邻域标签特征（四鱼同时验证，全部无效）

四条鱼各自独立实现"同 geo2/geo3 内、结构特征空间 KNN 的邻域类别分布"特征
（训练折内层 OOF、验证/测试用整折标签，严格防泄漏），并分别与自有模型/融合池对照：

| 鱼 | 做法 | 结果 |
|---|---|---|
| 青鳞 | d=51 距离空间，geo2 内 k=5/20/60 + geo3 内 KNN 标签分布 | 新特征加入后无 ≥0.0005 提升，保留 0.75710 |
| 赤鳍 | geo3 内 K=10/30，均值/p1/p2/p3/距离加权/有效邻居数；另试阈值/有序规则 | 保持 0.75289 |
| 银梭 | geo3 内 KNN 标签特征、伪标签、单调约束有序模型 | 保持 0.75669 |
| 墨尾 | 67 维结构空间 geo2 内最近 60 邻域标签特征 | 保持 0.75549 |

结论：**邻域标签特征本身有信号，但与已有 geo 目标编码高度冗余**；在 5 折 micro-F1 上不足以突破。
这也意味着当前特征体系（原始 + 地理层级 TE + 结构组合 + 邻域统计）已接近该数据的信息上限。

### 7.6 第九轮：折种子 bagging（P0）

每个成员原来只在 `random_state=42` 一个折划分上训练（测试预测只用了 80% 数据、单一划分）。
第九轮让四鱼对 fold seed = 42 / 7 / 2024 各训一遍，产出 `p0_seed{s}_*.npy` 三套测试概率，
主控合成时对三个折划分的 core6 测试概率取平均（OOF 仍用 42 口径，CV 保持 0.75723）。

| 鱼 | 产出 |
|---|---|
| 青鳞 | `p0_seed{s}_final`（自包含融合） |
| 银梭 | `p0_seed{s}_final9` + `p0_seed{s}_ff75` |
| 墨尾 | `p0_seed{s}_blend4` + `p0_seed{s}_xgb` |
| 赤鳍 | `p0_seed{s}_final4` |

结果：`summit/blend_seedbag_0.75723.csv`，OOF 复核 0.75723（passed），分布偏差 0.0741；
三个折划分下青鳞成员 OOF 分别 0.75503 / 0.75469 / 0.75488（波动 ±0.0002，说明单折划分确实有噪声）。
这是纯方差削减，不涉及调参，预期线上小幅正收益。

### 7.7 第十轮：针对错误结构的四类专项（全部未达门槛）

基于 OOF 错误分析（2↔3 占 73.2%、类 3 召回 0.651、六个 geo1 错误率 28~30%、age=0/单层子群偏高）：

| 鱼 | 专项 | 结果 |
|---|---|---|
| 青鳞 | 2 vs 3 专门分类器（235,477 行 ≥2 子集，3 模型 × 5 折）+ 重标定 | 重标定后 0.75629，低于 0.75710；并入 core6 后 0.75711 |
| 银梭 | 类 3 权重 1.5 / 2.0 / 2.5 + 结构交互特征 | 加权后 0.74933（-0.0066），交互特征 0.75517，均无效 |
| 墨尾 | 6 个高错误 geo1 的区域模型 / 校准 / 仲裁器 | 最好 nested +0.00005，未达 0.0005 |
| 赤鳍 | age=0、单层建筑子群专家 | 子群模型 0.74910，合并版 0.75391，均无效 |

主控把它们作为第 7 个等权成员并入 core6 逐一测试（固定等权，不拟合权重）：

| 候选 | 单模 CV | core6+候选 |
|---|---|---|
| 青鳞 2v3 重标定 | 0.75629 | 0.75711 |
| 赤鳍 子群合并 | 0.75391 | 0.75712 |
| 银梭 类3加权 | 0.74933 | 0.75689 |
| 银梭 交互特征 | 0.75517 | 0.75710 |
| 墨尾 区域模型 | 0.75452 | 0.75712 |
| **core6（基准）** | — | **0.75723** |

结论：**所有专项都低于基准，错误结构分析指向的方向在现有特征下已被模型吸收**。
至此，特征、模型族、融合、校准、折种子、错误结构专项六类方向均已系统验证，
0.7572（本地）/ 0.7561（线上）是当前信息量下的实际上限。

**成员交换的穷举验证**（`r5/swap.py`，全部固定等权、同一 OOF）：

| 实验 | 最优结果 | vs 基准 0.75723 |
|---|---|---|
| 14 组单成员替换 | 最高 0.75723（hill9→hill9_bags 打平） | ≤ 0 |
| 6 组去掉一个成员（5 等权） | 0.75710 | -0.00013 |
| 8 组加入第 7 个成员（7 等权） | 0.75717（+f4 xgb3） | -0.00006 |

说明当前 6 成员组合在"单点替换/删减/增加"这个邻域内已是局部最优；
更强的改动（权重拟合、折划分平均）本地更高但线上更低，因此不采用。

**大范围子集搜索（14 候选 × k=5~7，共 8,437 种等权组合）**：

- 候选池按"单模 CV ≥ 0.7545 + argmax 一致率 ≤ 0.995 去重"预筛到 14 个
- 稳定性过滤（≥4/5 折优于基准）后剩 282 个组合
- OOF 最高：0.75747（k=5：f1_w20 + f1_hill9 + f3_l128 + f4_blend4 + lgbdeep_bag3）
- **但同一搜索流程的嵌套估计只有 0.75697，比基准 0.75713 低 0.00016**

这量化了"组合搜索的选择偏差"：在 8,437 个候选里挑最优，OOF 会虚高约 +0.0003~0.0005。
因此该组合**不采纳**，core6r7 仍是最优已验证方案。

**线上验证**：把该 top5 组合提交后，LB = **0.7556**，比 core6r7 的 0.7561 低 0.0005，
与嵌套估计（0.75697）的方向完全一致——搜索出来的 OOF 高分确实不可信。

---

## 8. 源码清单（已拉取到本地）

```
source/
  fish-0001/
    fe_utils.py            地理聚合、结构特征、折内 TE
    exp_fe_f12.py          R2 增强特征（SVD、多级 TE）
    train.py               R1 七模型 5 折训练 + 融合
    train_r2_models.py     R2 三模型（可按折增量跑）
    evaluate_and_analyze.py 误差分析、混淆矩阵
    run_all.py             一键复现
    blend/blend.py         跨鱼融合（hill/LR/LGBM）
    blend/blend_all.py     26 模型池对比实验
    blend/export_variants.py 各版本提交导出与格式断言
  fish-0002/
    train.py               LGBM + 折内 TE 主流程
    models_v2.py           R2 模型（lgbm_allfull / xgb_g7）
    blend.py / optimize_blend.py  等权、权重搜索、类偏移
  fish-0003/
    train.py               R1 基线
    train2.py              R2 六模型（extra_trees / TE / ordinal）
    blend.py / blend2.py   融合
  fish-0004/
    train.py               基础特征pipeline
    train2.py              68 维新特征 + 三库训练入口
    stack.py               加权 / LR / LGBM 元学习器对比
    blend.py / analyze.py / compare.py
```

---

## 9. 给页面扩展 agent 的建议

1. 页面基调：**亮色**（白底、浅灰卡片、深色正文），与现有深色看板区分
2. 建议结构：总览 KPI → 验证协议 → 方法卡片（按特征/模型/融合分组）→ 四鱼路线 → 成绩总表（含上传成绩）→ 失败记录 → 源码链接
3. 每个方法卡片包含：原理一句话、关键参数/公式、使用方、分数、源码相对路径
4. 代码引用用 `../source/...` 相对链接；成绩表不要出现"归一化"列，但要有"上传成绩"
5. 不要写死"目标 0.73"——目标会持续变化
