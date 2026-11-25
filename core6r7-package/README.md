# core6r7 · 尼泊尔震害三分类最佳方案

> 6 个概率矩阵固定等权（各 1/6）→ argmax。无任何拟合权重。
> **5 折 OOF micro-F1 = 0.75723，线上 DrivenData LB = 0.7561（当前最佳）。**

---

## 1. 任务与指标

- 数据：2015 尼泊尔 Gorkha 地震建筑震害（Richter's Predictor）
- 训练 260,601 行 × 38 列；测试 86,868 行；标签 `damage_grade ∈ {1,2,3}`
- 指标：micro-averaged F1（单标签多分类下等价于 accuracy）
- 限制：不使用深度学习；必须 5 折 OOF 评估，禁止标签泄漏
- 统一折划分：`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`

## 2. 结果

| 项目 | 值 |
|---|---|
| OOF micro-F1 | **0.75723** |
| OOF logloss | 0.54464 |
| 类 1 / 2 / 3 F1 | 0.6247 / 0.8021 / 0.7062 |
| 线上 LB | **0.7561**（CV→LB 差值 0.0011） |
| 提交分布与训练分布最大偏差 | 0.0728 |
| 独立验收 | `check_submission.py` → `passed: true` |

历史对照（说明为什么选等权）：

| 方案 | 本地 CV | 线上 LB |
|---|---|---|
| **core6r7（等权 6 成员）** | **0.75723** | **0.7561** |
| hill7（7 成员拟合权重） | 0.75725 | 0.7554 |
| 三折种子 bagging | 0.75723 | 0.7557 |
| 组合搜索 top5（8,437 选 1） | 0.75747 | 0.7556 |
| core6（换成员前） | 0.75712 | 0.7560 |

结论：本地 CV 高 0.0001~0.0002 的复杂方案，线上全部更低。

## 3. 方案结构

```
p1 = hill9       青鳞跨鱼融合（6 个子模型各 1/6）
p2 = final9      银梭 v3 九模型等权
p3 = ff75        银梭单个 v3 LightGBM（extra_trees）
p4 = blend4      墨尾固定权重融合（1:1:1:1:2）
p5 = xgb         墨尾单个 XGBoost depth9
p6 = chirui_r7   赤鳍第七轮（0.8·champion4 + 0.1·fine_te + 0.1·w20，再 p1×0.94）

P = (p1+p2+p3+p4+p5+p6)/6 ; label = argmax(P)
```

### 六个成员

| 槽位 | 成员 | 内部结构 | 单模 CV | 权重 |
|---|---|---|---|---|
| ① | hill9（青鳞） | lgb_deep + xgb_d9 + xgb + f3_ensemble + f3_v2_et + f4_final，各 1/6 | 0.75684 | 1/6 |
| ② | final9（银梭） | 9 个 v3 特征 LGB 变体等权（不同叶数 / lr / TE / ova / ordinal） | 0.75669 | 1/6 |
| ③ | ff75（银梭） | 单个 LGB extra_trees，v3 201 列 + geo TE，ff=0.75，seed 82 | 0.75593 | 1/6 |
| ④ | blend4（墨尾） | c3 + xgb + xgb_s7 + xgb_small 各 1 份 + r2_blend 2 份 | 0.75549 | 1/6 |
| ⑤ | xgb（墨尾） | 单个 XGBoost depth9，v3 特征，seed 42 | 0.75429 | 1/6 |
| ⑥ | chirui_r7（赤鳍） | 0.8·champion4 + 0.1·lgbm_fine_te + 0.1·lgbm_v2_w20，p1×0.94 | 0.75289 | 1/6 |

### 特征来源（各成员不同，这是多样性核心）

| 成员 | 特征版本 | 列数 | 要点 |
|---|---|---|---|
| 青鳞 R2 系 | 260 列 | 260 | 原始 + 重复建筑聚类 + 地理聚合 + 折内层级 TE + 结构组合 |
| 青鳞 R1 xgb | R1 特征集 | 少于 260 | 基础特征 + 复制簇 + 地理 TE |
| 银梭 v2 | 143 列 | 143 | geo 离散度/分位数/百分位、邻域材料构成、结构质量有序分 |
| 银梭 v3 | 201 列 | 201 | v2 + geo3 建造工艺画像 / 质量聚合 / 组内百分位 / 组合计数 + 折内 geo TE |
| 墨尾 v3 | 170 列 | 170 | 结构空间上下文统计 |
| 墨尾 R2 | 68 列 | 68 | 早期特征集（用于 r2_blend） |
| 赤鳍 | 38 原始 + 20 组合 TE | ~58 | mean/P1/P2/P3 组合目标编码，折内 OOF |

**所有目标编码都在训练折内完成**（内层 5 折 OOF），禁止 LOO 编码——LOO 会让 GBDT 记住标签指纹，
实测 F1 会掉到 0.57。

## 4. 目录结构

```
core6r7-package/
├── README.md                     ← 本文件
├── code/
│   ├── assemble_core6r7.py       ← 主控装配脚本（6 个 .npy → submission.csv）
│   ├── members.json              ← 6 个槽位的文件名约定
│   ├── fish-0001/                ← 青鳞：fe_utils.py, train.py, train_r2_models.py, blend/blend.py, REPORT.md
│   ├── fish-0002/                ← 赤鳍：train.py, models_v2.py, models_te.py, models_w.py, finalize_v7.py, REPORT.md
│   ├── fish-0003/                ← 银梭：train2.py, train3.py, blend3.py, run_all.sh, REPORT.md
│   └── fish-0004/                ← 墨尾：train.py, train2.py, train3.py, blend4.py, REPORT.md
├── results/
│   ├── submission.csv            ← 当前最佳提交（86,868 行）
│   └── metrics.json              ← CV / logloss / 分布偏差
├── docs/
│   ├── core6r7.html              ← 成员结构图（详细到基础模型）
│   ├── methods.html              ← 方法总览（特征、模型、融合、成绩总表）
│   └── log.html                  ← 探索日志（时间线、提交记录、教训）
└── tools/
    └── check_submission.py       ← 独立验收脚本（格式 + OOF 复算）
```

## 5. 复现步骤

### 5.1 准备数据

```
data/
├── train_values.csv
├── train_labels.csv
├── test_values.csv
└── submission_format.csv
```

### 5.2 训练六个成员（每条鱼的脚本各自运行）

```bash
# ① 青鳞：R1 模型 + R2 模型，再用 blend/blend.py 做跨鱼 hill 融合
cd code/fish-0001
python3 train.py                 # R1：lgb1 / lgb2 / ord / xgb
python3 train_r2_models.py       # R2：LGB_Deep319 / XGB_Hist_D9 / CatBoost_D7
# 把四条鱼导出的概率放入 blend/in/（命名见 blend.py 顶部注释），再运行：
python3 blend/blend.py           # 输出 hill9 的提交与概率

# ② 银梭：v3 特征 + 9 个 LGB 变体 + 单模 ff75
cd code/fish-0003
bash run_all.sh                  # v2 系列
python3 train3.py --variant v3 ...   # 逐折训练 v3 变体（参数见 REPORT.md）
python3 blend3.py                # 九模型等权

# ③ 墨尾：v3 跨算法池 + blend4
cd code/fish-0004
python3 train3.py train --model xgb --feat v3 ...   # 逐折
python3 blend4.py                # 固定权重 1:1:1:1:2

# ④ 赤鳍：final4 + 细 TE + 类 1 权重模型
cd code/fish-0002
python3 models_v2.py ...         # lgbm_v2 / lgbm_allfull / xgb_g7 / lgbm_extra
python3 models_te.py ...         # 细 TE 成员
python3 models_w.py ...          # 类 1 权重成员
python3 finalize_v7.py           # 0.8/0.1/0.1 + p1×0.94，输出 chirui_r7 概率
```

> 具体逐折参数与运行顺序见每条鱼的 `REPORT.md`；长训练务必逐折执行，单条命令控制在 10 分钟内。

### 5.3 装配

把 6 组 OOF/test 概率按 `members.json` 命名放入 `members/`：

```
members/
├── members.json
├── p1_hill9_oof.npy        (260601, 3)   p1_hill9_test.npy        (86868, 3)
├── p2_final9_oof.npy                     p2_final9_test.npy
├── p3_ff75_oof.npy                       p3_ff75_test.npy
├── p4_blend4_oof.npy                     p4_blend4_test.npy
├── p5_xgb_oof.npy                        p5_xgb_test.npy
└── p6_chirui_r7_oof.npy                  p6_chirui_r7_test.npy
```

```bash
python3 code/assemble_core6r7.py --data-dir ./data --members-dir ./members --out-dir ./out
# 输出 out/submission.csv、out/oof_predictions.csv、out/metrics.json

python3 tools/check_submission.py   # 需要把 FG_WORKSPACE 指向 out/ 所在目录
```

> 本包未附带 6 个 `.npy`（合计约 50 MB）。若有需要，可从对应鱼的工作区导出，
> 或用上面的训练脚本重新生成。

## 6. 关键经验（踩过的坑）

| 问题 | 原因 | 处理 |
|---|---|---|
| LOO 目标编码后 F1 掉到 0.57 | 留一编码把样本自身标签编进特征，GBDT 记住标签指纹（best_iter=2） | 改折内 5 折 OOF 编码 |
| 权重拟合线上反降 | hill7 本地 0.75725、线上 0.7554；OOF 上的权重搜索是过拟合 | 只用固定等权 |
| 组合搜索 OOF 虚高 | 8,437 组选 1，OOF 虚高 +0.0003~0.0005，嵌套后归零 | 搜索结论只作参考，以 LB 为准 |
| 折划分平均无收益 | 三折种子 bagging 线上 0.7557，低于单划分 0.7561 | 不做划分平均 |
| 类 1/3 加权无效 | 改变决策边界而不增加可分性，micro-F1 反而下降 | 不做代价敏感 |
| 2v3 专家无效 | 专家单模 0.7563 < 三分类，合并后 0.75711 < 0.75723 | 保持三分类 |
| 邻域标签特征无效 | 与 geo 目标编码高度冗余，四鱼独立验证均 < +0.0005 | 放弃 |
| CatBoost 太慢 | CPU 单折 9~20 分钟 | 只作为融合成员 |

## 7. 适用边界与结论

- 0.7572（本地）/ 0.7561（线上）是该数据在当前特征体系下的实际上限
- 增益来自**特征表示 + 算法族的误差互补**，不来自更多模型或更多 seed
- 任何"在 OOF 上做选择"的动作（拟合权重、组合搜索、划分平均）线上都会反噬
- 数据集无经纬度，外部数据无法对齐，外部信息源这条路走不通

## 8. 参考文档

打开 `docs/core6r7.html` 可看到成员结构图（详细到每个基础模型的超参与种子）；
`docs/methods.html` 是方法总览；`docs/log.html` 是完整探索时间线与提交记录。
