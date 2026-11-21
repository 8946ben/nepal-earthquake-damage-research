# 第一轮任务：尼泊尔震害等级预测（独立执行）

## 你的目标
在 `/workspace/data` 的尼泊尔 2015 地震建筑数据上，做出**尽可能高的本地交叉验证 micro-F1** 的三分类模型，并产出可复现的代码与提交文件。详见 `/workspace/TASK.md`。

## 环境
- 数据已在 `/workspace/data/`：`train_values.csv`、`train_labels.csv`、`test_values.csv`、`submission_format.csv`
- 工作目录 `/workspace`，Python 3.11 可用；**已预装** pandas 3.1.1 / numpy / scikit-learn 1.9.1 / lightgbm 4.7.0
- 需要 xgboost / catboost 时再装：`pip3 install --break-system-packages -i https://pypi.tuna.tsinghua.edu.cn/simple xgboost catboost`
- 注意 pandas 是 3.x 版本，部分老 API（如 `df.append`）已移除
- 严禁使用深度学习（课程要求）
- 不要读取或修改 `/seed`、`/control`
- 不要把任何 API key 写入代码、日志或 git

## 必须交付（路径必须完全一致）
1. `submission.csv` —— 列：`building_id,damage_grade`，86,868 行，`damage_grade` 为整数 1/2/3
2. `oof_predictions.csv` —— 列：`building_id,damage_grade`，对**全部 260,601 条训练样本**给出折外预测（由交叉验证流程真实产生，禁止复制标签）
3. 可复现代码：至少包含数据加载 → 特征工程 → 交叉验证训练 → 生成 OOF 与提交文件的完整脚本（如 `train.py`、`run_all.py`），一条命令即可从零复跑
4. `REPORT.md` —— 简短技术报告：思路、关键发现、特征工程、模型对比、错误分析、CV 分数
5. `.fishgroup/summary.md`（本轮做了什么/结果/失败尝试/下一步）
6. `.fishgroup/metrics.json`，至少包含 `{"cv_f1": <数值>}`，与 OOF 实算一致

## 交叉验证要求
- 使用 StratifiedKFold 5 折（`shuffle=True, random_state` 固定）作为主口径，报告 micro-F1
- 如需其他划分做对比，可以额外报告，但 `metrics.json` 的 `cv_f1` 必须是上述 5 折 OOF 的 micro-F1
- 严禁使用测试集标签（测试集本身无标签），严禁把训练标签泄漏进特征

## 方法建议（按你自己的判断取舍，不必全做）
- 地理层级 `geo_level_1/2/3_id` 的频次编码、目标编码（务必在折内拟合防泄漏）、层级组合特征
- 结构材料 0/1 组合特征、面积/高度/楼层交互、房龄分箱
- 树模型（LightGBM 为主）+ 必要的超参搜索；可对比 XGBoost/CatBoost 并做 soft-voting 融合
- 类别不平衡与有序性：可尝试 sample_weight、oridinal 建模两种思路对比

## 工作方式
- 用 git 记录有意义节点（至少一次提交，提交信息说明做了什么和 CV 分数）
- 先跑通一个基线（快），再逐步迭代；每轮记录 CV 变化，避免无意义的随机调参
- 时间预算：约 90 分钟内完成本轮可交付成果；优先保证 OOF 与 submission 正确
- 结束前自检：`python3 /seed/*/check_submission.py` 应输出 `"passed": true`
