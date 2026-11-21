# 可提交版本汇总（summit）

全部文件已按 [提交格式说明](file:///C:/Users/ben/Desktop/数据挖掘2026/提交说明/提交格式说明.md) 校验通过：列名 `building_id,damage_grade`、86,868 行、`building_id` 顺序与 `submission_format.csv` 完全一致、`damage_grade` 为整数 1/2/3。

## 成绩表

| 文件 | 方法 | 本地 CV micro-F1 | 线上 DrivenData | 差值 | 状态 |
|---|---|---|---|---|---|
| `blend_core6r7_0.75723.csv` | core6 + 赤鳍R7 等权融合 | 0.75723 | **0.7561** | -0.0011 | 已提交（**线上最佳**） |
| `blend_equal6_0.75712.csv` | 跨鱼等权融合 core6 | 0.75712 | 0.7560 | -0.0011 | 已提交（排名 #3） |
| `blend_hill7_0.75725.csv` | 跨鱼 7 成员加权融合 | 0.75725 | 0.7554 | -0.0019 | 已提交（低于 core6） |
| `blend_seedbag_0.75723.csv` | core6 三折种子 bagging | 0.75723 | 0.7557 | -0.0015 | 已提交（低于 core6r7） |
| `blend_hill_0.75684.csv` | 跨鱼贪心加权融合 | 0.75684 | 0.7549 | -0.0019 | 已提交（排名 #13） |
| `blend_lgbm_stack_0.75654.csv` | LightGBM stacking | 0.75654 | — | — | 未提交 |
| `blend_lr_stack_0.75599.csv` | LogisticRegression stacking | 0.75599 | — | — | 未提交 |
| `fish_gemini_0.75539.csv` | 青鳞（gemini-4-argon）单鱼最佳 | 0.75539 | 0.7540 | -0.0014 | 已提交 |
| `fish_deepseek_0.75531.csv` | 银梭（DeepSeek-Flash）单鱼最佳 | 0.75531 | 0.7534 | -0.0019 | 已提交 |
| `fish_qwen4max_0.75265.csv` | 墨尾（qwen4-max）单鱼最佳 | 0.75265 | — | — | 未提交 |
| `fish_hy4flash_0.75205.csv` | 赤鳍（hy4-flash-free）单鱼最佳 | 0.75205 | — | — | 未提交 |

线上截图见同目录 `score_*.png`。

## 观察

- 线上分数普遍比本地 CV 低 **0.0011 ~ 0.0019**，属于训练集/测试集分布差异的正常范围
- core6 等权融合的差值最小（0.0011），说明无拟合权重的等权融合泛化更稳
- hill7 本地 CV 比 core6 高 0.00013，但线上低 0.0006：**带权重拟合的方案不可靠，固定等权更好**
- 融合相对单鱼在线上的增益（0.7560 vs 0.7540）与本地一致，说明融合方向有效
- 本地 CV 为 5 折 OOF micro-F1；线上为公开 LB

## 提交建议

每天限 3 次，当前已用 2 次（剩 1 次），建议：

1. 保留给第七轮（类 1 定向移植）结果出来后的新融合，且优先做**固定等权**版本
2. 新候选的 CV 至少比 core6 高 0.0005 才值得占用名额
3. `fish_hy4flash` 与 `fish_qwen4max` 分数较低，不建议占用名额

## 相关文件

- 方法原理与全部探索记录：[methods.html](../methods.html)
- 融合脚本与详细报告：[final/blend.py](../final/blend.py)、[final/blend_report.md](../final/blend_report.md)
