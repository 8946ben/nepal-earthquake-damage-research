# 跨鱼融合最终报告

## 结论

| 项目 | 数值 |
|---|---|
| 最终 CV micro-F1（5 折 OOF，嵌套评估） | **0.75684** |
| 单鱼最佳（青鳞 gemini-4-argon） | 0.75539 |
| 提升 | **+0.00145** |
| 目标（TASK.md） | 0.73（已达成） |
| 提交行数 / OOF 行数 | 86,868 / 260,601（均通过独立验收） |
| label_dist_gap | 0.0735 |

融合方案：**贪心加权（Caruana hill-climbing）**，在 9 个候选模型上选出 6 个等权模型。

最终权重：

```json
{
  "lgb_deep": 0.167,
  "xgb_d9": 0.167,
  "xgb": 0.167,
  "f3_ensemble": 0.167,
  "f3_v2_et": 0.167,
  "f4_final": 0.167
}
```

即青鳞的 LightGBM-deep / XGBoost-d9 / XGBoost、银梭的 ensemble 与 v2_et、墨尾的 final 各占 1/6。

## 融合方法对比（同一 5 折嵌套 CV）

| 方法 | micro-F1 | logloss |
|---|---|---|
| hill-climbing 加权 | **0.75684** | 0.54517 |
| LightGBM stacking | 0.75654 | 0.54576 |
| LogisticRegression stacking | 0.75599 | 0.56354 |

嵌套评估做法：以 `StratifiedKFold(5, shuffle=True, random_state=42)` 划分，每折用其余折的 OOF 预测拟合权重/元模型，再在被留出折上评估，因此分数不含权重拟合带来的乐观偏差。

## 输入与一致性校验

- 四条鱼 `data/train_values.csv`、`test_values.csv` 的 md5 完全一致，行序一致
- 三条鱼的基模型主口径均为 `StratifiedKFold(5, shuffle=True, random_state=42)`，可直接用于 stacking
- 候选池：每条鱼按 OOF micro-F1 取前 3，共 9 个模型（赤鳍未保存概率矩阵，本轮不参与软融合）
- 鱼间预测一致率均值 0.9405（最低 0.9180），仍具备融合增益空间

## 数据清洗说明

以下 3 个数组存在负值或行和不为 1（上游融合产物未归一化干净），已做 `clip(≥0)` + 按行归一化后使用：

- `f3_oof_probs_ensemble.npy`
- `f3_oof_probs_ord_a.npy`
- `f4_final_oof_probs.npy`（最大行和 1.049）

清洗后这三者的 OOF 分数分别为 0.75531 / 0.75243 / 0.75265，与各鱼上报值一致，说明清洗没有破坏信息。

## 风险与局限

1. **乐观偏差**：嵌套 CV 已消除权重拟合带来的偏差，但基模型 OOF 之间的折结构若存在细微差异，仍可能有约 0.0005 量级的乐观估计。
2. **赤鳍缺位**：fish-0002 未落盘概率矩阵，融合只用了 3 条鱼；若能补导出，预计还有 +0.0005 左右空间。
3. **测试集分布**：各模型 test 概率均值与 OOF 均值均约 0.3333，未见明显偏移；`label_dist_gap` 0.0735 与单鱼持平。
4. **青鳞未完成第二轮**：其 OpenCode Go 5 小时额度耗尽，中断在 4 折（当时报告 0.75679），若额度恢复后续跑，单鱼本身可能就到 0.756+。

## 复现方式

```bash
# 输入：blend/in/*.npy（各鱼 OOF 与 test 概率矩阵）
# 数据：data/train_values.csv、train_labels.csv、test_values.csv
python3 blend.py
```

产物写入 `blend/out/`：`submission.csv`、`oof_predictions.csv`、`metrics.json`、`report.md`。

## 交付清单

| 文件 | 说明 |
|---|---|
| `submission.csv` | 最终提交（86,868 行，整数 1/2/3） |
| `oof_predictions.csv` | 融合模型的 5 折 OOF 预测（260,601 行） |
| `metrics.json` | CV 指标与决策记录 |
| `blend.py` | 可一键复跑的融合脚本 |
| `blend_report.md` | 本报告 |

独立验收（`/seed` 只读脚本，不采信自我报告）：

```json
{"passed": true, "metrics": {"cv_f1": 0.75684, "label_dist_gap": 0.0735}}
```
