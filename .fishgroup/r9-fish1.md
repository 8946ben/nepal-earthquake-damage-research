# 第九轮（青鳞）：折种子 bagging（P0）+ 标签噪声清洗（P1）

## 本轮核心：P0 折种子 bagging

目标：让测试预测不再依赖单一折划分。对 **fold seed = 42 / 7 / 2024** 各训一遍，
产出 3 套测试概率供主控平均。

### 具体要求
1. 方案必须是**自包含**的（只依赖你自己工作区里的模型；不要引用其他鱼工作区的概率矩阵）。
   可以用你 R6 的 w20 思路，但成员须全部由你本地脚本产出。
2. 对 s ∈ {42, 7, 2024}：
   - `StratifiedKFold(5, shuffle=True, random_state=s)`（模型种子保持原值，只改折种子）
   - 训练你的自包含融合方案
   - 导出：`/workspace/p0_seed{s}_final.npy`（86868×3，行归一化）
   - 导出：`/workspace/p0_seed{s}_oof.npy`（260601×3，该折种子的 OOF）
3. 保留原有交付四件套不动（submission.csv / oof_predictions.csv / oof_probs_final.npy /
   test_probs_final.npy 仍是 seed42 版本）。
4. 报告里给出三个折种子下的 OOF micro-F1（仅作参考，主控只比较 42）。

## 次要：P1 标签噪声清洗（P0 完成后再做，时间不够就跳过）
- 用 seed42 的 OOF 概率找"模型高置信但标签不同"的样本（如 p>0.95 且 argmax≠真实标签）
- 折内剔除或降权后重训你的最强成员，比较 5 折 OOF（清洗判定也必须在训练折内完成）
- 只有提升 ≥0.0005 才报告为有效，否则写明无效

## 硬性约束
1. 禁止后台执行；按折拆命令，单条 ≤10 分钟。
2. 预算 3.5 小时；接近预算优先保证 P0 的三套产物齐全。
3. 起点保护：动手前复制交付四件套到 `best/r9/`。
4. 验收：`python3 /seed/*/check_submission.py` 必须 `"passed": true`（seed42 版本）。
5. 交付并验收后立即结束回合。

## CV 口径
主口径仍是 `StratifiedKFold(5, shuffle=True, random_state=42)`；7 / 2024 只用于 P0 的 bagging。
