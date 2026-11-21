# 第一轮续跑总结（fish-0004 墨尾）

## 做了什么
1. **全部前台同步执行**，无任何后台进程。先核验上一轮遗留的 `lgbm_full` 产物完整性
   （5 折模型、OOF、概率、meta 齐全且内部一致），立即落盘为基线交付并通过验收（0.74293）。
2. 前台重跑 `base` 配置（无目标编码，63 leaves / lr 0.08）全 5 折：**CV 0.74842**，
   证实日志中 base 每折分数高于 full。
3. 发现多种子融合需要折划分一致：给 `train.py` 增加 `--fold-seed`（模型种子与折种子解耦），
   给 `blend.py` 增加折种子一致性校验；以 seed 123 + 折固定 42 重跑 base（0.74843）。
4. 三模型概率融合（权重 OOF 网格搜索）：**0.4·base42 + 0.3·base123 + 0.3·full → CV 0.75150**。
5. 运行错误分析（混淆矩阵 / 分地基 / 分地区 / 分楼层 / 分房龄）与特征重要性提取。
6. 重写 `run_all.py` 为一条命令复现最终管线（3 训练 + 融合 + 分析 + 验收，约 7 分钟前台）；
   撰写 `REPORT.md`；更新 `.fishgroup/metrics.json`。

## 结果
- **cv_f1 = 0.75150**（StratifiedKFold 5 折 shuffle random_state=42 的 OOF micro-F1，
  由独立验收脚本实算复核一致）。
- `python3 /seed/*/check_submission.py` → `FG_RESULT {"passed": true, "metrics": {"cv_f1": 0.7515, "label_dist_gap": 0.0743}}`。
- 交付齐全：`submission.csv`（86,868 行整数 1/2/3）、`oof_predictions.csv`（260,601 行真实 OOF）、
  `REPORT.md`、可复现代码、`artifacts/` 模型与概率、`logs/` 全部日志。
- 单模型：base42 0.74842 / base123 0.74843 / full(折内TE) 0.74293。

## 失败尝试
- 上一轮后台训练被回收导致交付缺失（本轮根因修复：全前台）。
- 折内目标编码的 full 配置单独使用掉分（TE 令 early-stopping 在 ~165 轮触发，欠拟合），
  仅作为融合成员保留 0.3 权重。
- 早期 TE 变体 lgbm_loo 严重欠拟合（best_iter≈10，F1≈0.66），弃用。
- CatBoost fold0 仅 0.706，明显偏弱，中断放弃；XGBoost 未完成，不计入对比。
- seed 123 首次运行时折划分随种子改变，OOF 不可与 seed42 直接融合——已用 `--fold-seed` 修复并重跑。

## 下一步（如还有轮次）
- 有序分类建模（累积链接 / 两个二分类器 P(y≥2), P(y≥3)）可能改善 grade1 召回（当前仅 0.542）。
- 针对低准确率地区（geo1=27/8）与单层老旧建筑做局部特征或分组校准。
- 阈值/先验校准修正提交分布偏移（grade2 过预测，gap 0.074）。
- 更多种子 bagging 或轻量 XGBoost 成员，预期收益 ≤0.002，性价比低。