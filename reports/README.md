# DryDistill 实验结果索引

[中文结论](../docs/design/v0.0.1_kickoff/conclusion.md) · [实验计划](../docs/design/v0.0.1_kickoff/plan.md) · [过程记录](../docs/design/v0.0.1_kickoff/record_20261217.md) · [完整复跑](../docs/design/v0.0.1_kickoff/reproduce.md)

## 从同结构模型的统计对照开始

| 比较组 | 权重和激活 | 数值与输入控制 |
| --- | --- | --- |
| Qwen2.5-0.5B 基座和指令版 | [逐层图](qwen/statistics.svg) · [权重](qwen/weights.csv) · [通道对应和预测](qwen/activation.csv) | [模块](qwen/modules.csv) · [注意力头](qwen/heads.csv) · [等价性和列定义](qwen/controls.json) |
| OLMo 3 数学和代码教师 | [逐层图](olmo/statistics.svg) · [权重](olmo/weights.csv) · [通道对应和预测](olmo/activation.csv) · [相对底座更新](olmo/delta_norms.json) | [模块](olmo/modules.csv) · [注意力头](olmo/heads.csv) · [等价性和列定义](olmo/controls.json) |
| PolyPythias 两组种子 | [对照图](pythia_alignment.svg) · [汇总](pythia_summary.csv) · [权重](pythia_weights.csv) · [激活](pythia_activations.csv) | [预测与对照](pythia_predictions.csv) · [来源与设置](provenance/pythia.json) |

Qwen 和 OLMo 的 `a`、`b` 按表中模型的先后顺序。层号从 1 开始，权重表中的第 0 层表示输入嵌入。三个领域各 16 篇，`discovery` 和 `replication` 各占 8 篇。前 1% 通道的能量份额与两个模型前 1% 通道集合的重合率是两个不同的量。注意力、残差和归一化的取值位置按模型分别定义。

## S · 单教师压缩

[替代收益](qwen/summary.md) · [压缩曲线](s_quality.svg) · [校准对照](s_calibration.svg) · [全部任务和部署测量](s_vs_qwen.csv) · [配对差异](s_contrasts.csv) · [构造成本](s_construction.csv) · [深度诊断](qwen/depth.md) · [高能通道与首位置](qwen/drift.md)

如 `4096_cal_weight32` 表示中间宽度 4,096，使用 32 段校准文本选择配对，再用权重估计补偿系数。主方案为 `4096_weight_weight`。名称最后的 4 或 32 表示校准段数，每段 512 个 token。相同样本在不同方法中复用，每个学生按自己读取的预算报告。

## F · 多教师融合

[正式成绩图](f_quality.svg) · [正式分数与区间](f_formal.csv) · [按教师答题结果分组](f/overlap_formal.csv) · [通用任务和部署](f_vs_olmo-base.csv) · [诊断分数](f_diag.csv) · [联合实验判断](olmo/gate.json) · [构造成本](f_construction.csv)

| 代号 | 含义 |
| --- | --- |
| `olmo-base`、`olmo-math`、`olmo-code` | 公共底座、完整数学教师、完整代码教师 |
| `mean`、`double` | 直接平均、临时双宽 FFN。双宽只参加诊断 |
| `allocate`、`pair`、`random` | 按误差分配、每对留一、同次数随机交换。本次发生零次交换，三者[实际相同](f/identity.json) |
| `math_ffn`、`code_ffn` | 仅保留对应教师的 FFN，其他参数取均值 |
| `task`、`ties`、`tsv`、`actmat` | 四种固定系数的两教师融合实现，设置见[复跑说明](../docs/design/v0.0.1_kickoff/reproduce.md) |

`specialty` 为数学与代码等权均分，`macro` 为三项通用任务等权均分，均按百分制。`specialty_vs_best` 相对较高的完整教师综合分，`macro_pp` 相对公共底座，差值用百分点。`f_joint` 综合参数量、专长和通用能力三项。各任务的 `*_low`、`*_high` 是差值的 95% 区间。构造成本中的批次耗时和共享计算只能按批次记一次。

- [共享输入误差图](f/local.svg)、[局部误差表](f/local.csv)、[配额与交换成本](f/exchange.csv)只衡量模块近似。四个全模型强基线未参与该局部重放，相关列留空。
- [换行对照](template_diag.csv)、[长度诊断](length_diag.csv)、[正式题长度敏感性](length_formal.csv)、[BF16 解码审计](f/decode/)和[随机断言复核](f/random_tests.csv)均单独报告，不替换正式成绩。

## 不下载模型复算

从仓库根目录运行 `PYTHONPATH=src python scripts/review_scores.py`。只依赖 Python 标准库和 NumPy。脚本从 [paired](paired/) 读取逐题 0/1 结果和逐篇负对数似然，核对配对区间、教师交叉计数与正式判定。[来源摘要](provenance/)记录模型分片版本、数据清单和哈希。
