# Qwen2.5-1.5B 均匀 FFN 减参的项目通用质量验收

使用原先冻结的 `uniform` FFN 实体。28 层 FFN 均由 8,960 降到 8,832 个通道，实体参数为 **1,527,199,232（−1.06982697%）**。注意力、词表、分词器与原权重保持相同。原实体在 PG-19 和 C4 开发评测的相对困惑度上界分别为 +2.28855% 和 +2.92174%，严格止于原先的 +2% 门槛。本次对同一份实体应用项目此前已有的通用质量门槛，另行冻结验收协议；原 PG-19/C4 门槛和它的独立留出状态保持原有判定。[原实体与双域开发结果](../README.md) · [本次冻结协议](protocol.json)

用原生 Qwen BF16 SDPA、原 Qwen2 RoPE、2K 上下文评测 WikiText-2 test 60 篇以及 PIQA / ARC-Easy / HellaSwag 14,256 题。三项选择题使用已核验的完整 Qwen 教师缓存，WikiText-2 教师和学生重新评分。沿用原项目按 Unicode 码点归一化的选择题分数和 10,000 次配对 bootstrap。门槛是 WikiText-2 PPL 相对教师的 95% 上界 ≤ +5%、三任务宏平均准确率差的 95% 下界 ≥ −1pp、每项 95% 下界 ≥ −3pp。

## 正式结果

| 项目 | 数量 | 教师 | 物理 FFN 实体 | 变化与配对 95% 区间 | 判定 |
| --- | ---: | ---: | ---: | ---: | --- |
| WikiText-2 test PPL | 60 篇 / 298,878 token | 9.178672 | 9.316423 | +1.50078% [+1.28835%, +1.75948%] | 通过 |
| PIQA 准确率 | 1,838 题 | 76.00653% | 75.73449% | −0.27203pp [−1.03373, +0.48966] | 通过 |
| ARC-Easy 准确率 | 2,376 题 | 71.59091% | 71.59091% | 0.00000pp [−0.96801, +0.96801] | 通过 |
| HellaSwag 准确率 | 10,042 题 | 68.08405% | 67.25752% | −0.82653pp [−1.17531, −0.46803] | 通过 |
| 三任务等权宏平均 | 14,256 题 | 71.89383% | 71.52764% | −0.36619pp [−0.78516, +0.05271] | 通过 |

所有原项目通用质量门槛均通过。HellaSwag 有可分辨的准确率下降，407 题的预测发生变化，其中对变错 210 题、错变对 127 题。这份验收支持 Qwen2.5-1.5B 的均匀 FFN **减 16,515,072 个参数**在项目通用规则下可用，同时保留实际任务退化及较严 PG-19/C4 门槛的失败记录。[正式结果](quality_gate.csv) · [逐题和逐篇配对](quality_gate_per_item.csv) · [通用门槛判定](quality_gate_decisions.json)

## 复跑

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/score_qwen15b_ffn_ridge_general.py freeze
.venv/bin/python -u scripts/score_qwen15b_ffn_ridge_general.py evaluate
```
