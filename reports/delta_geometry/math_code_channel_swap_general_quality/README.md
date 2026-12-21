# Math/Code 通道替换实体的英文多选效用

评估正式通道替换实体 `math31-code-gated-channels`，使用清单 SHA-256 `23714b801553cc2402525c39231765e62851fd119bbf606169aea2644bea6137`。与共同基础检查点 `data/models/olmo-base` 的物理参数量均为 **7,298,011,136**。复用共同基础模型已缓存的 **14,256** 道题，以及原 PIQA、ARC-Easy 和 HellaSwag 的题面、选项和标签。本次评分不再选择通道或拟合权重。[正式融合构造](../math_code_channel_swap.md) · [原始英文质量协议](../../query_compact/quality_gate_protocol.json)

两端使用同一份共同基础 tokenizer，直接对原始提示和候选进行编码，无聊天模板和额外控制词元。候选原 tokenizer 还有 11 个重命名的控制 ID，冻结阶段逐条校验了两种原始分词器对这 **14,256** 条提示和 **53,345** 个候选给出的 token ID 完全一致。原始候选得分按 Unicode 码点数归一，BF16 和逐层 RoPE 保持原评分配置。每项与三项宏平均均由原按题配对 **10,000** 次 bootstrap 给出区间。逐项和宏平均的下界仍分别要求 **−3** 和 **−1** 个百分点，在等参数条件下判定效用。[冻结任务和缓存凭据](protocol.json) · [评分脚本](../../../scripts/score_olmo_channel_swap_choices.py)

## 实机结果

| 任务 | 题量 | 共同基础 | 通道替换 | 准确率差，百分点［配对 95% 区间］ | 原门槛 |
| --- | ---: | ---: | ---: | ---: | --- |
| PIQA | 1,838 | 78.62% | 78.45% | −0.16322 ［−0.59848, +0.21763］ | 通过 |
| ARC-Easy | 2,376 | 80.81% | 80.35% | −0.46296 ［−0.88384, −0.04209］ | 通过 |
| HellaSwag | 10,042 | 74.64% | 74.69% | +0.04979 ［−0.15933, +0.25916］ | 通过 |
| **三任务等权宏平均** | **14,256** | **78.02089%** | **77.82876%** | **−0.19213 ［−0.39932, +0.01534］** | **通过** |

三个任务和等权宏平均均通过原质量门槛。ARC-Easy 的小幅准确率下降可由同题配对区间区分，其余两项和宏平均的区间均跨零。候选在单张 H100 上严格重载并计数，与共同基础模型参数量相同。该比较检验这三个固定的原始英文多选任务。[机器判定](quality_gate_decisions.json) · [全部配对区间](quality_gate.csv) · [14,256 题成对预测](quality_gate_per_item.csv)

## 复现

保持正式实体、共同基础模型缓存和冻结题库在位，沿用已保存协议运行评分。评分脚本核对正式清单、权重分片、分词器和教师缓存。

```bash
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
.venv/bin/python scripts/score_olmo_channel_swap_choices.py evaluate --device cuda:0
```
