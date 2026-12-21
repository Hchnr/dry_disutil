# Math3.1 正向单行移植的原通用验收

只测试冻结的 `math_forward` BF16 实体。它保留 **7,298,011,136** 个模型参数，改动位置为 `lm_head.weight[74694]`。构造回执与全部权重分片和 tokenizer 文件已按 SHA-256 核对。评估与单行移植实验里的程序题分开。[实体构造](../construction.json) · [原程序题回执](../README.md)

PIQA、ARC-Easy、HellaSwag 使用原题、原提示与原始 common-base 缓存。运行采用本地原生 BF16、分层 RoPE 和原候选对数似然归一化设置，核对完整提示与选项的词元序列。复用基准的原始答案和评分哈希，候选与基准按同题、同标签配对。单项和三项等权均分使用原 **10,000 次**配对 bootstrap，区间下界阈值分别为 **−3** 与 **−1 个百分点**。[本次锁定协议](protocol.json)

[独立运行入口](../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/score_olmo31_math_row_transplant_utility.py)

## 原通用门结果

| 任务 | 题数 | Common base | Math3.1 正向单行 | 配对差值及 95% 区间（百分点） | 门槛 |
| --- | ---: | ---: | ---: | ---: | --- |
| PIQA | 1,838 | 78.61806% | 78.67247% | +0.05441［−0.32644，+0.43526］ | 通过 |
| ARC-Easy | 2,376 | 80.80808% | 80.68182% | −0.12626［−0.50505，+0.25253］ | 通过 |
| HellaSwag | 10,042 | 74.63653% | 74.64648% | +0.00996［−0.17925，+0.19916］ | 通过 |
| 三项等权宏平均 | 14,256 | 78.02089% | 78.00026% | **−0.02063［−0.21109，+0.16922］** | **通过** |

配对前核对了 **67,601** 个提示与拼接选项的编码、逐题 ID 与标签，以及原评分器指纹。对照均来自既有 common-base 记录。PIQA 分别有 7 题由错变对、6 题由对变错，ARC-Easy 为 9 和 12，HellaSwag 为 49 和 48。全模型参数计数与移植构造完全一致。三项和等权均分均过原门槛。[正式配对、完整模型位置及逐题 SHA](scores.json)

## 复跑

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python scripts/score_olmo31_math_row_transplant_utility.py freeze
.venv/bin/python scripts/score_olmo31_math_row_transplant_utility.py run --device cuda:6 --tasks piqa arc_easy
.venv/bin/python scripts/score_olmo31_math_row_transplant_utility.py run --device cuda:7 --tasks hellaswag
.venv/bin/python scripts/score_olmo31_math_row_transplant_utility.py report
~~~
