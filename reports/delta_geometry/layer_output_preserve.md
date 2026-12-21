# 在同位移下保留 Code 的 FFN 特征生成

向第 9–16 层的完整 IF 注意力移植加入四分之一 FFN 位移后，IFEval 从 35/128 提升到 46/128，执行 MBPP 从 14/32 降到 13/32。本轮冻结一个候选，把相同的 FFN 位移集中在下投影及 FFN 输出归一化上。门控和上投影留给 Code。在同一输入状态下，FFN 的中间激活由 Code 计算，IF 更新作用于这些激活如何写入残差。前层状态仍可能随新权重变化。[上一轮全 FFN 小步对照](layer_intermediate.md) · [本轮冻结配置](../../configs/ifeval_layer_output_preserve.json)

## 新候选和对照

两份匹配检查点使用完全相同的第 9–16 层完整 IF 注意力，比较已封存的四分之一全 FFN 候选和本轮仅改 FFN 输出候选。目标固定为上一轮全 FFN 已落盘的实际平方位移 **1.765787395**。只在下投影和它后面的 FFN RMSNorm 之间分配这段位移。通过统一标量及固定种子的 BF16 邻近端点选择达到目标。候选构造使用 **0 个校准输入词元**。除 16 张 FFN 输出张量以外，权重与注意力锚点相同。[模型与位移冻结清单](ifeval_layer_output_preserve_lock.json)

| 配置 | 注意力平方位移 | FFN 平方位移 | 合计 |
| --- | ---: | ---: | ---: |
| 上轮四分之一全 FFN | 3.089679708 | 1.765787395 | 4.855467103 |
| 本轮仅 FFN 输出 | 3.089679708 | 1.765787449 | 4.855467157 |

两份候选的 FFN 位移相对差为 **3.1×10⁻⁸**。仅 FFN 输出的统一标量约为 0.75，物理位移从 1.566822 跳到 1.782700。两端点有 1,931.9 万个坐标不同，固定方式对 1,780.5 万个取上端。落盘审计确认 16 张选择张量都在两端点之间，其余 339 张逐字节等于注意力锚点，检查点仍为 **7,298,011,136** 参数。将位移集中到输出分支会改变逐坐标的位移幅度和稀疏度，这两项属于本轮干预的一部分。[实际位移及端点选择](ifeval_layer_output_preserve_energy.json) · [落盘权重审计](ifeval_layer_output_preserve_tensor_audit.json)

延用分层 RoPE、原 GSM8K/MBPP/IFEval 提示和评分。晋级仍要求 GSM8K 至少 17/32、MBPP 至少 14/32、IFEval 严格至少 36/128，并且 IFEval 对 Code 的同题 95% 区间下端大于零。任何独立评测由封存判定启动。

## 真实生成

| 模型 | GSM8K / 32 | GSM8K 输出中位词元 | MBPP 通过 / 32 | IFEval 严格 / 128 | IFEval 触及上限 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 512 | 13 | 28 | 64 | 39.58% |
| 只移植注意力 | 23 | 455.5 | 14 | 35 | 43 | 47.66% |
| 注意力加四分之一全 FFN 位移 | 20 | 367.5 | 13 | 46 | 22 | 46.35% |
| 注意力加同位移 FFN 输出 | 22 | 379 | 13 | 38 | 27 | 46.35% |
| 完整移植第 9–16 层 | 12 | 4 | 12 | 78 | 12 | 45.31% |

与同位移全 FFN 候选相比，输出限定候选保住了 GSM8K 原先答对的 20 道并额外答对 2 道，差值 **+6.25 个百分点**，同题配对 95% 区间 [0.00, +15.63]。MBPP 通过集合与 Code 和同位移候选完全一致，均为 13 道。两种 FFN 小步方案在 GSM8K 都有 6 道输出不超过 8 个词元，输出中位数仅相差 11.5。数学差异与过往完整移植引起的长度变化不处于同一量级。[数学与可执行代码逐题](ifeval_layer_output_preserve_coding_per_item.csv) · [生成长度与截断](ifeval_layer_output_preserve_decode.csv)

输出限定候选的 IFEval 比同位移全 FFN 少通过 8 道，差值 **−6.25 个百分点** [−11.72, −1.56]。在两者都以结束词元停止的 93 道里，全 FFN 小步通过 32 道，输出限定通过 28 道。相对 Code，输出限定仍多通过 10 道，提升 **7.81 个百分点** [2.34, 13.28]。同一总位移分配给 FFN 的不同位置，会在数学和指令之间重新分配收益。当前对照同时改变了门控与上投影的可用性以及下投影的位移预算，证据适用于这两个已构造的组合。[任务配对区间](ifeval_layer_output_preserve_paired.csv) · [IFEval 严格逐题](ifeval_layer_output_preserve_ifeval_per_item.csv) · [同题结束方式分组](ifeval_layer_output_preserve_ifeval_decode_pairs.csv)

新候选达到数学和 IFEval 两项门槛，执行代码仍差 1 道。数学增加的 2 道对应 6.25 个百分点，和 IFEval 减少的 8 道在等权综合上正好相抵。候选未达到联合晋级条件，独立留出未使用。[封存的晋级判定](ifeval_layer_output_preserve_decision.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_layer_output_preserve freeze
.venv/bin/python -m scripts.ifeval_layer_output_preserve export --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_output_preserve audit
.venv/bin/python -m scripts.ifeval_layer_output_preserve run --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_output_preserve report
~~~
