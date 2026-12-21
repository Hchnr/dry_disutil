# 第 9–16 层注意力与 FFN 的同位移对照

完整移植 IF 的第 9–16 层后，IFEval 从 Code 的 28/128 提升到 78/128，同时 GSM8K 从 18/32 降到 12/32，MBPP 从 13/32 降到 12/32。本轮用两个同参数候选，检验在相同的实际 BF16 权重位移下，哪条残差分支对指令跟随、作答长度和程序正确性的影响更大。[上一轮完整移植结果](layer_graft.md) · [本轮冻结配置](../../configs/ifeval_layer_branch_graft.json)

## 权重构造

OLMo 3 先将注意力输出做归一化，再加到残差流。随后将 FFN 输出做归一化，再加到残差流。注意力候选包含 Q、K、V、O 投影、Q/K 归一化和该分支输出的归一化，每层共 7 张量。FFN 候选包含门控、上投影、下投影和 FFN 输出的归一化，每层共 4 张量。各候选只移动第 9–16 层所选分支中的权重，其余从 Code 检查点读取。两个候选均使用原模型维度和稠密 BF16 参数。

两个分支的共同位移预算是完全移植时较小的分支平方范数。注意力直接用 IF 端点。FFN 从 Code 向 IF 乘一个全分支公用的系数，并在 BF16 落盘后衡量位移。初次导出没有找到满足容差的单一缩放系数。大量教师间只差一个 BF16 表示间隔的坐标，在系数约 0.5 时跨过舍入中点，导致总位移跳过目标。在运行任何诊断前，冻结了固定种子的端点选择规则。先保留最终二分的两个相邻系数，只对其 BF16 表示发生变化的坐标决定选哪个端点。各张量按同一个比例填补跳变区间里的能量，避免分别调整各层的系数。这两份检查点构建用到 **0 个校准输入词元**。[分支张量和来源锁](ifeval_layer_branch_graft_lock.json)

| 移植分支 | 允许改动的参数 | 实际发生变化的参数 | 整支复制的位移平方 | 本轮落盘的位移平方 |
| --- | ---: | ---: | ---: | ---: |
| 注意力 | 536,969,216 | 346,889,586 | 3.089680 | 3.089679708 |
| FFN | 1,082,163,200 | 495,755,620 | 7.063149 | 3.089679684 |

FFN 在系数 0.50000763 与 0.50000858 之间，位移平方从 **2.704625** 跳到 **4.232118**。两个 BF16 端点共有约 **1.61 亿**坐标不同，其中约 **4,062 万**个选了上端。导出后两支实际位移的相对误差约 **7.7×10⁻⁹**。完全复制时两分支的位移平方之和是 **10.152829**，与上一轮整层实测一致。注意力的 V、O 投影占该支位移能量的 **58.3%**。相等的是总权重位移。两支涉及的参数数量和单坐标扰动分布不同。[逐张量 BF16 位移与舍入记录](ifeval_layer_branch_graft_energy.json)

## 评测口径

沿用分层 RoPE 和原有生成、提取及评分协议，使用 GSM8K 32 道、MBPP 32 道、IFEval 128 道。原 Code、IF、均值和完整第 9–16 层移植复用已校验的逐题档案。GSM8K 阅读正确数和生成长度，MBPP 使用执行验证，IFEval 使用严格指令评分并记录触及上限。门槛维持 GSM8K 至少 17/32、MBPP 至少 14/32、IFEval 至少 36/128 且相对 Code 的同题 95% 区间下端大于零。

两份检查点均有 **7,298,011,136** 参数。重新读取已落盘权重后，注意力候选的 56 张选择张量均逐字节与 IF 一致，其余 299 张逐字节与 Code 一致。FFN 候选只在规定的 32 张张量内选择冻结的两个物理端点，其余 323 张逐字节与 Code 一致。[落盘权重审计](ifeval_layer_branch_graft_tensor_audit.json)

## 真实生成

| 模型 | GSM8K / 32 | GSM8K 输出中位词元 | MBPP 通过 / 32 | IFEval 严格 / 128 | IFEval 达上限 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 512 | 13 | 28 | 64 | 39.58% |
| IF 教师 | 9 | 4 | 15 | 106 | 1 | 52.60% |
| Code、IF 等权均值 | 11 | 4 | 14 | 96 | 5 | 51.04% |
| 完整移植第 9–16 层 | 12 | 4 | 12 | 78 | 12 | 45.31% |
| 只移植注意力 | 23 | 455.5 | 14 | 35 | 43 | 47.66% |
| 同位移移植 FFN | 19 | 512 | 13 | 32 | 45 | 41.67% |

注意力候选的 GSM8K 相对 Code 多对 7 道、少对 2 道，净增 **5 道**，准确率差为 +15.63 个百分点，配对 95% 区间 [−3.13, +34.38]。MBPP 保住 Code 的全部 13 道通过题，另通过 1 道。两支的 GSM8K 中位输出仍是数百词元，未复现完整移植的 4 词元作答。[生成长度与截断](ifeval_layer_branch_graft_decode.csv) · [数学及程序执行逐题](ifeval_layer_branch_graft_coding_per_item.csv)

注意力候选的 IFEval 比 Code 多通过 **7 道**，提升 **5.47 个百分点**，配对 95% 区间 [+1.56, +10.16]。在两者都以结束词元停止的 53 道里，注意力候选通过 19 道，Code 通过 14 道。FFN 相对 Code 提升 **3.13 个百分点** [0.00, +7.03]。等位移的注意力相对 FFN 高 **2.34 个百分点** [−0.78, +6.25]，当前样本对哪支指令迁移更强仍缺少明确区分。IF 答对而 Code 答错的 82 道题，注意力和 FFN 分别恢复 5 和 4 道，完整移植此前恢复了 47 道。[同题配对区间](ifeval_layer_branch_graft_paired.csv) · [IFEval 逐题](ifeval_layer_branch_graft_ifeval_per_item.csv) · [同题结束方式分组](ifeval_layer_branch_graft_ifeval_decode_pairs.csv) · [教师互补题恢复](ifeval_layer_branch_graft_transfer_bounds.csv)

注意力候选的诊断三项等权比 Code 高 **8.07 个百分点** [1.82, 14.33]。注意力通过了数学、代码和 IFEval 配对区间门槛，严格答对 35 道，距冻结的 36 道还差 1 道。FFN 的代码和指令均低于门槛。两候选均未晋级，独立留出未使用。完整移植与任一分支在总改动幅度和同时作用的路径上都有区别；完整移植的较大指令收益还需要区分剂量与分支交互。[封存的晋级判定](ifeval_layer_branch_graft_decision.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_layer_branch_graft freeze
.venv/bin/python -m scripts.ifeval_layer_branch_graft export --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_branch_graft audit
.venv/bin/python -m scripts.ifeval_layer_branch_graft run code-if-graft-attention --device cuda:4
.venv/bin/python -m scripts.ifeval_layer_branch_graft run code-if-graft-ffn --device cuda:5
.venv/bin/python -m scripts.report_ifeval_layer_branch_graft
~~~
