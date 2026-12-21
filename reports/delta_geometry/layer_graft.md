# 直接移植八个完整 Transformer 层

前一轮同范数的小幅 FFN 移植只拿回了极少的 IF 专长。本轮检验 Code 与 IF 的差异是否能通过更完整的层级移植保留。以 Code 为底，把八个完整 Transformer 层的权重直接换成 IF 的原始 BF16 张量。四种相邻候选分别覆盖第 1–8、9–16、17–24、25–32 层。逐一构造分散的对照，用相同数量的六个滑窗层、两个全局层，匹配实际 BF16 权重改动的平方范数。[上一轮 FFN 结果](upstream_format.md) · [本轮配置](../../configs/ifeval_layer_graft.json)

## 入选规则

设每层的权重位移为 $E_l=\|W_l^\mathrm{IF}-W_l^\mathrm{Code}\|_F^2$。对连续八层逐个核查可匹配对照。最初每个区间固定取两层，在尚未运行校准前向时，纯权重检查已显示最前八层无法满足这个条件。因此在校准前冻结回退规则，维持八层、两种注意力层的数量和 0.5% 的位移容差，将可选范围放宽到覆盖至少三个区间、每个区间至多四层。仍无法配对的相邻候选在校准前排除。连续或分散均直接复制源权重，位移无需通过插值缩放匹配。

六条独立合成题包括三条代码表达式和三条简短格式要求。各有两条用于选择和一条保留作探查。用统一短模板进行教师强制，计算目标回答及结束标记的平均负对数似然。每份模型消耗 128 输入词元，10 份的预算为 1,280。与 GSM8K、MBPP、HumanEval 和 IFEval 比对，规范化精确匹配、完整提示嵌入、连续共享八词均为零。[校准输入、基准独立性和预算锁（公开摘要）](ifeval_layer_graft_lock.public.json)

在相邻候选中，先筛出代码拟合损失相对 Code 不高于 0.1 nats/词元的区间，再选其中格式拟合损失最低者。若全部不够，按格式损失与正的代码损失增量之和选一个诊断对照，并标记触发回退。保留探查题、分散对照的损失和正式诊断成绩均不影响选择。只把选出的相邻候选及其预先确定的分散对照送入原 GSM8K、MBPP 和 IFEval 诊断。门槛仍是至少 17/32、14/32、36/128 且 IFEval 对 Code 的配对区间下端大于零。

## 权重和校准结果

32 层各比较 11 张实际存储的 BF16 张量。按每层 202,391,552 个参数计算，教师间的逐参数差值 RMS 在 **7.26×10⁻⁵ 至 8.11×10⁻⁵** 之间。相邻四区的平方位移分别为 **9.3525、10.1528、10.0928、10.0744**。第一区的临近分散对照在放宽后仍相差 0.851%，超过 0.5%，因此在任何校准前向前退出。其余三个区间都有接近精确的对照。[逐层实际位移](ifeval_layer_graft_weight_energy.json) · [配对与排除记录](ifeval_layer_graft_geometry.json)

三对候选及两位教师完成 48 次前向，实际用 **1,024 输入词元**。三个相邻候选都通过代码拟合损失门槛；按冻结规则选第 **9–16** 层，相邻对照对应的分散层为 **6、8、13、15、18、19、28、31**。实际平方位移分别是 10.15282899、10.15286629，相差 **0.000367%**。

| 模型 | 格式拟合 NLL | 保留格式 NLL | 代码拟合 NLL | 保留代码 NLL |
| --- | ---: | ---: | ---: | ---: |
| Code 教师 | 2.811 | 3.670 | 3.252 | 2.925 |
| IF 教师 | 1.131 | 1.313 | 2.288 | 1.906 |
| 第 9–16 层 | 1.635 | 2.545 | 2.840 | 2.520 |
| 同位移分散层 | 2.111 | 2.908 | 2.914 | 2.575 |

相邻移植在保留格式上比同位移分散对照再降 0.363 nats/词元，提供了区分移植位置的短程信号。保留格式只有一条。两种移植的代码 NLL 均低于 Code 教师，真实 MBPP 却各少通过一题。当前短代码损失未能预测这两份检查点的功能正确性。[全部模型与逐题校准结果](ifeval_layer_graft_calibration.json)

## 真实生成

两份 BF16 检查点均为 **7,298,011,136** 参数。每份的 88 张替换张量逐字节与 IF 一致，其他 267 张张量逐字节与 Code 一致。[检查点字节核验](ifeval_layer_graft_tensor_audit.json)

| 模型 | GSM8K / 32 | MBPP / 32 | IFEval 严格 / 128 | IFEval 触及上限 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 13 | 28 | 64 | 39.58% |
| IF 教师 | 9 | 15 | 106 | 1 | 52.60% |
| Code、IF 等权均值 | 11 | 14 | 96 | 5 | 51.04% |
| 第 9–16 层 | 12 | 12 | 78 | 12 | 45.31% |
| 同位移分散层 | 16 | 12 | 59 | 21 | 44.53% |

相邻移植的 IFEval 比 Code 提升 **39.06 个百分点**，同题 95% 配对区间 [30.47, 47.66]。分散移植提升 **24.22 个百分点** [15.63, 32.03]。相邻移植比同位移分散对照高 **14.84 个百分点** [6.25, 23.44]。在两者都以结束词元停止的 100 道题中，相邻移植通过 61 道，分散对照通过 48 道，整体 19 道的差值有 13 道出现在这个子集。IF 教师答对而 Code 答错的 82 道题，相邻和分散分别取回 47、32 道。[配对区间](ifeval_layer_graft_paired.csv) · [严格通过逐题](ifeval_layer_graft_ifeval_per_item.csv) · [教师互补题恢复数](ifeval_layer_graft_transfer_bounds.csv)

GSM8K 的中位生成词元数从 Code 的 **512** 变成相邻移植的 **4**，与 IF 教师相同。分散移植的中位数是 **284.5**。在同一批 32 题上，相邻移植比同位移分散移植少生成词元的有 15 道，其余 17 道相同。分散移植答对、相邻移植答错的 7 道中，均能在相邻移植的 4 词元回答中提取明确数字，其中 6 道的分散输出更长。相邻移植多答对的 3 道，分散移植都在 512 词元处触及上限且缺少答案标记。相邻移植相对分散的数学正确率差是 −12.50 个百分点，95% 配对区间 [−31.25, +6.25]。输出长度和正确率均来自同一批次观察，改变输出长度对答案能力的因果影响仍未知。[长度及同题对照](ifeval_layer_graft_decode.csv) · [GSM8K 停止方式与正确率配对](ifeval_layer_graft_gsm_decode_pairs.csv)

**层位置对指令迁移有实测影响。** 两种移植具有几乎相同的 BF16 权重总位移，但相邻组合既保留了更多 IF 的指令行为，也更接近 IF 的简短数学作答。两组均未达到 GSM8K 和 MBPP 的联合门槛，独立留出未用于本轮。[晋级判定](ifeval_layer_graft_decision.json) · [数学与代码逐题](ifeval_layer_graft_coding_per_item.csv)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_layer_graft freeze
.venv/bin/python -m scripts.ifeval_layer_graft geometry --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_graft calibrate --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_graft export
.venv/bin/python -m scripts.ifeval_layer_graft run code-if-graft-contiguous --device cuda:4
.venv/bin/python -m scripts.ifeval_layer_graft run code-if-graft-spread --device cuda:5
.venv/bin/python -m scripts.report_ifeval_layer_graft
~~~
