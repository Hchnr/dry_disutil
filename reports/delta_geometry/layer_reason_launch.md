# 整层移植的推理入口读出修复

第 9–16 层完整移植在 128 道不重叠的 GSM8K 题上，原提示答对 43 道，外加已固定的十词元推理开头后答对 112 道，等长中性开头只答对 30 道。本轮把推理开头对应的读出调整写进模型权重，以原有提示、解码和评分检测自然生成中的变化。[固定预填机制实验](graft_math_prefill/README.md) · [冻结的单候选规则](../../configs/ifeval_layer_reason_launch.json)

## 参数映射

保留第 9–16 层完整 IF 移植的全部中间计算，将验证过的开头拆成十个已有词元。用不同于正式评分模板的独立合成数学提示进行因果前向，为每一步记录当前隐藏状态、对应词元分数和其他词元中的最高分。在合成数学拟合位置，用受约束的最小二乘为每步词元拟合所需增量。将合成代码、指令和数学开头之后的隐藏状态放入零空间保护。构造同时限定每行相对范数，过程中不提供数学答案。

共 16 条合成提示、**943 个输入词元**，与各基准的题文精确、整段和连续八词比对均零重合。固定十行中实际变化九行，落盘上共有 36,008 个坐标变化，权重位移平方为 0.55947238。只有开头对应的换行行触及预设相对范数上限。其余 354 个张量逐字节与完整移植锚点一致。模型仍有 **7,298,011,136** 参数，无提示预填、外部路由或新的推理算子。[合成输入与重合核验（公开摘要）](ifeval_layer_reason_launch_lock.public.json) · [拟合记录](ifeval_layer_reason_launch_fit.json) · [落盘权重审计](ifeval_layer_reason_launch_tensor_audit.json)

## 看见前缀后的转移与第一步入口

| 合成数学状态 | 各阶段目标词元原 top-1 | 编辑后 top-1 | 第一步编辑后 top-1 | 十步均为 top-1 的文档 |
| --- | ---: | ---: | ---: | ---: |
| 拟合 5 条，50 个条件状态 | 20/50 | 45/50 | 0/5 | 0/5 |
| 探查 3 条，30 个条件状态 | 12/30 | 25/30 | 0/3 | 0/3 |

表中每一步都以真正的目标词元作为已知历史。它检验后续转移学到了多少。真实生成还需要首先跨过入口竞争。保护用到的 88 个拟合状态在 BF16 回放中没有改变首选词元，40 个合成探查保护状态变化 1 个，发生在数学推理开头之后。[固定状态逐项回放](ifeval_layer_reason_launch_fit.json) · [逐阶段统计](ifeval_layer_reason_launch_entry.json)

候选封存后，另外用 Code 对相同的五条合成探查提示前向一次，共 **237 个输入词元**，只做入口诊断。首个换行词元的余量是其 logit 减去该位置最高的其他词元 logit。

| 合成探查 | Code 与整层移植的共同最高竞争词元 | Code 换行余量 | 整层移植换行余量 | 编辑后换行余量 |
| --- | --- | ---: | ---: | ---: |
| 电表计费 | `Okay` | −8.25 | −8.03 | −1.38 |
| 期刊装箱 | `###` | −10.78 | −10.72 | −2.31 |
| 路灯检查 | `Okay` | −9.11 | −9.61 | −0.94 |
| 代码补全 | `def` | −11.70 | −11.72 | −12.39 |
| 精确文本指令 | `Okay` | −16.13 | −14.70 | −15.24 |

三个合成数学提示上，Code 和移植模型提示末态的余弦为 **0.984–0.998**，两者读出权重也相同，交叉读出复现相同的竞争词元。三条数学探查均未把换行选为第一步，这个瓶颈在该合成小组中共享。原 GSM8K 诊断的生成文本却呈现不同分布：Code 的 32 道题全部以 `Okay` 起始，完整移植及本轮候选均有 27 道以 `Answer` 起始、5 道以 `Okay` 起始。这组合成探查没有复现原提示下的首词元竞争变化。[探查余量、竞争词元和交叉读出](ifeval_layer_reason_launch_entry.json)

## 原协议真实生成

| 模型 | GSM8K / 32 | GSM8K 输出中位词元 | MBPP 通过 / 32 | IFEval 严格 / 128 |
| --- | ---: | ---: | ---: | ---: |
| Code | 18 | 512 | 13 | 28 |
| 完整第 9–16 层移植 | 12 | 4 | 12 | 78 |
| 固定读出入口修复 | 11 | 4 | 13 | 79 |

真实原提示下没有生成完整的十词元推理开头，数学答案文本与基线有 29/32 逐题完全相同。相对完整移植，数学少通过 1 道，代码和指令各多通过 1 道，三项等权差值为 **+0.26 个百分点**，同题 95% 配对区间 [−2.86, +3.39]。固定联合门槛有两项未达到，独立留出未使用。[配对区间](ifeval_layer_reason_launch_paired.csv) · [数学和代码逐题](ifeval_layer_reason_launch_coding_per_item.csv) · [IFEval 逐题](ifeval_layer_reason_launch_ifeval_per_item.csv) · [封存判定](ifeval_layer_reason_launch_decision.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_layer_reason_launch freeze
.venv/bin/python -m scripts.ifeval_layer_reason_launch capture --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_reason_launch export
.venv/bin/python -m scripts.ifeval_layer_reason_launch audit
.venv/bin/python -m scripts.ifeval_layer_reason_launch run --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_reason_launch report
.venv/bin/python -m scripts.report_ifeval_layer_reason_entry --device cuda:5
~~~
