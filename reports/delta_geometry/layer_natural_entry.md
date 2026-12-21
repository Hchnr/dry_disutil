# 恢复自然数学入口的两行权重映射

原始 GSM8K 诊断中，Code 的 32 道回答均以 `Okay` 起始。第 9–16 层完整移植中，27 道以 `Answer` 起始，另外 5 道以 `Okay` 起始。上一轮写入外部推理前缀对应的十行读出权重，未能使候选生成该前缀。本轮把目标改为 Code 在相同算术提示下原有的 `Okay` 与 `Answer` 的分数差，只冻结一份双行候选。[前一轮读出入口对照](layer_reason_launch.md) · [本轮配置](../../configs/ifeval_layer_natural_entry.json)

## 事先确定的可行性门槛

构造 5 道拟合题和 3 道探查题，均是独立的合成算术题，用既有 GSM8K 诊断模板渲染。只有至少 4/5 道拟合、2/3 道探查同时满足 Code 首选 `Okay` 且完整移植首选 `Answer`，才允许拟合。实际所有拟合题和探查题均复现了这项分歧。两份模型各使用 1,023 个输入词元，共 **2,046** 个。合成原题与基准题面在规范化精确、整段嵌入和连续八词匹配下均零重合，校准没有提供数学题答案。[冻结序列及输入计数（公开摘要）](ifeval_layer_natural_entry_lock.public.json) · [逐题可行性证据](ifeval_layer_natural_entry_feasibility.json)

## 双行映射

把 Code 的 `Okay−Answer` logit 差作为目标，在完整移植的提示末态上拟合一个向量，将它加到 `Okay` 对应的读出行，从 `Answer` 行减去同一个向量。两位教师在合成代码、指令以及数学开头后的状态共同构成保护空间。使用固定岭系数和 BF16 落盘，没有在拟合后改变幅度或筛选候选。除两行读出权重外，模型继承完整层移植的全部权重，参数仍为 **7,298,011,136**，推理时使用原始提示及原解码器。

| 独立探查题 | Code 的分数差 | 原完整移植的分数差 | 双行编辑后的分数差 |
| --- | ---: | ---: | ---: |
| 墨水托盘 | +3.44 | −0.59 | +2.94 |
| 山毛榉框架 | +2.56 | −0.66 | +2.84 |
| 运河旗帜 | +2.63 | −1.28 | +2.22 |

三条探查都把 `Okay` 恢复成最大 logit。实际 BF16 位移平方为 **0.00249165**，两行相对 L2 位移约为 **2.95% / 3.00%**。这次直接检查首词元竞争，无需给定已验证但非自然启动的换行词元。[保护空间与探查分数](ifeval_layer_natural_entry_fit.json)

## 诊断

沿用分层 RoPE 与冻结的 GSM8K、MBPP、IFEval 诊断。独立评测的门槛仍为 GSM8K 至少 17/32、MBPP 至少 14/32、IFEval 严格至少 36/128 且相对 Code 的同题配对区间下端大于零。

| 模型 | GSM8K / 32 | GSM8K 输出中位词元 | MBPP 通过 / 32 | IFEval 严格 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 512 | 13 | 28 | 39.58% |
| 完整第 9–16 层移植 | 12 | 4 | 12 | 78 | 45.31% |
| 原模板自然入口双行映射 | 25 | 389.5 | 12 | 78 | 58.85% |

将已保存的生成文本重新分词后，完整移植的 GSM8K 开头为 `Okay` 5 道和 `Answer` 27 道，双行映射后的 32 道均为 `Okay`。完整移植在原 `Answer` 组答对 9/27，双行映射答对 22/27。原 `Okay` 组仍答对 3/5。全部 13 道净改善都出现在原本从 `Answer` 开始的题中，原 12 道正确题全部保留。相对同一完整移植，GSM8K 提升 **40.63 个百分点**，配对 95% 区间 **[25.00, 59.38]**。长度从中位 4 词元增至 389.5，至多生成 8 词元的题数从 27 降到 0。[首词元、重叠和同题配对证据](ifeval_layer_natural_entry_mechanisms.json) · [逐题生成评分](ifeval_layer_natural_entry_coding_per_item.csv)

IFEval 保持 **78/128**，128 道的原始生成文本和严格通过标志均逐题一致。执行代码的 32 份生成文本与完整移植逐字相同，仍为 **12 通过、9 执行异常、11 结果错误**。三项等权比完整移植高 **13.54 个百分点** [8.33, 19.79]。执行 MBPP 低于 14/32，独立留出未使用。[配对区间](ifeval_layer_natural_entry_paired.csv) · [IFEval 逐题](ifeval_layer_natural_entry_ifeval_per_item.csv) · [封存判定](ifeval_layer_natural_entry_decision.json)

执行异常中，一个可定向观察的机制是重复示例触发停止。在子列表最大长度题上，完整移植及本轮候选先复述示例，又生成一个 `# Example` 标记，固定解码在第 32 个词元停止。此时尚无函数定义，执行判为异常。仅注意力移植、同位移 FFN 移植及四分之一 FFN 中间候选都生成了函数并通过该题。这个失败与数学入口修复可独立区分，证据来自已经封存的实际执行记录。[程序失败及分支对照](ifeval_layer_natural_entry_mechanisms.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_layer_natural_entry freeze
.venv/bin/python -m scripts.ifeval_layer_natural_entry capture --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_natural_entry export
.venv/bin/python -m scripts.ifeval_layer_natural_entry audit
.venv/bin/python -m scripts.ifeval_layer_natural_entry run --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_natural_entry report
~~~
