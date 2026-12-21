# 注意力锚点加 IF 的 FFN 输出归一化增益

第 9–16 层的 IF 注意力移植在原诊断中得到 GSM8K 23/32、执行 MBPP 14/32 和严格 IFEval 35/128，距指令门槛差 1 道。此前将 FFN 下投影和输出归一化一起移植时，两者的作用没有分开。本轮只测试一个候选，把该注意力锚点中第 9–16 层的 FFN 后置 RMSNorm 增益换成 IF 的原始 BF16 权重。每层的门控、上投影和下投影均保留 Code。[注意力锚点](layer_branch_graft.md) · [之前的 FFN 输出联合移植](layer_output_preserve.md) · [本轮冻结配置](../../configs/ifeval_layer_ffn_norm_only.json)

构造使用 **0 个输入词元**。权重形状和原始提示、解码、执行代码及指令评分均固定。该候选只改变 FFN 计算完成后的按维缩放，归一化计算和注意力已登记的分层 RoPE 一并沿用原实现。仍按 GSM8K 17/32、MBPP 14/32、IFEval 36/128 及 IFEval 对 Code 同题配对 95% 区间下端大于零的冻结门槛晋级。[候选张量清单](ifeval_layer_ffn_norm_only_lock.json)

8 张增益向量共有 32,768 个 BF16 坐标，Code 与 IF 实际只在 **201 个坐标**上不同，占 **0.61%**。移植的平方位移为 **9.524×10⁻⁶**。落盘审计确认 8 张增益逐字节与 IF 一致，其余 347 张权重逐字节与注意力锚点一致，参数总数为 **7,298,011,136**。[逐层实际位移](ifeval_layer_ffn_norm_only_energy.json) · [落盘逐字节审计](ifeval_layer_ffn_norm_only_tensor_audit.json)

## 真实生成

| 模型 | GSM8K / 32 | MBPP 通过 / 32 | IFEval 严格 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 13 | 28 | 39.58% |
| 只移植注意力 | 23 | 14 | 35 | 47.66% |
| 注意力加 FFN 输出增益 | 21 | 13 | 32 | 43.75% |

相对注意力锚点，数学有 2 道转正、4 道转错，差值 −6.25 个百分点 [−21.88, +9.38]。开头为 `Okay` 的题数从 31 增至 32，说明只改起始词不能预测本轮的数学得分。MBPP 唯一判分变化是 Lucas 递推题。两个版本都生成了完整函数、在 96 词元处正常停止，错误版本把递推中两个系数互换。两份模型的 23/32 道代码文本逐字相同。这个结果显示，在同样的注意力和 FFN 三个投影下，少量通道增益也足以改变一次具体程序的逻辑选择。[逐题数学与代码](ifeval_layer_ffn_norm_only_coding_per_item.csv) · [程序执行变化](ifeval_layer_ffn_norm_only_mechanisms.json)

IFEval 严格减少 3 道，差值 **−2.34 个百分点**，同题配对 95% 区间 [−5.47, 0.00]。MBPP 和 IFEval 都低于原晋级门槛，未使用独立留出。[同题配对结果](ifeval_layer_ffn_norm_only_paired.csv) · [IFEval 逐题](ifeval_layer_ffn_norm_only_ifeval_per_item.csv) · [封存判定](ifeval_layer_ffn_norm_only_decision.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_layer_ffn_norm_only freeze
.venv/bin/python -m scripts.ifeval_layer_ffn_norm_only export
.venv/bin/python -m scripts.ifeval_layer_ffn_norm_only audit
.venv/bin/python -m scripts.ifeval_layer_ffn_norm_only run --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_ffn_norm_only report
~~~
