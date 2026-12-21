# 用代码输入子空间约束 FFN 移植

上一轮对第 9–16 层只移植 FFN 输出，GSM8K、执行 MBPP 和 IFEval 诊断分别为 22/32、13/32、38/128。本轮只冻结一个候选，保留同一个完整 IF 注意力锚点与同一份 FFN 输出增量方向，再投影掉会扰动锚点所见代码状态的部分。FFN 输出归一化使用注意力锚点的权重，使下投影上的保护能够延伸到归一化后的残差增量。[原输出限定对照](layer_output_preserve.md) · [冻结配置](../../configs/ifeval_layer_code_guard.json)

## 校准与权重投影

只在注意力锚点上对独立合成代码做六次因果前向，捕获第 9–16 层下投影输入。四段用来确定受保护空间，消耗 152 个输入词元。另两段仅用于探查，消耗 74 个词元。实际总量为 **226 个输入词元**。对 GSM8K、MBPP、HumanEval 和 IFEval 的提示，规范化精确匹配、整段嵌入、连续八词匹配均为零。[校准输入、审计与计数（公开摘要）](ifeval_layer_code_guard_lock.public.json) · [前向回执](ifeval_layer_code_guard_capture.json)

把某层捕获的代码状态作为行向量堆成矩阵 $Z$，并令 $U$ 的列向量构成这些输入方向的正交基。以此前已落盘的下投影增量 $\Delta$ 为起点，对每层做 $\Delta' = \Delta(I-UU^\mathsf{T})$。各层拟合状态的有效秩均为 149。共用一个全局正标量仅调整幅度，再用固定方式选择最后两个 BF16 端点之间的坐标。所需 FFN 位移平方取自上一轮实际落盘的完整输出分支。本轮达到 **1.7657874428**，目标是 **1.7657874488**，相对差约 **3.4×10⁻⁹**。权重形状保持原样，仍为 **7,298,011,136** 参数。[逐张量物理位移与回放](ifeval_layer_code_guard_energy.json)

## BF16 舍入对保护的影响

| 代码状态 | 原未保护的位移 RMS 范围 | 投影后、舍入前的位移 RMS 范围 | BF16 落盘后的位移 RMS 范围 | 落盘扰动相对原扰动，逐层比例均值 |
| --- | ---: | ---: | ---: | ---: |
| 152 个拟合位置 | 4.07×10⁻⁴–1.17×10⁻³ | 9.66×10⁻¹²–2.66×10⁻¹¹ | 2.14×10⁻⁴–6.15×10⁻⁴ | 54.6% |
| 74 个探查位置 | 4.22×10⁻⁴–1.14×10⁻³ | 2.53×10⁻⁴–5.79×10⁻⁴ | 3.08×10⁻⁴–7.94×10⁻⁴ | 72.0% |

这里比较的是固定锚点状态下，下投影产生的归一化前扰动。拟合位置在 FP32 更新表示中接近零，落盘后约保留原扰动的一半。探查位置仍保留原扰动的约七成。这个差距给出了当前 BF16 处理下能实现的局部保护程度。真实生成还包含各层输入随候选权重改变的效应。

## 评测口径

沿用分层 RoPE、原 GSM8K/MBPP/IFEval 提示和评分。晋级仍要求 GSM8K 至少 17/32、MBPP 至少 14/32、IFEval 严格至少 36/128，且 IFEval 对 Code 的同题 95% 区间下端大于零。

## 真实生成

| 模型 | GSM8K / 32 | GSM8K 输出中位词元 | MBPP 通过 / 32 | IFEval 严格 / 128 | IFEval 触及上限 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 512 | 13 | 28 | 64 | 39.58% |
| 完整注意力锚点 | 23 | 455.5 | 14 | 35 | 43 | 47.66% |
| 未保护的同位移输出移植 | 22 | 379 | 13 | 38 | 27 | 46.35% |
| 保护代码输入空间 | 20 | 398 | 13 | 35 | 32 | 43.49% |

相对未保护的输出移植，保护候选的 MBPP 通过集合逐题相同，且与 Code 的 13 道通过题一致。GSM8K 保住了同位移候选的 20 道正确题，另有 2 道变错，差值 **−6.25 个百分点**，同题配对 95% 区间 [−15.63, 0.00]。IFEval 相对未保护候选少 3 道，差值 **−2.34 个百分点** [−6.25, +0.78]。两者都正常结束的 89 道 IFEval 各答对 29 道。触及输出上限的数量从 27 增至 32。三项诊断等权差值为 **−2.86 个百分点** [−6.25, −0.26]。[真实生成配对区间](ifeval_layer_code_guard_paired.csv) · [数学与执行代码逐题](ifeval_layer_code_guard_coding_per_item.csv) · [IFEval 逐题和停止方式分组](ifeval_layer_code_guard_ifeval_decode_pairs.csv)

落盘审计确认候选只改了 8 张下投影，其余 347 张逐字节等于注意力锚点。局部投影减小了合成代码状态上的扰动，执行代码通过集合没有扩展。比较还包含把 FFN 输出归一化恢复到注意力锚点的变化，该项占上轮 FFN 位移能量约 0.00052%。本轮只达到数学和指令配对区间门槛，执行 MBPP 与严格 IFEval 均差 1 道。独立留出未使用。[落盘审计](ifeval_layer_code_guard_tensor_audit.json) · [封存的晋级判定](ifeval_layer_code_guard_decision.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_layer_code_guard freeze
.venv/bin/python -m scripts.ifeval_layer_code_guard capture --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_code_guard export --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_code_guard audit
.venv/bin/python -m scripts.ifeval_layer_code_guard run --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_code_guard report
~~~
