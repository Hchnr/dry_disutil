# 按代码续写的功能方向移植 Math 的完整 FFN 通道

The/Let 候选在原诊断完整正确多三道数学，执行代码仍逐题等于原 Code 的 13 道。为寻找能补代码能力的改动，这次保留这个候选的末层和词表读出，在第 24 层试搬完整的 Math SwiGLU 中间通道。这个位置恰在前一轮后八层注意力内容投影之前，通道选择依据代码参考继续的局部功能效应。[实体阶段锚](math_phase_the_let.md) · [后八层内容投影对照](math_content_circuit.md)

## 冻结构造

新编六条 Python 参考轨迹与四段算术保护轨迹，共 **1,240** 前向输入词元，其中代码 752、保护数学 488。六个参考程序均先执行全部断言。另保留四条 Python 与三条算术题，做固定参考继续与自然生成的两类测试。训练、保护与本地测试互相检查，全部构造和本地测试也对原始 32+32 核查。文本精确、整段嵌入和共享连续八词均为零。评测题不参与选通道。[构造、保护和本地探针](../../configs/math_code_channel_swap.json) · [指纹、选取规则和数据锁（公开摘要）](math_code_channel_swap_lock.public.json)

以已有 The/Let 实体的状态为共同输入，计算第 $j$ 个 Math 通道替换原通道的精确局部残差 $\delta r_j = d_{M,j}z_{M,j} - d_{C,j}z_{C,j}$。每个 $z_j$ 由本教师的 gate 行与 up 行构成 SwiGLU 乘积，$d_j$ 为本教师的 down 列。对六条训练代码，取真实参考继续的对数概率梯度 $g$，用单位词元平均 $g^\top\delta r_j$ 估计该通道对继续生成正确程序的局部作用。

只有局部得分为正、且数学保护状态的单位词元平方扰动不大于代码状态的通道有资格参与。从高至低复制最多 64 个通道的完整 gate 行、up 行和 down 列。每组直接取 Math 的已有 BF16 位。其余模型权重，尤其 The/Let 数学阶段映射所在的末层，保留原锚。实体参数仍为 **7,298,011,136**。单通道估计用于选择局部支持，最终按实际静态模型生成评估。[计算与实体实现](../../scripts/math_code_channel_swap.py)

## 选中通道和独立程序探针

第 24 层 11,008 个通道中，有 1,831 个满足两条功能条件，按预锁排序复制 64 个。拟合的程序继续含 **291** 个位置，保护算术推导含 **114** 个位置。选中通道逐项扰动平方能量之和，数学侧约为代码侧的 **10.1%**。原拟合程序上的一阶预测仅为 **+0.000307 nats/词元**。三张张量合计改变 **434,867** 个 BF16 坐标，其余 **352 张**连同末层阶段权重沿用上述锚点。[选择、落盘和本地逐题（公开摘要）](math_code_channel_swap_probes.public.json)

独立四个程序的正确参考继续 NLL 均下降，均值从 **0.605148** 降到 **0.602639 nats/词元**。这四个自由生成程序在锚点和候选上逐字一致，均执行通过，四题已在锚点上达到满分。三道独立算术的原数字正确均为 2/3，三个输出均触顶，只有一道的生成文本变化。[同题参考继续与实际输出（公开摘要）](math_code_channel_swap_probes.public.json)

## 原诊断的实体效果

| 每项 32 道 | 原 Code | 新版 Math | The/Let 锚点 | 完整通道候选 |
| --- | ---: | ---: | ---: | ---: |
| 数学原数字提取 | 18 | 17 | 19 | 18 |
| 数学非截断数字正确 | 12 | 16 | 15 | 13 |
| 数学标准标记正确 | 9 | 0 | 9 | 9 |
| 数学触顶 | 20 | 16 | 17 | 19 |
| MBPP 执行通过 | 13 | 12 | 13 | 14 |

候选保住原 Code 与锚点共同通过的全部 13 个程序，新增 `mbpp-val-529`。同样在 96 词元停止，原 Code、原 Math 和锚点都生成 `2 * J(n−1) + J(n−2)`，候选从提示注释起改生成 `J(n−1) + 2 * J(n−2)`，随后正式函数通过全部断言。MBPP 共有 28/32 道程序文本逐字与锚点相同。执行净增 **3.13 个百分点**，同题配对 95% 区间 [0.00, +9.38]。[原执行器结果、配对和输出指纹](math_code_channel_swap_scores.json)

相对锚点，数学原数字新增 2 道、丢失 3 道，差值 **−3.13 个百分点**，区间 [−15.63, +9.38]。非截断正确少 2 道，相对原 Code 仍多 1 道。候选在这个 Math/Code 组合中通过两项开发阈值。数学与代码的原指标等权为 **50.00%**，锚点同为 **50.00%**，原 Code 为 **48.44%**。实体按原门槛进入单独的正式比较。[数学及代码逐题](math_code_channel_swap_scores.json)

## 新增通过程序的固定前缀复查

在 `mbpp-val-529` 的真实代码生成位置，交叉重放锚点与候选各自产生的前缀。用锚点原先写出的错误提示时，正确实现首词元对错误实现的对数概率差是 **−0.375**，完整候选在同一前缀上为 **−0.3125**。用候选先前写出的正确提示时，这个差值分别变为 **+4.9844** 和 **+4.9688**。只移植 gate/up 或只移植 down 的局部对照也有同一模式。这个个例中，两份权重都跟随较早的公式提示，变化主要出现在生成代码前的推导。固定前缀比较来自已观察到的题目，适用范围为该题。[四种权重与前缀的配对明细](math_code_channel_recurrence.json) · [复查脚本](../../scripts/audit_code_channel_recurrence.py)

## 独立 MBPP 测试题

从作者发布的原版 500 道测试题固定选取 128 道。按题号哈希排序，排除与 MBPP 开发题、HumanEval、构造与保护程序重复的题干或连续八词，筛去含额外测试准备代码、断言不足或原参考无法通过该执行器的题目。入选的原参考均通过同一沙箱。三份原权重和输入在评估前锁定，这批题不参与选通道。[MBPP 作者的划分](https://github.com/google-research/google-research/blob/f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/README.md) · [测试版本、题号和排除记录（公开摘要）](math_code_channel_mbpp_lock.public.json)

| 模型 | 真实执行通过 / 128 |
| --- | ---: |
| 原 Code | 44 |
| The/Let 锚点 | 44 |
| 完整通道候选 | 43 |

相对原 Code，候选新增 3 道、丢失 4 道，配对差 **−0.78 个百分点［−4.69, +3.13］**。相对直接锚点新增 1 道、丢失 2 道，配对差 **−0.78 个百分点［−3.13, +1.56］**。固定开发题的新增程序在这个测试样本上未转化为总体提升。[原执行结果和逐题配对](math_code_channel_mbpp_scores.json) · [复查脚本](../../scripts/eval_code_channel_mbpp.py)

三道相对锚点改变通过状态的题里，游程编码题改用了断言需要的计数、值顺序并补全解码函数。Pell 数题从简洁的递推提示变为持续列举数列，耗尽生成长度。最大数题把原先的排序实现改成按位数展开特例，同样触顶。这些是固定权重的自由生成结果。[逐题执行记录](math_code_channel_mbpp_scores.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.math_code_channel_swap freeze
.venv/bin/python -m scripts.math_code_channel_swap construct --device cuda:4
.venv/bin/python -m scripts.math_code_channel_swap run --device cuda:4
.venv/bin/python -m scripts.math_code_channel_swap report
~~~

完整输出和清单位于 `results/ifeval_fusion/math_code_channel_swap/`，生成采用原分层 RoPE、贪心、批 24、数学 512/代码 384 词元与原执行器。开发晋级门槛为数学 17/32 和程序 14/32。

独立复查读取作者固定版本的 `mbpp/mbpp.jsonl`，保存为 `data/diagnostics/mbpp_author_full.jsonl`。依次以 `freeze`、`run <模型名> --device cuda:设备编号` 和 `report` 调用 `scripts.eval_code_channel_mbpp`。三份模型名是 `olmo-code`、`math31-the-let-phase-on-code`、`math31-code-gated-channels`。完整输出位于 `results/ifeval_fusion/math_code_channel_mbpp/`。[锁定语料和校验值（公开摘要）](math_code_channel_mbpp_lock.public.json)
