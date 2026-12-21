# 从保住执行代码的锚点迁移指令首个自然分岔

第 9–16 层的 IF 注意力移植得到 GSM8K 23/32、执行 MBPP 14/32、严格 IFEval 35/128。加入 FFN 的五种方式在同一道代码诊断产生了逐字相同的错误程序。本轮从注意力锚补充指令能力，保留它的整段 Code FFN 及其他权重。编辑范围只允许最后一个 Transformer 块的下投影。[注意力锚](layer_branch_graft.md) · [FFN 干预的代码轨迹对照](layer_channel_graft.md)

此前的格式行实验根据人工续写在固定 26 个词元上拟合读出。随后两处 FFN 实验拟合人工续写的教师残差，未带来独立格式收益。全网络和末层小步对照使用教师权重方向。本轮的目标由两模型自然贪心选择产生，在它们仍共享的输入历史上读取各自选择的两个词元分差。[格式行实验](format_calibration.md) · [两处 FFN 格式移植](upstream_format.md) · [末层权重方向对照](final_output_layer_rope.md)

## 冻结构造

注意力锚与原始 IF 教师接收同一条合成指令，使用原直接应答模板。每条序列最多观察前 16 个贪心决策，碰到原结束词元即停止。每条最多取首次出现不同首选词元的一处。两模型对各自选择的优势都需至少 0.125 logits。在弱分岔之后的词元不进入拟合。拟合 4 条指令，另保留 2 条；4 条代码和 4 条数学各自分成 2 条保护、2 条独立验证。首次模型前向前缩小指令样本数和搜索窗口，以在 2,048 个模型输入词元内保留原完整模板。合成提示与原诊断和正式提示去重，检查归一化全文、整段嵌入和连续 8 词。[冻结样本与门槛](../../configs/ifeval_instruction_branch.json) · [输入与实现锁（公开摘要）](ifeval_instruction_branch_lock.public.json)

以 IF 选择词元对锚选择词元的分差为目标，期望 IF 首选领先 0.25 logits，单点改变量截在 3.0 logits。通过末层分支归一化和模型最终归一化的解析雅可比，把分差约束映射到最后一个 FFN 的下投影。约束解的输入因子位于代码和数学拟合激活的正交补，输出因子由两个词元的实际读出差确定。所有系数一次求得，写回现有稠密 BF16 权重，推理继续使用同一个模型。[解析求解方法与此前代码前缀实验](rollout_margin.md)

独立指令至少要有 2 个合格的自然分岔、两处都向 IF 的选择移动，并使 BF16 分差平方误差减少至少 10%。独立代码和数学各自全词表 KL 上限为 0.005 nats/token，首词元必须一致。更新相对下投影的 L2 上限 1%。通过后，先在保留合成指令上读取候选自然生成，再按原协议跑固定的 32 道数学、32 道可执行代码和 128 道指令。正式门槛沿用数学 17/32、执行代码 14/32、严格指令 36/128，且指令相对 Code 的配对 95% 区间下端大于零。

## 合成自然分岔与 BF16 重放

注意力锚和 IF 实际分别前向 1,162 和 581 个词元，共 **1,743**。4 条拟合和 2 条独立指令的第一次分岔都出现在首词元。注意力锚用 Okay 开始解释题意，IF 从分隔符、标签文本或载荷开始。两个模型的输出有明确风格差异，IF 在保留例子中仍可能漏掉内容或用错 JSON 结构，分岔编辑针对读出选择。[前向收据](ifeval_instruction_branch_capture.json) · [分岔、逐序列重放与筛查](ifeval_instruction_branch_feasibility.json)

| 独立合成测试 | 注意力锚分差 | 候选实际 BF16 分差 | 移动 |
| --- | ---: | ---: | ---: |
| JSON 颜色数组 | −14.4375 | −12.1875 | +2.250 |
| 定长消息与开头标签 | −7.7500 | −6.6250 | +1.125 |

两处累计平方误差从 18.00 降到 4.078，降低 **77.34%**。这里的目标是每处相对原分差增加 3.0，两处首词元的排序均尚未交换。独立代码和数学的全词表漂移分别为 **0.00001447** 和 **0.00010752** nats/token，4 条非指令探针首词元逐条保持。下投影的实际 BF16 平方位移为 0.019629，相对 L2 为 **0.100%**。候选通过冻结的方向与保护筛查，随后使用原诊断做端到端检验。

两条保留指令在候选的独立贪心前向中，前 16 个词元均与注意力锚完全相同。候选重放又使用 212 个词元，合成校准和验证总计 **1,955**。保存检查点共 **7,298,011,136** 参数，除最后一层下投影外，其余 354 张权重逐字节等于注意力锚。[候选自然前缀和落盘审计](ifeval_instruction_branch_candidate_probe.json)

## 原协议真实生成

| 模型 | GSM8K / 32 | MBPP 执行通过 / 32 | IFEval 严格 / 128 | IFEval 达上限 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 13 | 28 | 64 | 39.58% |
| 完整 IF 教师 | 9 | 15 | 106 | 1 | 52.60% |
| 仅 IF 注意力锚 | 23 | 14 | 35 | 43 | 47.66% |
| 注意力锚加自然分岔映射 | 24 | 14 | 34 | 39 | 48.44% |

执行代码 32 道的判分逐题相同，30 道生成文本逐字相同，之前易受 FFN 修改影响的递推题仍通过。数学多答对 1 道，提升 3.13 个百分点，配对 95% 区间 [0.00, +9.38]。原通过题全部保留，中位生成长度由 455.5 降至 442.5 个词元，两模型各有 12 道触及上限。

严格指令有 2 道转正、3 道转错，相对注意力锚变化 −0.78 个百分点 [−4.69, +2.34]，相对 Code 提高 4.69 个百分点 [+0.78, +9.38]。触及上限由 43 道减少到 39 道。两模型均以结束词元终止的 78 道中，正确数由 25 降至 24。三项等权提高 0.78 个百分点 [−1.04, +3.39]，变化由新增的数学正确题贡献。正向迁移保留了执行代码判分，独立合成分差的改善未增加这批指令的通过数。严格指令差 2 道达到晋级门槛，独立留出未使用。[数学与执行代码逐题](ifeval_instruction_branch_coding_per_item.csv) · [指令逐题](ifeval_instruction_branch_ifeval_per_item.csv) · [配对区间](ifeval_instruction_branch_paired.csv) · [结束方式配对](ifeval_instruction_branch_ifeval_decode_pairs.csv) · [冻结判定](ifeval_instruction_branch_decision.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.ifeval_instruction_branch freeze
.venv/bin/python -m scripts.ifeval_instruction_branch capture --device cuda:5
.venv/bin/python -m scripts.ifeval_instruction_branch export --device cuda:5
.venv/bin/python -m scripts.ifeval_instruction_branch probe --device cuda:5
.venv/bin/python -m scripts.ifeval_instruction_branch run --device cuda:5
.venv/bin/python -m scripts.ifeval_instruction_branch report
~~~
