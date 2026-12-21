# 两千词元内的格式行为校准

在分层 RoPE 口径下，以原代码教师为锚。上一轮仅用权重选方向可以恢复部分数学诊断得分，指令跟随仍接近代码教师。本轮检查少量、结构明确的格式提示能否产生可迁移的输出方向。[权重方案开发结果](anchor_layer_rope.md) · [末层同预算对照](final_output_layer_rope.md)

## 预冻结的校准与对照

合成六组同载荷提示，每组一条要求特定格式、一条只要求输出载荷。拟合使用四组，另外两组只检查校准方向能否迁移到未拟合的格式。两位教师都接收相同的直接应答模板与人工给定的短响应前缀。每条输入只做一次完整因果前向，并在开始答题、格式前缀及结束位置读 logits。合计 **1,992 个模型输入词元**，包括模板和人工前缀，两位教师分别计数；校准阶段无生成续写和梯度。[合成提示和实验配置](../../configs/ifeval_format_calibration.json) · [冻结输入、词元计数和来源（公开摘要）](ifeval_format_calibration_lock.public.json)

审计覆盖 GSM8K 的 32 道诊断和 1,319 道正式题、MBPP 32 道诊断、HumanEval 164 道及 IFEval 541 道。对校准负载与这些题面比对，规范化精确匹配、校准提示整段嵌入、共享连续八词均为零。对话模板是固定的评测协议，不计入内容重合。本轮复用旧诊断参照，校准过程没有读取它们的得分作为拟合目标。

计算每个状态上“IF 的格式与普通提示 logits 差”减去“Code 的格式与普通提示 logits 差”，去除全词表共同平移，再取冻结的 26 个格式和停止词元行。以 Code 归一化后的隐藏状态为输入，在普通提示拟合状态的零空间内闭式求解岭回归。编辑范围只包含 Code 的 LM head 这组行。反事实对照保留同一批行与同一约束，循环打乱拟合状态和教师差值的配对。两组按实际 BF16 改动的平方范数匹配，再做真实生成。零空间的模型编辑约束已有先例，本轮检验的是能否用极少的非基准格式数据迁移 IF 行为。[ROME](https://arxiv.org/abs/2202.05262) · [AlphaEdit](https://arxiv.org/abs/2410.02355)

生成分别使用原 GSM8K 32 道、MBPP 32 道及 IFEval 128 道诊断。仍要求 GSM8K 至少 17 道、MBPP 至少 14 道、IFEval 严格至少 36 道，且 IFEval 相对 Code 的配对 95% 区间下端高于零，达到全部条件才进入独立留出。[此前锁定的开发判定](ifeval_anchor_layer_rope_decision.json)

## 校准结果

| 方法 | 拟合状态的 logits 残差 RMS | 保留格式的 logits 残差 RMS | 拟合普通状态的 logits 改动 RMS | 保留普通状态的 logits 改动 RMS |
| --- | ---: | ---: | ---: | ---: |
| 未编辑 Code | 2.4362 | 2.6221 | 0 | 0 |
| 格式差值拟合 | 0.2764 | 2.6111 | 0.00325 | 0.83656 |
| 同范数配对打乱 | 2.9409 | 2.8852 | 0.00409 | 0.61317 |

拟合用到 4 组提示中的 27 个前缀位置，保留的 2 组提供 12 个位置。拟合位置的残差降低约 88.7%，保留格式只降低约 0.4%。普通提示零空间能保护放入约束的状态，保留的普通状态仍出现可测漂移。两份编辑的实际 BF16 平方位移为 2.03389634 和 2.03389599。[校准统计](ifeval_format_calibration_fit.json) · [稀疏行字节审计](ifeval_format_calibration_tensor_audit.json)

## 真实生成

| 模型 | GSM8K / 32 | MBPP / 32 | IFEval 严格 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 13 | 28 | 39.58% |
| IF 教师 | 9 | 15 | 106 | 52.60% |
| Code、IF 等权均值 | 11 | 14 | 96 | 51.04% |
| 格式差值拟合 | 19 | 12 | 32 | 40.63% |
| 同范数配对打乱 | 21 | 4 | 29 | 33.59% |

实际校准消耗与冻结值一致，Code、IF 各前向 996 个词元、12 条序列。两个模型各有 7,298,011,136 参数，均只改 LM head 的 26 行。拟合对于 Code 的 IFEval 差值是 **+3.13 个百分点**，配对 95% 区间 [−0.78, +7.03]，三项等权差值为 **+1.04 个百分点** [−7.29, +9.11]。拟合的 MBPP 为 12 道、IFEval 严格为 32 道，分别低于冻结门槛 14 和 36。两个候选都未晋级，独立留出没有用于本轮候选。[同题配对区间](ifeval_format_calibration_paired.csv) · [冻结的晋级判定](ifeval_format_calibration_decision.json)

与同能量打乱相比，拟合多通过 8 道 MBPP，对应 **+25.00 个百分点** [9.38, 43.75]。打乱时 MBPP 有 15 道触及上限，拟合有 4 道，Code 有 3 道。配对信息在控制相同输出行和能量的情况下减轻了代码退化。对保留的合成格式，logits 差还没有可靠缩小，原诊断也没有确认指令跟随增益。当前结果支持用结构化数据约束这类编辑的副作用，尚未展示足够的跨提示行为迁移。[数学与代码逐题](ifeval_format_calibration_coding_per_item.csv) · [IFEval 逐题](ifeval_format_calibration_ifeval_per_item.csv)

## 复现

在仓库根目录保留上一轮的分层 RoPE 参照和锁，单独运行下列命令。校准结果一次生成，诊断按两个独立进程执行。

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_format_calibration freeze
.venv/bin/python -m scripts.ifeval_format_calibration calibrate --device cuda:5
.venv/bin/python -m scripts.ifeval_format_calibration run code-if-format-ridge --device cuda:4
.venv/bin/python -m scripts.ifeval_format_calibration run code-if-format-shuffle --device cuda:5
.venv/bin/python -m scripts.report_ifeval_format_calibration
~~~
