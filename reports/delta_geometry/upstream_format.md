# 两千词元内的 FFN 格式行为移植

以代码教师 Code 为锚，尝试把 IF 教师的格式行为写入第 28、31 层 FFN 的下投影。两处干预均使用原模型维度和现有算子。上一轮编辑输出词元行时，格式拟合在新合成格式上的改善很小。本轮检验在更早的残差流里拟合教师差值，是否能保持代码能力并扩大指令收益。[上轮结果](format_calibration.md) · [本轮冻结配置](../../configs/ifeval_upstream_format.json) · [生成参照与校准预算锁](ifeval_upstream_format_lock.json)

## 输入、权重编辑与对照

冻结六对同载荷合成提示，每对包含一个格式要求版本和一个直接应答版本。两位教师分别做 12 条带人工响应前缀的因果前向，各用 996 输入词元，合计 **1,992**。四对提供 27 个拟合位置，两对提供 12 个合成探查位置。校准内容已与 GSM8K、MBPP、HumanEval、IFEval 的诊断或正式题面核验，规范化精确匹配、完整提示嵌入、共享连续八词均为零。[合成输入与独立性审计（公开摘要）](ifeval_format_calibration_lock.public.json)

在每个位置分别求两位教师的格式与普通提示在 FFN 后的残差差值，再取 IF 与 Code 的差。以 Code 的下投影输出为线性化点，经后置 RMSNorm 的切空间将目标折回下投影输出。输出方向限制在 IF 相对 Code 的矩阵增量的前 64 个左奇异向量张成的子空间，拟合解在 Code 普通提示 FFN 输入的正交补内做岭回归。谱截断、拟合范围、矩阵和干预预算先于生成冻结。

| 变体 | 同一组矩阵的更新 |
| --- | --- |
| 格式差值拟合 | 联结每个输入状态和对应的两教师格式差，在预定子空间内求解 |
| 同块直接插值 | 将这两张矩阵从 Code 向 IF 移动，不使用校准前向 |
| 同块打乱 | 用相同的输入状态、目标向量和约束，循环打乱状态与目标配对 |

三份检查点各有 **7,298,011,136** 参数。逐张矩阵匹配落盘后的实际 BF16 改变量平方范数，分别约为 0.01494524 和 0.01568699。权重字节审计确认三份检查点都只改两张下投影，其余权重保持逐字节一致。[检查点字节审计](ifeval_upstream_format_tensor_audit.json)

## 局部回放

| FFN 下投影 | 评测位置 | 未编辑残差 RMS | 格式拟合 | 同块直接插值 | 同块打乱 |
| --- | --- | ---: | ---: | ---: | ---: |
| 第 28 层 | 拟合 | 0.161447 | 0.161228 | 0.161448 | 0.161438 |
| 第 28 层 | 新合成格式 | 0.179685 | 0.179653 | 0.179684 | 0.179676 |
| 第 31 层 | 拟合 | 0.296666 | 0.296178 | 0.296666 | 0.296654 |
| 第 31 层 | 新合成格式 | 0.325192 | 0.325123 | 0.325176 | 0.325181 |

格式拟合在 FP32 中把更新限制在预定的 IF 输出子空间。保存为 BF16 后，两处实际改动能量在该子空间内的比例是 64.0%、72.2%，其余约 36%、28% 出现在子空间外。同块直接插值的子空间内比例是 9.2%、13.3%，同块打乱则是 64.1%、70.1%。格式拟合在新合成格式中的两处残差 RMS 分别降低约 0.018%、0.021%。回放固定各层编辑前的 Code 输入，并用改动后的单层算子计算；整网行为由真实生成检验。[逐矩阵实际能量、残差与普通提示漂移](ifeval_upstream_format_local_replay.json)

对同一批冻结状态计算一阶 RMSNorm 的乐观上界，额外前向为零。用权重位移范数乘目标在权重空间的梯度范数，限制残差平方和能降低的幅度。新合成格式上，即使允许任意输入和输出方向，相同位移能降低的残差 RMS 至多为 **3.33% / 4.88%**。精确保留普通拟合输入后，相应的上界为 **2.36% / 4.17%**。实际拟合还远低于这两个上界。当前位移和所在层限制了局部可恢复幅度，方向选择和校准泛化仍有可能影响这段差距。上界描述固定状态的一阶近似。[局部上界及假设](ifeval_upstream_format_local_bound.json)

## 真实生成

按分层 RoPE、固定解码预算和原诊断切片评测。晋级要求 GSM8K 至少 17/32、MBPP 至少 14/32、IFEval 严格至少 36/128，且 IFEval 相对 Code 的配对 95% 区间下端高于零。正式 GSM8K、HumanEval 和 IFEval 的独立留出只在候选全部达标后执行。

| 模型 | GSM8K / 32 | MBPP / 32 | IFEval 严格 / 128 | IFEval 触及上限 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 13 | 28 | 64 | 39.58% |
| IF 教师 | 9 | 15 | 106 | 1 | 52.60% |
| Code、IF 等权均值 | 11 | 14 | 96 | 5 | 51.04% |
| 格式差值拟合 | 22 | 12 | 27 | 54 | 42.45% |
| 同块直接插值 | 17 | 13 | 30 | 57 | 39.06% |
| 同块打乱 | 19 | 14 | 28 | 62 | 41.67% |

正确配对的拟合比 Code 多答对 4 道 GSM8K，差值为 +12.50 个百分点，95% 同题配对区间 [0.00, +28.13]。相对同能量打乱，数学差值 +9.38 个百分点 [−3.13, +21.88]，MBPP 少通过 2 道，IFEval 少通过 1 道，IFEval 差值 −0.78 个百分点 [−4.69, +3.13]。相对 Code，格式拟合触及 IFEval 生成上限的题数少了 10 道，严格正确数少 1 道。三组均未晋级，本轮封存了诊断结果，未运行独立留出。[冻结的晋级判定](ifeval_upstream_format_decision.json) · [同题配对区间](ifeval_upstream_format_paired.csv)

| 候选 | IF 对而 Code 错的 82 题中恢复 | 原 Code 答对后变错 | 两位教师都错而候选答对 | 相对 Code 的 IFEval 增益 | 三候选同时 95% 的单侧上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 格式差值拟合 | 1 | 3 | 1 | −0.78 个百分点 | +3.13 个百分点 |
| 同块直接插值 | 2 | 1 | 1 | +1.56 个百分点 | +4.69 个百分点 |
| 同块打乱 | 2 | 2 | 0 | 0.00 个百分点 | +3.13 个百分点 |

按相同题目配对 bootstrap，并对三个冻结候选用 Bonferroni 校正，诊断中最乐观的收益上限仍低于晋级所需的 **+6.25 个百分点**。这批 128 道题显示 IF 提供了大量 Code 未掌握的行为，当前两处 FFN 的小幅移植只能取回极少一部分。上限适用于这三份检查点及当前诊断口径。[指令迁移与上限计算结果](ifeval_upstream_format_transfer_bounds.csv) · [IFEval 逐题](ifeval_upstream_format_ifeval_per_item.csv) · [GSM8K 和 MBPP 逐题](ifeval_upstream_format_coding_per_item.csv)

## 复现

使用已有分层 RoPE 的 Code、IF、均值参照和上轮冻结的六对合成输入。新实验首次运行时冻结并捕获，后续可直接校验原捕获并导出权重。诊断分别沿用同一 GSM8K 32、MBPP 32、IFEval 128 和评测模板。

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_upstream_format freeze
.venv/bin/python -m scripts.ifeval_upstream_format capture olmo-code --device cuda:4
.venv/bin/python -m scripts.ifeval_upstream_format capture olmo-if --device cuda:5
.venv/bin/python -m scripts.ifeval_upstream_format export --device cuda:5
for model in code-if-upstream-fit code-if-upstream-copy code-if-upstream-shuffle; do
  .venv/bin/python -m scripts.ifeval_upstream_format run "$model" --device cuda:5
done
.venv/bin/python -m scripts.report_ifeval_upstream_format
.venv/bin/python -m scripts.report_ifeval_upstream_local_bound
~~~
