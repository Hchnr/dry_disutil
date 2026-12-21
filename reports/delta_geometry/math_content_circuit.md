# 后段注意力内容投影能否转移 Math 的作答收束

在固定 32 道数学上，新版 Math 完整正确 16 道，原 Code 完整正确 12 道。上一轮把半剂量 Math 增量加到全部注意力与 FFN 投影后，两个实体都由原 Code 的 18/32 数字提取降到 12/32。本轮检验较早完整作答是否随 Math 层内的注意力内容读取移动。[完整教师对照](math_code_revision_diagnostic.md) · [上一轮实体融合](math_code_axis_merge.md)

## 唯一候选和反向对照

冻结后四分之一即第 25–32 层为干预区域。候选在原 Code 上把这八层的 V 与 O 原始 BF16 权重逐位换成新版 Math，共 16 张张量。Q/K、归一化、FFN、其他层和词表头沿用原 Code。对照在新版 Math 上反向换入同位置的 Code V/O，仅做独立探针。两者参数均为 **7,298,011,136**，用同一个静态检查点处理所有任务，使用零校准词元。[预锁方案和输入（公开摘要）](math_content_circuit_lock.public.json) · [源配置](../../configs/math_content_circuit.json)

本轮开发诊断前锁定六条独立算术和四条程序题，原始输入合计 943 词元。对原 GSM8K、MBPP、HumanEval、IFEval 以及前次教师试验的六加六批次检查，文本精确、全文包含、共享连续八词均为零。程序参考先用原执行器验证四组断言。合成题只做测量，权重构造由固定矩阵位置决定。候选另外跑原始固定的 32 道数学和 32 道程序，沿用分层 RoPE、BF16、贪心、批 24、数学 512/代码 384 词元与原评分。反向对照留在合成探针。[原始诊断协议（公开摘要）](math_code_revision_diagnostic_lock.public.json)

## 作答阶段和激活的测法

每条合成数学用原始提示自由作答，记录自然结束、触顶、原数字提取和答题标记。另给同一个模型依次强制读取未完成的验算前缀、已经算出答案的前缀、已写明最终答案的前缀。在前两种状态比较继续复核与进入正式答案的两个固定续写的每词元平均对数概率，另在最后一种状态测 EOS 相对最强非停止词元的分差。代码同时记录自由执行和固定正确函数体的 NLL，定位内容移植对程序路径的副作用。

在每个固定前缀终点记录第 25–32 层 O 线性投影输出，计算它在原 Code 到新版 Math 实际输出差向量上的标量投影，除以该差向量的平方范数。正向为 1 表示完整复现该方向的教师分量。反向以 Math 到 Code 为参照。原生前向和自由生成均采用分层 RoPE。激活的方向变化、读出分差、实际停止和执行通过逐层核对。[实验实现](../../scripts/math_content_circuit.py)

## 原始 32+32 的真实结果

| 每项 32 道 | 原 Code | 新版 Math | Math 后段 V/O 移植 |
| --- | ---: | ---: | ---: |
| 数学原数字提取 | 18 | 17 | 16 |
| 数学非截断数字正确 | 12 | 16 | 11 |
| 数学标准标记正确 | 9 | 0 | 6 |
| 数学触及长度上限 | 20 | 16 | 21 |
| MBPP 执行通过 | 13 | 12 | 12 |

将上一轮全部投影的半剂量改为后段 V/O 整体复制，数学数字提取由 12 道升至 16 道，代码由 13 道降至 12 道。相较原 Code，本轮数学数字提取新增 4 道、丢失 6 道，差值为 **−6.25 个百分点**，配对 95% 区间为 [−25.00, +12.50]。非截断数学无新增、少 1 道，执行程序亦无新增、少 1 道。未达预锁门槛 **17/32 数学、14/32 代码**。[本轮逐题与配对结果](math_content_circuit_scores.json) · [全部投影半剂量结果](math_code_axis_merge.md)

`gsm_diag-969` 和 `gsm_diag-4443` 是新版 Math 独有的完整正确。候选恢复了原提取器的数字 81 和 33，但两道仍触顶，原 Code 的生成途中也已写过 81 和 33。两道的差异来自截断位置附近的验算内容。`gsm_diag-6301` 两教师完整给出 55，候选计算出 55 后开始新一轮复核，在长度上限处被提取为 5。后三条响应区分了推导中写到正确数字、抽取时取到该数字和最终收束三种现象。[逐题正误和终止方式](math_content_circuit_scores.json)

候选唯一新增的执行失败为 `mbpp-val-540`。原 Code 在循环中计算频次最小值前用 `min = n`，新版 Math 与候选都用 `min = 0`，使最小值无法随正频次更新。候选保存了整体频次算法，也复现了供体在关键初始化上的执行错误。原 Code 通过全部断言，候选生成的程序返回错误答案。[真实执行逐题](math_content_circuit_scores.json)

在已评分的这道程序上做事后只读重放。给四个模型原 Code 的真实生成前缀，截在 `min =`。原 Code 对 ` n` 与数字路径首个空格的分差是 **+0.0625**，候选为 **−0.03125**，贪心的首选也从 ` n` 变成空格。在原 Math 和候选自己的真实前缀上，候选也选择数字路径的空格。候选在原 Code 前缀对完整 ` n\n` 的对数概率仍比完整 ` 0\n` 高 **0.608**，表明错误发生在更早的贪心分叉。此次只读分析未改权重，也未用于挑选候选。[三个真实前缀及词元级重放](math_content_circuit_code_replay.json)

## 独立合成题的分相证据

| 模型 | 六题数学数字正确 | 数学非截断正确 | 四题代码执行通过 | 已解相对未解的答句优势变化 | 已写最终答案后 EOS 分差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原 Code | 1 | 0 | 1 | −0.214 | +3.270 |
| 新版 Math | 3 | 1 | 0 | +0.221 | +6.540 |
| Math 后段 V/O 移植到 Code | 3 | 1 | 1 | −0.192 | +3.625 |
| Code 后段 V/O 移植到 Math | 2 | 1 | 0 | +0.215 | +6.528 |

答句优势以 `The final answer is` 与 `Let me double-check` 两条固定续写的平均每词元对数概率差衡量，后一阶段减前一阶段。两个交叉对照的变化方向均跟随接收者。已写明最终答案后，四模型在六条同前缀上均优先选 EOS，Math 的优势约是原 Code 的两倍。合成 `velvet-gate` 上候选确有一次自然收束，397 词元正确结束，原 Code 触顶，新版 Math 用 496 词元正确结束。在这一小样本上看到个别实际迁移，原大样本的总体收束仍下降。[自然作答、固定前缀与运行指纹](math_content_circuit_probes.json)

第 32 层的 O 输出在正向移植后，只得到 Math 教师差方向的 **11.9%**（数学已解）、**13.2%**（数学已写答案），代码参照前缀则得到 **24.7%**。反向是 **12.9%**、**16.6%**、**23.0%**。因此复制了同一组矩阵，状态空间的实际移动仍随接收者和当前任务而异。更强的移动出现在代码探针中，原诊断也观察到供体的代码初始化错误随候选出现。每模型使用 5,029 个受控前向输入词元作诊断，权重构造保持零校准。[逐层状态与受控制输出](math_content_circuit_probes.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.math_content_circuit freeze
.venv/bin/python -m scripts.math_content_circuit export
.venv/bin/python -m scripts.math_content_circuit run --device cuda:4
.venv/bin/python -m scripts.math_content_circuit probe --device cuda:4
.venv/bin/python -m scripts.math_content_circuit report
.venv/bin/python -m scripts.math_content_circuit_code_replay --device cuda:4
~~~

完整响应和检查点摘要位于 `results/ifeval_fusion/math_content_circuit/`，两个实体按预锁公式可从本地教师重新构建。
