# 同一推导下的数学作答阶段与 FFN 权重映射

两位教师在已经写出正确结果后，仍可能对进入答案行和继续复核有不同偏好。本轮使用一个匹配对照来测量这种差异。每对输入中的故事前提与推导逐字相同，只换题目所问的量。一个问题所求的量在当前推导中已经算出，另一个问题仍缺后续一步。这样可以控制最后一个数字、标点和推导文本。[自然生成的阶段分析](math_natural_finalization.md) · [固定词元与实验锁](math_phase_transfer_lock.json)

## 从配对差值直接更新一张权重

构造使用 **12 对合成数学状态、4 条合成代码前缀**。额外留出 **8 对数学状态、4 条代码前缀**做局部诊断，这部分权重拟合不使用。合成题面同冻结 GSM8K、MBPP、HumanEval 数据查重，共检查 43,316 个构造配对和 30,940 个局部诊断配对，未见精确匹配、全文包含或连续八词匹配。两位教师对 48 条输入使用相同词元 ID。构造读取 **5,364 个模型输入词元**，每条按对应模型输入计一次，无教师生成和反向更新。[样本及预算](../../configs/math_phase_transfer.json) · [重叠检查](math_phase_transfer_lock.json)

定义答案候选集合为 The、Therefore、Thus、Answer、So，复核集合为 Let、I、Now、Wait、We，以两组下一词元 logits 的均值差作为局部读数。对每位教师，在同一推导上计算已解和未解状态的读数差。将 Math 的差减去 Code 的差，并截在 ±3 logits 内，作为已解状态的目标位移。目标可能为负。

取原 Code 最后一层 SwiGLU 的下投影输入作键，用同层分支 RMSNorm 和末端 RMSNorm 的雅可比转置将目标分差映回下投影原输出。对保护代码及未解状态的键做正交投影，在剩余空间做岭回归，得到一项加到原下投影的低秩更新。保留原通道与所有层维度。用落盘 BF16 误差做两次固定的残差修正。零空间保护有模型知识编辑的先例，本实验的监督量来自同源教师对同一推导的阶段配对差。[算子实现](../../src/drydistill/phase_transfer.py) · [AlphaEdit](https://arxiv.org/abs/2410.02355)

## 实体和任务结果

218 个保护位置在设定容差下给出 216 维保护空间。求解后只有最后一层下投影改变，更新 Frobenius 范数为该矩阵原范数的 **0.397%**，其余 **354** 张权重逐值一致，参数总量仍为 **7,298,011,136**。BF16 修正后，局部目标误差平方和从首轮的 **162.80 降至 27.74**。四条独立代码前缀的下一词元首选全部保留，最大的全词表 KL 为 **0.0003223 nat**。[局部测量与落盘审计](math_phase_transfer_probes.json)

| 已解减未解的平均起始词差 | 原 Code | 新版 Math | 融合学生 |
| --- | ---: | ---: | ---: |
| 12 对构造状态 | +1.629 | +1.096 | +1.112 |
| 8 对独立状态 | +0.795 | +0.556 | +0.526 |

宽泛词集合测到的 Math 阶段差比 Code 小，配对映射按预先固定的有符号目标缩小了 Code 的差。独立状态也出现相同方向的变化。实际 32 道数学的数字正确数从 Code 的 **18 降至 16**，正常结束且正确的 **12 道逐题相同**。32 道代码的执行通过数从 **13 降至 12**，少了一道原本通过的题。局部代码前缀上的低 KL 和首选一致不足以预测整段代码执行。实体未达到数学 **17/32**、代码 **14/32** 的既有开发线。[逐题、配对区间与晋级判定](math_phase_transfer_scores.json)

对失去的执行题 MBPP 540 事后固定真实输出前缀，在 `min =` 下比较正确的 ` n` 与数字路径的首差词元。给原 Code 的前缀时，原权重和新权重分差分别为 **+0.0625 和 +0.09375**，均走向正确变量。给学生的前缀时，两份权重的分差都是 **−0.0625**，均走向数字路径。这两条前缀在此前的解释注释不同，直到初始化位置的程序正文相同。这个反事实将该题的分岔定位在先前生成的文本，与早期 V/O 干预在同前缀上直接翻转局部分差的情况可区分。[原样前缀的四种交叉重放](math_phase_code_branch.json) · [此前 V/O 的同前缀对照](math_content_circuit_code_replay.json)

## 同一答案和复核原句的分解

另以固定的 The final answer is 和 Let me double-check 重放两种配对设计。在保持问题、改变推导进度的六组旧探针上，句点与换行能够合并成单个 BPE 词元。复查同时记录原来的指定词元切分和规范切分，后者才与自然文本编码一致。以下使用规范切分，已解与未解两边的候选句都从相同题面前缀分岔。[旧探针和候选句（公开摘要）](math_content_circuit_lock.public.json) · [复查锁与计分](math_phase_continuation_audit.json)

| 配对设计 | 模型 | 首差词元分差变化 | 整句每词元分差变化 | 去掉首词元后的每词元分差变化 |
| --- | --- | ---: | ---: | ---: |
| 同题改变推导进度 | Code | +0.510 | −0.244 | −0.496 |
| 同题改变推导进度 | Math | +1.473 | +0.283 | −0.113 |
| 同推导改变所求的量 | Code | −0.234 | +0.044 | +0.137 |
| 同推导改变所求的量 | Math | +0.454 | +0.204 | +0.120 |

这里的变化均为已解减未解，正值代表作答相对复核更占优。同题推进时，Code 的首词元趋势和整句趋势符号相反。同推导换问题的八对样本中，对题目配对重采样 10,000 次，Math 相对 Code 的首差词元变化为 **+0.688 [0.346, 1.152]**，整句每词元变化为 **+0.159 [−0.073, 0.359]**。两组宽泛起始词均值的教师差点估计为 **−0.240 [−0.474, 0.018]**。这些量各自刻画了不同的解码决策，宽泛平均值的排序不能代替实际候选的分岔。[逐词元分解和规范切分脚本](../../scripts/audit_math_phase_continuations.py)

## 复现

~~~bash
export PYTHONPATH=src:. OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.math_phase_transfer freeze
.venv/bin/python -m scripts.math_phase_transfer construct --device cuda:5
.venv/bin/python -m scripts.math_phase_transfer run --device cuda:5
.venv/bin/python -m scripts.math_phase_transfer report
.venv/bin/python -m scripts.audit_math_phase_continuations --device cuda:6
~~~

实体位于 /tmp/dry_disutil_20261218/math_phase_transfer/，逐题生成原文存于 results/ifeval_fusion/math_phase_transfer/。
