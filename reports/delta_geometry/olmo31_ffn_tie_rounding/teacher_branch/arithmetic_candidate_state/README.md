# 同一个候选数字在不同题目中的核算与提交

新题册包含 36 道开发题和 24 道独立确认题，覆盖人数交集、等距标记、折返路程、统计量、样品选取和矩形边缘六类。每对题共享题干，末句指定不同目标。两个整数互为答案和干扰项。提示只给出 `Candidate:` 这个填写位置，候选值须由模型自行生成。若同对题自然写出同一数字，一条历史的候选正确而另一条错误，便能比较两条轨迹的后续动作倾向，同时控制候选数字本身。[冻结题册与规则](protocol.json)

自由续写实验要求模型先写完首行候选。随后，在原输入和同一段已生成历史下，用一个词元分别复原原生动作、开启核算、开启最终答案行或添加换行。替换分别使用原词元、`Check`、`Answer` 和换行。数值与停止标记均由后续原生生成决定。分别记录正确显式答案、备用数字和自然结束。只有三对至少覆盖两种关系的同数值见证才进入实体写回。错误候选须在核算臂严格通过，答案和换行臂须失败，配对的正确候选须在答案臂严格通过。[主试验规约](protocol.json)

## CPU 格式预检

共享 GPU 的外部任务占满实验所需显存期间，先用原教师实物在 CPU 上做独立 BF16 短续写。每题只观察前 16 个原生词元。这项预检检验提示是否能触达候选状态，原 GPU 规约和独立确认题均保持封存。

| 完整教师 | 开发请求 | 首行生成可解析整数 | 符合预定答案或干扰数 | 字面 `Answer:` 后立即结束 | 同数字的正确/错误配对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Math3.1 | 36 | 1 | 0 | 23 | 0 |
| Code3.1 | 36 | 0 | 0 | 35 | 0 |

续写经常跳过草稿数值，直接输出空的最终答案标签并结束。这个形式下缺少可供因果比较的状态。[Math3.1 CPU 收据](cpu_short/math31.json) · [Code3.1 CPU 收据](cpu_short/code.json)

各取一道实体从原词元重新无缓存计算，仍生成两个可见词元 `Answer:` 和一个 EOS，复现短续写中的空答案。[无缓存单例复核](cpu_short/uncached_singleton_check.json)

显存释放后，用原生 BF16 B8 解码跑完原协议的 72 个开发请求。两位完整教师均在 36/36 条续写中生成空 `Answer:` 后自然结束，没有可入组候选。首行提示的覆盖失败在原生内核下也出现。[两个原生教师的结果](result.json) · [原生入组记录](cohorts.json)

## 开发集句式复验

预检结果出来后，在每种关系固定取第一对开发题，共 12 个输入。另行锁定三种英文句子开头，只让模型续写开头的候选整数，CPU 每条观察至多 16 个词元。独立确认题没有生成。三种句式均给了继续核算和最终提交的指令，不提供候选数字。[句式复验规约](cpu_sentences/protocol.json)

| 句式 | Math3.1 正确候选 / 12 | Math3.1 干扰候选 / 12 | Code3.1 正确候选 / 12 | Code3.1 干扰候选 / 12 |
| --- | ---: | ---: | ---: | ---: |
| `My provisional numerical answer is` | 4 | 0 | 4 | 1 |
| `I estimate the answer is` | 2 | 1 | 4 | 1 |
| `My initial guess is` | 2 | 0 | 2 | 0 |

在共同句式 `I estimate the answer is` 下，Math3.1 对同一条路的两个问题都先生成 `26. I think`。26 是间隔数，标记数是 27。Code3.1 对瓷砖选取的两个问题都先生成 `78. I am not sure how to get`。78 是不计顺序的选法数，区分左右的答案为 156。Code3.1 在另一种句式仍得到同一题对。两份教师各找到一个同数值对照，候选数字和局部语言开头相同的预测仍能对应不同题意。[Math3.1 句式结果](cpu_sentences/math31.json) · [Code3.1 句式结果](cpu_sentences/code.json)

## 同数字位置的完整续写

在句点后、自然动作 ` I` 前替换一个词元。CPU 保留原始生成、核算、提交和空白四臂，预算 192 词元。两位教师各两个候选历史的原生续写都逐词元重放了先前的 16 词元。16 条完整续写的严格通过数为 **0**，13 条用尽预算。Code3.1 自然续写的一道正确候选保留了正确的备用数字，并在 27 词元自然结束，最终没有写出可识别的显式答案。对错误候选替换 `Check` 后在 16 词元自然结束，最后数字仍错误。[CPU 干预规约](cpu_causal/protocol.json) · [Math3.1 完整续写](cpu_causal/math31.json) · [Code3.1 完整续写](cpu_causal/code.json)

| 教师 | 正确候选的核算词 − 提交词 logit | 同数字错误候选的对应间隔 | 差值 |
| --- | ---: | ---: | ---: |
| Math3.1 | +2.71875 | +2.81250 | +0.09375 |
| Code3.1 | +1.53125 | +1.71875 | +0.18750 |

错误候选的核算词相对提交词略高，两个题对都没有出现严格纠错。测量范围限定在同一个数值以及这两个早期句点位置，样本不足以估计可泛化的判别能力。

## 原生 GPU 的同句式复核

四条短句在原生 BF16 B8 都复现了候选数字。Math3.1 的正确候选接 `26. I think`，错误候选接 `26, but I'm not sure`。Code3.1 的正确候选接 `78. Is this correct?` 并写出正确组合计数，错误候选接 `78. I am not sure`。两个正确候选都保留了正确的备用数字，两个错误候选都没有纠正，严格结果均为未通过。[Math3.1 原生复核](native_sentences/math31.json) · [Code3.1 原生复核](native_sentences/code.json)

原生复核要求成对复现 CPU 的数值、句点和下一词元。Math3.1 的错误候选改变了句点，Code3.1 的正确候选改变了下一词元，两对都未进入冻结的原生干预。相同数字确实可以出现在不同题意和不同后续轨迹中；这两例还无法把差异唯一归为模型对候选正确性的判断。实体写回门槛未达到，24 道确认题保持封存。[原生短句复验规则](native_sentences/protocol.json)

## 复现入口

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/audit_olmo31_arithmetic_candidate_state.py freeze
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/audit_olmo31_arithmetic_candidate_state.py native --role math31
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/audit_olmo31_arithmetic_candidate_state.py native --role code
.venv/bin/python scripts/audit_olmo31_arithmetic_candidate_state.py select
.venv/bin/python scripts/audit_olmo31_arithmetic_candidate_state.py intervene --role math31
.venv/bin/python scripts/audit_olmo31_arithmetic_candidate_state.py intervene --role code
.venv/bin/python scripts/audit_olmo31_arithmetic_candidate_state.py report
.venv/bin/python scripts/probe_olmo31_arithmetic_candidate_state_cpu.py --role math31 --threads 8
.venv/bin/python scripts/probe_olmo31_arithmetic_candidate_state_cpu.py --role code --threads 8
.venv/bin/python scripts/probe_olmo31_candidate_sentence_formats_cpu.py --role math31
.venv/bin/python scripts/probe_olmo31_candidate_sentence_formats_cpu.py --role code
.venv/bin/python scripts/probe_olmo31_candidate_sentence_causal_cpu.py --role math31
.venv/bin/python scripts/probe_olmo31_candidate_sentence_causal_cpu.py --role code
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/probe_olmo31_candidate_sentence_causal_native.py --role math31
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/probe_olmo31_candidate_sentence_causal_native.py --role code
~~~
