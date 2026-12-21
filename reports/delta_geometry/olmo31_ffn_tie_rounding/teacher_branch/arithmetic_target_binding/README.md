# 先绑定目标列，再比较算术交接

封存了 32 道算术开发题和 24 道确认题。每对题的应用事实、两个列名和两列实际数值相同，只改变最终索取哪列。开发集用 Amber 和 Blue，并在不同配对中交换哪个列名对应哪种算式。确认使用 Lake 和 Hill，改写提问并更换数值。提示要求模型先算两列，说明正在提交哪列，再给出 `Answer:`。输入末尾只给问题，两个计算值和绑定词均由模型原生生成。[冻结题册和模型设置](protocol.json)

在原生固定 B8 BF16 下，两位教师先分别自由生成。只有最终答案出现之前已经生成两个正确整数，随后通过明确的目标行或同义陈述给出可定位的一个列名词元，才提取绑定位置。优先比较 Math3.1 选错列且全题失败的历史，同时保留正确选择但未交付的轨迹作收束诊断。Code3.1 接续原输入下真正的 Math3.1 历史，到绑定词之前便停止复制，随后自由生成完整答案。[冻结入组规则](protocol.json)

只有 Code3.1 在同一历史下实际改选正确列并严格通过，才将那个真实列名词元单独应用给 Math3.1。对照恢复原生动作，并在同数值、索取对侧列名的题上比较相同剂量。评估始终要求正确显式答案和自然结束。新增提示只用于暴露决策位置，完整权重成果由后续独立实物门判定。

## 原生目标绑定覆盖

| 教师 | 严格通过 / 32 | 任意早晚位置出现两列的正确整数 / 32 | 评分器把对侧列的值记作最后显式答案 / 32 | 入组 / 32 |
| --- | ---: | ---: | ---: | ---: |
| Math3.1 | 3 | 29 | 14 | 0 |
| Code3.1 | 0 | 23 | 6 | 0 |

数字出现计数检查真实输出是否含两个精确值。表中的 14 和 6 保留原评分字段 `explicit_answer` 的口径。逐词复核发现，Math3.1 的 14 条中有 **13 条**先框出所求列的正确值，再框出对侧列的值，两个框都对应正确列名，随后自然结束。评分器在这种输出中取最后一个框。这 13 条属于多交付；余下一条耗尽预算。14 条这一统计因此包含交付格式差异，不能直接作为实际选错目标的频数。[逐题声明顺序与列名复核](../arithmetic_final_quantity_policy/prior_format_audit.json)

冻结的赋值位置还要求两个值先出现、没有先报最终答案，以及列名落在独立的单个词元边界上。两个教师都没有生成符合全部条件的绑定，入组数均为零。[原生入组结果](cohorts.json) · [数值与最后显式答案的原始统计](numeric_mentions.json) · [物理门](result.json)

## 无数字目标短语的同剂量干预

另在之前已经曝光的三对同事实问题上做助手轨迹干预。三对包含两对托盘和一对面积。所有臂保留原输入和真实复制历史，继续生成前分别补同剂量的目标提示：与当前问题对齐、与另一个问题对齐，或不指向目标的中性短语。三种短语的开头相同，决定目标的文字来自 Code3.1 对该题原生正确续写中已实际说过的短语。每对托盘补 8 个词元，面积补 9 个词元。补入内容不提供答案数字或结束标记。[等长措辞和来源](semantic_rebind/protocol.json)

| 教师 | 无补句 / 6 | 对齐目标 / 6 | 反向目标 / 6 | 中性补句 / 6 |
| --- | ---: | ---: | ---: | ---: |
| Math3.1 | 0 | 4 | 1 | 2 |
| Code3.1 | 4 | 5 | 3 | 4 |

最清楚的对照是从相同的 294 面积历史接着回答去掉的面积。无补句时两个教师都提交 **294** 并自然结束；加上指向去掉面积的同剂量短语后，两个教师都正确提交 **63** 并自然结束。中性及反向措辞都没取得这道题的严格通过。另一方面，Math3.1 两道同值托盘反面中只有一道在对齐措辞后严格通过，中性补句和反向措辞也各有通过。这个结果限定于三对已曝光问题的助手历史干预，24 道新增确认题保持封存。[完整原生续写、计分和停止原因](semantic_rebind/result.json)

## 复跑

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/audit_olmo31_arithmetic_target_binding.py freeze
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/audit_olmo31_arithmetic_target_binding.py native --role math31
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/audit_olmo31_arithmetic_target_binding.py native --role code
.venv/bin/python scripts/audit_olmo31_arithmetic_target_binding.py select
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/audit_olmo31_arithmetic_target_binding.py cross
.venv/bin/python scripts/audit_olmo31_arithmetic_target_binding.py actions
.venv/bin/python scripts/audit_olmo31_arithmetic_target_binding.py self
.venv/bin/python scripts/audit_olmo31_arithmetic_target_binding.py swap
.venv/bin/python scripts/audit_olmo31_arithmetic_target_binding.py report
.venv/bin/python scripts/probe_olmo31_arithmetic_semantic_rebind.py freeze
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/probe_olmo31_arithmetic_semantic_rebind.py run --role math31
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/probe_olmo31_arithmetic_semantic_rebind.py run --role code
.venv/bin/python scripts/probe_olmo31_arithmetic_semantic_rebind.py report
~~~
