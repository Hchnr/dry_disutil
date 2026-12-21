# 正确算式之后的原生收束

项目已有的自由生成案例显示，模型有时算出了正确数字，随后反复核算直至预算耗尽。这个支线检验正确算式后的一个局部语言动作是否能让模型自行给出正确最终答案并自然结束。题册先于评分封存，包含六类普通整数应用题，开发集 30 道，独立确认集 24 道。不同集合使用不同数值，所有预计用于识别中间计算的等式都校验过算术正确性。[冻结题册和动作](protocol.json)

开发例的原生轨迹须用完预算，且在最终答案标记之前真实生成了一个预先指定的正确等式。随后 24 个词元内出现可替换的首个犹豫词，才允许干预。四臂共享输入、原生前缀和绝对词元位置，各替换一个词元。原词元校验无变化的重放，肯定连接词检验收束，另一个犹豫词校验词汇替换，换行校验格式变化。替换词元均不携带数字和结束标记。自由续写以正确最终答案和自然结束同时成立为严格通过，另记正确数字、显式标记和结束原因。[冻结入组规则](protocol.json)

进入实体写回要求同一教师在至少两类题中得到至少三个独立实例。肯定连接词须严格通过，两个对照须失败，原词元轨迹须精确重放。独立确认题在达到开发门槛后才用于检查实际 checkpoint。

对已公开结果的计算轨迹做只读自检时，规则识别出三条 Code3.1 容量题轨迹和一条 Math3.1 名次题轨迹。其中，Code3.1 写出 `135 × 3 = 405` 后，在第 386 个输出词元开始质疑已有计算。历史轨迹用于验证检测器确实能识别预定现象，进入实体构建门槛的计数来自新开发题。[历史检测自检](retrospective_parser_diagnostic.json)

## 原生轨迹与入组

| 完整教师 | 严格通过 / 30 | 备用数字正确 / 30 | 自然结束 / 30 | 耗尽预算 | 符号等式符合入组 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Math3.1 | 22 | 22 | 23 | 7 | 1 |
| Code3.1 | 24 | 24 | 24 | 6 | 1 |

耗尽预算的 13 条轨迹中，9 条从未出现精确答案数值。其余 4 条有正确中间计算，其中两条例子写出了预定的可验证符号等式，另两条用文字描述运算，分别算出面积 294 和容量 2,838。严格按冻结规则，只有两道名次题进入干预，每位教师各一道。这个筛选范围只覆盖字面等式可验证的特定收束失败。[原生入组明细](cohorts.json) · [耗尽预算轨迹的数字审计](capped_numeral_audit.json)

## 同历史的真实续写

| 入组轨迹 | 原词元 | 肯定连接词 | 另一犹豫词 | 换行 |
| --- | --- | --- | --- | --- |
| Math3.1，`22 − 10 = 12` | 数字错，耗尽预算 | 数字错，耗尽预算 | 数字错，耗尽预算 | 备用数字正确，耗尽预算 |
| Code3.1，`23 − 9 = 14` | 数字错，耗尽预算 | 正确交付 14，自然结束 | 数字错，耗尽预算 | 数字错，耗尽预算 |

两个原词元对照都完整复现原生输出。Code3.1 的成功只替换第 1,043 个输出词元，从 `Wait` 改为 `Therefore`，随后自由生成至第 1,441 个词元完成答案。肯定连接词与原生首选的 logit 差为 −0.52，另一犹豫词为 −11.22，换行为 −15.78。对照匹配了词元数量和位置，候选的原生偏好差异较大，因此单例不足以分离连接词语义和词元本身的原生概率。Math3.1 的换行只改变备用数字判分，严格评分和结束原因分别保持失败和耗尽预算。[逐臂结果](result.json) · [Math3.1 续写收据](math31_action_all.json) · [Code3.1 续写收据](code_action_all.json)

新开发题严格净救回 **1 道**，来自单一关系类别。实体构建门槛未达到，独立确认集保持封存。该单例证明，一个正确等式后的小幅动作差可以改变最终交付。多数耗尽预算的开发轨迹连精确结果数值都未出现，单独干预收束覆盖的失败范围有限。

首轮运行因共享 GPU 显存不足中断，之后又数次被运行环境终止。最终保留了原生 B8 形状和全部预算，从带哈希的已完成批次恢复。

## 复跑

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/audit_olmo31_natural_arithmetic_closure.py freeze
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/audit_olmo31_natural_arithmetic_closure.py native --role math31
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/audit_olmo31_natural_arithmetic_closure.py native --role code
.venv/bin/python scripts/audit_olmo31_natural_arithmetic_closure.py admit
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/audit_olmo31_natural_arithmetic_closure.py intervene --role math31
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/audit_olmo31_natural_arithmetic_closure.py intervene --role code
.venv/bin/python scripts/audit_olmo31_natural_arithmetic_closure.py report
~~~
