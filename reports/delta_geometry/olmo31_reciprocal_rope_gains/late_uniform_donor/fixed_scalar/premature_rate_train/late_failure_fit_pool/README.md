# 后期收束和程序正文的旧训练实验池

冻结 8 道已有训练诊断题的精确提示、输入词元、归档输出词元、检查位置和检查点 SHA。6 道数学来自 MATH 作者训练集，固定融合都展示了可复算的正确推导，随后继续生成 140–1,314 个词元到 1,536 上限。Math3.1 在其中 1 题用相同原提示正确结束，另外 5 题也触顶。2 道 APPS 来自原冻结第二段训练 fit 的 192 道，固定融合通过，Code3.1 在共享 33 或 179 个输出词元后走出不同的实际实现并失败。[新实验池锁（公开摘要）](protocol.public.json) · [旧数学报告](../../rational_branch_scout/README.md) · [旧程序协议](../../branch_transport_extension/protocol.json) · [同前缀教师行为实测](terminal_action/README.md)

| 作者训练题 | 旧归档的观察与用途 |
| --- | --- |
| MATH Algebra 1537 | 共轭乘积化简得 −1，随后重算 |
| MATH Number Theory 0080 | 用 36 复核两个最小公倍数后检查其他候选 |
| MATH Number Theory 0840 | 用 4 与 8 核得最小值后再次枚举 |
| MATH Number Theory 0358 | 循环小数相减得到 9/1100，融合反复验算，数学教师完成 |
| MATH Number Theory 0806 | 给出完整的两个因子对，随后继续枚举 |
| MATH Number Theory 0749 | 二进制数转十进制得到 318，继续重复推导 |
| APPS train 02873 | Josephus 递推直到后半段才出现偏一差异 |
| APPS train 03684 | 正交矩阵程序共享 179 词元，固定融合触顶仍通过，Code3.1 语法失败 |

MATH 作者训练源固定 `21a5633873b6a120296cce3e2df9d5550074f4a3`，通过旧训练诊断构造器锁定自然精确值。APPS 源固定 `21e74ddf8de1a21436da12e3e653065c5213e9d1`，沿用原作者训练、正式断言和函数完成格式，旧构造器已运行参考程序。新锁没有生成或执行支出。检查仅接触盲 128 与盲 80 的题目定义，用来排除重叠，同时排除正式 GSM8K 1,319、HumanEval 164 和 MATH-500 题面。使用作者题号、归一化题面和数值模板，数学额外排除共享八词片段，APPS 额外核对 URL、题面别名与原提示。池子由旧轨迹富集，只可用于机制诊断或训练。两个 APPS 例子均是融合保住的功能，不能据此推断存在可移植进融合的晚段代码教师优势。[原数学构造器](../../../../../../../scripts/audit_olmo31_rational_branch_scout.py) · [原 APPS 扩充构造器](../../../../../../../scripts/prepare_olmo31_branch_supervision_expansion.py) · [归档生成器](../../../../../../../scripts/eval_olmo31_fusion_branch_transport_extension.py)

```bash
PYTHONPATH=src:scripts:. CUDA_VISIBLE_DEVICES='' .venv/bin/python \
  -m scripts.audit_olmo31_late_failure_and_fit_pool freeze-pool
```
