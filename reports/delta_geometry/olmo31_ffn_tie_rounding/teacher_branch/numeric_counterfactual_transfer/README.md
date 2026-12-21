# Code3.1 算术优势的换数复验

公开复核的 96 道 GSM8K 中，标准模板有 6 道、题干优先模板有 5 道出现 Code3.1 严格通过而 Math3.1 未严格通过。这 11 道互不重复，其中 8 道连 Math3.1 的备用数字评分也未通过。我们取其中出现过的六种基础关系，另写 12 对普通算术题。每对保留题干结构，只改一个数值并重新计算答案。24 道新题都沿用公开复核的标准模板。这个设计检验关系能否跨数值和题干复现，题量不足以估计普遍数学能力。[公开复核](../official_replication/README.md) · [冻结规则和权重哈希](protocol.json)

两位完整教师均为 7,298,011,136 参数，使用相同词元、原生 BF16、固定物理批次 B8 和 2,048 词元生成预算。严格通过要求显式最终答案正确且自然结束。另记备用数字评分和成对通过率。只有 Code3.1 严格答对且 Math3.1 数字答错的例子能进入后续筛选。若两条原生历史在第 48 词元前均未给出正确结果，长度都足够且历史不同，就交换各自前 48 个实际生成词元，再由两个模型分别自由续写。自身前缀的重放须逐词元匹配原结果。可立项的门槛是跨至少两种关系得到至少三个实例，其中 Code3.1 在 Math3.1 的失败历史上仍通过，且 Code3.1 在对应换数题中也自然通过。[冻结规则和权重哈希](protocol.json)

## 原生自由生成

| 教师 | 严格通过 / 24 | 备用数字正确 / 24 | 自然结束 / 24 | 两题均严格通过 / 12 对 |
| --- | ---: | ---: | ---: | ---: |
| Math3.1 | 16 | 16 | 16 | 8 |
| Code3.1 | 17 | 18 | 18 | 8 |

四类基础关系共有 16 道，两位教师全过。名次变化四道，两位教师全错。剩下的四道是多级容量换算，Math3.1 未通过，Code3.1 有一道严格通过和另一道仅通过备用数字评分。Code3.1 多通过的题没有增加两题都正确的题对数，严格口径和备用数字口径均如此。[Math3.1 原生收据](math31_natural.json) · [Code3.1 原生收据](code_natural.json)

唯一严格优势来自 45 个大件、容量为两倍的中件、每个中件等于三个小件的题。把两倍改成三倍后，Code3.1 的续写确实算出 `135 × 3 = 405`，随后重新质疑换算并用尽生成预算，最终数字评分也未通过。两道换数题中，Code3.1 自然生成的前 48 个词元完全相同，分化发生在后续推理或收束阶段。这个个例说明，最终失败可以出现在正确算式已经生成之后。[入组记录](cohorts.json)

## 用同一段历史续写

| 实际续写教师 | Math3.1 原生前 48 词元 | Code3.1 原生前 48 词元 |
| --- | --- | --- |
| Math3.1 | 失败，预算耗尽 | 失败，预算耗尽 |
| Code3.1 | 正确给出 270 并自然结束 | 正确给出 270 并自然结束 |

两位教师接回自己的前缀都逐词元复现。换成同一段 Math3.1 历史后，两位教师随后还自然生成了相同的四个词元，第 53 个词元才首次分岔。该处改变的是“这道题问……”的措辞，完整续写表明教师存在同历史下的行为差异，现有证据无法把它归到一个算术动作或某层权重。[交换结果](result.json) · [Math3.1 交换收据](math31_handoff.json) · [Code3.1 交换收据](code_handoff.json)

预定门槛下的可复用见证为 **0**，因为唯一同历史见证的换数版本没有严格通过。本轮未构建融合权重。对这类容量题，两题都正确比单题赢一次更能识别稳定性。正确中间结果和自然结束也值得分别计数，单独看到 `405` 无法预测最终生成是否交付这个答案。

## 复跑

从仓库根目录使用已缓存的教师和前两轮冻结记录。两位教师的原生生成完成后再运行 `match` 和前缀交换。脚本按批保存结果，重启会核验并复用已完成的结果。

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/audit_olmo31_numeric_counterfactual_transfer.py freeze
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/audit_olmo31_numeric_counterfactual_transfer.py native --role math31
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/audit_olmo31_numeric_counterfactual_transfer.py native --role code
.venv/bin/python scripts/audit_olmo31_numeric_counterfactual_transfer.py match
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/audit_olmo31_numeric_counterfactual_transfer.py cross --role math31
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/audit_olmo31_numeric_counterfactual_transfer.py cross --role code
.venv/bin/python scripts/audit_olmo31_numeric_counterfactual_transfer.py report
~~~
