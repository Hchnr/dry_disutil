# 通过同一中间量观察跨教师算术续写

为两位完整 OLMo Math3.1 和 Code3.1 构造发生在六类普通应用题中的同值反面。每对题的事实相同，末句要求的答案不同，两题共享一个可验证的乘法小计。小计和两道题的最终答案均不同。先封存 36 道开发题与 24 道独立确认题，确认题另换数值和措辞。[冻结范围和检查点](protocol.json)

两个教师先分别按原生固定 B8 与 2,048 词元预算自由作答。只有两位教师各自生成了同一个已知可验证的小计，且 Math3.1 的续写最终未严格通过，才纳入跨教师检验。优先配入同值题中 Math3.1 原本严格通过的反面。交接时按词元复制真实 Math3.1 历史至小计完成，随后 Code3.1 自由续写。可用供体须最终写出显式正确答案并自然结束，其本人原始续写的得分另计。[交接规约](protocol.json)

单词元干预只考虑交接后十六个词元内首次发生的真实分岔。复制词元不能包含数值和停止标记。除了真实供体动作，还比较词类、词元数和原生 logit 接近的对照，并将相同供体动作放在同值反面的对应位置。实体写回要求至少跨两类关系出现三次严格救回，且对照验证选择性。没有达到前置门槛时，确认题保持封存。

## 原生轨迹与可用小计

| 教师 | 严格通过 / 36 | 备用数字正确 / 36 | 自然结束 / 36 | 最终答案前写出指定小计 / 36 |
| --- | ---: | ---: | ---: | ---: |
| Math3.1 | 24 | 25 | 24 | 13 |
| Code3.1 | 28 | 29 | 31 | 19 |

九道题的两位教师都写出了正确小计。其中三道 Math3.1 严格失败，Code3.1 的原生续写全部通过。两道托盘供应题都有原本严格通过的同值反面，两条 Math3.1 失败轨迹分别实际算出 467 和 694，随后继续推演直至预算耗尽。第三道是往返距离，Math3.1 算出共享的 713 厘米后转去算相对标线的位置，整条续写从未出现全程的正确数值 771。这三个实例包含两种失败机制。交接的 1,799 个词元逐词核验在两个 tokenizer 下含义一致。[自然入组记录](cohorts.json) · [跨词表复制核验](copied_token_audit.json)

## 共享历史上的交接结果

| 开发题 | 复制到 Code3.1 的 Math3.1 小计历史 | Math3.1 原生结果 | Code3.1 接续同一历史 |
| --- | ---: | --- | --- |
| 托盘和额外份数合计 | 713 词元，17 × 26 = 442 | 写出 467 后继续推演，耗尽预算 | 显式给出 467，自然结束于 1,100 词元 |
| 原托盘剩余份数 | 613 词元，23 × 31 = 713 | 写出 694 后继续推演，耗尽预算 | 显式给出 694，自然结束于 829 词元 |
| 往返行走总距离 | 473 词元，23 × 31 = 713 | 转去算相对标线的位置，耗尽预算 | 从借来的历史延续位置计算，耗尽预算 |

供体接续成功的两条历史都已经能走到正确算式。同一供体在第三题原生作答通过，接收已经走向错误问题目标的 Math3.1 历史后仍失败。实际互补发生在两条待收束的正确计算轨迹，目标量选错的历史没有被此次交接修正。[Code3.1 同历史续写收据](code_handoff.json)

## 一个真实供体词元与等剂量对照

| 目标 | 真实供体词元及相对原生首选 logit | 同类对照词元及相对 logit | Math3.1 的真实续写结果 |
| --- | --- | --- | --- |
| 467，托盘和额外份数合计 | ` left`，−0.383 | ` become`，−0.766 | 两臂都耗尽 2,048 词元，最终分失败 |
| 694，原托盘剩余份数 | ` elsewhere`，−0.375 | ` from`，−0.742 | 供体臂耗尽预算，对照接成 `from the trays` 后答出 694，于 1,068 词元自然结束 |

强制一次供体词元后，Math3.1 随后还分别自由生成了与供体完全相同的 **24** 和 **9** 个连续词元。两条轨迹仍耗尽预算。第二题的近概率对照通过了严格评分，表明这个同剂量原生备选词能改善本题的续写。两道同值反面仍严格通过，第二道反面的原生下一词元已是 `elsewhere`，因此只有第一道反面发生了真实改动。符合写回门槛的单词元见证为 **0 个**，24 道确认题保持封存。[单词元、同值反面与概率对照](decision/result.json) · [干预后逐词元对齐](decision/continuation_alignment.json)

## 复现入口

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/audit_olmo31_arithmetic_shared_value_handoff.py freeze
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/audit_olmo31_arithmetic_shared_value_handoff.py native --role math31
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/audit_olmo31_arithmetic_shared_value_handoff.py native --role code
.venv/bin/python scripts/audit_olmo31_arithmetic_shared_value_handoff.py match
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/audit_olmo31_arithmetic_shared_value_handoff.py handoff
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/probe_olmo31_arithmetic_shared_value_action.py donor
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/probe_olmo31_arithmetic_shared_value_action.py foil
.venv/bin/python scripts/probe_olmo31_arithmetic_shared_value_action.py report
~~~
