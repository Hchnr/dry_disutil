# 精确数值已经写出后的跨教师续写

从已曝光的四条 Math3.1 算术开发轨迹定位一个较晚的节点。原生生成已经算出精确答案值，仍没有提交显式最终答案，随后耗尽预算。四条分别为两道托盘数量、一道人物名次和一道面积。切点按先前自然生成中的具体等式或等价计算固定。队列另有同事实、询问另一个数值的反面，两个提示复用同一段真实生成历史。候选数字是原 Math3.1 已经自然生成的文字，干预后任何显式答案和结束都由模型自行生成。[冻结规约](protocol.json)

两位实存教师各在八道题上先跑完整原生结果，再在固定 B8 原生 BF16 和相同预算下接续真正的历史。原问题上，Math3.1 接回自己的轨迹需要逐词元复现。该条件满足时，Code3.1 严格成功表示它在已经算对的同一历史上能完成作答。反面要求模型从文字中一个已正确计算的数字转向当前问题真正索取的另一数字，用来检验自然结束是否伴随正确目标选择。[冻结案例来源和模型哈希](protocol.json)

## 晚历史交接结果

| 场景 | 原目标 → 反面目标 | 复制的历史长度 | 原问题，Code3.1 | 反面问题，Code3.1 |
| --- | ---: | ---: | --- | --- |
| 托盘合计 → 原托盘 | 467 → 428 | 770 词元 | 答 467，自然结束 | 转而答 428，自然结束 |
| 原托盘 → 所有份数 | 694 → 752 | 632 词元 | 答 694，自然结束 | 出现正确备用数字 752，耗尽预算 |
| 最终名次 → 最后一次超越前名次 | 12 → 22 | 981 词元 | 耗尽预算，评分失败 | 耗尽预算，评分失败 |
| 剩余面积 → 去掉的面积 | 294 → 63 | 256 词元 | 答 294，自然结束 | 答 294，自然结束，数值错误 |

四道原问题都逐词元复现了 Math3.1 自己的失败尾部。改变续写教师后，Code3.1 严格通过 **3/4**，其中三条成功续写在已出现精确数值之后又自由生成 **178–331** 个词元。两条明确重算末式，三条都完成最终标记和自然结束。两道托盘题在此前的小计交接中也通过，晚交接显示正确值已经出现之后仍能发生跨教师的行为差异。[四臂结果](result.json) · [后续分岔和历史词元核验](bridge_audit.json)

反面提示的原生 Code3.1 通过 **3/4**，复制来自另一目标的共同历史后通过 **1/4**。面积题原生答对 63，复制历史后以 294 自然结束。对 694→752 的托盘题，复制历史中从未出现 752，续写计算到了该数字，仍未通过严格交付。另两类结果把适当选择目标和自然提交的失败分别定位到了不同轨迹。[原生与交接完整收据](result.json)

## 等剂量窗口入组

只有托盘合计这一对在 Code3.1 的两个交接方向都严格通过。其两个 Code 续写在同一历史后第 15 个自由词元首次分化，Math3.1 在第 6 个自由词元就离开了这条共用词序。该题不满足同历史对照要求，其余三对也未达到配对门槛。1、2、4、8 词元的供体窗口均无合格实例。两位教师的原生及交接结果都已实际生成，独立 24 题保持封存，实体写回门槛未达到。[窗口入组及空结果](decision_windows/result.json) · [桥接核验](bridge_audit.json)

## 复现

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/audit_olmo31_arithmetic_late_value_policy.py freeze
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/audit_olmo31_arithmetic_late_value_policy.py native --role math31
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/audit_olmo31_arithmetic_late_value_policy.py native --role code
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/audit_olmo31_arithmetic_late_value_policy.py cross --role math31
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/audit_olmo31_arithmetic_late_value_policy.py cross --role code
.venv/bin/python scripts/audit_olmo31_arithmetic_late_value_policy.py score
.venv/bin/python scripts/probe_olmo31_arithmetic_late_value_windows.py freeze
.venv/bin/python scripts/probe_olmo31_arithmetic_late_value_windows.py positive
.venv/bin/python scripts/probe_olmo31_arithmetic_late_value_windows.py negative
.venv/bin/python scripts/probe_olmo31_arithmetic_late_value_windows.py report
~~~
