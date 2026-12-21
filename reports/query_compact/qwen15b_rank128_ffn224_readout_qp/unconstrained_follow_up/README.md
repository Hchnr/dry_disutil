# 无约束固定对照的独立自然复评

此复评固定上一协议已经实际评分的 **无约束联合折回**，沿用 224 个物理删除通道、列配对、BF16 系数和 **1,494,682,880** 个实际参数。前一协议的约束主臂因新 C4 完整 KL 未过门，其判定保留。作为后续立项的已知信息，无约束对照在此前两套七域检查同时通过。此处检验真实新自然正文上的泛化，不再拟合权重、调剂量或从多份模型择优。[前期结果](../README.md) · [后续冻结方案](plan.json)

从冻结的原母体和已登记 FP32 列系数恢复原三臂。动态装入时，三臂各自原来的 **3,574 个真实目标**的 NLL、参考 NLL、完整词表 KL 和 **3,584 个最终状态**误差均复现原记录数值。持久化和重读新 checkpoint 后继续使用原输入补偿、输出残差和 tokenizer，维持 151,936 个逻辑输出。[逐值及 BF16 张量指纹](exact_replay_receipt.json) · [物理 checkpoint 清单](construction.json)

使用原定四项通过门。真实尾词暴露俄语与中文的成对 PPL 上界相对已验 3.109334% 须低于或等于 +0.5%，普通阿语和 C4 上界须低于或等于 +0.25%。完整教师、同预算直切与约束对照同期评分；两份同预算结果用于解释。通过后顺序执行归档 800 篇对完整教师的十组 +2% 门及原 WikiText-2、14,256 题质量验收。[自然预锁](fresh_capacity_screen/preregistered_scope.json)

## 实际独立结果

五臂各评 **256 篇**，完成 **1,280 次**原生 BF16 正文前向。俄中尾词组含 155 个真实低秩目标，分别 74 和 81 个。将新正文按准确词元 ID 恢复后，未发现与本次 FIT 和前一独立七域数据相同的 32 词元窗口。此次自然验证对候选及诊断角色使用同一原始正文、tokenizer 和全部目标。[冻结正文](fresh_capacity_screen/protocol.json) · [排重凭据](fresh_capacity_screen/no_fit_window_overlap.json)

| 范围 | 旧直切 PPL 上界 | 旧约束 PPL 上界 | 无约束候选 PPL 变化和 95% 区间 | 冻结上限 |
| --- | ---: | ---: | ---: | ---: |
| 俄语尾词暴露 | +0.13669% | +0.24833% | +0.11037% [−0.01267%, +0.23359%] | +0.50% |
| 中文尾词暴露 | +0.27310% | +0.27710% | +0.07555% [−0.09167%, +0.23318%] | +0.50% |
| 普通阿语 | +0.24425% | +0.23655% | +0.08603% [−0.08961%, **+0.26547%**] | +0.25% |
| 普通 C4 | +0.08870% | +0.09227% | +0.04165% [−0.00293%, +0.08809%] | +0.25% |

无约束主候选通过三项，阿语上界超门 **0.01547 个百分点**，没有进入归档 800 篇或通用评测。相对完整教师，阿语点变化 +0.35930%，95% 区间 [−0.43059%, +1.61816%]。阿语对三份同预算实体的成对比较区间均跨零。前两份仅作为同文诊断纳入，自然四项虽都落在门内，旧直切在原探针仍受印地语限制，旧约束在相应新七域探针仍受 C4 完整 KL 限制。这些真实三份候选尚没有一份满足所有冻结门槛。[主候选裁决](fresh_capacity_screen/decision.json) · [逐篇对照](fresh_capacity_screen/per_document.csv) · [诊断相对锚点](fresh_capacity_screen/diagnostic_controls/against_anchor.csv)

```sh
PYTHONPATH=.:src:scripts .venv/bin/python scripts/confirm_qwen15b_ffn224_unconstrained_qp.py export
PYTHONPATH=.:src:scripts .venv/bin/python scripts/confirm_qwen15b_ffn224_unconstrained_qp.py fresh
```

使用 CUDA1 项目租约复跑。[正式执行入口](../../../../scripts/confirm_qwen15b_ffn224_unconstrained_qp.py)
