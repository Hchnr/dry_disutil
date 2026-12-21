# 完整注意力加四分之一 FFN 位移

第 9–16 层的注意力移植在诊断上得到 GSM8K 23/32、MBPP 14/32、IFEval 35/128，距指令晋级门槛差 1 道。同层完整移植得到 IFEval 78/128，但 GSM8K 和 MBPP 均为 12/32。本轮只冻结一个中间候选，检验保留完整注意力移植并少量加入 FFN，能否迁移更多指令行为并保住数学和执行代码结果。[注意力与 FFN 对照](layer_branch_graft.md) · [完整层移植](layer_graft.md) · [单候选配置](../../configs/ifeval_layer_intermediate.json)

## 固定构造

以已封存的完整注意力候选为参照，第 9–16 层的注意力保持 IF 端点。对同层 FFN，从 Code 向 IF 使用同一全分支步长，物理位移平方固定为完整 FFN 移植的 **25%**。比例在本轮生成前冻结。按实际 BF16 邻近端点匹配权重位移，所有候选构建合计使用 **0 个校准输入词元**。稠密模型仍为 **7,298,011,136** 参数。

| 项目 | BF16 位移平方 |
| --- | ---: |
| 固定的注意力移植 | 3.089679708 |
| 完整 FFN 位移 | 7.063149286 |
| 本轮 FFN 目标 | 1.765787321 |
| 本轮实际 FFN 位移 | 1.765787395 |
| 本轮合计 | 4.855467103 |

FFN 的标量二分端点约为 0.49999142 和 0.49999237。固定种子只决定两端点之间有变化的 BF16 坐标取哪一端。实际 FFN 位移相对目标误差约 4.2×10⁻⁸。[权重位移与端点选择](ifeval_layer_intermediate_energy.json)

## 评测口径

沿用同一诊断切片和分层 RoPE。晋级仍要求 GSM8K ≥17/32、执行 MBPP ≥14/32、严格 IFEval ≥36/128，且 IFEval 相对 Code 的同题 95% 区间下端大于零。此前的 Code、IF、等权均值、整层移植和注意力移植结果通过已封存的逐题档案复用。

审计从落盘检查点重新计算位移，结果与构造时一致。32 张 FFN 张量均处于冻结的两个 BF16 端点之间，其余 323 张逐字节与注意力锚点一致。[落盘权重审计](ifeval_layer_intermediate_tensor_audit.json)

## 真实生成

| 模型 | GSM8K / 32 | GSM8K 输出中位词元 | MBPP 通过 / 32 | IFEval 严格 / 128 | IFEval 达上限 / 128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 512 | 13 | 28 | 64 |
| IF 教师 | 9 | 4 | 15 | 106 | 1 |
| Code、IF 等权均值 | 11 | 4 | 14 | 96 | 5 |
| 完整注意力，0% FFN 位移 | 23 | 455.5 | 14 | 35 | 43 |
| 完整注意力，25% FFN 位移 | 20 | 367.5 | 13 | 46 | 22 |
| 完整注意力，100% FFN 位移 | 12 | 4 | 12 | 78 | 12 |

在完整注意力锚点上加入 25% FFN 位移，IFEval 严格通过数从 **35 增至 46**，提升 **8.59 个百分点**，同题配对 95% 区间 [+2.34, +14.84]。相对 Code 高 **14.06 个百分点** [+7.81, +20.31]。两份注意力候选均正常结束的 78 道里，中间组答对 29 道、注意力组答对 24 道，净提升 11 道中有 5 道发生在这个子集。Code 答错而 IF 答对的 82 道里，中间候选取回 18 道，注意力锚点取回 5 道。[同题配对区间](ifeval_layer_intermediate_paired.csv) · [IFEval 逐题](ifeval_layer_intermediate_ifeval_per_item.csv) · [正常结束与截断分组](ifeval_layer_intermediate_ifeval_decode_pairs.csv) · [教师互补题恢复](ifeval_layer_intermediate_transfer_bounds.csv)

中间候选的 GSM8K 比注意力锚点少 3 道，差值 −9.38 个百分点 [−21.88, +3.13]；中位作答从 455.5 缩至 367.5 词元。MBPP 少通过 1 道，与原 Code 通过的 13 道完全一致。固定注意力后，三个已测 FFN 位移档的 IFEval 严格通过数依次上升，数学和执行代码得分依次下降。中间候选达到数学和指令门槛，执行代码差 1 道，独立留出未使用。这三个档位描述了当前教师、层组和诊断切片下的权衡。[数学与程序执行逐题](ifeval_layer_intermediate_coding_per_item.csv) · [生成长度](ifeval_layer_intermediate_decode.csv) · [封存的晋级判定](ifeval_layer_intermediate_decision.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_layer_intermediate freeze
.venv/bin/python -m scripts.ifeval_layer_intermediate export --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_intermediate audit
.venv/bin/python -m scripts.ifeval_layer_intermediate run --device cuda:5
.venv/bin/python -m scripts.report_ifeval_layer_intermediate
~~~
