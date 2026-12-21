# 全局共享 Q/K 控制实物

在相同 FFN 裁剪底座上保留每层共享基底，仅将上一轮逐层等额的秩分配换成全局整数分配。新增因子由权重构造，使用零新增样本、零模型前向，各层共享秩不低于 64。底座继承原动作臂已登记的构造流程。显式增益也计入 5.098% 减参预算。CPU 冷载参数 **6,925,971,396**，距离原动作参数上限只余 **60**。底座分片 SHA 与局部共享和全局分立逐字节相同。三个实物在同一批原高频缺失坐标补回因子输出，保持完整 BF16 输出头和原紧凑 RMS 分母。[冻结构造](protocol.json) · [实物与分片摘要](checkpoint.json) · [全局分立实物](../independent_physical/README.md)

静态高频子算子的原动作遗漏误差追回比为近 **69.13%**、远 **64.49%**。依次从逐层共享换到全局共享，再换到全局分立，远偏移的追回比为 **51.45% → 64.49% → 67.89%**。该代理量由实际 BF16 权重恢复并使用真实 RoPE 表，假设 Q/K 的输入为独立白向量，未代入实际激活或 RMS。[统一相位和算子参考](operator_audit/comparison.json)

## 复现题组的原生生成

按原冻结的 48 个问题和对应近远版本成对比较。全局共享保留近版收益，全局分立更多改善远版。两者使用的实际 BF16 底座完全相同，秩分配分别在各自的基底约束下求解。

| 实物 | 近严格 /48 | 远严格 /48 | 近数值正确 /48 | 远数值正确 /48 |
| --- | ---: | ---: | ---: | ---: |
| 原 5.098% 动作 | 18 | 6 | 18 | 9 |
| 逐层等额共享 | 24 | 10 | 24 | 11 |
| 全局共享 | 26 | 9 | 27 | 13 |
| 全局分立 | 16 | 13 | 18 | 17 |
| 1.612% 同头参照 | 27 | 12 | 29 | 14 |

全局共享相对全局分立为近版 **+20.83 pp [6.25, 35.42]**、远版 **−8.33 pp [−16.67, −2.08]**，近远交互（远减近）**−29.17 pp [−45.83, −12.50]**。相对原动作则为近版 **+16.67 pp [0, 33.33]**、远版 **+6.25 pp [−4.17, 16.67]**。相对 1.612% 的两种距离等权差 **−4.17 pp [−14.58, 6.25]**。配对区间跨过较宽参照的 −5 pp 非劣门；全局分立的旧版代码结果没有用于挑选这份全局共享权重。[原生配对和输出摘要](arithmetic_replication/comparison.json) · [各机制 12 题的探索性计数](arithmetic_replication/family_counts.json)


~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/export_olmo31_global_shared_qk.py export
.venv/bin/python scripts/audit_olmo31_global_shared_qk_operator.py
.venv/bin/python scripts/eval_olmo31_global_shared_qk.py run --group math_canonical --gpu 2
.venv/bin/python scripts/eval_olmo31_global_shared_qk.py run --group math_reordered --gpu 3
.venv/bin/python scripts/eval_olmo31_global_shared_qk.py compare
~~~

## 第二题组补测

原 48×2 上严格 **27/48 近、9/48 远**，原动作 **23/48、3/48**。两队列合并相对原动作，近版 **+12.50 pp [1.04, 23.96]**、远版 **+9.38 pp [1.04, 17.71]**，等权 **+10.94 pp [3.12, 18.75]**。同头 1.612% 等权参照差为 **−2.60 pp [−10.42, 5.21]**，区间下界仍低于原 −5 pp 门槛。[原题及合并的配对分析](../original_distance/README.md)
