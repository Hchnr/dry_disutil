# 将旧版等参衰减迁到 Code 3.1 的同权重四臂对照

旧 Code 与 Math 3.1 的原生等参融合在正式专项上领先其来源教师。这里把原先可产生优势的同一坐标规则用于已有的新版 `donor_only` 权重。该起点只写入 Math 差量，原正式等权分相对两位新版教师的最强者变化 **+0.491 个百分点［−1.485, +2.507］**。本次构造直接读这个检查点，未增加校准样本、模型前向或反向。起点继承之前用过真实轨迹的融合步骤。[旧版原生等参结果](../olmo_native_fusion_trajectories/README.md) · [新版起点正式结果](../olmo31_sequence_weight_balance/donor_only/formal/README.md) · [起点构造和数据成本](../olmo31_sequence_weight_balance/README.md)

## 权重设计和物理核验

四个格子分别为未额外衰减、只衰减 FFN 下投影、只衰减 Q/K 增益、两侧同时衰减。FFN 每层使用旧掩码的 128 列，值乘 0.25。Q/K 使用旧压缩几何里被移除位置对应的归一化增益，值乘 0.5，两份原有投影与 RMS 分母完整保留。实际修改为 **32** 张 FFN 矩阵或 **64** 张归一化向量，BF16 平方位移分别为 **4,186.996766** 和 **1,189.899144**。四个模型均保留 **7,298,011,136** 参数、同一分词器与原生加载入口。[冻结协议（公开摘要）](protocol.public.json) · [FFN 单独构造](ffn.json) · [Q/K 单独构造](qk.json) · [联合构造](joint.json)

从四份落盘 BF16 文件逐张读取 **355** 张权重。两个单独改动的坐标集互斥。联合模型在两个改动集上的张量分别与单独模型逐位一致，其余张量与起点逐位一致。这个核验允许把生成分数中的交互与权重写入错误区分开。[物理组合核验](weight_factorial_audit.json)

从官方 Code 权重与两代的合并起点直接计算差量。新版起点在 32 张下投影中有约 **3.63 亿**个系数改变，差量范数仅为完整下投影的 **0.178%**。被衰减的 4,096 个 FFN 列上，Math 差量平方能量为 **0**。旧版对应比例为 **1.16%**。两代的 64 张 Q/K 增益向量在施加衰减前均与各自 Code 教师逐位相同。因而新版四臂对照改变的是原 Code 坐标的作用，保留了已经写入的 Math 差量。[两代实际权重差核验](donor_support_audit.json) · [复算实现](../../../scripts/audit_donor_topology_support.py)

## 评测及外部确认

三个实体都按原始 1,319 道 GSM8K、164 道 HumanEval 和 14,256 道通用多选评测。联合格是事先指定的换教师复评。专项同时报告原数字、正确且未截断、程序实际执行。两位完整新版教师按每次配对重采样的最高等权综合重新选，另对三个新格给出同时区间。FFN 主效应、Q/K 主效应和交互都以同题四臂计算。同一正式数据曾用于先前方法评估，单独加了新的数值变体来复核。[原生构造和正式评分入口](../../../scripts/eval_olmo31_donor_topology_factorial.py)

额外数学取 GSM-Symbolic 主集的 100 个模板，每个固定散列两道数值变体，排除任何与原 GSM8K 测试题逐字相同的题干。配对重采样按模板分簇。代码部分从原 HumanEval 生成文本重判官方 HumanEval+ v0.1.10 的扩展断言，仍用项目原沙箱。将发行测试依赖的测试端 `allclose` 调用换成沙箱可执行的 Python 数值和列表比较。164 题中 1 道提示文本不同，余下 163 道先运行来源的标准答案，其中 158 道通过，4 道超时，1 道运行异常。扩展成绩的分母为这 158 道，保留原任务通过和扩展断言均通过的要求。[外部复核协议（公开摘要）](robustness/protocol.public.json) · [参考实现核验](robustness/canonical_code_audit.json) · [GSM-Symbolic 论文](https://arxiv.org/abs/2410.05229) · [HumanEval+ v0.1.10](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10)

## 14,256 道通用多选

三个实体的三项单独准确率和等权均分都通过公共底座的原非劣门槛。等权差为 FFN **−0.180 个百分点［−0.412, +0.048］**，Q/K **−0.007［−0.258, +0.237］**，联合 **+0.023［−0.268, +0.312］**。原始提示与选项词元编码逐项通过一致性核验。[FFN](utility/ffn/scores.json) · [Q/K](utility/qk/scores.json) · [联合](utility/joint/scores.json)

## 原专项全量

| 模型 | GSM8K 原数字 / 1,319 | 正确且未触顶 / 1,319 | HumanEval 执行 / 164 | 相对最强来源教师的原综合及 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| Code 3.1 | 849 | 726 | 77 | 作为参照 |
| Math 3.1 | 695 | 529 | 67 | 作为参照 |
| 未衰减的供体模型 | 870 | 727 | 76 | +0.49 个百分点［−1.48, +2.51］ |
| 只衰减 FFN | 893 | 765 | 74 | +0.75 个百分点［−1.72, +3.26］ |
| 只衰减 Q/K | 880 | 739 | 72 | −0.35 个百分点［−2.52, +1.75］ |
| 联合衰减 | 906 | 779 | 70 | +0.03 个百分点［−2.22, +2.12］ |

联合相对完整 Code 3.1 的完成数学增加 **53 道**，配对为 **+4.02 个百分点［+1.82, +6.37］**。HumanEval 少 **7 道**，配对差 **−4.27［−7.93, −1.22］**。对三个正式候选控制同时误差后，这两项区间仍各自排除零；原综合同时区间 **［−2.75, +2.65］**。联合档相对 Code 3.1 精确失去 8 道原可执行程序，新增 1 道，失去的 8 道均为错解。三个候选都通过通用门槛，对当前最强来源教师的综合优势均未确立。[完整题 ID 和配对统计](scores.json) · [逐题对错转移计数](paired_changes.json)

在完成数学上，FFN 主效应 **+2.96 个百分点［+1.40, +4.47］**，Q/K **+0.99［−0.53, +2.54］**，交互 **+0.15［−2.58, +2.96］**。程序执行的两个主效应分别为 **−1.22［−4.57, +1.83］** 和 **−2.44［−5.49, +0.30］**，交互 **0.00［−4.27, +4.27］**。在原正式数据上，完成数学的主要作用来自 FFN 衰减。交互区间仍容纳相当宽的效应，两组改动在权重坐标上互斥并不足以确定任务层面的独立性。[原数字、完成口径及两因素配对](scores.json)

## 数值变体外部验证

| 模型 | 原数字 / 200 | 正确且未触顶 / 200 | 完成数学相对最强教师及配对区间 |
| --- | ---: | ---: | ---: |
| Code 3.1 | 101 | 73 | 作为参照 |
| Math 3.1 | 61 | 40 | 作为参照 |
| 未衰减的供体模型 | 98 | 68 | −2.50 个百分点［−7.50, +2.50］ |
| 只衰减 FFN | 105 | 68 | −2.50 个百分点［−9.00, +4.00］ |
| 只衰减 Q/K | 100 | 76 | +1.50 个百分点［−5.50, +8.00］ |
| 联合衰减 | 104 | 71 | −1.00 个百分点［−7.00, +4.50］ |

三个新实体的数值变体区间均跨零。只衰减 FFN 的原数字由起点的 98 增到 105，预算内完成数仍为 68。只衰减 Q/K 的原数字为 100，预算内完成数达到 76。这区分了生成含有可抽取数字和在原预算内结束并答对。[按模板配对的数值变体与终止口径](robustness/math_scores.json)

## 158 道扩展代码断言

对完全相同的原 HumanEval 生成文本追加官方扩展断言。Code 3.1、Math 3.1、未衰减、FFN、Q/K、联合分别通过 **66、57、65、61、63、61** 道。联合比 Code 3.1 低 **3.16 个百分点［−6.33, 0.00］**。这次重判保持了原提示及原生成，补充的是代码行为覆盖。[扩展逐题和配对](robustness/code_scores.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m scripts.eval_olmo31_donor_topology_factorial freeze
for role in ffn qk joint; do
  .venv/bin/python -m scripts.eval_olmo31_donor_topology_factorial build --role "$role"
  .venv/bin/python -m scripts.eval_olmo31_donor_topology_factorial run --role "$role" --device cuda:0
  .venv/bin/python -m scripts.eval_olmo31_donor_topology_factorial utility --role "$role" --device cuda:0
  .venv/bin/python -m scripts.eval_olmo31_donor_topology_factorial utility-report --role "$role"
done
.venv/bin/python -m scripts.eval_olmo31_donor_topology_factorial report
```

外部验证的数据版本、固定下载地址和文件校验值登记在 [复核协议（公开摘要）](robustness/protocol.public.json)，评测与再评分见 [复核入口](../../../scripts/eval_olmo31_donor_robustness.py)。
