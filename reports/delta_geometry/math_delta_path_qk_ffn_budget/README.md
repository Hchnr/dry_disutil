# 把融合学生的部分 Q/K 裁剪预算移到 FFN

两次 RMS 分母校准和一次注意力分数校准都固定了原来的 Q/K 掩码。它们在局部回放中降低误差，仍没有修回原联合学生丢失的程序。本轮改物理掩码，将一部分预算从 Q/K 转给 FFN，固定相同稠密融合起点、同一参数总数和两套确定性权重规则。四个候选或参照用同题比较，保留已经过评估的题组作为拓扑变化诊断。 [原 Q/K 实体](../math_delta_path_direct_qk/README.md) · [同掩码的分数校准](../math_delta_path_qk_logit_calibration/README.md) · [冻结分配与评估（公开摘要）](protocol.public.json)

Q/K 的候选恢复组是同一头内的一对 RoPE 坐标，跨 Q 与 K 一起恢复原先被删的行。用稠密融合模型中的每行平方范数和 RMS 增益估计恢复前后点积分数的平方能量，再乘该注意力头的 V/O 输出度量。按恢复每行的估计收益排序。新掩码用原预算中的 9 行能量补偿重新刻画剩余被删行，保留实际位置和原张量数据类型。FFN 用权重传播的逐坐标残差矩估计 SwiGLU 激活能量，结合局部归一化后的输出敏感度排序。每删一个 FFN 通道移除 gate、up、down 各一行或一列，支付 3 行 Q/K 的恢复。结构重分配之前已有 ZipLM、LLM-Pruner 等方法，这里检验从同一个已融合实体出发的等参、零样本预算交换。 [ZipLM](https://arxiv.org/abs/2302.04089) · [LLM-Pruner](https://arxiv.org/abs/2305.11627) · [构造与评估脚本](../../../scripts/rebalance_fused_qk_ffn.py)

| 预算 | 总物理参数 | Q/K 减参百分点 | FFN 减参百分点 | 每层 FFN 宽度 | 恢复 Q/K 行数 |
|---|---:|---:|---:|---:|---:|
| 原全 Q/K | 6,932,262,912 | 5.011615 | 0 | 11,008 | 0 |
| FFN 每层删 128 | 6,932,262,912 | 4.321953 | 0.689663 | 10,880 | 12,288 |
| FFN 每层删 256 | 6,932,262,912 | 3.632290 | 1.379325 | 10,752 | 24,576 |

两档依次恢复 3,072 与 6,144 个完整四行旋转平面。其中最后八层分别拿回 **6,584** 行和 **10,996** 行。两份实体均从稠密定向融合的真实权重构造，各 355 张权重已落盘后逐值重读。构造新增输入词元、教师前向和反向均为 0，继承的稠密融合本身使用过少量真实轨迹。 [128 通道实体](ffn128.json) · [256 通道实体](ffn256.json)

## 先前题组的同题复评

每格依次为数学原数字正确、未截断正确和程序执行通过。生成沿用原分层 RoPE、BF16、贪心，以及 512/384 数学和代码词元预算。

| 固定题组 | 稠密融合 | 原全 Q/K | FFN 每层删 128 | FFN 每层删 256 |
|---|---:|---:|---:|---:|
| 96 道数学、64 道程序 | 61 / 46 / 30 | 53 / 44 / 26 | 65 / 56 / 31 | 64 / 55 / 29 |
| 64 道数学、24 道程序 | 51 / 47 / 7 | 52 / 47 / 5 | 56 / 52 / 5 | 55 / 53 / 6 |

在 160 道题上，每层删 128 通道相对原全 Q/K 学生，原数字与执行的等权分增加 **10.16 个百分点［4.17, 16.41］**，数学净增 12 道。代码 7 增 2 失，执行差 **+7.81 个百分点［−1.56, +17.19］**。相对稠密融合，原数值和代码的综合差 **+2.86［−2.86, +8.59］**，数学完成正确与代码的综合差 **+5.99［+0.26, +11.72］**。256 通道档相对全 Q/K 的原综合也有 **+8.07［+1.30, +15.10］**。小题组已有早期报告，区间描述既定题组上的配对差。 [160 道逐题对照](reserve_scores.json)

在早期 88 道题中，每层删 128 通道比全 Q/K 多完成 5 道正确数学，程序通过的 5 道逐题相同。每层删 256 通道多完成 6 道正确数学，并修回原先失去词边界条件的程序 mbpp-test-319。另一个失败程序 mbpp-test-210 仍未修回。 [88 道逐题对照](original_scores.json)

## 全量通用验收

以完整稠密定向融合为参考，沿用项目原 WikiText-2 测试、PIQA、ARC-Easy、HellaSwag 数据与门槛。三份物理学生都通过。128 通道档的 60 篇 WikiText-2 困惑度由 **7.5574 到 7.5818**，增加 **0.322%［0.074%, 0.539%］**。14,256 道选择题等权均分变化 **−0.025 个百分点［−0.349, +0.302］**。256 通道档对应为 **+0.841%［0.618%, 1.063%］** 和 **+0.165 个百分点［−0.148, +0.484］**。128 通道档 HellaSwag 下降 **0.458 个百分点［0.209, 0.717］**，仍在原单项非劣门槛内。 [固定评分协议](utility/protocol.json) · [通用配对统计](utility/quality_gate.csv) · [逐文档和逐题票据](utility/quality_gate_per_item.csv)

## FFN 通道判据的同结构消融

固定 128 通道档的 Q/K 掩码、参数与原运行路径，只把 FFN 删除名单改为按缩放不变的原始范数判据选择。两份实体中全部 259 张非 FFN 权重逐位一致。相同 160 道题上，范数档的数学原数字正确降到 **42/96**，实际代码执行通过降到 **8/64**。逐题等权差为 **−29.95 个百分点［−38.28, −21.61］**。复放独立的 1,747 个真实词元时，后 8 层实际删减产生的 post-RMS 局部平方误差中位数由 **0.744% 升至 8.737%**。第 31 层的范数筛选切掉了 **31.61%** 的实际 SwiGLU 激活平方能量。该干预只改变 FFN 通道名单，逐层回放用于度量损失分布。 [同结构对照、真实回放和复跑](../math_delta_path_qk_ffn128_weight_ablation/README.md)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.rebalance_fused_qk_ffn export --device cuda:1
for stage in reserve original; do
  for role in ffn128 ffn256; do
    .venv/bin/python -m scripts.rebalance_fused_qk_ffn "$stage" "$role" --device cuda:1
  done
  .venv/bin/python -m scripts.rebalance_fused_qk_ffn score "$stage"
done
.venv/bin/python -m scripts.score_rebalanced_fusion_utility freeze
for task in wiki_test piqa arc_easy hellaswag; do
  .venv/bin/python -m scripts.score_rebalanced_fusion_utility "$task" --device cuda:0
done
.venv/bin/python -m scripts.score_rebalanced_fusion_utility report
```
