# 6.936923% FFN 与词表重配实体的英文多选质量

对通过独立六语 OPUS-100 留出的 `context_rebalanced` 实体，复用原英文多选质量协议。学生含 **6,791,753,728** 个参数，比完整 7B 教师少 **6.936923%**。本次只评分原锁定的 **14,256** 道 PIQA、ARC-Easy 和 HellaSwag 题，复用同题稠密教师缓存，沿用已有检查点、可见词表和原始题面。评分过程沿用 BF16、原生逐层 RoPE 和按 Unicode 码点归一的候选对数似然。[模型构造](../plan.json) · [独立 OPUS 判定](../fresh_opus/decision.json) · [冻结多选协议](protocol.json)

教师 HF BPE 与候选的 `VisibleBPE` 各对 **14,256** 条原提示和 **53,345** 个候选完成了 UTF-8 文本往返和精确 token 前缀检查。准确率的直接区间以同一题为单位配对 bootstrap **10,000** 次。逐任务要求准确率差的 95% 区间下界至少 **−3** 个百分点，三任务等权宏平均至少 **−1** 个百分点。两项阈值沿用原协议。[原始质量协议](../../../quality_gate_protocol.json)

## 实机结果

| 任务 | 题量 | 完整教师 | 重配实体 | 准确率差，百分点［配对 95% 区间］ | 原门槛 |
| --- | ---: | ---: | ---: | ---: | --- |
| PIQA | 1,838 | 78.62% | 78.67% | +0.05441 ［−0.54407, +0.65288］ | 通过 |
| ARC-Easy | 2,376 | 80.81% | 81.06% | +0.25253 ［−0.46296, +0.96801］ | 通过 |
| HellaSwag | 10,042 | 74.64% | 74.25% | −0.38837 ［−0.64728, −0.10954］ | 通过 |
| **三任务等权宏平均** | **14,256** | **78.02089%** | **77.99374%** | **−0.02715 ［−0.35438, +0.29804］** | **通过** |

三个任务及宏平均都通过原门槛。HellaSwag 的配对区间低于零，显示该实体在此任务有小幅下降。PIQA、ARC-Easy 与宏平均的区间均跨零。结论范围为这三个冻结英文多选任务。候选在单张 H100 上严格重载并计数，教师使用原先按同一原生评分配置缓存的逐题结果。[机器判定](quality_gate_decisions.json) · [全部配对区间](quality_gate.csv) · [14,256 题的成对预测](quality_gate_per_item.csv) · [原选项哈希及两端对数似然](choice_log_probabilities.csv)

## 复现

冻结协议记录了检查点、主干和词表构造、字节留出的判定、三份题库以及三份教师缓存的 SHA-256。原缓存和实体在位时，可复用冻结协议运行评分入口。[评分脚本](../../../../../scripts/score_olmo_context_rebalanced_choices.py)

```bash
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
.venv/bin/python scripts/score_olmo_context_rebalanced_choices.py evaluate --device cuda:0
```
