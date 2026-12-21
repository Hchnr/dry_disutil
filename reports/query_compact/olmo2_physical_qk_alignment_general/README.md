# OLMo 2 7B 物理 Q/K 对齐档的通用质量复评

物理 16 行对齐的学生实存 **7,006,195,712** 个参数，相对完整教师减参 **4.00653%**。它比原 **4.033%** 学生多 **1,908,736** 个参数，且已通过原 PG-19 与 C4 独立语言建模门槛。这次使用原通用任务的全部题目，验证这个物理检查点的通用能力。[物理实体与独立留出](../olmo2_physical_qk_alignment/README.md) · [本次冻结协议](protocol.json)

冻结输入为 **PIQA 1,838 道、ARC-Easy 2,376 道、HellaSwag 10,042 道**，总计 **14,256** 道，另计原 **60** 篇 WikiText-2 测试文档。评分沿用原生 OLMo 2 RoPE、BF16、SDPA、上下文 2,048 词元、原分词器和选项的 Unicode 字符数归一化。完整教师和旧学生使用此前归档的同题分数，新实体使用原评分入口实际重跑。比对前检查样本标识、正确标签、分词器、实际参数量、权重和评测代码指纹。

选择题使用 10,000 次按题配对的 95% 区间。三个任务等权准确率相对教师的区间下界需达到 **−1 个百分点**，每项需达到 **−3 个百分点**。WikiText-2 的教师相对 PPL 增幅区间上界需不超过 **+5%**。与旧学生的同题比较用于衡量物理对齐前后的变化，教师相对指标按原门槛判定。[原已通过的 4.033% 档](../olmo2_diagonal_general_quality/README.md)

## 全量选择题结果

物理对齐学生重载后的参数量为 **7,006,195,712**。三项任务各自和等权平均均通过原门槛。下表的变化和区间单位为百分点。[原教师相对结果](quality_gate.csv) · [逐题记录](quality_gate_per_item.csv) · [正式判定](quality_gate_decisions.json)

| 任务 | 题数 | 完整教师准确率 | 对齐学生准确率 | 相对教师的变化及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| PIQA | 1,838 | 81.066% | 80.849% | −0.218 ［−0.871，+0.381］ |
| ARC-Easy | 2,376 | 82.786% | 82.239% | −0.547 ［−1.263，+0.126］ |
| HellaSwag | 10,042 | 80.731% | 80.562% | −0.169 ［−0.428，+0.080］ |
| 三项等权 | 14,256 | 81.528% | 81.216% | **−0.311 ［−0.638，+0.007］** |

对齐学生相对原 4.033% 学生的等权准确率变化为 **−0.091 个百分点［−0.195，+0.010］**。PIQA 准确率持平，4 道题的预测发生变化。ARC-Easy 有 8 道预测变化，净少答对 **6** 道，准确率变化 **−0.253 个百分点［−0.463，−0.084］**。HellaSwag 有 19 道预测变化，净少答对 2 道，区间跨零。相对旧学生可区分的下降出现在 ARC-Easy，幅度仍在项目针对教师设定的门槛内。[与旧学生的直接配对](paired_vs_original_4p033.csv)

原 60 篇 WikiText-2 的 PPL 从教师的 **6.02367** 变为 **6.17203**，增幅 **2.463%［1.871%，3.180%］**，通过原 **+5%** 上界。相对旧学生的 PPL 变化为 **+0.00038%［−0.00839%，+0.01136%］**。[PPL 及原门槛判定](quality_gate.csv)

## 复现

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
out="$(mktemp -d /tmp/olmo2-physical-quality.XXXXXX)"
.venv/bin/python scripts/score_olmo2_physical_alignment_quality.py freeze \
  --report "$out/report" --results "$out/results"
.venv/bin/python scripts/score_olmo2_physical_alignment_quality.py evaluate \
  --report "$out/report" --results "$out/results" --device cuda:6
```
