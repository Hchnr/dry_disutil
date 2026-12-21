# OLMo 3 7B 的三档零校准压缩通过原质量门槛

**2.691%、5.012%、5.098%** 三个冻结学生均通过项目目标 A 的通用评估。5.098% 档保留 **6,925,971,456** 个参数，比教师少 **372,039,680** 个。WikiText-2 的 PPL 相对增加 **0.894%**，PIQA、ARC‑Easy、HellaSwag 的等权准确率变化 **+0.226 个百分点**（95% 区间 −0.054 至 +0.518）。三项的区间下界均高于原计划允许的 −3 个百分点，均分的区间下界也高于 −1 个百分点。 [预先锁定的权重、评分和门槛](quality_gate_protocol.json) · [原项目判据](../../docs/design/v0.0.1_kickoff/goal.md#如何判断是否成功)

| 任务 | 教师 | 2.691% 减参 | 5.012% 减参 | 5.098% 减参 |
| --- | ---: | ---: | ---: | ---: |
| WikiText-2 测试 PPL，60 篇 | 7.4690 | 7.4690 | 7.5261 | 7.5358 |
| PIQA，1,838 题 | 78.62% | 78.67% | 78.67% | 78.67% |
| ARC‑Easy，2,376 题 | 80.81% | 80.72% | 81.73% | 81.69% |
| HellaSwag，10,042 题 | 74.64% | 74.67% | 74.35% | 74.38% |
| 通用三项等权均分 | 78.02% | 78.02% | 78.25% | 78.25% |
| BoolQ，3,270 题 | 80.37% | 80.40% | 81.31% | 81.35% |
| ARC‑Challenge 测试，1,172 题 | 53.75% | 53.67% | 54.10% | 53.58% |

WikiText-2 以与教师配对的 PPL 增幅上界 ≤5% 为门槛。其他三项全量题目按字符归一化的候选对数似然评分，组合成等权平均。BoolQ 和 ARC‑Challenge 是额外对照。各任务按题目配对重采样 10,000 次，通用均分对各任务独立重采样再求平均。各模型采用相同 token ID 和 BF16，滑动层使用标准 RoPE，全局层使用 YaRN。 [逐任务区间、改判和验收](quality_gate.csv) · [逐题预测与逐篇 NLL](quality_gate_per_item.csv)

5.098% 档在 ARC‑Easy 的准确率变化为 +0.884 个百分点，在 HellaSwag 为 −0.259 个百分点。BoolQ 的 +0.979 个百分点区间为 [+0.245, +1.713]，ARC‑Challenge 的 −0.171 个百分点区间为 [−1.280, +0.939]。两项各有约 4.7% 的题目改变预测。相近的总准确率允许部分问题互有得失。之前冻结的 PG‑19、C4 和 8K 复评是同一权重的语言建模对照。 [5.098% 的双域及长窗复评](layered_ffn_holdout.md)

## 复跑

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
models=(teacher=data/models/olmo-base
        low_gain269=artifacts/query_compact_qk/qk_gain_r16
        moment501=artifacts/query_compact_frontier/plane_moment_qk_only_5_r9
        moment_ffn510=/tmp/dry_disutil_20261218/query_layered_frontier/tail_transport5098)
for pair in wiki_test:data/eval piqa:data/eval arc_easy:data/eval hellaswag:data/eval \
  boolq_validation:data/compression_cross_domain arc_challenge_test:data/compression_arc; do
  task=${pair%%:*}
  python scripts/compression_nll.py --fused --olmo-layer-rope --context 2048 \
    --tokens-per-batch 8192 --logits-chunk 4096 --device cuda:2 --task "$task" \
    --data "${pair#*:}" --output "results/query_quality_gate/$task" --models "${models[@]}"
done
python scripts/report_query_quality_gate.py
```
