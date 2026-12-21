# OLMo 3 7B 分层 RoPE 复评

冻结的 **5.0116% 减参**检查点在分层 RoPE 实现下，通过了 PG-19 与 C4 的双域门槛。通过要求每个数据集上，相对原教师的 PPL 增幅的 95% 配对区间上界不超过 +2%。模型有 **6,932,262,912** 个参数，实际移除 **365,748,224** 个参数。

OLMo 3 的训练方案只在全局注意力层使用 YaRN，滑动窗口层使用普通 RoPE。项目固定的 Transformers 5.6.2 受回归影响，滑动层也收到 YaRN；上游已恢复分层策略。本轮评分启用 `--olmo-layer-rope`，将分层行为同时应用到教师与学生。 [OLMo 3 论文 §3.6.4](https://arxiv.org/html/2512.13961v2#S3.SS6.SSS4) · [Transformers 修复 #46911](https://github.com/huggingface/transformers/pull/46911)

## 固定样本与结果

沿用原冻结的模型权重、评分输入和 2,048 token 上下文配置。两套样本是 PG-19 原测试集 100 篇及 C4 英文验证集第二分片中的独立 128 篇。分词器、输入标识、token 计数和评分协议在同一比较内逐项核对，区间按文档配对重采样 10,000 次。本轮没有调参。 [模型和样本冻结清单](frontier_confirmation_freeze.json)

| 数据 | 教师 PPL | 5.0116% 学生 PPL | 相对 PPL 增幅 | 95% 配对区间 |
| --- | ---: | ---: | ---: | ---: |
| PG-19 测试，100 篇 | 12.0621 | 12.2336 | +1.421% | [+1.293%, +1.549%] |
| C4 第二分片，128 篇 | 11.6497 | 11.7952 | +1.249% | [+0.872%, +1.725%] |

原评分实现得到的教师 PPL 分别为 16.0493 和 13.3177。分层复评后，教师 PPL 在两套数据上分别下降约 24.8% 和 12.5%。原实现得到的 5.0116% 候选相对增幅在 PG-19 为 +0.447%，在 C4 为 +1.983%，C4 区间跨过 +2%。这两份评分记录对应不同的 RoPE 策略。 [原评分](frontier_confirmation.csv) · [分层复评汇总](frontier_layer_rope.csv) · [分层复评逐篇 NLL](frontier_layer_rope_per_document.csv)

## 旧冻结档的同口径对照

两个先前选定的检查点也在这两套输入上重载，权重及映射摘要与原冻结一致。表中值为相对本轮教师的 PPL 增幅及其 95% 配对区间。

| 固定检查点 | 减参 | PG-19 测试 | C4 第二分片 |
| --- | ---: | --- | --- |
| 仅 Q/K，增益阈值 10⁻⁶，每投影最多 16 行 RMS 补偿 | 2.691% | −0.014% [−0.026%, −0.002%] | +0.004% [−0.003%, +0.011%] |
| Q/K 与 FFN，增益阈值 10⁻³，每投影 1 行对角补偿 | 3.982% | +1.058% [+0.982%, +1.139%] | +0.918% [+0.832%, +1.006%] |
| 仅 Q/K，权重矩选 RoPE 平面，每投影 9 行补偿 | 5.012% | +1.421% [+1.293%, +1.549%] | +1.249% [+0.872%, +1.725%] |

[2.691% 档冻结清单](query_key_freeze.json) · [3.982% 档冻结摘要](combined_frozen.sha256)

## 复跑

~~~bash
export PYTHONPATH=src OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
for pair in wiki_pg19_test:data/pg19 wiki_c4_confirmation:data/query_frontier_confirmation; do
  task=${pair%%:*}
  data=${pair#*:}
  python scripts/compression_nll.py --fused --olmo-layer-rope --context 2048 \
    --tokens-per-batch 16384 --logits-chunk 4096 --device cuda:3 --task "$task" \
    --data "$data" --output "results/query_compact_layer_rope/$task" \
    --models teacher=data/models/olmo-base \
      qk_plane5=artifacts/query_compact_frontier/plane_moment_qk_only_5_r9 \
      qk_gain_r16=artifacts/query_compact_qk/qk_gain_r16 \
      qk_ffn_wide=/tmp/dry_disutil_20261218/query_compact/ffn_qk_wide
done
python scripts/report_query_layer_rope.py
~~~
