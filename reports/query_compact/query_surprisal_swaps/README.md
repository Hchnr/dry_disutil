# 用训练序列的低惊讶度历史选择 Q/K 平面

在 OLMo 3 7B 上固定 **6,860,128,256 个参数**及全部 FFN 权重，通过保护训练序列的低惊讶度历史选择 **26 对 Q/K 平面交换**。相对原 6% 学生，PG-19 和 C4 开发 PPL 分别变化 **−0.0084% 和 −0.0014%**。两个配对区间均覆盖零。候选未通过预锁的 C4 改善门槛，未进入留出评估。[开发集配对](development.csv) · [晋级判定](development_decision.json) · [构造前封存](plan.json)

固定学生的两份 C4 已有结果提供描述性动机。用每篇教师困惑度排序，最低四分位约占旧 128 篇样本的 25.1% 的评分词元及 49.3% 的额外 NLL，在新 512 主机样本中约占 25.7% 的评分词元及 40.1% 的额外 NLL。旧语料排除事后识别的三篇最大退化网页后，该份额降至 22.7%。新语料同样排除三篇时仍为 32.1%。这些观测描述误差集中程度。构造只读取同一 WikiText-2 训练文章和固定的权重或校准制品。[旧标准复评](../ffn_robust_budget/shift54/README.md#锁定权重后的持出评分) · [512 主机独立复评](../c4_host_holdout/README.md)

## 构造

用同一训练文章 `train-0000` 的前 2,048 个 token 执行一次原教师前向。对于固定的末 128 个查询位置，按该位置**之前** 32 个可预测目标的教师平均 NLL 排序。低惊讶度组取其中最低的 32 个查询，另 96 个查询为补组。查询自身和其预测的未来目标均不会进入历史均值。词元、排序方向、查询数及窗口长度在评分前登记。

在同一次前向保存的 Q/K 与 RoPE 张量上，计算两个组各自的正文 Fisher 矩阵。基于两组按 25% 和 75% 加权的总体对角统一缩放，再与原短历史对角先验按一半权重混合。这个加权平均保持原学生的 Fisher 排序目标，实际交换用两组各 50% 的目标使低惊讶度查询权重翻倍。

每个头最多交换一对、全局最多 128 对。每次交换保持该头实际裁掉的 Q/K 合计投影行数相同，两个平面的原对角先验相差至多两倍。低惊讶度组的代价需下降至少 0.5%，补组及原总体代价均最多增加 1%，同时等权目标需降低。RMS 秩依旧为 9，保持 227 个非 Q/K 张量逐字节相同。没有反向或优化步骤。[代码与目标约束](../../../scripts/query_surprisal_swaps.py)

规则在 1,024 个头中找到 **26 对**符合全部约束的平面交换。低组和补组的过去 32 个目标 NLL 中位数分别为 **1.554 和 1.984 nats**。两个条件 Fisher 合并后与存档总体矩阵的相对误差为 **1.25×10⁻⁵**。跨头汇总，低组代价下降 **0.151%**，补组增加 **0.066%**，按原查询比例加权的总体代价增加 **0.012%**。稠密教师前向和局部代价计算共耗时 4.73 秒，另计加载、导出与评分。[训练组及交换记录](calibration.json)

## 实体模型开发评分

固定文档、教师记录、分层 RoPE 与 2,048 token 上下文。方括号为按文档配对重采样 10,000 次所得的 95% 区间。

| 语料 | 原学生 PPL | 新学生 PPL | 新学生相对原学生 | 新学生相对教师 |
| --- | ---: | ---: | ---: | ---: |
| PG-19 验证，50 篇 | 12.39018 | 12.38914 | −0.0084% [−0.0259%, +0.0086%] | +1.6985% [1.5126%, 1.8923%] |
| C4 第一分片，128 篇 | 12.17216 | 12.17200 | −0.0014% [−0.0094%, +0.0067%] | +1.2898% [1.0295%, 1.7187%] |

两域相对教师的区间上界低于 2%，PG-19 相对原学生的上界满足 +0.10% 容差，C4 相对原学生的上界为 +0.0067%，超过预锁的零门槛。

按原学生的逐篇退化固定排序，C4 最差网页的额外 NLL 从 401.638 降至 399.727，减少 1.911 nats。最差十篇合计多 1.932 nats，全 128 篇少 3.023 nats。旧学生的最差网页有小幅改善，保护这一个训练篇中的低惊讶度查询组尚未带来可确认的跨域收益。[固定误差尾部](document_tail.csv) · [按连续位置分组的独立对照](../query_group_swaps/README.md)

## 复跑

用相同计划导出检查点，之后在 PG-19 验证集和 C4 第一分片上评估。配置、模型和构造日志中的 SHA-256 在新学生开始跑分时固定。如目录中已有结果，复制计划并换成新的输出路径。[源码、模型和结果指纹](SHA256SUMS)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
report=reports/query_compact/query_surprisal_swaps
out=results/query_surprisal_swaps
baseline=results/query_history_cross_ffn_shift54
candidate=/tmp/dry_disutil_20261218/query_surprisal_swaps/historycorrffn2048
mkdir -p "$out"
sha256sum "$report/plan.json" scripts/query_surprisal_swaps.py scripts/query_robust_head_groups.py \
  > "$out/preconstruction.sha256"
.venv/bin/python scripts/query_surprisal_swaps.py --plan "$report/plan.json" --device cuda:6
sha256sum "$report/plan.json" "$candidate/config.json" "$candidate/mapping.json" > "$out/predevelopment.sha256"
for pair in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${pair%%:*}
  data=${pair#*:}
  mkdir -p "$out/$task"
  cp -aL "$baseline/$task/teacher" "$out/$task/teacher"
  .venv/bin/python scripts/compression_nll.py --fused --olmo-layer-rope --context 2048 \
    --tokens-per-batch 16384 --logits-chunk 4096 --device cuda:6 --task "$task" --data "$data" \
    --output "$out/$task" --models teacher=data/models/olmo-base "historycorrffn2048=$candidate"
done
.venv/bin/python scripts/report_query_robust_head_groups.py --plan "$report/plan.json"
```
