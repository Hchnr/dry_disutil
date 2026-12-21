# 固定 6% 参数预算下的最差查询组 Q/K 对照

在 OLMo 3 7B 的 6% 联合压缩档上，重新选择 95 对 Q/K 平面使校准中最差查询组的 Fisher 代价下降 **0.372%**。在同参数的真实开发评分上，PG-19 和 C4 的 PPL 相对原学生分别变化 **+0.0073%** 和 **+0.0018%**，两个配对区间均跨零。候选未达到预先登记的 C4 改善门槛，未进入留出评分。[双域配对](development.csv) · [晋级判定](development_decision.json)

原学生在 C4 开发集上，PPL 增幅最大的网页为 **+29.71%**，只占 **0.694%** 的评分词元，贡献相对教师的额外 NLL 的 **14.08%**。在固定 PG-19 开发集上，同一统计的最高 PPL 增幅为 **+3.89%**，最差书籍贡献额外 NLL 的 **4.34%**。权重选择只读取原有训练文章。[原同参学生](../ffn_robust_budget/shift54/README.md) · [按旧学生挑出的开发误差尾部](document_tail.csv) · [预锁方案](plan.json)

## 固定的构造规则

使用原 WikiText-2 训练篇 `train-0000` 的前 **2,048 个 token**，重新执行一次稠密教师主干前向，收集原末 128 个查询中四个连续 32-query 组的正文 Fisher 矩阵。每个查询看到原有的因果历史。校准 token 增量为零，反向和优化调用均为零。

对每头，令 $F_g$ 为组 Fisher 矩阵，$p$ 为固定的原短历史对角权重。用四组均值的对角统一缩放各组 Fisher，再与 $\operatorname{diag}(p)$ 各取一半。对零方差方向保留原先验对角。四组代价的均值还原原联合学生的排序代价。用长度为 64 的被删平面指示向量 $m$ 计算该组的代价 $m^\top Q_gm$。

每个头最多交换一对，每次恢复一个已删平面并删除一个原保留平面，两者对应等量的 Q/K 合计投影行且原对角权重相差至多两倍。仅接受使本头最大组代价降低至少 0.5%、四组均值增加至多 1% 的交换。最多执行 128 个头的交换，按预计最大组代价绝对降幅选定。实际执行 **95 对**。RMS 补偿秩为 9，仍净删 96,213 个 Q/K 投影行，**227 个非 Q/K 张量逐字节相同**，实际参数数仍为 **6,860,128,256**。[实际交换与校准记录](calibration.json) · [构造脚本](../../../scripts/query_robust_head_groups.py)

四组 Fisher 的平均值逐元素还原已有长历史 Fisher 矩阵。预设的混合代价跨头汇总后，最大组从 **0.000930379** 降到 **0.000926920**（−0.372%），其余三组均略升，四组均值升 **0.168%**。单次教师前向和局部 Fisher 计算用时 8.71 秒，另计模型加载、导出和评分。[校准记录](calibration.json)

## 开发评分

评估沿用两域的文档、教师得分、2,048 token 窗口与分层 RoPE。方括号为按文档配对重采样 10,000 次得到的 95% 区间。

| 开发语料 | 原学生 PPL | 新学生 PPL | 新学生相对原学生 | 新学生相对教师 |
| --- | ---: | ---: | ---: | ---: |
| PG-19 验证，50 篇 | 12.39018 | 12.39109 | +0.0073% [−0.0094%, +0.0239%] | +1.7145% [1.5275%, 1.9062%] |
| C4 第一分片，128 篇 | 12.17216 | 12.17238 | +0.0018% [−0.0100%, +0.0127%] | +1.2929% [1.0340%, 1.7218%] |

预锁的晋级要求包括双域相对教师上界不超过 +2%、PG-19 相对原学生上界不超过 +0.10%，以及 C4 相对原学生上界低于零。候选满足前两项，C4 相对原学生的上界为 **+0.0127%**。

按原学生逐篇退化排序，C4 最差网页的额外 NLL 从 **401.638 降到 399.226**，少 2.412 nats。C4 最差十篇合计反而多 1.334 nats，全 128 篇总计多 3.904 nats。四段来自同一文章，降低本篇中最差组的 Fisher 代价没有带来可确认的跨域收益。[固定尾部逐组统计](document_tail.csv) · [双域配对数据](development.csv)

## 复跑

从仓库根目录运行。复用只读的旧教师与 `shift54` 原始得分，导出新学生并在两域开发集各重跑一次。已有同名制品时，复制计划并仅替换 `outputs` 中的产物和评分路径，同时在下列命令中使用新路径。[源码、模型和结果指纹](SHA256SUMS)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
report=reports/query_compact/query_group_swaps
plan="$report/plan.json"
out=results/query_robust_head_groups
anchor_scores=results/query_history_cross_ffn_shift54
candidate=/tmp/dry_disutil_20261218/query_robust_head_groups/historycorrffn2048
mkdir -p "$out"
sha256sum "$plan" scripts/query_robust_head_groups.py > "$out/preconstruction.sha256"
.venv/bin/python scripts/query_robust_head_groups.py --plan "$plan" --device cuda:6
sha256sum "$plan" "$candidate/config.json" "$candidate/mapping.json" > "$out/predevelopment.sha256"
for pair in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${pair%%:*}
  data=${pair#*:}
  mkdir -p "$out/$task"
  cp -aL "$anchor_scores/$task/teacher" "$out/$task/teacher"
  .venv/bin/python scripts/compression_nll.py --fused --olmo-layer-rope --context 2048 \
    --tokens-per-batch 16384 --logits-chunk 4096 --device cuda:6 --task "$task" --data "$data" \
    --output "$out/$task" --models teacher=data/models/olmo-base "historycorrffn2048=$candidate"
done
.venv/bin/python scripts/report_query_robust_head_groups.py --plan "$plan"
```
