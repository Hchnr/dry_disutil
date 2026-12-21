# OLMo 3 7B 的 6% Q/K 同预算对照

**6% 的双域门槛在本组中不限于纯权重排序。** 基于真实激活的 RACE 排序让 C4 通过 +2% 门槛，也让 PG-19 优于纯权重对照，但在 PG-19 的 PPL 增幅仍为 **+3.754%**。基于逐段 Fisher 的 RAP 排序在两域都未通过。这里比较的是同一架构和约束下的排序适配，RACE 与 RAP 论文中的 V/O 压缩和恢复训练未进入实验。[5.0116% 同口径参考](../race_rap_reference/README.md) · [分层纯权重实验](../layered6.md)

## 同预算结果

所有 6% 实体检查点均有 **6,860,128,256** 个参数，比教师的 7,298,011,136 个参数少 **437,882,880** 个，实际减参 **6.0000303%**。完整 FFN 宽度仍为 11,008。以下区间为相对同一完整教师的按文档配对 bootstrap 95% 区间。

| 检查点 | PG-19 dev PPL | PG-19 增幅及 95% 区间 | C4 dev PPL | C4 增幅及 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 完整教师 | 12.1822 | — | 12.0170 | — |
| 冻结 5.0116% 纯权重 | 12.3811 | +1.632% [1.427%, 1.836%] | 12.1436 | +1.053% [0.854%, 1.346%] |
| RACE 排序 5.0116% | 12.4533 | +2.225% [2.000%, 2.451%] | 12.0865 | +0.578% [0.421%, 0.821%] |
| RAP 排序 5.0116% | 12.3815 | +1.636% [1.461%, 1.817%] | 12.1297 | +0.938% [0.693%, 1.298%] |
| 分层纯权重 Q/K 6% | 13.0157 | +6.841% [6.379%, 7.323%] | 12.5259 | +4.235% [3.812%, 4.812%] |
| 跨层纯权重 cross6 | 12.8542 | +5.516% [5.127%, 5.911%] | 12.3938 | +3.135% [2.756%, 3.705%] |
| 固定自身权重纯 Q/K 6% | 12.9082 | +5.959% [5.602%, 6.301%] | 12.3873 | +3.082% [2.682%, 3.685%] |
| RACE 排序 6% | 12.6395 | **+3.754% [3.430%, 4.079%]** | 12.1872 | **+1.416% [1.119%, 1.859%]** |
| RAP 排序 6% | 12.8404 | +5.403% [4.905%, 5.941%] | 12.3192 | +2.515% [2.168%, 3.010%] |

RACE6 相对同预算 cross6 的 PPL 在 PG-19 低 **1.670%** [−1.980%, −1.357%]，在 C4 低 **1.667%** [−1.864%, −1.466%]。RAP6 相对 cross6 在 PG-19 变化 −0.107% [−0.633%, +0.471%]，在 C4 低 0.602% [−0.815%, −0.370%]。两种排序从各自 5.0116% 档扩展到 6% 时，均只追加 17,611 个删除行，原删除行全部保留。RACE 的 PPL 分别增加 1.496% 和 0.833%，RAP 分别增加 3.707% 和 1.562%。[完整开发集表](development.csv) · [直接配对差异](paired.csv)

## 原分母反事实

在 PG-19 保留原教师稠密 Q/K 投影，只将学生删除位置的增益置零。这个反事实保留原 RMS 分母机制，沿用相同掩码和分层 RoPE。两组样本的配对差异显示，主要损失对应所删的 Q/K 交互。

| 6% 掩码 | 物理学生 PPL | 保留原分母 PPL | 原分母相对教师差异及 95% 区间 | 原分母相对物理学生差异及 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| RACE | 12.6395 | 12.6328 | +3.698% [3.389%, 4.007%] | −0.054% [−0.111%, +0.002%] |
| RAP | 12.8404 | 12.8764 | +5.698% [5.175%, 6.264%] | +0.280% [+0.217%, +0.348%] |

## 固定办法

保留原参考实验的 \(10^{-3}\) 共同增益掩码，并按完整 RoPE 平面排序补足预算。每个 Q/K 投影仍有 8 个 PCA 行和 1 个对角能量行，净删 106,905 行。直接复用已有的 RACE 激活能量和 RAP v4 根 Fisher 分数。原分数来自同一批四段、每段 512 token 的 WikiText 训练输入。RACE 的排序需要四次前向，RAP 还需要四次反向，这次增加预算未追加校准调用。新增评分沿用分层 RoPE、2,048 token 上下文、16,384 token 批限和 4,096 token logits 分块。PG-19 50 篇、C4 第一分片验证 128 篇的逐篇 token 数和所有冻结收据已核对。[RACE 算法 1](https://arxiv.org/html/2610.28385v1) · [RAP v4 `4](https://arxiv.org/html/2602.02599v4#S4) · [模型与数据指纹](manifest.json) · [逐篇原始 NLL](per_document.csv)

## 复跑

先完成上一档参考报告中的校准打分，保留 `pair_scores.safetensors` 和 `calibration.json`。同预算权重对照来自 [分层纯权重实验](../layered6.md)。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
his=/tmp/dry_disutil_20261218/query_layered_frontier
old_scores=/tmp/dry_disutil_20261218/qk_projection_reference
new=/tmp/dry_disutil_20261218/qk_projection_reference6

for method in race rap; do
  .venv/bin/python scripts/export_query_pair_reference_6.py --source data/models/olmo-base \
    --budget-reference "$his/qk6" --scored "$old_scores" --output "$new" --method "$method"
done
for item in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${item%%:*}
  data=${item#*:}
  .venv/bin/python scripts/compression_nll.py --fused --olmo-layer-rope --device cuda:1 \
    --context 2048 --tokens-per-batch 16384 --logits-chunk 4096 --task "$task" \
    --data "$data" --output "results/query_compact_qk_reference6/$task" \
    --models teacher=data/models/olmo-base frozen5=artifacts/query_compact_frontier/plane_moment_qk_only_5_r9 \
             qk6="$his/qk6" qk6_fixed="$his/qk6_fixed" cross6="$his/cross6" \
             race6="$new/race" rap6="$new/rap"
done
.venv/bin/python scripts/query_frontier_denominator_probe.py --olmo-layer-rope --device cuda:0 \
  --source data/models/olmo-base --checkpoints "$new/race" "$new/rap" \
  --teacher-records results/query_compact_qk_reference6/wiki_pg19_validation/teacher \
  --output results/query_compact_qk_reference6/oracle_pg19
```
