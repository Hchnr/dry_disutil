# Q/K 跨平面项与固定 FFN 裁剪的 6% 学生

实体参数数为 **6,860,128,256**，较 OLMo 3 7B 教师少 **437,882,880 个（6.00003%）**。在已有的 5.6% Q/K 加 FFN 裁剪方案上保持逐层 FFN 宽度、实际通道索引、全部其余权重及总参数预算。仅用长历史下实测的 Fisher 跨平面项改选 Q/K 平面。导出后逐值核对了 **227 张非 Q/K 张量**。校准输入为同一训练文章的 2,048 个唯一词元，两个 Q/K 评分和原有 FFN 分配结果直接复用，组合阶段无新前向。两个原制品在 BF16 低增益阈值上相差 13 行，因此受影响的 13 个平面沿用原对角分数。[跨平面项](../matched_history.md) · [FFN 分配](../ffn_robust_budget/README.md) · [评分前封存协议](freeze.json)

| 两域开发集 | PPL 增幅 | 95% 配对区间 |
| --- | ---: | ---: |
| PG-19 50 篇，2K | +1.753% | +1.543% 至 +1.964% |
| C4 第一分片 128 篇，2K | +1.313% | +1.024% 至 +1.784% |

开发集两项均满足区间上界不高于 +2%，然后锁定检查点、评分脚本和三组留出协议。PG-19 2K 使用 100 篇测试文本，C4 2K 使用独立第二分片，8K 使用 PG-19 的 48 篇测试长窗。相同预算的纯 Q/K 基线和冻结 FFN 基线的配对对照也一并保存。[开发集配对](development_paired.csv)

| 留出及长窗复查 | PPL 增幅 | 95% 配对区间 |
| --- | ---: | ---: |
| PG-19 测试 100 篇，2K | +1.975% | +1.750% 至 +2.232% |
| C4 第二分片 128 篇，2K | +1.892% | +1.225% 至 +2.745% |
| PG-19 测试 48 篇，8K | +2.005% | +1.697% 至 +2.427% |

三项区间上界都高于 +2%。在 C4 独立分片，逐篇 PPL 增幅中位数为 +1.06%，变化最大的网页为 +44.68%。它占 0.73% 的评分词元，贡献 14.48% 的额外 NLL。此前测试的 5.70% Q/K 学生在同一网页上的增幅为 +52.23%。两份学生在这批 C4 中退化最大的十篇网页集合完全相同，逐篇增幅的 Spearman 相关为 0.913。5.098% 档与 6% 档的最差十篇重叠六篇。这里比较的是固定分片下事后统计的误差集中程度，评分和阈值判断包含全部网页。[留出汇总](scores.csv) · [逐篇 NLL](per_document.csv) · [5.70% 留出](../calibration_diversity/README.md)

## 项目原定的通用任务门槛

同一份 6% 实体学生通过了项目原定的通用质量门槛。WikiText-2 的 PPL 相对增加 **1.364%** [1.173%, 1.573%]，上界低于原定 +5%。三项通用任务的等权准确率由 **78.021%** 变为 **78.040%**，配对差为 **+0.019 个百分点** [−0.268, +0.310]。均分的区间下界高于 −1 个百分点，每项的区间下界也都高于 −3 个百分点。[原有验收协议](quality_gate_protocol.json) · [自动验收](quality_gate_decisions.json)

| 任务 | 教师 | 6% 学生 | 95% 区间的配对变化 |
| --- | ---: | ---: | ---: |
| WikiText-2 测试 PPL | 7.4690 | 7.5709 | +1.173% 至 +1.573% |
| PIQA 准确率 | 78.62% | 78.78% | −0.435 至 +0.762 个百分点 |
| ARC‑Easy 准确率 | 80.81% | 80.85% | −0.547 至 +0.631 个百分点 |
| HellaSwag 准确率 | 74.64% | 74.49% | −0.398 至 +0.100 个百分点 |

补充指标 BoolQ 和 ARC‑Challenge 分别改变 +0.550、−0.768 个百分点，两个区间均跨零。通用任务分数支持该配置达到预先声明的项目标准，三项严格的跨域与长窗门槛仍保留在上节。[全量分数及区间](quality_gate.csv) · [逐题配对](quality_gate_per_item.csv)

## 复现

先按 [FFN 固定排序](../ffn_robust_budget/README.md) 得到 Q/K 减参 5.6% 的 6% 联合模板。用 [长历史校准实现](../../../scripts/query_history_matched.py) 生成短、长历史评分，再用 [实测协方差实现](../../../scripts/query_history_correlated.py) 计算跨平面项。最后用下列命令导出含固定 FFN 的实体检查点。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
root=/tmp/dry_disutil_20261218
.venv/bin/python scripts/query_history_cross_transfer.py \
  --reference "$root/query_layered_frontier/cross6" \
  --tail-reference "$root/query_calibration_context" \
  --gram-reference "$root/query_history_correlated" \
  --prior-scores "$root/query_body_fisher/plane_scores.safetensors" \
  --frozen-ffn "$root/query_ffn_robust_budget_shift56/ffnrobust512" \
  --output "$root/query_history_cross_ffn"
```

对两个开发任务使用原 [配对评分设置](../calibration_diversity/README.md)，回执写入 `results/query_history_cross_ffn`。评分后运行 `scripts/report_query_history_confirmation.py freeze`，脚本验证原先锁定的双域开发门槛并保存检查点及留出来源哈希。沿用 [2K 与 8K 的独立评分命令](../layered_ffn_holdout.md#复跑)，模型列表使用封存协议里的教师和 `historycorrffn2048`。留出回执写入 `results/query_history_confirmation`，最后运行同一脚本的 `report` 入口。

通用任务使用 [原有复跑命令](../quality_gate.md#复跑) 及本报告的 `quality_gate_protocol.json`。将模型列表改为教师和 `historycorrffn2048`，输出到 `results/query_history_quality_gate`，运行 `scripts/report_query_quality_gate.py --results results/query_history_quality_gate --protocol reports/query_compact/history_cross_confirmation/quality_gate_protocol.json --output reports/query_compact/history_cross_confirmation` 复算。
