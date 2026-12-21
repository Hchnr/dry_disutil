# 同参 6% 压缩的 5.4% Q/K 预算对照

在固定 **6,860,128,256 个实体参数**和原有校准输入时，将 Q/K 的减参比重从 5.6% 降到 5.4%，把约 0.2 个百分点交给 FFN。新学生在 PG-19 和 C4 开发集的相对教师 PPL 增幅分别为 **+1.707%** 和 **+1.291%**，两域通过预定的 2% 区间上界。与同样用实测 Fisher 跨平面项的 5.6 档直接配对时，两个区间都覆盖零。[构造前封存计划](plan.json) · [开发集配对](paired.csv) · [5.6% 对照](../../history_cross_confirmation/README.md)

| 等参模型 | Q/K 减参占教师 | Q/K 净删投影行 | FFN 实删通道 | FFN 减参占教师 |
| --- | ---: | ---: | ---: | ---: |
| TailRank512，纯 Q/K | 6.000030% | 106,905 | 0 | 0% |
| 实测跨平面项，5.6 档 | 5.599972% | 99,777 | 2,376 | 0.400058% |
| 实测跨平面项，5.4 档 | 5.399943% | 96,213 | 3,564 | 0.600087% |

FFN 预算平均从每层 74.25 通道增至 111.375 通道。可选删减量继续按 16 通道分组，唯一一层承担额外的 12 通道。常规上限按两倍平均删量向上对齐为 224 通道。构造复用同一篇 WikiText-2 训练文的 2,048 个唯一 token，FFN 分配新增一次 Q/K 锚点的前 512 token 主干前向。最后复用保存的短历史对角分数和长历史 Fisher 跨平面项完成 Q/K 权重导出。梯度与优化器调用均为零。[FFN 方法](../README.md) · [Q/K 跨平面项代码](../../../../scripts/query_history_cross_transfer.py)

原权重弱尾顺序的共用部分逐项相同。5.4 档继续裁掉 5.6 档的全部 2,376 个通道，再删 1,188 个。19 层被裁剪，14 层各删 224 个，第 13 层删 236 个，第 8、26 层首次裁剪且各删 16 个，另外 13 层保持全宽。最终 FFN 宽度为 10,772–11,008。相对同样删 3,564 通道的纯权重代理分配，最坏组校准误差和从 0.25887 降到 0.19562（−24.4%），传播先验代价从 0.06535 升到 0.07800（+19.4%）。这两个数衡量构造时的风险函数。[逐层预算](allocation.csv) · [FFN 校准记录](ffn_calibration.json)

两个实际学生的 Q/K 保留索引也严格嵌套。5.4 档恢复了 914 个 RoPE 平面，其他已删平面保持原样，等效恢复 3,564 个 Q/K 投影行。最后导出时逐元素核对了 227 个非 Q/K 张量，均与该档 FFN 模板相同。[物理审计](development_decision.json) · [注意力校准记录](cross_calibration.json)

## 开发集

开发集与先前评估使用相同的文档、token、分层 RoPE 和 2,048 上下文。PG-19 有 50 篇，C4 第一分片有 128 篇。方括号为 10,000 次文档配对重采样所得的 95% 区间。

| 学生 | PG-19 PPL | 相对教师 | C4 PPL | 相对教师 |
| --- | ---: | ---: | ---: | ---: |
| 教师 | 12.18223 | — | 12.01701 | — |
| 6% 纯 Q/K | 12.43235 | +2.053% [1.813%, 2.313%] | 12.21497 | +1.647% [1.241%, 2.318%] |
| 实测跨平面项，5.6 档 | 12.39583 | +1.753% [1.543%, 1.964%] | 12.17478 | +1.313% [1.024%, 1.784%] |
| 实测跨平面项，5.4 档 | 12.39018 | **+1.707% [1.519%, 1.900%]** | 12.17216 | **+1.291% [1.031%, 1.723%]** |

5.4 档比 6% 纯 Q/K 的 PPL 低 **0.339%** [−0.465%, −0.223%] 和 **0.350%** [−0.598%, −0.180%]。相对 5.6 档，PG-19 和 C4 的差分别为 **−0.046%** [−0.110%, +0.020%] 和 **−0.021%** [−0.074%, +0.022%]。恢复这批 Q/K 方向、同时追加 FFN 裁剪的效果接近打平。[开发集完整结果](development.csv) · [直接配对](paired.csv)

## 锁定权重后的持出评分

双域开发门槛通过后，以同一个 5.4 档检查点做标准复核。评分前封存了检查点、输入与评分源的 SHA-256。两组 2K 评分沿用原教师逐篇得分。8K 脚本重新评分教师，记录与原结果逐字节相同。8K 从 PG-19 测试书目中抽取不同长片段，用于检验上下文长度。[评分前封存](confirmation/freeze.json) · [逐篇结果](confirmation/per_document.csv)

| 持出语料 | 教师 PPL | 5.4 档 PPL | 5.4 档 PPL 增幅及配对 95% 区间 |
| --- | ---: | ---: | ---: |
| PG-19 测试，100 篇，2K | 12.06212 | 12.29193 | +1.905% [1.701%, 2.143%] |
| C4 第二分片，128 篇，2K | 11.64969 | 11.86411 | +1.841% [1.230%, 2.617%] |
| PG-19 测试，48 篇，8K | 10.33341 | 10.53302 | +1.932% [1.665%, 2.299%] |

三组的 PPL 增幅点估都低于 2%，三个区间上界均超过 2%。相对 5.6 档，PPL 在 PG-19 2K 降 **0.068%** [−0.112%, −0.025%]，在 PG-19 8K 降 **0.072%** [−0.131%, −0.024%]。C4 的变化为 **−0.051%** [−0.125%, +0.013%]。保留更多 Q/K 并多裁 FFN 改善了同一测试语料的两个上下文长度，C4 的配对区间仍覆盖零。[正式评分汇总](confirmation/scores.csv) · [与 5.6 档逐篇配对](confirmation/paired_56.csv)

## 复跑

从项目根目录运行。下列三个构造命令依次导出纯 Q/K 锚点、定宽 FFN 模板和唯一参与新跑分的真实学生。三处导出目录须为空缺路径。开发测使用 PG-19 验证集和 C4 第一分片，按 OLMo 3 的分层 RoPE 设置评分。[源码和结果指纹](SHA256SUMS)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
root=/tmp/dry_disutil_20261218
report=reports/query_compact/ffn_robust_budget/shift54
out=results/query_history_cross_ffn_shift54
mkdir -p "$out"
sha256sum "$report/plan.json" scripts/query_ffn_robust_budget.py scripts/query_history_cross_transfer.py \
  > "$out/preconstruction.sha256"
.venv/bin/python scripts/query_ffn_robust_budget.py --export-anchor --device cuda:6 \
  --plan "$report/plan.json" --output "$root/query_ffn_robust_anchor54"
.venv/bin/python scripts/query_ffn_robust_budget.py --device cuda:6 \
  --plan "$report/plan.json" --output "$root/query_ffn_robust_budget_shift54"
.venv/bin/python scripts/query_history_cross_transfer.py --device cuda:6 \
  --reference "$root/query_layered_frontier/cross6" \
  --tail-reference "$root/query_calibration_context" --gram-reference "$root/query_history_correlated" \
  --prior-scores "$root/query_body_fisher/plane_scores.safetensors" \
  --frozen-ffn "$root/query_ffn_robust_budget_shift54/ffnrobust512" \
  --output "$root/query_history_cross_ffn_shift54"
candidate="$root/query_history_cross_ffn_shift54/historycorrffn2048"
sha256sum "$report/plan.json" "$candidate/config.json" "$candidate/mapping.json" \
  > "$out/predevelopment.sha256"
for pair in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${pair%%:*}
  data=${pair#*:}
  .venv/bin/python scripts/compression_nll.py --fused --olmo-layer-rope --device cuda:6 \
    --context 2048 --tokens-per-batch 16384 --logits-chunk 4096 --task "$task" --data "$data" \
    --output "$out/$task" --models teacher=data/models/olmo-base \
    "tailrankfisher512=$root/query_calibration_context/tailrankfisher512" "historycorrffn2048=$candidate"
done
.venv/bin/python scripts/report_query_ffn_budget_shift54.py
```

将检查点和 `results/query_history_confirmation_shift54` 替换到[标准 2K 和 8K 评分命令](../../layered_ffn_holdout.md#复跑)，模型列表使用教师和 `historycorrffn2048`。评分前和评分后分别调用：

```bash
holdout=results/query_history_confirmation_shift54
.venv/bin/python scripts/report_query_history_confirmation.py freeze \
  --development "$out" --checkpoint "$candidate" --output "$report/confirmation"
.venv/bin/python scripts/report_query_history_confirmation.py report \
  --results "$holdout" --output "$report/confirmation"
.venv/bin/python scripts/report_query_ffn_budget_shift54.py --confirmation "$holdout"
```
