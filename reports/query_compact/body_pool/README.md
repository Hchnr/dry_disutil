# 固定 512 校准 token，分给多篇训练文本值得吗

在 OLMo 3 7B 上，固定 **6.0000303%** 减参、**6,860,128,256** 个实体参数和 rank9 RMS 补偿。把 512 个校准 token 分成四篇各 128 token 后，正文 Fisher 与精确 KL 在 PG-19 开发集上都比原单篇 512 token 档差，C4 变化较小。 [原单篇对照](../body_fisher/README.md)

## 预锁定的校准池

- **1×512。** 原报告的 train-0000 前 512 token。
- **4×128。** WikiText-2 训练文件前四篇 train-0000、train-0001、train-0002、train-0003 各前 128 token。
- **2×256。** 同一训练文件前两篇 train-0000、train-0001 各前 256 token。

多篇方案都保留原文章。预先固定文件顺序、文章 ID 和各前缀 token 哈希。每篇独立设置因果窗口和位置编号，每个池仅跑 **一次 batched 教师前向**，教师不更新，也无反向。原正文 Fisher 对每篇求 $\mathrm{Var}_p(\delta z)$，精确 KL 对同一扰动计算 $\log\sum_j p_j\exp(-\delta z_j)+\sum_j p_j\delta z_j$。两者均从 query 2 开始按篇平均，扰动只作用于首位置与自身之间的历史正文。池化对逐篇绝对代价取算术平均，排序、完整旋转平面约束、低增益起始掩码与 rank9 结构导出沿用旧实验。 [锁定的 ID 与哈希](calibration_plan.json)

H100 上，4×128 捕获与打分用时 1.20 秒，2×256 用时 2.12 秒，已分配显存峰值均约 13.85 GiB（含教师）。4×128 的 Fisher 总代价质量在四篇中占 24.11%–26.37%。52,900 个有效平面上的逐篇 Spearman 为 0.900–0.932；精确 KL 为 0.901–0.933。原 train-0000 前 128 token 的新批次与原 1×512 前向中的同一前缀，两项逐平面排序的 Spearman 均为 1。 [逐篇绝对代价份额](document_score_mass.csv) · [跨文档相关性](document_score_correlations.csv)

## 固定预算的真实开发评测

开发评分使用 PG-19 开发集 50 篇及 C4 第一分片 128 篇，评分上下文仍为 2,048 token。同一语料逐篇配对重采样 10,000 次。预定质量门槛为两域的相对教师 PPL 增幅 95% 区间上界均不超过 +2%。 [逐档分数](development.csv) · [同预算配对差](paired.csv)

| 校准池与排序 | PG-19 PPL 增幅及 95% 区间 | C4 PPL 增幅及 95% 区间 |
| --- | --- | --- |
| 零文本 Cross6 | +5.516% [+5.127%, +5.911%] | +3.135% [+2.756%, +3.705%] |
| 1×512，Fisher | +2.722% [+2.431%, +3.030%] | +1.362% [+1.006%, +1.938%] |
| 1×512，精确 KL | +2.712% [+2.423%, +3.017%] | +1.364% [+1.009%, +1.940%] |
| 4×128，Fisher | +3.462% [+3.168%, +3.772%] | +1.441% [+1.136%, +1.930%] |
| 4×128，精确 KL | +3.453% [+3.158%, +3.766%] | +1.447% [+1.139%, +1.940%] |
| 2×256，Fisher | +3.541% [+3.175%, +3.928%] | +1.494% [+1.139%, +2.070%] |
| 2×256，精确 KL | +3.535% [+3.168%, +3.923%] | +1.493% [+1.144%, +2.056%] |

相对同准则的 1×512，在 PG-19 上 4×128 的 Fisher 和精确 KL 分别使 PPL 增加 **0.720%**（配对区间 +0.573% 至 +0.844%）和 **0.721%**（+0.580% 至 +0.848%）；2×256 分别增加 **0.797%**（+0.669% 至 +0.942%）和 **0.801%**（+0.670% 至 +0.948%）。C4 上 4×128 的两个配对区间均含零，2×256 的两个区间均高于零。整体上，固定 512 token 预算时，这两个预锁定的多篇方案未改善原方案。和单篇对照相比，它们同时改变文章覆盖和有效历史长度。四个多篇候选均未过双域门槛，未读取 PG-19 测试或 C4 第二分片。 [主对照的冻结验收](development_freeze.json)

## 同文四块的控制

把同一 train-0000 的前 512 token 分成连续四块，每块 128 token。**重置上下文**在一次 batch 调用里让每块独立进入教师，直接复用已封存的纯 Fisher 代价，导出时无新增前向。**保留上游隐藏态**让同一段完整进入教师，然后仅在排序计算中截断可见历史并重置各块的 RoPE 位置。两者在相同块内容、评分窗口、无效边界查询和 Fisher 目标下比较。第一块相对已缓存的重置数据，Fisher 的相对 L2 差为 $6.62\times10^{-7}$。后续三块的相对差分别为 53.7%、62.3%、59.7%，说明上游历史确实让相同评分窗口内的归一化 Q/K 发生变化。 [重置协议](reset_history_plan.json) · [保留隐藏态协议](restricted_history_plan.json)

| 同一正文 Fisher 排序 | PG-19 PPL 增幅及 95% 区间 | C4 PPL 增幅及 95% 区间 |
| --- | --- | --- |
| 同文 1×512，完整上游和评分历史 | +2.722% [+2.431%, +3.030%] | +1.362% [+1.006%, +1.938%] |
| 同文四块，上游与评分都重置 | +3.077% [+2.747%, +3.432%] | +1.437% [+1.124%, +1.925%] |
| 同文四块，保留上游历史、限制评分窗口 | +3.727% [+3.388%, +4.075%] | +1.456% [+1.131%, +1.974%] |
| 四篇各 128，上游与评分都重置 | +3.462% [+3.168%, +3.772%] | +1.441% [+1.136%, +1.930%] |

保持同一文本与完整上游隐藏态，将评分改成局部窗口和块内有效查询后，PG-19 PPL 比完整评分增加 **0.978%**（配对区间 +0.786% 至 +1.167%）。在评分窗口和查询完全一致时，保留上游长历史的方案比独立重置四块增加 **0.630%**（+0.468% 至 +0.787%）。在都重置的短窗下，同文四块比四篇短池降低 **0.372%**（−0.495% 至 −0.226%）。这三个差在 C4 的区间均含零。PG-19 上，缩短评分历史、上游上下文的处理方式以及更换文本都影响排序；当前两个短窗控制也未过双域门槛。 [控制档分数](history_control.csv) · [单因素配对差](history_control_paired.csv)

## 复跑与逐篇代价

多篇池写出 `scores_per_document.safetensors`。其中 Fisher 和精确 KL 都按 `[文档, 32 层, 32 头, 64 平面]` 保存，值为各文档内的绝对平均代价，文档顺序与冻结计划一致。4×128 和 2×256 的同类 `plane_scores.safetensors` 分别存放物理导出用的算术平均。保留隐藏态的控制使用相同布局保存逐块结果。

~~~bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
root=/tmp/dry_disutil_20261218
for pool in 4x128 2x256; do
  python scripts/query_body_pool.py --pool "$pool" --device cuda:3 \
    --output "$root/query_body_pool_$pool"
done
python scripts/query_body_pool_history.py --device cuda:3 --output "$root/query_body_pool_history"
if [[ ! -s "$root/query_calibration_diversity/plane_scores.safetensors" ]]; then
  python scripts/query_calibration_diversity.py --device cuda:3 --output "$root/query_calibration_diversity" \
    --reference "$root/query_layered_frontier/cross6" --fisher-reference "$root/query_body_fisher/fisher512" \
    --prior-scores "$root/query_body_fisher/plane_scores.safetensors" --pools blocks diverse
fi
python scripts/query_body_pool_history.py --device cuda:3 --output "$root/query_body_pool_reset" \
  --plan reports/query_compact/body_pool/reset_history_plan.json \
  --cached-blocks "$root/query_calibration_diversity/plane_scores.safetensors"
base=(teacher=data/models/olmo-base "fisher512=$root/query_body_fisher/fisher512")
main=("${base[@]}" "cross6=$root/query_layered_frontier/cross6" \
      "exact512=$root/query_body_fisher_finite/exact512")
for pool in 4x128 2x256; do
  for method in fisher exact; do main+=("$method$pool=$root/query_body_pool_$pool/${method}pool512"); done
done
history=("${base[@]}" "fisher4x128=$root/query_body_pool_4x128/fisherpool512" \
         "fisherhistory512=$root/query_body_pool_history/fisherhistory512" \
         "fisherreset512=$root/query_body_pool_reset/fisherreset512")
evaluate() {
  local out=$1
  shift
  python scripts/compression_nll.py --fused --olmo-layer-rope --context 2048 \
    --tokens-per-batch 16384 --logits-chunk 4096 --device cuda:3 \
    --task "$task" --data "$data" --output "$out/$task" --models "$@"
}
for pair in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${pair%%:*}
  data=${pair#*:}
  evaluate results/query_body_pool "${main[@]}"
  evaluate results/query_body_pool_history "${history[@]}"
done
python scripts/report_query_body_pool.py --history results/query_body_pool_history --freeze
~~~

[逐篇与逐块校准指纹](sources.sha256)
