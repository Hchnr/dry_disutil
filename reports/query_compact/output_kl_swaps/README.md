# 6% 等参数实验：用输出 KL 守门的平面交换

在 TailRankFisher512 学生上做等预算交换。三档仍有 **6,860,128,256** 个实体参数，较教师实际减少 **437,882,880** 个（**6.0000303%**）。最保守的 19 对交换降低了校准段两组查询的输出 KL 代价，开发集 PPL 却在 PG-19 和 C4 上分别比原学生高 **0.494%** 与 **0.298%**。 [物理检查点与开发判定](development_decision.json) · [逐篇配对区间](paired.csv)

## 一阶预测与精确回放

使用同一篇 WikiText-2 训练文章 train-0000 的前 512 token，在最后 128 个查询上比较教师与掩码模型的词表分布。两次反向仅求门控导数，教师权重冻结，优化步数为零。局部构造保留教师原 Q/K RMS 分母；真实学生严格重载缩窄后的投影及 rank9 分母补偿。在种子掩码上，单侧门控与同时遮罩 Q/K 的最大输出 logit 差为 0。

均值档使用输出 KL 均值。风险档等权平均 KL 均值和最差四分之一查询的 KL 均值。预测与精确回放采用同一个目标，单位为 nat。起始均值为 **0.008240**，起始风险代价为 **0.017140**。

| 目标 | 交换对数 | 一阶预测降低 | 精确回放目标 |
| --- | ---: | ---: | ---: |
| 均值 | 128 | 0.039510 | 0.100786 |
| 均值 | 384 | 0.059736 | 0.575201 |
| 均值 | 1,024 | 0.080273 | 0.494604 |
| 风险 | 128 | 0.092193 | 0.197720 |
| 风险 | 384 | 0.139687 | 0.846362 |
| 风险 | 1,024 | 0.187052 | 0.897957 |

六个预测降幅都大于各自的起始代价，线性外推落到了该目标的零下界之外。六个真实掩码的回放代价都升高。两档各自导出试验中代价最低的 128 对，构造累计 10 次模型前向。 [全部预测和精确回放](calibration_trials.csv)

守门档在两个梯度排名中提取 118 对候选，44 对单交换在尾段偶、奇两组查询的风险代价均下降。再评估 20 个累积前缀，选出 19 对。偶组代价 **0.022164 → 0.015689**（−29.21%），奇组 **0.011968 → 0.011448**（−4.35%）。每组 64 个查询，来自同一段校准文本。守门阶段共批量回放 139 个掩码序列，用 18 次掩码前向加一次完整教师前向，构造累计 29 次调用。校准始终只使用这段 512 token。 [两组代价](calibration_guard.csv) · [梯度搜索回执](calibration_swaps.json) · [守门回执](calibration_guard_raw.json)

排名窗口没有限制原选择分数的倍率。两种 128 对候选中，新删平面与恢复平面的旧 TailRankFisher 分数之比，其中位数分别为 **913 倍、1,120 倍**。19 对守门交换中，新删平面的原分数之和为 **0.004496**，恢复平面为 **0.000002576**。精确回放控制了同段的输出误差，仍允许舍弃原排序高度看重的平面。 [旧排序分数漂移](priority_drift.csv)

## 双域开发集

分层 RoPE、2,048 token 窗口，PG-19 开发 50 篇与 C4 第一分片 128 篇，按文档配对重采样 10,000 次。表中为相对完整教师的 PPL 增幅及 95% 区间。

| 方法 | PG-19 | C4 |
| --- | ---: | ---: |
| 零文本 Cross6 | +5.516% [+5.127%, +5.911%] | +3.135% [+2.756%, +3.705%] |
| TailRankFisher512 种子 | +2.053% [+1.813%, +2.313%] | +1.647% [+1.241%, +2.318%] |
| 128 对均值交换 | +40.753% [+34.075%, +47.991%] | +21.191% [+18.666%, +23.922%] |
| 128 对风险交换 | +12.263% [+11.321%, +13.222%] | +8.093% [+7.269%, +9.215%] |
| 19 对精确守门 | +2.557% [+2.273%, +2.867%] | +1.950% [+1.548%, +2.625%] |

相对种子，19 对守门档的直接配对差在 PG-19 为 **+0.494%** [+0.380%, +0.615%]，C4 为 **+0.298%** [+0.232%, +0.360%]。同一校准段的两组输出 KL 都降低，仍未转化成另一语料上物理学生的收益。当前对照同时改变了输入语料与分母补偿环节，不能将差距全归于其中一项。三档均未通过两域 PPL 增幅区间上界 ≤2% 的门槛，未评测独立留出。 [完整配对差](paired.csv)

独立的权重掩码回放固定同一组评分查询、绝对位置和下一词元标签，并保留教师原 RMS 分母。接回前面的 1,536 个 token 后，19 对交换引起的平均输出 KL 退化在两篇文章中分别从 **+8.71% 升至 +74.33%**、从 **+15.49% 升至 +57.25%**。这些区间未参与交换选择。 [同查询的长短历史对照](../output_kl_transfer/README.md)

## 复跑

~~~bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
base=/tmp/dry_disutil_20261218
out_base="$base/query_output_kl_repro"
raw=results/query_output_kl_repro
reference="$base/query_layered_frontier/cross6"
anchor="$base/query_calibration_context/tailrankfisher512"
priority="$base/query_calibration_context/plane_scores.safetensors"
probe="$out_base/query_output_kl_swaps"
guard="$out_base/query_output_kl_guard"
python scripts/query_output_kl_swaps.py --device cuda:3 --reference "$reference" \
  --anchor "$anchor" --anchor-scores "$priority" \
  --gain-scores "$base/query_body_fisher/plane_scores.safetensors" --output "$probe"
python scripts/query_output_kl_guard.py --device cuda:7 --reference "$reference" \
  --anchor "$anchor" --anchor-scores "$priority" --probed "$probe" --output "$guard"
baseline=(teacher=data/models/olmo-base "cross6=$reference" "tailrankfisher512=$anchor")
evaluate() {
  local out=$1
  shift
  python scripts/compression_nll.py --fused --olmo-layer-rope --context 2048 \
    --tokens-per-batch 16384 --logits-chunk 4096 --device cuda:3 \
    --task "$task" --data "$data" --output "$raw/$out/$task" --models "${baseline[@]}" "$@"
}
for pair in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${pair%%:*}
  data=${pair#*:}
  evaluate query_output_kl_swaps "swapmean512=$probe/swapmean512" "swaprisk512=$probe/swaprisk512"
  evaluate query_output_kl_guard "swapguard512=$guard/swapguard512"
done
python scripts/report_query_output_kl_swaps.py --input "$raw" --artifacts "$out_base" \
  --anchor-scores "$priority" --output "$raw/report"
~~~

构造脚本要求输出目录尚未存在。使用现有冻结回执直接重算表格时，运行 `PYTHONPATH=src python scripts/report_query_output_kl_swaps.py`。 [脚本、语料和回执 SHA256](sources.sha256)
