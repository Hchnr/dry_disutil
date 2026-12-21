# 按层 RoPE 下的 OLMo 3 7B 零文本压缩前沿

本轮继续评估冻结的 **5.0116%** 档，并尝试 **6.00003%** 实体减参。教师有 7,298,011,136 个参数。6% 等预算组的每个学生均有 **6,860,128,256** 个参数，少 437,882,880 个。构造阶段只计算权重，没有读取校准 token、调用教师前向或运行反向。评分只使用 PG-19 开发集 50 篇和 C4 第一个分片的 128 篇，2,048 token 上下文和配对重抽样规则与前轮一致。双域的相对 PPL 增幅 95% 区间上界均不超过 +2% 才通过开发门槛。

## 分层传播与同参数对照

传播阶段按 OLMo 3 的 24 个滑动层、8 个全局层逐层计算。滑动层保留普通 RoPE 的频率和倍率 1，全局层使用原 YaRN 频率与倍率。Q/K 乘积的平方通过全局层的 RoPE 倍率四次方修正。相位相关的交互能量以两个均匀位置之差平均。估计自身注意力时，以非负均匀滞后计算同位置与上下文 logits 的均值差，按层修正 V/O 残差闭包中的自身权重。滑动层的两个计算均受窗口限制。另保留自身权重固定为 0.25 的对照。评分阶段沿用已验证的 `--olmo-layer-rope`。 [OLMo 3 训练策略](https://arxiv.org/html/2512.13961v2#S3.SS6.SSS4) · [分层 RoPE 确认结果](frontier_layer_rope.md)

6% 纯 Q/K 路径净移除 106,905 个投影行。缩 FFN 至 10,880 的联合路径净移除 94,617 个 Q/K 行，其余预算等价地从 gate、up、down 去除。跨层版本利用高斯均值 Jacobian、注意力/FFN 残差连接与输出投影，逆向传播输出二次型，再按各注意力头输出方向重新加权。为控制连乘的条件数，每层重新归一并与各向同性度量等权混合。补偿对照在同一删除掩码、同秩下，用权重先验二阶矩提取补偿主方向。rank17 档包含比 rank9 多 512 个补偿行，对应提高被删原始通道总数以保持净预算。

| 构造 | 减参 | PG-19 增幅及 95% 区间 | C4 增幅及 95% 区间 |
| --- | ---: | --- | --- |
| 原冻结纯 Q/K | 5.012% | +1.63% [+1.43%, +1.84%] | +1.05% [+0.85%, +1.35%] |
| 分层矩，纯 Q/K，rank9 | 6.000% | +6.84% [+6.38%, +7.32%] | +4.24% [+3.81%, +4.81%] |
| 自身权重固定 0.25，纯 Q/K，rank9 | 6.000% | +5.96% [+5.60%, +6.30%] | +3.08% [+2.68%, +3.69%] |
| 分层矩，FFN 10,880 与 Q/K，rank9 | 6.000% | +4.93% [+4.59%, +5.27%] | +2.84% [+2.52%, +3.29%] |
| 跨层输出度量，纯 Q/K，rank9 | 6.000% | +5.52% [+5.13%, +5.91%] | +3.14% [+2.76%, +3.71%] |
| 协方差补偿，同一纯 Q/K 掩码，rank9 | 6.000% | +6.89% [+6.43%, +7.37%] | +4.24% [+3.82%, +4.82%] |
| 协方差补偿，纯 Q/K，rank17 | 6.000% | +7.18% [+6.69%, +7.71%] | +4.53% [+4.09%, +5.13%] |

6% 的各档均超开发门槛。相同宽度和补偿秩下，跨层权重代理相对分层矩的层内代理，PG-19 和 C4 PPL 分别降低 **1.24%**（配对区间 −1.46% 至 −1.05%）和 **1.06%**（−1.18% 至 −0.93%）。使用一小部分 FFN 预算的学生在等参数组最好，分别降低 **1.79%** 和 **1.34%**。自身权重固定的对照也改善了实测结果。估计自身权重的候选需要校验代理与实际注意力选择之间的关系。

## 失效机制

保留原始 Q/K 投影，用相同的掩码只将被删行的归一化增益置零，可保留真实 RMS 分母并隔离损失。PG-19 上，层内纯 Q/K 6% 由 +6.841% 降为 +6.506%，跨层档由 +5.516% 降为 +5.418%。更换同一掩码下的补偿方案或保留完整分母都无法恢复大部分差距。与分母估计相比，被删除的 Q/K 交互本身解释了更大的 PPL 差距。 [分母诊断](layered6_oracle.csv)

仅靠总平均 Q/K 代理能量会掩盖集中损失。6% 的分层矩纯 Q/K 档删去了约 0.249% 的估计交互能量，但第 29 层单个投影删除的原始平方权重能量达到 37.53%。跨层代理把该层的这个值提高到 42.84%，同时让两域 PPL 明确改善。需要用层的作用而非该层局部原始能量单独判断代价。固定自身权重与估计自身权重的两个方案分别给出 0.407% 和 0.249% 的候选代理损失，实际质量顺序相反。代理数值依赖各自传播的输入分布。

## 更小预算与冻结结论

| 构造 | 减参 | PG-19 增幅及 95% 区间 | C4 增幅及 95% 区间 |
| --- | ---: | --- | --- |
| 分层矩，纯 Q/K，rank9 | 5.500% | +4.389% [+4.070%, +4.722%] | +2.349% [+2.055%, +2.775%] |
| 跨层输出度量，纯 Q/K，rank9 | 5.500% | +3.895% [+3.608%, +4.184%] | +1.909% [+1.634%, +2.323%] |
| 冻结 Q/K 加 FFN 10,992 | 5.098% | +1.792% [+1.573%, +2.009%] | +1.181% [+0.974%, +1.481%] |
| 冻结 Q/K 加 FFN 10,976 | 5.184% | +1.939% [+1.711%, +2.164%] | +1.296% [+1.079%, +1.610%] |
| 冻结 Q/K 加 FFN 10,944 | 5.356% | +2.163% [+1.920%, +2.406%] | +1.511% [+1.280%, +1.846%] |
| 冻结 Q/K 加 FFN 10,880 | 5.701% | +2.535% [+2.292%, +2.778%] | +1.870% [+1.622%, +2.235%] |
| 冻结 Q/K 加 FFN 10,816 | 6.046% | +2.846% [+2.595%, +3.098%] | +2.178% [+1.912%, +2.571%] |
| 冻结 Q/K 加 FFN 10,816，闭式修复 down | 6.046% | +2.853% [+2.602%, +3.103%] | +2.181% [+1.915%, +2.577%] |

5.5% 时，跨层权重代理在 PG-19 和 C4 上相对同参数层内代理分别降低 PPL 0.47% 和 0.43%，两个配对区间均低于零。冻结 Q/K 后把后续预算转给 FFN，在更高的 6.046% 档仍比 6.000% 等参数组的最优路径更准。在同一 FFN 掩码下，将原下投影与二阶矩闭式解按 1∶1 混合，两个语料的 PPL 配对区间均落在 ±0.03% 内。

均匀削减的 5.098% 档在 PG-19 的区间上界比门槛高 0.009 个百分点。已冻结的 5.0116% 有双域独立验证。 [开发权重指纹及判定](layered6_dev_freeze.json) · [既有独立复评](frontier_layer_rope.md)

在 H100 上，6% 等参数组共享的权重矩分析用时 8.49 秒，固定自身权重的对照分析用时 1.98 秒。这些时间仅计构造分析，检查点导出、装载和评分单列。

## 固定 Q/K 后按联合误差分配 FFN

在各层沿用已有的低分通道顺序，对前一组待删通道估计整个 FFN 输出的二阶扰动。被删通道的二阶矩包含传播得到的均值项、共享输入在线性近似下产生的相关项，以及各通道的剩余方差。对输出经过 RMSNorm 的扰动，使用方向内积计算交叉项，允许同一层内的删除扰动相消或叠加。联合代价与仅计各通道单独误差的代价各占一半。

局部组在 FFN 的残差输出处度量扰动。跨层组用最终 RMSNorm 和去中心的词表投影建立二次型，再沿注意力与 FFN 的残差 Jacobian 反向传播。每层将度量标准化到单位平均对角值，并与单位阵等权混合，以控制长链的数值偏差。两个方案使用同一权重排序、相同整模参数和每层最多两倍于均匀削减量的约束。整数规划每次移动 16 个 FFN 通道。四个检查点实测均保持冻结基础档的 Q/K 权重，构造过程中仍使用 0 个校准 token、0 次教师前向和反向。

SPDY 已用动态规划分配逐层压缩预算，Global RKU 已用真实激活和梯度给最终状态贡献分配跨层信用。本轮检验由权重传播矩直接估计成组删除的方向与方差，再分配实体参数预算。 [SPDY 原论文](https://proceedings.mlr.press/v162/frantar22a.html) · [Global RKU §4](https://arxiv.org/html/2605.09008#S4)

| 分配与减参 | PG-19 增幅及 95% 区间 | C4 增幅及 95% 区间 | 相对同参均匀档的 PPL 变化（PG-19 / C4） |
| --- | --- | --- | --- |
| 跨层 5.098% | +1.744% [+1.538%, +1.951%] | +1.138% [+0.933%, +1.437%] | −0.048% / −0.043% |
| 跨层 5.356% | +2.089% [+1.858%, +2.319%] | +1.455% [+1.234%, +1.774%] | −0.072% / −0.056% |
| 局部 6.046% | +2.909% [+2.649%, +3.166%] | +2.165% [+1.906%, +2.547%] | +0.061% / −0.012% |
| 跨层 6.046% | +2.884% [+2.627%, +3.137%] | +2.157% [+1.902%, +2.531%] | +0.036% / −0.021% |

5.098% 跨层档有 **6,925,971,456** 个参数，少 **372,039,680** 个参数，通过两个开发集的门槛。相对同参数量均匀档，C4 的配对区间为 −0.065% 至 −0.022%，PG-19 为 −0.098% 至 +0.003%。5.356% 档在两个语料上相对同参数量均匀档的配对区间均低于零，PG-19 仍跨 +2%。6.046% 档的两套分配都让各自代理估计降低约 65%，相对均匀档的四个配对区间均含零。代理给出的排序收益随删减量扩大而消失。 [全部配对差](layered6_paired.csv) · [冻结的 5.098% 及开发判定](layered6_dev_freeze.json) · [冻结档的独立复评](layered_ffn_holdout.md)

5.098% 档保留 12 层完整 FFN，包括前八层与最后一层，主要从第 10–20 层移除通道。每层 FFN 宽度在 10,976 至 11,008 之间。6.046% 档也保护了早期 FFN，多数第 10–19 层达到本轮的删除上限。H100 上装载教师和完成两种代理约用 20.9 秒，四个物理检查点各自导出约 27–28 秒，评分另计。 [逐层预算](layered6_ffn_budget.csv)

## 复跑

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
base=artifacts/query_compact_frontier/plane_moment_qk_only_5_r9
out=/tmp/dry_disutil_20261218/query_layered_frontier
python scripts/query_layered_frontier.py --output "$out" --device cuda:3 \
  --variants qk6 ffn6 cross6 covrms6 covrms6_r17 qk5p5 cross5p5 covrms5p5
python scripts/query_layered_frontier.py --output "$out" --device cuda:3 --variants qk6_fixed
python scripts/query_layered_frontier.py --output "$out" --device cuda:3 \
  --append-ffn-base "$base" --variants append10992 append10976 append10944 append10880 append10816 append_moment10816
python scripts/query_layered_ffn_frontier.py --output "$out" --device cuda:3
score() {
  local suffix=$1
  shift
  local specs=(teacher=data/models/olmo-base)
  local name
  for name in "$@"; do
    if [[ "$name" == frozen5 ]]; then specs+=("frozen5=$base"); else specs+=("$name=$out/$name"); fi
  done
  python scripts/compression_nll.py --fused --olmo-layer-rope --context 2048 \
    --tokens-per-batch 16384 --logits-chunk 4096 --device cuda:3 --task "$task" \
    --data "$data" --output "results/query_layered_frontier/$task$suffix" --models "${specs[@]}"
}
for pair in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${pair%%:*}
  data=${pair#*:}
  score "" frozen5 qk6 ffn6 cross6 covrms6 covrms6_r17
  score _fixed qk6_fixed
  score _5p5 qk5p5 cross5p5 covrms5p5
  score _append append10944 append10880 append10816
  score _append_extra append10992 append10976 append_moment10816
  score _tail tail_local6 tail_transport6 tail_transport5356 tail_transport5098
done
python scripts/query_frontier_denominator_probe.py --olmo-layer-rope --device cuda:3 \
  --source data/models/olmo-base --checkpoints "$out/qk6" "$out/cross6" "$base" \
  --teacher-records results/query_layered_frontier/wiki_pg19_validation/teacher \
  --output results/query_layered_frontier/oracle
python scripts/report_query_layered_frontier.py --freeze
```

[全部开发分数](layered6_development.csv) · [等参数及冻结基线配对差](layered6_paired.csv) · [逐层通道删除与原始/估计能量](layered6_weights.csv)
