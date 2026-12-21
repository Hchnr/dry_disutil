# OLMo 3 7B 的零文本 Q/K 减参前沿

按 OLMo 3 的分层 RoPE 训练配置重评后，冻结的 5.0116% 检查点通过了两个独立数据集的 +2% 门槛。本文表格记录原运行时的开发过程。[分层 RoPE 复评](frontier_layer_rope.md) · [等参数量参考](race_rap_reference/README.md)

教师有 7,298,011,136 个参数。所有候选只从教师权重和已导出的零文本 FFN 权重推导，构造读取 0 个 token，执行 0 次教师前向和反向。同一任务中用相同分词器和评测输入，按文章配对重采样 10,000 次。开发只使用 PG-19 的 50 篇开发文档和此前固定的 C4 128 篇。PPL 相对教师增加最多 2% 是唯一验收线，要求两个域的 95% 区间上界均不超过 2%。

## 单坐标增益阈值

Q/K 原始投影列长为 4,096，每删一个输出行移除 4,096 个参数。每层每个投影追加一行对角 RMS 补偿，表中净减参计入这些行。增益加权能量以 `sum_i g_i² ||w_i||²` 计量。

| 增益绝对值上限 | Q/K 被删行数 | Q/K 净减参，整模 | 删除原始能量 | 删除增益加权能量 |
| ---: | ---: | ---: | ---: | ---: |
| 0.001 | 58,725 | 3.292% | 0.11661% | <0.000001% |
| 0.003 | 60,502 | 3.392% | 0.12739% | 0.0000001% |
| 0.01 | 61,996 | 3.476% | 0.14428% | 0.0000011% |
| 0.03 | 63,049 | 3.535% | 0.17172% | 0.0000154% |
| 0.10 | 64,294 | 3.605% | 0.25258% | 0.0006085% |
| 0.45 | 77,070 | 4.322% | 3.20055% | 0.5249349% |

0.45 再合并宽度 10,880 的 FFN，可以达到 **5.012%** 实体减参，但 PG-19 与 C4 的 PPL 分别为 **57.61 和 34.09**，教师为 16.39 和 13.59。按增益加权的全模型能量很小，仍可能丢失真实输入依赖的强交互方向。阈值 0.03 与同一 FFN 组合达到 **4.225%** 整模减参，PG-19 PPL 增加 **1.484%**（95% 区间 +1.265% 至 +1.701%），C4 增加 **1.071%**（+0.960% 至 +1.189%）。阈值 0.10 的对应增幅分别为 +7.100% 与 +3.554%，均超线。[逐层、逐权重阈值扫描](frontier_gain_scan.csv)

## 权重矩估计 RoPE 平面的交互能量

保留原增益阈值 0.001 的掩码为起点，以额外删除一个完整 RoPE 平面为分配单元。同一已配对的 Query 和 Key 平面输出记为 `q₀,q₁,k₀,k₁`，其中增益已折入权重行。其双线性映射随相对相位由两个分量加权组成，`A=q₀⊗k₀+q₁⊗k₁`、`B=q₁⊗k₀−q₀⊗k₁`。均匀相位下的平均平方能量为 `(||A||²+||B||²)/2`，等于两侧平面能量乘积的一半。两侧的权重行先用原投影 RMS 能量归一，各层按预计删除损失与新增可省行数分配。

各向同性版本直接用行内积。权重矩版本从均匀质量的教师词嵌入行开始，按 [跨层残差矩传播](../weight_moments/README.md) 的固定自身注意力质量 0.25 算各层输入的 `C+μμᵀ`。半矩版本将其单位平均方差化后，与单位阵各占一半。无符号的 RMS 能量护栏只参与分配，已删原始 Q/K 行的分母贡献仍用真实权重构造的对角补偿行处理。另一组使用 2,048 的固定上下文长度估计相位由均匀位置差分产生的分布，另测使用 V/O 算子能量加权。RACE 在 RoPE 成对约束下使用真实校准输入的 Q/K 激活能量之和，RAP 使用真实数据估计 Fisher 评分。这里比较的是权重矩能否替代该步骤，以及额外保留 RMS 分母贡献后能达到的实体参数预算。[RACE 联合 Q/K 激活能量](https://arxiv.org/html/2610.28385v1) · [RAP](https://arxiv.org/html/2602.02599v4)

构造保持真实净删行数相同。例如 5.012% 的等参候选恰好移除 365,748,224 个参数。附加 9 行分母补偿相对 1 行，需要多裁 512 个原始行才能维持精确预算。评分用保留 RoPE 原精度缓冲的加载器，报告收录加载器指纹。

## 等参数开发结果

表中为相对同批教师的 PPL 增幅及 95% 配对区间。

| 方式 | 整模减参 | PG-19 开发 | C4 开发 |
| --- | ---: | --- | --- |
| 增益 0.03，FFN 10,880，秩 1 | 4.225% | +1.48% [+1.27%, +1.70%] | +1.07% [+0.96%, +1.19%] |
| 增益 0.45，FFN 10,880，秩 1 | 5.012% | +251.52% [+226.02%, +278.84%] | +150.90% [+134.39%, +169.02%] |
| 各向同性平面，FFN 10,880，秩 1 | 5.012% | +90.84% [+82.59%, +99.39%] | +50.71% [+46.64%, +54.89%] |
| 半矩平面，FFN 10,880，秩 1 | 5.012% | +2.66% [+2.18%, +3.12%] | +2.06% [+1.81%, +2.34%] |
| 半矩平面，FFN 10,944，秩 1 | 5.012% | +2.38% [+1.89%, +2.86%] | +2.20% [+1.91%, +2.55%] |
| 半矩平面，完整 FFN，秩 1 | 5.012% | +1.25% [+0.69%, +1.76%] | +1.83% [+1.54%, +2.18%] |
| 半矩平面，完整 FFN，秩 9 | **5.012%** | **+0.59% [+0.03%, +1.09%]** | **+1.63% [+1.36%, +1.95%]** |

通过开发双域门槛的 5.012% 档有 **6,932,262,912** 个参数。它保留宽度 11,008 的完整 FFN，共删除 44,605 个 Q 行和 45,265 个 K 行，再附加 576 个只恢复分母的行。每个补偿由 8 个低秩方向和 1 个对角剩余能量行组成。其删除的原始 Q/K 权重能量为 8.10%。按权重矩估算的平面交互能量仅减少约 0.089%。这两个比例度量不同对象，后者是选择代理。

同参数量下最明显的收益来自跨层权重矩所恢复的输入方向，再把参数预算集中给 Q/K。2,048 上下文相位加权、V/O 加权以及全矩都未超过半矩主方案。完整 FFN 中从 1 行补偿换成 9 行、保持相同净减参时，新增的 512 个裁剪行也改变了掩码，结果对应整个组合。 [实际开发分数](frontier_development.csv) · [等参数量配对差](frontier_paired.csv)

## 独立确认

只冻结开发双域通过且减参最高的 5.012% 档。PG-19 采用 100 篇原测试文档。C4 从第二个固定英文验证 shard 提取 128 篇，排除开发 C4 的 128 个主机名及相同文本。输入、配置、映射和物理权重的 SHA256 均在本轮确认评分前锁定。

| 独立数据 | 教师 PPL | 冻结学生 PPL | 相对增幅 | 95% 配对区间 | +2% 验收 |
| --- | ---: | ---: | ---: | --- | --- |
| PG-19 测试，100 篇 | 16.0493 | 16.1210 | +0.447% | [+0.105%, +0.761%] | 通过 |
| C4 第二 shard，128 篇 | 13.3177 | 13.5818 | +1.983% | [+1.487%, +2.583%] | 未确定 |

两个独立域的点估计均在 +2% 内。由于 C4 的区间跨过门槛，**严格双域持出验收仍未确认**。 [冻结清单](frontier_confirmation_freeze.json) · [确认分数](frontier_confirmation.csv) · [逐篇配对 NLL](frontier_confirmation_per_document.csv)

冻结模型另存于 `artifacts/query_compact_frontier/plane_moment_qk_only_5_r9`，物理 SHA256 与评分前锁定的检查点一致。

## 误差机制

**精确保留原分母的诊断。** 从宽 10,880 的 FFN 学生开始保留原始完整 Q/K 权重，只将对应被删行的 RMSNorm 增益置零。这使推理时仍能算完整 RMS 分母，掩码屏蔽的注意力分子与压缩检查点一致。0.45 标量阈值与各向同性平面的 PG-19 PPL 从物理学生的 **57.61、31.28** 降至 **52.23、27.89**。这两组保留分母也远高于教师。诊断模型仍承担原 Q/K 投影参数，供定位误差来源。

**近频平面合并的可行性扫描。** 对相邻平面，把 `u=q₀+iq₁`、`v=k₀+ik₁` 作为复数权重行。两平面相位相同时，交互算子和的两个非零奇异值可以从两个复 2×2 Gram 求出。对基准阈值处理后两侧仍有作用的 49,194 个相邻对做扫描。8,192 位置内相位差不超过 0.1 rad 的 21,204 个对，最佳秩一近似的平方误差中位数为总双平面能量的 **45.49%**，或直接删较弱平面误差的 **98.39%**。把误差降到直接删较弱一侧的一半以下时，最多只数到 76 个不重叠对。每次合并至多减少四个原投影行，故这批对最多移除约 125 万个参数。相位相近并不能说明两个平面的 Q/K 权重子空间接近。[相位与秩扫描](frontier_nearby_planes.csv)

## 复跑

~~~bash
export PYTHONPATH=src OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python scripts/query_compact_frontier_scan.py
python scripts/query_plane_merge_scan.py
base=/tmp/dry_disutil_20261218/query_frontier
ffn=artifacts/weight_moments_scaling_near/olmo-base_10880_depth
python -m drydistill.query_compact --source "$ffn" \
  --output "$base/g045_ffn10880" --method gain --projections q k --gain .45 \
  --rank 1 --rms-repair diagonal --device cpu
python scripts/query_plane_frontier.py --source data/models/olmo-base \
  --output "$base/plane_moment_qk_only_5_r9" --rank 9 --net-rows 89294 \
  --moment-prior .5 --device cuda:3
label=plane_moment_qk_only_5_r9
for pair in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${pair%%:*}
  data=${pair#*:}
  python scripts/compression_nll.py --fused --device cuda:3 --task "$task" --data "$data" \
    --output "results/query_compact_frontier_plane/$label/$task" \
    --models teacher=data/models/olmo-base "$label=$base/$label"
done
python scripts/prepare_query_frontier_confirmation.py
python scripts/report_query_frontier.py --freeze-candidate "$label"
for pair in wiki_pg19_test:data/pg19 wiki_c4_confirmation:data/query_frontier_confirmation; do
  task=${pair%%:*}
  data=${pair#*:}
  python scripts/compression_nll.py --fused --device cuda:3 --task "$task" --data "$data" \
    --output "results/query_compact_frontier_confirmation/$task" \
    --models teacher=data/models/olmo-base "$label=$base/$label"
done
python scripts/report_query_frontier.py --confirmation
python scripts/query_frontier_denominator_probe.py --checkpoints \
  "$base/g045_ffn10880" "$base/plane_r1_ffn10880"
python -m pytest -q tests/test_query_plane_frontier.py
~~~
