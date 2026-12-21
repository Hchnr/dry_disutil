# 严格减参 6% 时的 Q/K 与 FFN 预算交换

OLMo 3 7B 的三个等参学生各有 **6,860,128,256 个实际保存的参数**，相对教师的 7,298,011,136 参数少 **6.000030%**。把约 0.4 个百分点减参从 Q/K 转到 FFN，相对纯 Q/K 的 6% 学生，PG-19 开发集 PPL 降 **0.226%**，C4 开发集 PPL 降 **0.109%**，两个直接配对的 95% 区间均低于零。该档相对教师的 PPL 增幅区间上界分别为 **2.055% 和 2.101%**，未达到双域 2% 开发门槛。[教师对照](shift56/development.csv) · [等参配对](shift56/paired.csv) · [物理审计](shift56/development_freeze.json)

## 构造与对照

| 学生 | Q/K 净减参占教师 | Q/K 净删投影行 | FFN 实删通道 | 合计参数 |
| --- | ---: | ---: | ---: | ---: |
| TailRank512 | 6.00003% | 106,905 | 0 | 6,860,128,256 |
| TailRank512 + FFN，5.7 档 | 5.69999% | 101,559 | 1,782 | 6,860,128,256 |
| TailRank512 + FFN，5.6 档 | 5.59997% | 99,777 | 2,376 | 6,860,128,256 |

两档的 Q/K 排序均来自现成的 TailRank512 分数，即原教师在同一篇 WikiText-2 训练文章 `train-0000` 上一次 512 token 前向，用末 128 个 query 的 Fisher 和排序间隔分数选 RoPE 平面，固定 9 行 RMS 补偿。每档已有 Q/K 掩码固定后，在该档 Q/K 学生上用同一批 token 再跑一次主干前向。输入合计 **512 个独特 token、一次原教师前向和一次 Q/K 学生前向、零反向和零优化**。审计对每档比较了切片前后的 128 个 Q/K 权重与增益张量，逐元素相等，并读取每层 gate、up、down 的物理形状核算最终参数。[5.7 构造计划](plan.json) · [5.6 构造计划](plan_shift56.json)

通道顺序取自零样本权重传播模型。在每层只测试由同一顺序形成的前缀删减集合 \(S\)，从实际 SwiGLU 激活取整体被删向量，经过原有 post-FFN RMSNorm 求有限扰动。设 \(h_t\) 为真实激活，\(D\) 为 down 矩阵，\(N\) 为该层 RMSNorm。对每组 query \(G\) 求

\[
R_{G}(S)=\frac{\sum_{t\in G}\lVert N(Dh_t)-N(Dh_t-D_Sh_{t,S})\rVert_2^2}{\sum_{t\in G}\lVert N(Dh_t)\rVert_2^2}.
\]

按 `[1,128)`、`[128,256)`、`[256,384)`、`[384,512)` 切分并取最大组风险，首 token 只作上下文。令 \(P\) 为传播权重先验，\(E\) 为最大组风险。将两者各自除以 64 通道档的跨层和，再以 \(P\sqrt{\operatorname{clip}(E/P,1/4,4)}\) 作为代价。多选整数动态规划分配跨层宽度，恰好一层承担未对齐的 6 或 8 通道，其余层按 16 通道分配。每个被删 SwiGLU 通道从三张矩阵物理移除，共减 12,288 个参数。[构造脚本](../../../scripts/query_ffn_robust_budget.py) · [此前的层内重排对照](../ffn_activation_reference/README.md)

## 开发集

上下文 2,048，按 OLMo 3 训练协议分层设置 RoPE。PG-19 用验证集 50 篇、97,678 个计分 token，C4 用第一片的开发集 128 篇、222,399 个计分 token。方括号为按文档配对重采样 10,000 次得到的 95% 区间。预定开发门槛要求两个领域的相对教师 PPL 增幅区间上界均不超过 2%。本轮只测开发集。[配对与核验脚本](../../../scripts/report_query_ffn_robust_budget.py)

| 学生 | PG-19 PPL | 相对教师 | C4 PPL | 相对教师 |
| --- | ---: | ---: | ---: | ---: |
| 教师 | 12.18223 | — | 12.01701 | — |
| TailRank512，纯 Q/K 6% | 12.43235 | +2.053% [+1.813%, +2.313%] | 12.21497 | +1.647% [+1.241%, +2.318%] |
| TailRank512 + FFN，5.7 档 | 12.41452 | +1.907% [+1.669%, +2.153%] | 12.20160 | +1.536% [+1.174%, +2.127%] |
| TailRank512 + FFN，5.6 档 | 12.40429 | +1.823% [+1.595%, +2.055%] | 12.20166 | +1.537% [+1.192%, +2.101%] |

| 直接配对的 PPL 相对变化 | PG-19 | C4 |
| --- | ---: | ---: |
| 5.7 档比纯 Q/K 6% | −0.143% [−0.219%, −0.065%] | −0.109% [−0.198%, −0.038%] |
| 5.6 档比纯 Q/K 6% | −0.226% [−0.308%, −0.142%] | −0.109% [−0.227%, −0.019%] |
| 5.6 档比 5.7 档 | −0.082% [−0.128%, −0.038%] | +0.0005% [−0.040%, +0.036%] |

在固定总减参率和 512 token 校准的条件下，把减参预算转给 FFN 的两档均优于纯 Q/K。再转移约 0.1 个百分点继续降低 PG-19 PPL，C4 的直接配对区间覆盖零。两档都留在开发阶段。[5.7 档配对结果](paired.csv) · [5.6 档配对结果](shift56/paired.csv)

单看未切 FFN 的 5.7% Q/K 锚点，PPL 为 PG-19 **12.39193**、C4 **12.17234**。在其上切去 1,782 个 FFN 通道的直接代价分别为 **+0.182%** [0.126%, 0.234%] 和 **+0.240%** [0.199%, 0.284%]，小于追加到同总减参率的 Q/K 切除代价。这一历史 Q/K 锚点通过开发门槛，先前独立验证的上界未过门槛。[历史独立结果](../calibration_diversity/tail57_holdout.csv)

## 层间分配诊断

5.7 档保留了 13 层的全部 11,008 个通道，另外 19 层各删 16–118 个。最大 118 通道在第 13 层（从 1 计数）。相对等预算的纯权重代理分配，混合分配将校准段的最坏组风险之和由 0.13666 降至 0.09846（降 28.0%），原传播先验的目标由 0.02850 升至 0.03411（升 19.7%）。这组对比使用构造坐标上的代理值；部署对照比较的是切好物理张量的学生。权重传播耗时 7.21 秒，Q/K 学生前向和局部风险计算耗时 0.67 秒，另计模型加载、导出和开发评分。[5.7 校准记录](calibration_57.json)

5.6 档保留了 15 层的全部 11,008 个通道，另外 17 层各删 16–168 个，第 13 层删最多。两档的通道排序在共用长度内逐项相同。两个实际删除集合共用 1,686 个通道，Jaccard 为 68.2%。第二档增加删减总数的同时，减少了第 8、9、20、26 层的删减。相对同预算的纯权重代理分配，最大组风险之和由 0.17313 降至 0.12680（降 26.8%），原传播先验的目标由 0.03796 升至 0.04714（升 24.2%）。权重传播和含局部风险计算的前向分别耗时 7.76 秒和 0.82 秒。[5.6 校准记录](calibration_56.json) · [逐层分配](allocations.csv)

## 复跑

从项目根目录运行。两档默认读取计划中写明的教师、旧分数缓存和 Q/K 锚点。权重导出目录须为新目录。用同一份教师和纯 Q/K 控制作配对。首档运行时的源码保存在 `results/query_ffn_robust_budget.executed.py`，当前入口还支持第二档。[输入、源码与评测摘要指纹](SHA256SUMS)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
root=/tmp/dry_disutil_20261218
report=reports/query_compact/ffn_robust_budget
seed57="$root/query_ffn_robust_budget"
seed56="$root/query_ffn_robust_budget_shift56"
.venv/bin/python scripts/query_ffn_robust_budget.py --plan "$report/plan.json" \
  --device cuda:6 --output "$seed57"
.venv/bin/python scripts/query_ffn_robust_budget.py --export-anchor --plan "$report/plan_shift56.json" \
  --device cuda:6 --output "$root/query_ffn_robust_anchor56"
.venv/bin/python scripts/query_ffn_robust_budget.py --plan "$report/plan_shift56.json" \
  --device cuda:6 --output "$seed56"
for pair in "query_ffn_robust_budget:$seed57" "query_ffn_robust_budget_shift56:$seed56"; do
  result=${pair%%:*}
  candidate=${pair#*:}
  for data_pair in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
    task=${data_pair%%:*}
    data=${data_pair#*:}
    .venv/bin/python scripts/compression_nll.py --fused --olmo-layer-rope --device cuda:6 \
      --context 2048 --tokens-per-batch 16384 --logits-chunk 4096 --task "$task" --data "$data" \
      --output "results/$result/$task" --models teacher=data/models/olmo-base \
      "tailrankfisher512=$root/query_calibration_context/tailrankfisher512" "ffnrobust512=$candidate/ffnrobust512"
  done
done
.venv/bin/python scripts/report_query_ffn_robust_budget.py
.venv/bin/python scripts/report_query_ffn_robust_budget.py --skip-anchor-scores \
  --plan "$report/plan_shift56.json" --artifact "$seed56" --scored results/query_ffn_robust_budget_shift56 \
  --peer-scores results/query_ffn_robust_budget --output "$report/shift56"
```
