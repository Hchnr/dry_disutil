# OLMo 3 7B 零文本压缩的保质边界

采用 [已验证的 7B 零文本权重传播](../weight_reconstruction/README.md)。自身注意力权重固定为 0.25，求积为 24 点，输入矩来自嵌入权重。全套候选读取 0 个校准 token，执行 0 次教师前向和反向。导出前用权重重算全部通道排序，32 层在宽度 9,216 都与先前检查点的保留索引完全一致。

## 参数与验收

原教师有 **7,298,011,136** 个参数，具有 32 层、隐藏宽度 4,096、FFN 宽度 11,008。每层删除一个 SwiGLU 中间通道实际移除 12,288 个参数。对照只改变 FFN 中间宽度。同一平均宽度下，各分配策略物理参数数目完全相同。

| 平均 FFN 宽度 | 学生参数 | 整体减参 | FFN 通道减幅 |
| ---: | ---: | ---: | ---: |
| 10,880 | 7,247,679,488 | 0.690% | 1.163% |
| 10,816 | 7,222,513,664 | 1.034% | 1.744% |
| 10,624 | 7,147,016,192 | 2.069% | 3.488% |
| 10,560 | 7,121,850,368 | 2.414% | 4.070% |
| 10,112 | 6,945,689,600 | 4.828% | 8.140% |
| 10,048 | 6,920,523,776 | 5.172% | 8.721% |
| 9,216 | 6,593,368,064 | 9.655% | 16.279% |

10,624 与 10,048 是直接指定的宽度。另测在 64 通道对齐下最接近整模减参 2.4% 和 4.8% 的 10,560 与 10,112，并用 10,816 补齐更小减参量。10,816 的 PG-19 区间跨过 +2% 后，独立补测更靠近原模型的 10,880，以判断门槛附近的低减参边界。该补测沿用原先约定的模型与评分规则。

**唯一保质指标是相对原教师的 PPL 增幅最多 +2%。** 在同一批 PG-19 开发集 50 篇、C4 验证集 128 篇上成对评测。两个数据集的 95% 配对区间上界均不超过 +2% 才算通过。任一数据集的下界超过 +2% 即超标，其他情况记为未确定。这里给出指定网格的开发边界。

## 同参数预算的三种固定分配

- **均匀。** 每层保留同样多的最高分通道。
- **保护首末层。** 首末各 2 层保留完整 FFN，其余删除量按 64 通道块尽量均匀摊给中间 28 层。该规则与预先观测的位置敏感性相符，实际效应由开发集检验。
- **相对能量。** 用每层权重先验通道总能量归一低分通道，以 64 通道为一组，选总相对删除能量最小的精确参数预算。每层最多删除均匀方案删减通道数的两倍。保证候选仍按同一套权重先验选通道。

保护和相对能量分配都只在预先指定的 10,624 和 10,048 平均宽度下比较。完整候选写入构造清单，再作评分。

分层检查点复测使用保留 RoPE 频率缓冲原生精度的变宽加载器，并在逐篇分数清单中写入加载器 SHA256。发现早期加载器会将频率缓冲一并转成 bfloat16 后，原始日志留存，报告采用重新评分的结果。均匀检查点走 Transformers 的标准加载器，原逐篇分数可直接复用。

## 开发结果

原教师的 PG-19 和 C4 PPL 分别为 **16.3888、13.5855**。表中括号为相对教师的 PPL 增幅及 95% 配对区间，所有学生均从物理检查点严格重载。

| 平均宽度 | 分配方式 | PG-19 PPL，增幅及区间 | C4 PPL，增幅及区间 | +2% 双域验收 |
| ---: | --- | --- | --- | --- |
| 10,880 | 均匀，低端补测 | 16.6187，+1.40% [+1.18%, +1.62%] | 13.7316，+1.08% [+0.97%, +1.19%] | **通过** |
| 10,816 | 均匀 | 16.6998，+1.90% [+1.62%, +2.15%] | 13.7821，+1.45% [+1.32%, +1.58%] | 未确定 |
| 10,624 | 均匀 | 16.8741，+2.96% [+2.61%, +3.31%] | 13.9254，+2.50% [+2.31%, +2.73%] | 超标 |
| 10,624 | 保护首末层 | 16.8469，+2.80% [+2.47%, +3.12%] | 13.9154，+2.43% [+2.23%, +2.66%] | 超标 |
| 10,624 | 相对能量 | 16.8085，+2.56% [+2.33%, +2.79%] | 13.9124，+2.41% [+2.22%, +2.62%] | 超标 |
| 10,560 | 均匀 | 16.9546，+3.45% [+3.08%, +3.81%] | 13.9811，+2.91% [+2.68%, +3.18%] | 超标 |
| 10,112 | 均匀 | 17.4002，+6.17% [+5.63%, +6.68%] | 14.3373，+5.53% [+5.12%, +6.05%] | 超标 |
| 10,048 | 均匀 | 17.4906，+6.72% [+6.14%, +7.27%] | 14.3919，+5.94% [+5.50%, +6.48%] | 超标 |
| 10,048 | 保护首末层 | 17.5778，+7.26% [+6.68%, +7.77%] | 14.4154，+6.11% [+5.65%, +6.67%] | 超标 |
| 10,048 | 相对能量 | 17.7144，+8.09% [+7.68%, +8.50%] | 14.4994，+6.73% [+6.29%, +7.28%] | 超标 |
| 9,216 | 均匀，先前检查点 | 18.7695，+14.53% [+13.65%, +15.36%] | 15.2999，+12.62% [+11.79%, +13.68%] | 超标 |

- **本次通过 +2% 验收的最大减参量为 0.690%。** 对应删除 50,331,648 个参数。1.034% 的两域点估计都低于 +2%，但 PG-19 区间跨门槛。名义档位对应的 2.414% 和 4.828% 均明确超标。
- **层宽分配的效果随预算改变。** 10,624 相对能量分配较同参数均匀档降低 PG-19 PPL 0.39%（区间 0.14%–0.64%），C4 降低 0.09%（配对差区间 −0.22% 至 +0.03%）。10,048 则分别比均匀档高 1.28%（0.80%–1.77%）和 0.75%（0.57%–0.92%）。保护首末层在 10,624 的结果接近均匀，到 10,048 时两个域分别高 0.50% 和 0.16%。
- **局部代理的降幅没有直接转化为端到端保质。** 相对能量分配在 10,624 和 10,048 让规划的总相对删除能量分别下降约 63% 和 58%。较大预算下 PPL 仍上升，说明层间代价还取决于通道删除对后续层的影响。当前证据适用于同一 7B 基座及这两组开发语料。

共享权重评分耗时 0.868 秒，GPU 峰值分配 15.140 GiB（含原教师），物理写盘和校验另计。参数核验独立读取 safetensors 的全部物理形状，并与严格重载的参数计数逐一匹配。

[逐档 PPL 及区间](scaling_development.csv) · [同预算配对差](scaling_allocation_contrasts.csv) · [逐层物理宽度与代理能量](scaling_allocations.csv)

## 复跑

~~~bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python scripts/olmo_weight_scaling.py --device cuda:1
python -m drydistill.weight_moments --teacher data/models/olmo-base --width 10880 \
  --validation 0 --methods depth --attention-self-mass 0.25 \
  --output artifacts/weight_moments_scaling_near \
  --report results/weight_moments_scaling_near/olmo_10880.json --device cuda:0

models=(teacher=data/models/olmo-base depth=artifacts/weight_moments_olmo/olmo-base_9216_depth)
for candidate in 10816_uniform 10624_uniform 10560_uniform 10112_uniform 10048_uniform; do
  models+=("$candidate=artifacts/weight_moments_scaling/olmo-base_$candidate")
done
allocations=(teacher=data/models/olmo-base)
for candidate in 10624_protected 10624_relative 10048_protected 10048_relative; do
  allocations+=("$candidate=artifacts/weight_moments_scaling/olmo-base_$candidate")
done
for pair in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${pair%%:*}
  data=${pair#*:}
  python scripts/compression_nll.py --fused --device cuda:1 --task "$task" --data "$data" \
    --output "results/weight_moments_scaling/$task" --models "${models[@]}"
  python scripts/compression_nll.py --fused --device cuda:1 --task "$task" --data "$data" \
    --output "results/weight_moments_scaling_corrected/$task" --models "${allocations[@]}"
  python scripts/compression_nll.py --fused --device cuda:1 --task "$task" --data "$data" \
    --output "results/weight_moments_scaling_near/$task" --models teacher=data/models/olmo-base \
    10880_uniform=artifacts/weight_moments_scaling_near/olmo-base_10880_depth
done
python scripts/report_olmo_weight_scaling.py
python -m pytest -q tests/test_olmo_weight_scaling.py
~~~
