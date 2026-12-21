# 严格 6% 预算下的真实激活 FFN 排序对照

在 **6,860,128,256 个参数**、同一份 Fisher512 Q/K 张量和相同逐层 FFN 宽度下，按真实激活重新选择 FFN 通道，两种排序均弱于原权重模板。Jacobian 排序在校准序列上把被删通道的局部方向能量降至原来的约 **18%**，但 PG-19 和 C4 的 PPL 分别上升 **0.283%** 和 **0.120%**。本轮只做开发集对照。[配对结果](paired.csv) · [校准与模型指纹](manifest.json)

## 方法

原学生来自 `ffn192_fisher512`，每层宽度平均比教师少 192。实验保持所有 32 层的宽度和 9 行 Q/K RMS 补偿。对每个被压缩层，只用新排序选出的索引切片原教师的 gate、up 行和 down 列。两个学生各有 **259 个非 FFN 张量逐值与模板相同**，其中 128 个属于 Q/K；模型配置也逐字节相同。[物理张量核验](physical_audit.json)

两组学生共用原 Q/K 构造时的 WikiText-2 训练样本 `train-0000` 前 512 token。比对了两轮 token IDs 的 SHA-256。新增 **1 次完整教师主干前向、0 次反向、0 次优化**，在采用按层 RoPE 的教师上采集每层真实 BF16 SwiGLU 激活 \(h_t\) 以及 down 的实际输出 \(y_t\)。包括继承的 Q/K 构造，合计 **512 个独特 token、2 次教师前向**。

设 \(w_j\) 为 down 的第 \(j\) 列，\(g\) 为真实 post-FFN RMSNorm 增益，\(r_t^2=\operatorname{mean}(y_t^2)+\epsilon\)，\(u_t=y_t/(\sqrt d\,r_t)\)。主方法按下式的 token 均值保留高分通道。

\[
\frac{h_{tj}^2}{r_t^2}
\left\|g\odot\bigl(w_j-u_t(u_t^\top w_j)\bigr)\right\|_2^2 .
\]

该值是单通道移除扰动经过真实 RMSNorm 一阶 Jacobian 的平方范数。幅度对照按 \(\operatorname{mean}_t(h_{tj}^2)\lVert w_j\rVert_2^2\) 排序。两者使用同一批张量和同样的层内预算。[构造脚本](../../../scripts/query_ffn_activation_reference.py)

## 开发集配对

| FFN 保留索引 | PG-19 dev PPL | 相对原模板 | C4 dev PPL | 相对原模板 |
| --- | ---: | ---: | ---: | ---: |
| 原权重模板 | 12.4704 | — | 12.2180 | — |
| RMS Jacobian 方向能量 | 12.5057 | +0.283% [+0.122%, +0.447%] | 12.2326 | +0.120% [+0.015%, +0.232%] |
| 激活幅度与 down 范数 | 12.5070 | +0.294% [+0.113%, +0.478%] | 12.2490 | +0.254% [+0.143%, +0.370%] |

方括号为按文档配对重采样 10,000 次的 95% 区间。Jacobian 相对幅度对照在 C4 的 PPL 低 **0.134%** [−0.218%, −0.060%]，PG-19 配对区间覆盖零。校准序列上的被删 Jacobian 方向能量占比从原模板的 **1.249%** 降到 **0.221%**；同一层预算下，Jacobian 删除集与原模板的 Jaccard 为 **3.76%**。这段校准序列上的局部排序改善没有延伸到两套开发集。[教师相对值](development.csv) · [逐篇 NLL](per_document.csv) · [逐层重叠和代理损失](channel_overlap.json)

## 复跑

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
baseline=/tmp/dry_disutil_20261218/query_fisher_ffn/ffn192_fisher512
new=/tmp/dry_disutil_20261218/query_fisher_ffn_activation
.venv/bin/python scripts/query_ffn_activation_reference.py --teacher data/models/olmo-base \
  --template "$baseline" --output "$new" --device cuda:1
for item in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${item%%:*}
  data=${item#*:}
  .venv/bin/python scripts/compression_nll.py --fused --olmo-layer-rope --device cuda:1 \
    --context 2048 --tokens-per-batch 16384 --logits-chunk 4096 --task "$task" --data "$data" \
    --output "results/query_fisher_ffn_activation/$task" --models teacher=data/models/olmo-base \
    ffn192_fisher512="$baseline" jacobian="$new/jacobian" magnitude="$new/magnitude"
done
```
