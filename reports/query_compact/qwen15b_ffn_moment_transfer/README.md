# Qwen2.5-1.5B 的 3.209% 零文本 FFN 对照

使用本地完整 Qwen2.5-1.5B 基础模型，固定每层 FFN 宽度从 8,960 减到 8,576。28 层合计删去 49,545,216 个参数，模型从 1,543,714,304 减至 **1,494,169,088** 个参数，即 **3.209481%**。所有候选用原 BF16 保留切片。词嵌入和词表输出共享权重，参数计数只计一份。构造使用 0 个校准 token、0 次模型前向和 0 次反向。三种权重排序均未通过两域开发门槛。

三种对照共享既有 [权重矩实现](../../../src/drydistill/weight_moments.py) 的 Qwen2 pre-RMS 路径和一个固定宽度：

| 方法 | 删除排序分数 |
| --- | --- |
| `norm` | gate、up 行和 down 列原始平方范数之和。 |
| `diagonal` | 完整传播估计残差矩。仅在通道排序的 SwiGLU 积分中保留输入均值与协方差对角线。 |
| `depth` | 在相同传播下使用输入完整协方差计算 SwiGLU 二阶矩。 |

两种矩排序都从全部词嵌入权重行开始，经原 Attention 和 FFN 权重逐层估计残差。Qwen2 在 Attention 与 FFN 分支前做 RMSNorm。这条测试复用它的 pre-RMS 公式。FFN 通道的二阶响应乘下投影列的平方范数得到局部分数。`diagonal` 与 `depth` 使用相同的前向矩状态，因此比较的是评分是否保留协方差非对角项。

## 评测

使用原生 Qwen2 BF16 和 SDPA，在原 PG-19 50 篇与 C4 128 篇开发文档上用 Qwen 分词器计算 2K PPL。每种候选的两个相对教师的配对 95% 区间上界均须不超过 +2%，才能进入固定独立 PG-19/C4 留出。三种方法和预算在开发前冻结。

[冻结方案及官方权重指纹](plan.json)、[权重构造记录](weight_construction.json)、[评分前实体收据](predevelopment.json)

## 实测结果

| 开发集 | 教师 PPL | 方法 | 候选 PPL | 相对教师变化及配对 95% 区间 |
| --- | ---: | --- | ---: | ---: |
| PG-19，50 篇 / 98,001 token | 14.7311 | 原始范数 | 77.4023 | +425.435% [+399.748%, +452.031%] |
| PG-19 | 14.7311 | 对角评分 | 65.3408 | +343.557% [+320.385%, +370.265%] |
| PG-19 | 14.7311 | 完整评分 | 20.9994 | +42.552% [+40.319%, +45.173%] |
| C4，128 篇 / 225,961 token | 14.0417 | 原始范数 | 43.2492 | +208.004% [+195.397%, +221.887%] |
| C4 | 14.0417 | 对角评分 | 39.3921 | +180.536% [+168.804%, +193.377%] |
| C4 | 14.0417 | 完整评分 | 19.3647 | +37.908% [+36.027%, +39.933%] |

同预算直接配对，完整评分相对原始范数的 PPL 变化分别为 −72.870% ［−73.930%, −71.700%］和 −55.225% ［−56.677%, −53.759%］。相对对角评分，分别为 −67.862% ［−69.267%, −66.458%］和 −50.841% ［−52.502%, −49.180%］。三种候选在全部 178 篇开发文档上的 NLL 都比教师高，三档止步开发。每档的 84 个原 FFN 切片和 254 个非 FFN 权重均逐元素核验。

[开发表](development.csv)、[等预算配对](paired.csv)、[逐篇 NLL](per_document.csv)、[开发判定](development_decision.json)、[实体核验](physical_audit.json)

## 通道集合与原始范数

三个候选各删除 10,752 个 FFN 通道。完整评分与对角评分重合 2,590 个，对角评分与原始范数重合 7,469 个。按层取中位，完整评分删除的 gate、up、down 权重平方范数分别占原矩阵的 3.653%、3.848%、3.913%，原始范数选择分别占 2.179%、2.964%、3.099%。完整评分删除的原始范数质量更大，困惑度反而低很多。

这组对照说明在相同 Qwen2 前传矩下，评分是否保留协方差非对角项会实质改变选通道和 PPL。这次 Qwen2 压力测试只裁 FFN，删掉 4.286% 的 FFN 通道。与 OLMo 2 的 Q/K 加 FFN 档相比，架构和 FFN 削减强度都不同。

[逐层删除集合重合度和原始范数统计](mask_and_raw_weight.csv)

## 复现

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
root=/tmp/dry_disutil_20261218/qwen15b_ffn_moment_transfer
report=reports/query_compact/qwen15b_ffn_moment_transfer
out=results/qwen15b_ffn_moment_transfer
.venv/bin/python -u -m drydistill.weight_moments --teacher data/models/qwen-1.5b --width 8576 \
  --output "$root" --report "$report/weight_construction.json" --device cuda:6 \
  --methods norm diagonal depth --documents 0 --validation 0
for task in wiki_pg19_validation wiki_c4_validation; do
  data=data/pg19
  if test "$task" = wiki_c4_validation; then data=data/compression_cross_domain; fi
  .venv/bin/python scripts/compression_nll.py \
    --models teacher=data/models/qwen-1.5b "norm=$root/qwen-1.5b_8576_norm" \
      "diagonal=$root/qwen-1.5b_8576_diagonal" "depth=$root/qwen-1.5b_8576_depth" \
    --task "$task" --data "$data" --output "$out/$task" --device cuda:6 \
    --context 2048 --tokens-per-batch 16384 --logits-chunk 4096 --fused
done
.venv/bin/python scripts/score_qwen15b_ffn_moment_transfer.py --plan "$report/plan.json" development
.venv/bin/python scripts/score_qwen15b_ffn_moment_transfer.py --plan "$report/plan.json" --device cuda:6 holdout
```
