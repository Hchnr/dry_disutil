# OLMo 2 7B 等预算的范数与各向同性对照

沿用 [原同预算实验](../olmo2_ffn_ablation/README.md) 的 A 档作为基准。所有候选固定 2.653476% 的 Q/K 压缩、每层裁掉 128 个 FFN 通道，保留原始 FFN 切片，实际参数量均为 7,054,618,624。评分使用相同的 PG-19 50 篇和 C4 128 篇开发集、同一分词器和原生 BF16 模型。

| 模型 | FFN 选择分数 |
| --- | --- |
| A | 完整传播的高斯输入下，SwiGLU 二阶矩乘局部 post-FFN RMSNorm 输出敏感度。 |
| C | 原始 FP32 gate 行平方范数加两倍 up 行范数与 down 列范数的乘积。这个分数等于固定 gate 后，对 up 行和 down 列做互逆缩放所能达到的最小原始平方范数和。 |
| D | 与 A 使用相同的完整输入矩传播和 post-FFN RMSNorm 输出敏感度。计算每个通道的 SwiGLU 二阶矩时，将输入换成零均值的各向同性高斯，方向平均后的方差设为 `(tr(Σ) + ||μ||²) / d`。 |

C 检验消除互逆缩放影响的范数。D 同时去除均值方向和协方差形状，保留输入的总二阶能量，并校验每层重算的完整矩掩码与 A 的冻结记录相同。D 的比较一起检验这两类方向信息。

## 同预算实测

| 开发集 | 教师 PPL | A 完整矩 PPL | B 原始范数 PPL | C 平衡范数 PPL | D 各向同性 PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| PG-19，50 篇 | 11.2280 | 11.3055 | 17.4793 | 17.6487 | 43.2383 |
| C4，128 篇 | 11.0752 | 11.1445 | 16.2876 | 16.4622 | 28.5229 |

| 相对 A 的配对 PPL 变化 | PG-19 及 95% 区间 | C4 及 95% 区间 |
| --- | ---: | ---: |
| C 平衡范数 | +56.107% [+49.399%, +63.712%] | +47.716% [+44.474%, +51.430%] |
| D 各向同性 | +282.453% [+263.557%, +304.514%] | +155.937% [+146.362%, +166.941%] |

两者的 96 个 FFN 张量均与原矩阵的实际保留切片相同，259 个非 FFN 张量逐元素相同。D 重算的 32 层完整矩选择逐层复现 A。即使沿用该传播状态的总二阶能量和输出敏感度，各向同性估计选择的通道仍造成很大的 PPL 代价。

[C 配对结果](ffn_balanced_nofold_paired.csv)、[D 配对结果](ffn_isotropic_nofold_paired.csv)、[C 逐篇 NLL](ffn_balanced_nofold_per_document.csv)、[D 逐篇 NLL](ffn_isotropic_nofold_per_document.csv)、[实际切片校验](export_audit.json)

## 原始权重中的范数平衡

352,256 个通道的 up 行范数与对应 down 列范数之比，中位为 1.0101，P05–P95 为 0.9829–1.0433。C 从 B 的分数中减去两范数差的平方，这一折扣占原始分数的中位数只有 0.00447%。C 与 B 的实际删除集合重合 4,057/4,096 个，接近 99.05%。D 与 B 仍重合 3,447 个，与 A 重合 90 个。不同权重规则即使删去同样数量，通道身份差异仍对应很大的语言建模代价。

[原始权重统计](raw_balance_statistics.json)、[掩码交集](mask_intersection.csv)、[冻结方案](plan.json)

## 复现

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
plan=reports/query_compact/olmo2_ffn_stronger_controls/plan.json
.venv/bin/python -u scripts/olmo2_ffn_stronger_controls.py --plan "$plan" --mode ffn_balanced_nofold --device cuda:3 export
.venv/bin/python -u scripts/olmo2_ffn_stronger_controls.py --plan "$plan" --mode ffn_balanced_nofold --device cuda:3 score
.venv/bin/python -u scripts/olmo2_ffn_stronger_controls.py --plan "$plan" --mode ffn_isotropic_nofold --device cuda:7 export
.venv/bin/python -u scripts/olmo2_ffn_stronger_controls.py --plan "$plan" --mode ffn_isotropic_nofold --device cuda:7 score
```
