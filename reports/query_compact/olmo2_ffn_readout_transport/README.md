# OLMo 2 7B 的 4.722% 词表敏感度 FFN 对照

两套实体都固定 [4.033% 对角档](../olmo2_ffn_diagonal_propagation/README.md) 的 Q/K 权重及每层原已删除的 256 个 FFN 通道，另外全局删除 4,096 个通道。参数量均为 6,953,955,328，相对教师减参 **4.722292%**。构造使用原始 FP32 保留切片、0 个校准 token、0 次模型前向、0 次自动微分反向。敏感度回传直接计算权重矩阵公式。定宽和有界变宽两档均止步开发集。

## 冻结方法

前传沿用完整教师的逐坐标均值与方差。由经过最终 RMSNorm 的去中心词表线性头初始化对角度量。若最终期望增益为 `g`、残差均值为 `μ`，局部 RMS 导数为按行乘 `g` 的 `I − μμᵀ / E`，其中 `E` 为均值平方和、方差和与稳定项之和。对去中心的每个词表投影行，乘该导数后平方并沿词表求和。该度量采用对所有词表行等权的对数值扰动。

从后往前，以 FFN 或 Attention 的 post-RMS 分支切向矩阵 `T` 回传度量。FFN 残差使用 `I+T`。Attention 使用 `I+sT`，其中自身质量 `s=0.25`，并向前传模型中的 8 个等权他位置给出平方导数项。两条路径的输出对角度量回传后都归一化到均值 1，再与各向同性度量等权混合。每个通道以本层归一化后局部二阶扰动与词表回传加权扰动的较大者作为追加删除分数。

此构造参考 [32B 的对角双目标试验](../32b_ffn_diagonal.md)。OLMo 2 使用自身的 MHA 权重、FFN 和 Attention 的 post-RMS 残差，逐层额外检查新排序前的局部分数能复现原先的 256 个锚与均匀局部法的 384 个删除通道。

| 实体档 | 每层新增 FFN 删除 | 比较对象 |
| --- | ---: | --- |
| 固定宽度 | 每层 128 | 对照原均匀局部法，固定逐层宽度而改变新增通道排序。 |
| [有界变宽](../olmo2_ffn_readout_transport_bounded/README.md) | 每层 96 至 160，步长 16 | 对照新固定宽度，用同一新排列检验有限的跨层分配。 |

开发及独立使用冻结的原生 OLMo 2 BF16 SDPA、2K PG-19 与 C4。每个候选须在原两组开发样本上达到相对教师的 PPL 配对 95% 区间上界不超过 +2%，随后按同一门槛进入原独立留出。两套候选及规则均在开发评分前固定。

[固定宽度方案](plan.json)、[有界变宽方案](../olmo2_ffn_readout_transport_bounded/plan.json)

## 静态诊断

词表初始对角敏感度最大的坐标约为最小的 23.34 倍。归一后，32 层回传度量的坐标 P95 逐层中位仅为 1.02156，尺度基准为均值 1。从第 32 层回到 31 和 30 层，P95 依次为 1.090、1.023、1.009。固定宽度档与原局部单项法在 4,096 个新增删除位置上重合 4,091 个，5 处改变中有 4 处位于最后两层。有界变宽将 496 个新增删除名额跨层重新分配，15 层删 96 个、15 层删 160 个，另有一层删 112 个、一层删 144 个。分配后的双目标尾部代理和相对固定宽度下降 25.49%。

[逐层敏感度与交集](layer_metrics.csv)、[词表种子及构造记录](ranking_profile.json)、[有界分配](../olmo2_ffn_readout_transport_bounded/allocation.csv)

## 固定宽度评分

| 开发集 | 原均匀单项 PPL | 定宽回传 PPL | 相对教师变化及配对 95% 区间 | 相对同宽单项变化及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| PG-19，50 篇 | 11.4626 | 11.4611 | +2.076% [+1.818%, +2.366%] | −0.0125% [−0.0279%, +0.0024%] |
| C4，128 篇 | 11.3165 | 11.3157 | +2.172% [+1.952%, +2.441%] | −0.0074% [−0.0158%, +0.0010%] |

同宽真实配对区间均跨过零。相对教师的开发区间上界都高于 +2%，此档止步开发。逐张量核对了 96 个原始 FFN 切片和 259 个非 FFN 权重，并确认保留了原锚的全部 8,192 个删除位置。

[固定档开发评分](development.csv)、[固定档逐篇 NLL](per_document.csv)、[固定档权重审计](export_audit.json)

## 有界变宽评分

| 开发集 | 有界变宽 PPL | 相对教师及配对 95% 区间 | 相对定宽回传及配对 95% 区间 |
| --- | ---: | ---: | ---: |
| PG-19，50 篇 | 11.4674 | +2.132% [+1.872%, +2.418%] | +0.0550% [+0.0066%, +0.1015%] |
| C4，128 篇 | 11.3309 | +2.309% [+2.071%, +2.610%] | +0.1341% [+0.0895%, +0.1843%] |

同一词表双目标权重排序下，有界分配降低静态尾部代价，却在两域显著增加 PPL。相对更早的 [无窄带变宽档](../olmo2_ffn_variable_budget/README.md)，PPL 分别降低 0.213% 和 0.210%，配对区间均低于零。该历史配对同时改变局部分数和跨层分配约束。

[三条同预算配对](paired_transport.csv)、[有界档报告及历史配对](../olmo2_ffn_readout_transport_bounded/README.md)

## 复现

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
fixed=reports/query_compact/olmo2_ffn_readout_transport/plan.json
bounded=reports/query_compact/olmo2_ffn_readout_transport_bounded/plan.json
fx=results/olmo2_ffn_readout_transport
bx=results/olmo2_ffn_readout_transport_bounded
mkdir -p "$fx" "$bx"
sha256sum "$fixed" "$bounded" scripts/olmo2_ffn_readout_transport.py \
  scripts/olmo2_ffn_diagonal_propagation.py scripts/olmo2_ffn_gaussian_fold.py \
  scripts/olmo2_ffn_variable_budget.py scripts/score_olmo2_ffn_variable_budget.py \
  scripts/score_olmo2_ffn_gaussian_fold.py src/drydistill/weight_moments.py > "$fx/preconstruction.sha256"
cp "$fx/preconstruction.sha256" "$bx/preconstruction.sha256"
.venv/bin/python scripts/olmo2_ffn_readout_transport.py --fixed "$fixed" --bounded "$bounded" --device cuda:6 export
.venv/bin/python scripts/score_olmo2_ffn_gaussian_fold.py --plan "$fixed" --device cuda:6
.venv/bin/python scripts/score_olmo2_ffn_variable_budget.py --plan "$bounded" --device cuda:6 development
.venv/bin/python scripts/olmo2_ffn_readout_transport.py --fixed "$fixed" --bounded "$bounded" compare
```
