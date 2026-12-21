# OLMo 2 7B 4.033% 的全矩无折叠对照

复用 [原全矩折叠档](../olmo2_ffn_gaussian_fold_4pct/README.md) 的每层 256 个删除通道，直接取原始 FP32 权重的保留切片。三个检查点都使用固定 Q/K 压缩和 7,004,286,976 个参数。全矩无折叠相对全矩折叠只改变折叠。[端到端对角无折叠](../olmo2_ffn_diagonal_propagation/README.md) 相对全矩无折叠，只改变构造时传播的残差矩和由此得到的 FFN 通道选择。对照使用同一原生 BF16、SDPA、2K 开发集。

| 开发集 | 全矩折叠 PPL | 全矩无折叠 PPL | 对角无折叠 PPL | 全矩无折叠相对全矩折叠及配对 95% 区间 | 对角无折叠相对全矩无折叠及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PG-19，50 篇 | 11.3923 | 11.3923 | 11.3647 | −0.00008% [−0.01747%, +0.01682%] | −0.24214% [−0.40719%, −0.07441%] |
| C4，128 篇 | 11.2205 | 11.2202 | 11.2175 | −0.00259% [−0.01031%, +0.00507%] | −0.02446% [−0.13701%, +0.09438%] |

这组 4.033% 对照中，单独去掉折叠的变化很小。固定原始切片以后，对角路径在 PG-19 上困惑度较低，C4 的区间跨零。全矩无折叠候选权重 SHA-256 为 `b339563e40287537d261eec6c885ce805fb46c0e981fcb46429c29ea1df5c3e0`。96 个 FFN 张量和 259 个非 FFN 张量都通过了原始权重切片或逐元素一致性校验。

[配对区间](causal_paired.csv)、[逐篇 NLL](per_document.csv)、[实际权重校验](export_audit.json)

[冻结方案](plan.json)、[构造校验](preconstruction.sha256)、[评分前校验](predevelopment.json)

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
plan=reports/query_compact/olmo2_ffn_full_nofold_control/plan.json
out=results/olmo2_ffn_full_nofold_control
mkdir -p "$out"
sha256sum "$plan" scripts/olmo2_ffn_full_nofold_control.py scripts/olmo2_ffn_diagonal_propagation.py \
  scripts/olmo2_ffn_gaussian_fold.py scripts/score_olmo2_ffn_gaussian_fold.py \
  src/drydistill/weight_moments.py > "$out/preconstruction.sha256"
.venv/bin/python -u scripts/olmo2_ffn_full_nofold_control.py --plan "$plan" export
.venv/bin/python -u scripts/score_olmo2_ffn_gaussian_fold.py --plan "$plan" --device cuda:6
.venv/bin/python scripts/olmo2_ffn_full_nofold_control.py --plan "$plan" compare
```
