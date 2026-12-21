# OLMo 2 7B 的跨坐标协方差对照

沿用 [完整矩无折叠 A](../olmo2_ffn_ablation/README.md) 的 Q/K 权重，固定每层裁掉 128 个 FFN 通道并保留原始权重切片。E 的结构参数量为 7,054,618,624，相对教师减参 3.343081%。构造使用 0 个校准 token、0 次教师模型前向和 0 次反向。

E 在每层完整传播得到 `μ, Σ` 和完整 post-FFN RMSNorm 输出敏感度。仅在计算用于选通道的 SwiGLU 二阶矩时，以 `diag(Σ)` 为输入协方差矩阵。保留均值和每个隐藏坐标的方差，继续用完整矩推进后续层。对 gate 或 up 的投影行 `w`，其投影方差 `wᵀΣw` 仍受到这一操作的影响。构造时逐层校验完整矩的删除掩码与 A 的冻结记录一致。

这与 [各向同性 D](../olmo2_ffn_stronger_controls/README.md) 有明确的变量差异。E 只清除非对角协方差，D 同时平均各坐标方差并清除均值。A 与 E 的原生 BF16 开发集差异量化清除非对角协方差后，固定权重选择规则得到的结构质量差异。

## 开发集实测

| 开发集 | 教师 PPL | A 完整矩 PPL | E 对角协方差 PPL | E 相对 A 的 PPL 变化及配对 95% 区间 | E 相对教师的 PPL 变化及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PG-19，50 篇 | 11.2280 | 11.3055 | 11.3056 | +0.001% [−0.124%, +0.122%] | +0.691% [+0.548%, +0.837%] |
| C4，128 篇 | 11.0752 | 11.1445 | 11.1696 | +0.225% [+0.140%, +0.320%] | +0.853% [+0.756%, +0.962%] |

E 与 A 的删除集合只重合 1,707/4,096 个，每层交集中位数为 41/128。PG-19 两档困惑度接近，C4 上保留非对角协方差的完整矩更好，幅度约 0.225%。在保留坐标均值和方差的条件下，去掉非对角协方差只产生了这组幅度的变化，而将整个输入矩改为零均值各向同性的 D 产生了大得多的退化。D 同时去掉了逐坐标均值和方差差异，实验尚未分别测量两者的贡献。E 的证据来自开发集，而且仍需完整传播来计算输出敏感度。

96 个 FFN 张量与原矩阵对应保留切片逐元素相等，259 个非 FFN 张量也逐元素相等。候选权重 SHA-256 为 `fed4e031e577a96faadf7af4752088d907fa20bb84c30743f3652920b62922ae`。

[配对区间](ffn_diagonal_nofold_paired.csv)、[逐篇 NLL](ffn_diagonal_nofold_per_document.csv)、[掩码交集](ffn_diagonal_nofold_mask_overlap.csv)、[实际切片核对](export_audit.json)

## 复现

[冻结方案](plan.json)、[构造校验](preconstruction.sha256)、[评分前校验](ffn_diagonal_nofold_predevelopment.json)

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
plan=reports/query_compact/olmo2_ffn_diagonal_control/plan.json
.venv/bin/python -u scripts/olmo2_ffn_diagonal_control.py --plan "$plan" --device cuda:3 export
.venv/bin/python -u scripts/olmo2_ffn_diagonal_control.py --plan "$plan" --device cuda:3 score
```
