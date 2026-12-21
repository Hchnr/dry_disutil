# OLMo 2 7B 零文本 FFN 裁剪与局部折叠

在已通过两域独立复评的 [2.653% Q/K 压缩模型](../olmo2_bounded_axes/README.md) 上，每层 FFN 宽度从 11,008 减到 10,880。32 层一共少 50,331,648 个 FFN 参数，固定目标为 7,054,618,624 个物理参数，比 7,298,617,344 参数的原教师少 **3.343081%**。构造读取权重，校准 token、教师模型前向和反向次数均为 0。独立 PG-19 与 C4 的 PPL 增幅分别为 0.720% 和 0.704%，配对区间上界均低于 1%。

## 固定构造

1. 对所有词嵌入行等权计算均值和协方差。在每层用现有权重矩模型估计 FFN 输入分布，attention 使用固定自位置质量 0.25 和 8 个独立上下文分量。使用 24 阶一维 Gauss–Hermite 积分计算每个 SwiGLU 通道的二阶矩。将其乘以下投影列经 post-FFN RMSNorm 的局部平方敏感度，每层裁最小的 128 个。
2. 令 `h_j = SiLU(g_j) u_j`。用一阶协方差和均值项为每个待裁通道找 8 个保留候选，再计算联合高斯近似下的 `E[h_i h_j]`。给定两个门控值，up 分支的条件均值是仿射函数，条件协方差为常量。通过 8×8 Gauss–Hermite 积分计算联合二阶矩。
3. 对每个待裁通道 `j`，在保留列 `i` 上测试局部折叠 `D_i ← D_i + a D_j`，其中 `a = E[h_i h_j] / (1.05 E[h_i²])`。使用固定约束 `|a|·||D_j||_RMS ≤ 0.25·||D_i||_RMS`。按删除风险从低到高依次匹配，给每个待裁通道分配使预计误差降低最多的未用保留列。每个保留列最多接收一次折叠。实际切去 gate 和 up 的行以及 down 的列，沿用原生 OLMo 2 推理结构。

高斯闭包给出排序和局部补偿系数。它近似 attention 权重和各 FFN 通道的高阶相关性。构造只导出这一个候选，保留先前候选和教师作为配对参照。实验未单设等宽无折叠模型，因此端到端差异无法单独归因到折叠。

## 原始权重中的分布

每层删除 1.163% 的通道。对原检查点 FP32 权重逐层统计，下面取 32 层中位数。被裁通道在 gate、up、down 投影的平方范数和分别占该矩阵的 0.950%、1.098%、1.100%。被裁通道的范数中位数除以层内全部通道的范数中位数，三者分别为 0.938、0.970、0.975。把三个投影的通道平方范数直接相加，每层最低 128 个与实际删除集合的重合数中位为 3，范围为 0–9。权重矩排序选中的通道在原始权重范数上接近典型通道。

按局部输出模型预测，删除通道占每层 FFN 输出分数的中位 0.0441%，范围为 0.00686%–0.2548%。在 4,096 个删除通道中，3,970 个获得非零折叠系数，折叠系数绝对值的全局中位数为 0.0135。折叠预计收回被裁分数的逐层中位 1.79%。这些是权重闭包的代理量，真实影响由同文交叉熵衡量。

[逐层原始权重统计](weight_statistics.csv)

## 语言建模效果

使用原生 OLMo 2 RoPE、BF16 和 SDPA，在 PG-19 dev 50 篇和 C4 dev 128 篇对比相同文档及 token。每篇最多 2,048 token。分别按文档做 10,000 次配对 bootstrap，种子 20261218。两域开发集相对教师的 PPL 增幅 95% 区间上界均须不超过 +2%，之后才能按同门槛评价冻结的 PG-19 测试集与 C4 第二分片。

| 开发集 | 文档 / token | 教师 PPL | 2.653% PPL | 3.343% PPL | 相对教师变化及配对 95% 区间 | 相对 2.653% 变化及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PG-19 | 50 / 97,678 | 11.2280 | 11.2261 | 11.3039 | +0.676% [+0.556%, +0.795%] | +0.693% [+0.574%, +0.810%] |
| C4 | 128 / 222,399 | 11.0752 | 11.0753 | 11.1441 | +0.622% [+0.546%, +0.706%] | +0.621% [+0.544%, +0.705%] |

[开发集结果](development.csv)、[配对结果](paired.csv)、[逐篇 NLL](per_document.csv)、[开发门槛判定](development_decision.json)

| 独立留出集 | 文档 / token | 教师 PPL | 2.653% PPL | 3.343% PPL | 相对教师变化及配对 95% 区间 | 相对 2.653% 变化及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PG-19 测试集 | 100 / 198,697 | 11.0935 | 11.0946 | 11.1734 | +0.720% [+0.619%, +0.833%] | +0.710% [+0.610%, +0.822%] |
| C4 第二分片 | 128 / 224,231 | 11.0884 | 11.0885 | 11.1665 | +0.704% [+0.622%, +0.796%] | +0.703% [+0.620%, +0.796%] |

增加 0.690 个百分点减参，在两域付出了约 0.70% 的额外 PPL，满足原定 +2% 语言建模质量界。这组证据覆盖原生 2K 双域困惑度。

[独立留出结果](holdout/summary.csv)、[配对结果](holdout/paired.csv)、[逐篇 NLL](holdout/per_document.csv)、[独立判定](holdout/decision.json)

## 复现

单次构造约 95.7 秒，包含加载、权重计算和导出，GPU 峰值分配约 15.20 GiB。原生评分前逐个对照两个检查点的所有非 FFN 权重，张量逐元素相同。候选权重 SHA-256 为 `1623aa2430b48366a0159b533df5b454f58d9936df25e6a512752cc71e75c59f`。

[构造冻结](plan.json)、[构造脚本校验](preconstruction.sha256)、[原教师实际权重校验](teacher_shards.sha256)、[评分输入校验](predevelopment.json)、[独立留出冻结](holdout/freeze.json)

```bash
plan=reports/query_compact/olmo2_ffn_gaussian_fold/plan.json
result=results/olmo2_ffn_gaussian_fold
mkdir -p "$result"
sha256sum scripts/olmo2_ffn_gaussian_fold.py "$plan" scripts/olmo2_plane_validation.py \
  scripts/query_layered_frontier.py src/drydistill/weight_moments.py > "$result/preconstruction.sha256"
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u scripts/olmo2_ffn_gaussian_fold.py --plan "$plan" --device cuda:6
.venv/bin/python -u scripts/score_olmo2_ffn_gaussian_fold.py --plan "$plan" --device cuda:6
.venv/bin/python scripts/audit_olmo2_ffn_gaussian_fold.py --plan "$plan"
.venv/bin/python -u scripts/score_olmo2_ffn_gaussian_holdout.py --plan "$plan" --device cuda:6 freeze
.venv/bin/python -u scripts/score_olmo2_ffn_gaussian_holdout.py --plan "$plan" --device cuda:6 score
```
