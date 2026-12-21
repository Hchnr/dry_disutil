# OLMo 2 7B 的 4.722% FFN 联合删除

保持 [有界 Q/K 压缩](../olmo2_bounded_axes/README.md) 及 [4.033% 对角传播档](../olmo2_ffn_diagonal_propagation/README.md) 每层已删除的 256 个 FFN 通道，每层再删 128 个。最终 FFN 宽度 10,624，实存 6,953,955,328 个参数，相比原教师实际减参 **4.722292%**。两种候选使用原 FP32 权重切片，构造使用 0 个校准 token、0 次教师模型前向和 0 次反向。两组开发集均越过预定的 +2% 上界门槛。

## 固定联合代价

逐层传播残差均值和方差，对 FFN 使用原有 SwiGLU 权重矩与局部 post-RMSNorm 输出敏感度。记原单通道分数为 `q_j`，另取每层次低分的 256 个通道，和原先的 256 个删除通道组成大小 512 的候选池。

从对角残差矩推导候选池内的 SwiGLU 联合二阶矩。该估计含通道均值的外积、由期望梯度得到的线性响应 Gram 矩阵，以及各通道的剩余方差。再计算 post-RMSNorm 雅可比作用后的下投影列 Gram 矩阵。分别归一化这两个 Gram 矩阵，逐元素相乘后按 `√(q_i q_j)` 恢复扰动尺度。矩阵对角就是原来的单通道分数。计算集合代价时，非对角项乘固定 0.5，以减弱近似交叉项对选择的影响。每次按该二次型的当前边际代价选一个通道，直到增加 128 个。

等预算对照在同一候选池直接选择单通道分数最小的 128 个。两组构造共用一次对角传播，固定每层参数量。切片、Q/K 及推理配置一致，区别在扩张时使用的代价。[联合冻结方案](plan.json)、[单项对照冻结方案](../olmo2_ffn_joint_budget_unary/plan.json)

## 静态权重诊断

两种规则在新增的 4,096 个删除位置中重合 3,974 个，占 97.02%。联合规则相对单项规则降低的局部二次代价，逐层中位为 0.01264%，最高为 0.09622%。新增删除的估计代价占各层全体通道单项分数的中位数为 0.01721%，第 3、4 层分别达到 0.38814%、0.32700%。

直接在原始 FP32 down 权重上，统计新增删除列两两夹角余弦的绝对值。逐层余弦绝对值中位数的中位为 0.01249，逐层 P95 的中位为 0.03806。这描述所删列的原始欧氏几何。联合代价另外包含 post-RMSNorm 敏感度和按权重推导的通道相关性。

[逐层联合代理](layer_risk.csv)、[原始下投影列夹角](down_weight_geometry.csv)

## 评测

采用原生 OLMo 2 RoPE、BF16、SDPA 和原固定 2K 文档。PG-19 开发集 50 篇，C4 开发集 128 篇。分别与原教师、已冻结 4.033% 档及同预算单项对照做文档级配对。只有预先指定的联合删除档进入正式质量门槛，两域开发 PPL 增幅的配对 95% 区间上界均不超过 +2% 才运行独立留出。

历史 [约 5.012% 纯 Q/K 试验](../olmo2_7b_pg19_dev.csv) 在同一开发口径的 PG-19 和 C4 分别增加 39.418% 和 25.747% PPL。两个试验用相近的减参规模比较裁剪位置，精确的减参量与 FFN、Q/K 的分配不同。

| 开发集 | 教师 PPL | 4.033% PPL | 4.722% 联合 PPL | 联合相对教师及配对 95% 区间 | 4.722% 单项 PPL | 单项相对教师及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PG-19，50 篇 / 97,678 token | 11.2280 | 11.3647 | 11.4673 | +2.131% [+1.868%, +2.428%] | 11.4626 | +2.089% [+1.826%, +2.383%] |
| C4，128 篇 / 222,399 token | 11.0752 | 11.2175 | 11.3131 | +2.148% [+1.933%, +2.418%] | 11.3165 | +2.179% [+1.959%, +2.449%] |

| 直接配对 PPL 变化 | PG-19 及 95% 区间 | C4 及 95% 区间 |
| --- | ---: | ---: |
| 联合相对等预算单项 | +0.0418% [+0.0180%, +0.0665%] | −0.0307% [−0.0922%, +0.0096%] |
| 联合相对既有 4.033% | +0.9033% [+0.7471%, +1.0703%] | +0.8522% [+0.7514%, +0.9647%] |
| 联合相对历史 5.012% 纯 Q/K | −26.745% [−28.553%, −24.778%] | −18.767% [−20.136%, −17.397%] |

联合和单项都因两域区间上界超过 +2% 而止步开发阶段。联合代价在权重代理上略有下降，真实 PPL 在 PG-19 小幅显著变差，C4 的区间跨零。相对既有 4.033% 档，联合档在 PG-19 的 50/50 篇和 C4 的 125/128 篇上增加了 NLL。单项对照也有类似的广泛退化。逐层代理在若干早层更大，现有实测证据无法把质量差距定位到具体层。

两套检查点的 259 个非 FFN 张量逐元素相同，96 个 FFN 张量均等于原权重中保留通道的切片，且保留上一档全部 8,192 个删除位置。联合模型 SHA-256 为 `70ea3171a06ecfffed91fd75e5fbaf7d52b571c6f7428df0f9e8ba588ae7db8e`。一次权重分析同时生成两套选择，观测到排序 1.67 秒、PyTorch 分配峰值约 14.80 GiB。

[联合实测](development.csv)、[单项实测](../olmo2_ffn_joint_budget_unary/development.csv)、[同预算配对](causal_paired.csv)、[历史配对](history_comparison.csv)、[逐篇 NLL](per_document.csv)、[文档差距摘要](document_delta_summary.csv)、[门槛判定](development_decision.json)、[逐张量审计](export_audit.json)

## 复现

[构造校验](preconstruction.sha256)、[评分前校验](predevelopment.json)

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
main=reports/query_compact/olmo2_ffn_joint_budget/plan.json
unary=reports/query_compact/olmo2_ffn_joint_budget_unary/plan.json
out=results/olmo2_ffn_joint_budget
baseout=results/olmo2_ffn_joint_budget_unary
mkdir -p "$out" "$baseout"
sha256sum "$main" "$unary" scripts/olmo2_ffn_joint_budget.py scripts/olmo2_ffn_diagonal_propagation.py \
  scripts/olmo2_ffn_gaussian_fold.py scripts/score_olmo2_ffn_gaussian_fold.py \
  src/drydistill/weight_moments.py > "$out/preconstruction.sha256"
cp "$out/preconstruction.sha256" "$baseout/preconstruction.sha256"
.venv/bin/python scripts/olmo2_ffn_joint_budget.py --plan "$main" --unary "$unary" --device cuda:6 export
.venv/bin/python scripts/score_olmo2_ffn_gaussian_fold.py --plan "$main" --device cuda:6
.venv/bin/python scripts/score_olmo2_ffn_gaussian_fold.py --plan "$unary" --device cuda:6
.venv/bin/python scripts/olmo2_ffn_joint_budget.py --plan "$main" --unary "$unary" compare
.venv/bin/python scripts/report_olmo2_ffn_budget.py \
  --reference reports/query_compact/olmo2_ffn_diagonal_propagation/plan.json --expanded "$main"
```
