# OLMo 2 7B 的完整平面增益乘积裁剪

OLMo 2 7B 用零校准从 **2.21383%** 扩到 **2.48573%** 整模减参，额外移除 **19,845,120** 个参数。冻结后的两项 2K 留出评测均通过。相对教师，PG-19 测试和 C4 第二分片的 PPL 分别增加 **0.01037%** 和 **0.00146%**，95% 配对区间上界为 **0.02010%** 和 **0.00864%**。[独立配对复评](holdout/paired.csv) · [开发集配对](paired.csv) · [固定方案](plan.json)

保留原学生的低增益坐标掩码，另外删去满足 $m_Qm_K\le 10^{-6}$ 的完整 RoPE 平面，其中 $m_Q,m_K$ 分别为该平面的两个 Q、K RMSNorm 增益绝对值中的较大者。在新增删行的投影里，用同一 rank-16 配方重建原 RMS 分母的能量贡献。FFN 和其他投影直接沿用保守学生的权重。

完整模型含 7,298,617,344 个参数。固定规则在旧掩码上再删 **2,405 个 Q 行、2,440 个 K 行**，涉及 1,796 个平面，每行 4,096 个参数。逐层新增删行数为 Q **10–458**、K **10–460**。补偿秩相同，实体候选剩 **7,117,193,216** 个参数。构造只用权重，前向、反向和校准词元计数均为零。[实体参数与逐层权重记录](mapping.json)

若保留原 RMS 分母，新增平面删除引起的单头注意力分数变化上界为 $\frac{4096}{\sqrt{128}} \max_j (m_Q m_K)$，在此检查点约为 **3.58×10⁻⁴**。实际删除投影行也改变共用的 RMS 分母，rank-16 补偿对其做近似。这个直接分数界衡量固定分母下的增量干预，下游 PPL 由实体模型复评。[原推导与阈值数据](../rope_gain_families.md#二维平面中两侧增益的乘积)

按每个原投影自身的平方 Frobenius 能量归一，新增删行的逐层占比中位数在 Q 和 K 分别为 **6.82×10⁻⁷** 和 **2.79×10⁻⁶**，最大值分别为 **0.0653%**（第 19 层 Q）和 **0.0617%**（第 15 层 K）。这里统计的是原权重行的能量比例。[逐层权重数据](mapping.json)

## 开发集结果

教师、原保守档和新候选使用同一原生 OLMo 2 加载器、分词器、RoPE、BF16 以及 2,048-token 窗口。原教师及原保守档逐篇结果按相同文件指纹复用。区间以篇为单位配对重采样 10,000 次。

| 开发语料 | 教师 PPL | 保守 PPL | 新学生 PPL | 新学生相对教师及 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| PG-19 验证，50 篇 | 11.228029 | 11.227493 | 11.227383 | −0.005754% [−0.020272%, +0.009081%] |
| C4 第一分片，128 篇 | 11.075161 | 11.075543 | 11.075556 | +0.003567% [−0.003890%, +0.010789%] |

相对保守学生的配对区间为 PG-19 **[−0.014263%, +0.012104%]**、C4 **[−0.007406%, +0.007427%]**。新增减参在原生 2K 开发集上无可测的 PPL 代价。已有较高的 5.01% 权重矩方案在 OLMo 2 上仍远超门槛。[开发完整数据](development.csv) · [配对结果](paired.csv) · [开发判定](development_decision.json)

## 独立 2K 复评

开发达标后，锁定同一个候选的完整权重 SHA-256、原评分器及其依赖、原教师和保守档逐篇记录，以及 PG-19 测试 100 篇和 C4 第二分片 128 篇的输入指纹。两项预定门槛均为相对教师的 PPL 增幅配对 95% 区间上界不超过 **+2%**。核验候选和保守档完整权重后，沿用旧原生评分入口，只重跑新候选。[独立封存](holdout/freeze.json) · [冻结及复评入口](../../../scripts/score_olmo2_gain_product_confirmation.py)

| 2K 留出语料 | 教师 PPL | 保守 PPL | 新学生 PPL | 新学生相对教师及 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| PG-19 测试，100 篇 | 11.093522 | 11.093963 | 11.094672 | +0.010365% [0.000426%, 0.020095%] |
| C4 第二分片，128 篇 | 11.088367 | 11.088706 | 11.088528 | +0.001459% [−0.005877%, 0.008637%] |

同样的输入下，相对原保守档的 PPL 变化为 PG-19 **+0.006391%** [−0.005440%, +0.018399%]、C4 **−0.001604%** [−0.008816%, +0.005424%]。这是该候选在两套 2K 留出语料上的结果。固定增益乘积的保守扩展可在 OLMo 2 上多删一段权重，先前尝试的 5.01% 权重矩裁剪仍未达标。[配对区间](holdout/paired.csv) · [逐篇 NLL](holdout/per_document.csv) · [最终判定](holdout/decision.json)

## 复跑

构造读取固定的官方权重、保守检查点和方案。使用原有 OLMo 2 评分入口、BF16 原生 RoPE、2,048 token 窗口、PG-19 验证 50 篇及 C4 第一分片 128 篇。评估前冻结检查点元数据。复制与本次权重和评分协议对应的原教师记录及保守档记录，实跑新增学生。[源码及结果指纹](SHA256SUMS)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
report=reports/query_compact/olmo2_gain_product
out=results/olmo2_gain_product
base=/tmp/dry_disutil_20261218/olmo2_7b
mkdir -p "$out"
sha256sum "$report/plan.json" scripts/olmo2_gain_product.py scripts/olmo2_plane_validation.py \
  > "$out/preconstruction.sha256"
.venv/bin/python scripts/olmo2_gain_product.py --plan "$report/plan.json" --device cuda:6
sha256sum "$report/plan.json" "$base/product_rank16/config.json" "$base/product_rank16/mapping.json" \
  > "$out/predevelopment.sha256"
for spec in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${spec%%:*}
  data=${spec#*:}
  mkdir -p "$out/$task"
  cp -aL "results/olmo2_plane_validation/$task/teacher" "results/olmo2_plane_validation/$task/conservative" "$out/$task/"
  .venv/bin/python scripts/olmo2_plane_validation.py --device cuda:6 score \
    --task "$task" --data "$data" --students "$base/conservative" "$base/product_rank16" --output "$out/$task"
done
.venv/bin/python scripts/report_olmo2_gain_product.py --plan "$report/plan.json"
```

评分前执行 `.venv/bin/python scripts/score_olmo2_gain_product_confirmation.py freeze` 写入独立封存文件。随后执行同脚本的 `evaluate`，复算双域持出分数和对保守档的配对结果。数据与模型保持封存路径，复跑已有结果时保留原封存文件并使用新 `--output`。
