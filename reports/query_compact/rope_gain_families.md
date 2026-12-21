# Q/K 低增益平面的跨模型复核

OLMo 3 7B 的近零增益平面可以在 OLMo 2 的 7B 和 13B 基座复现。OLMo 2 的 1B 只有 20 个，Qwen3-0.6B 在相同阈值下没有检出。OLMo 2 的这些模型使用原始 RoPE，近零平面在 OLMo 3 的分层 YaRN 配置之前已经存在。这里的证据来自权重检查，比例描述各检查点中可测的配对结构。 [逐层数据](rope_family_layers.csv) · [固定来源及增益分位数](rope_family_sources.json) · [OLMo 2 模型卡](https://huggingface.co/allenai/OLMo-2-0425-1B)

每个 RoPE 平面包含同一个头中的两个旋转坐标。只有 Q 和对应的 K 的四个 RMSNorm 增益绝对值均低于阈值，才计入共同平面。独立打乱的期望保留每层每头两侧的低增益平面数量，打乱它们的平面编号。Qwen3 每层的 Q 或 K 增益向量在各自所有头之间共享，按注意力算子展开后再计数。 [Qwen3 固定权重与配置](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

| 基座 | 共同平面，增益 <10⁻⁶ | 同阈值打乱期望 | 共同平面，增益 <10⁻³ |
| --- | ---: | ---: | ---: |
| OLMo 2 1B | 20 / 16,384（0.12%） | 2.39 | 57（0.35%） |
| OLMo 2 7B | 8,402 / 65,536（12.82%） | 4,825.97 | 10,188（15.55%） |
| OLMo 2 13B | 33,515 / 102,400（32.73%） | 26,475.69 | 34,660（33.85%） |
| Qwen3 0.6B | 0 / 28,672 | 0 | 0 |

Qwen3 仍有小增益。Q 和 K 的最小绝对值分别为 2.11×10⁻⁵ 和 1.48×10⁻⁵，到 10⁻³ 仍没有双方共同的完整平面。OLMo 2 7B 中，共同平面最多的一层有 724 个，最少的一层有 116 个。3 个 OLMo 2 模型的训练 token 数和规模均有差异，表中的变化只比较已发布检查点。OLMo 3 7B 的预训练轨迹提供了固定模型规模随训练演化的另一个对照。[训练轨迹与 32B 结果](rope_plane_stages.md)

从固定提交的 safetensors HTTP 字节范围读取 `q_norm.weight` 与 `k_norm.weight`。复算校验每一段的 `Content-Range`、维数与字节数，记录提取张量的 SHA-256。模型比较读取权重，无需教师前向。

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python reports/query_compact/recompute_rope_families.py \
  --output results/rope_family_audit
```

## 二维平面中两侧增益的乘积

保留原 Q/K RMS 分母时，可以用两侧增益的乘积界定删除整平面引起的直接分数变化。在一个旋转平面 $j$ 中，令 $m_j$ 为该 Q 头与 KV 头各自两个归一化增益的最大绝对值之积。实数算术下，删除整平面造成的分数差属于块对角双线性算子，每个块的谱范数不超过 $a^2 m_j$，其中 $a$ 是 RoPE 的幅值缩放。设 $D_Q,D_K$ 为投影的完整宽度、$d$ 为头宽，则每个头的直接分数差不超过

$$
a^2 \sqrt{D_Q D_K / d}\max_{j\in\mathcal{D}} m_j.
$$

$\mathcal{D}$ 只含相对于逐坐标低增益掩码新增删除的平面。多个被删平面仍取最大值，因为这些块作用在互不重叠的坐标上。删除共享 K 头的一整个平面时，取其对应各 Q 头的最大乘积。32B 的 KV 头各对应五个 Q 头。

| 固定检查点 | 乘积阈值 | 逐坐标掩码之外的 Q/K 行 | 保持草图秩的额外投影参数潜力 | 原 RMS 分母下直接分数差上界 |
| --- | ---: | ---: | ---: | ---: |
| OLMo 3 32B | 10⁻⁸ | 1,684 / 431 | 10,828,800 | 2.94×10⁻⁶ |
| OLMo 3 32B | 10⁻⁶ | 2,844 / 656 | 17,920,000 | 2.94×10⁻⁴ |
| OLMo 2 7B | 10⁻⁸ | 1,816 / 1,847 | 15,003,648 | 3.61×10⁻⁶ |
| OLMo 2 7B | 10⁻⁶ | 2,405 / 2,440 | 19,845,120 | 3.58×10⁻⁴ |

32B 使用包含全局 YaRN 的幅值上界。阈值 10⁻⁶ 下，两个模型的额外参数潜力分别约占全模型的 **0.056%** 和 **0.272%**。表中的上界只涉及给定原 RMS 分母的直接分数差。物理删行改变草图输入后，仍需另外量化分母误差与下游困惑度。本计算不进入两套已冻结的实体模型配方。[固定增益计算](check_rope_gain_products.py) · [分阈值数据](rope_gain_product_bounds.json)

## OLMo 2 7B 的实体检查点复评

先在该模型内比较两个零校准学生。保守档按绝对增益 10⁻⁶ 选行，尽可能保留 16 行 RMS 能量补偿。第二档从学得的词嵌入传播残差二阶矩，按完整 RoPE 平面分配与 OLMo 3 7B 的 5.0116% 档相同的相对预算。教师和学生在各自原生 RoPE 下，以同一分词器及 BF16 推理。开发样本固定为 PG-19 的 50 篇和 C4 第一分片的 128 篇，评价同一配对的 PPL 增幅。物理导出与原生 OLMo 2 加载已在小模型上复核。[OLMo 2 7B 固定来源](https://huggingface.co/allenai/OLMo-2-1124-7B/tree/7df9a82518afdecae4e8c026b27adccc8c1f0032)

官方索引和运行时模型均有 **7,298,617,344** 个参数，对应 29,194,469,376 字节 FP32 张量。六个官方分片于 2026-12-18 12:33 UTC 前通过全量 SHA-256。保守档的 40,472 个低增益行分布在 64 个 Q/K 投影。扣除每投影 16 行补偿后，导出的检查点有 **7,137,038,336** 个参数，净移除 **161,579,008** 个参数（**2.21383%**）。权重矩档导出 **6,932,840,448** 个参数，实际移除 **365,776,896** 个（**5.01159%**）。[逐层增益数据](rope_family_layers.csv) · [实体保守档映射](olmo2_7b_conservative_mapping.json) · [实体权重矩档映射](olmo2_7b_moment_mapping.json)

在 32 层完整官方权重上，保守档删行占比的逐层中位数为 Q **13.02%**、K **12.84%**。删行占投影平方 Frobenius 能量的逐层中位数分别为 **1.10×10⁻⁸** 和 **2.33×10⁻⁷**，最大值分别为 **0.0600%** 和 **0.632%**。首层 K 删掉 43.26% 的行，能量占 **0.108%**。OLMo 3 32B 首层删行比例接近，为 41.99%，对应能量占 **9.075%**。同样的删行率在两个检查点对 RMS 分母的影响可能差很多。[32 层实测权重能量](olmo2_7b_qk_row_energy.json) · [跨模型复跑脚本](check_family_row_energy.py) · [32B 首层分析](32b.md)

对真实 7B 增益及各向同性权重矩做了整行预算预检。在较宽的 10⁻³ 阈值下，Q、K 共 50,882 个低增益行，完整平面选取并扣除补偿行后可以精确达到目标的 89,301 行。在两层合成 OLMo 2 上，以 FP32 教师检查点为输入，两个配方都通过了物理导出、严格 BF16 重载和原生前向。该实验的保守档在被删投影行为精确零时与稠密教师 logits 逐值相同。[原生 OLMo 2 导出回归](../../tests/test_olmo2_plane_validation.py)

基座和两个实体学生按文档配对做 BF16 开发评分。保守档通过 +2% 上界门槛，权重矩档在两个数据集均高出门槛。将 OLMo 3 7B 的 5.01% 裁剪预算和配方用于 OLMo 2 7B，未能保持这两个任务的 PPL。[PG-19 开发评分](olmo2_7b_pg19_dev.csv) · [C4 开发评分](olmo2_7b_c4_dev.csv) · [逐文档 NLL](olmo2_7b_dev_per_document.csv)

| 整模开发集 | 教师 PPL | 保守档 PPL 与相对差的配对 95% 区间 | 权重矩档 PPL 与相对差的配对 95% 区间 |
| --- | ---: | ---: | ---: |
| PG-19，50 篇，97,678 目标词元 | 11.2280 | 11.2275［−0.0159%, +0.0063%］ | 15.6539［+35.62%, +43.14%］ |
| C4，128 篇，222,399 目标词元 | 11.0752 | 11.0755［−0.0045%, +0.0114%］ | 13.9267［+23.63%, +27.90%］ |

独立复评使用 PG-19 测试 100 篇和 C4 独立第二分片 128 篇。每个开发集和留出集的判定门槛均为相对 PPL 的配对 95% 区间上界不超过 +2%。封存时已有一份教师 PG-19 开发原始结果，学生开发结果和配对总结均未产出。按冻结的规则，保守档进入留出评分，并通过两个独立留出集。[独立复评冻结](olmo2_7b_holdout_freeze.json) · [准入凭据](olmo2_7b_holdout_admission.json) · [复评脚本](../../scripts/score_olmo2_plane_holdout.py)

| 独立 2K 留出集 | 目标词元 | 教师 PPL | 保守档 PPL | PPL 相对差配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| PG-19 测试，100 篇 | 198,697 | 11.093522 | 11.093963 | ［−0.00736%, +0.01551%］ |
| C4 第二分片，128 篇 | 224,231 | 11.088367 | 11.088706 | ［−0.00443%, +0.01113%］ |

因此已确认 OLMo 2 7B 可以在零校准下省 **2.21%** 的整模参数，并在两个独立 2K 语料上保持 PPL。[独立复评结果](olmo2_7b_holdout.json) · [逐文档 NLL](olmo2_7b_holdout_per_document.csv)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python scripts/fetch_models.py --workers 8 olmo2-7b
for mode in conservative moment; do
  python scripts/olmo2_plane_validation.py export --mode "$mode" \
    --output "artifacts/olmo2_plane_validation/$mode"
done
for pair in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${pair%%:*}
  python scripts/olmo2_plane_validation.py score --task "$task" --data "${pair#*:}" \
    --students artifacts/olmo2_plane_validation/conservative artifacts/olmo2_plane_validation/moment \
    --output "results/olmo2_plane_validation/$task"
done

holdout_output=results/olmo2_plane_holdout
mkdir -p "$holdout_output"
cp reports/query_compact/olmo2_7b_holdout_freeze.json "$holdout_output/freeze.json"
python scripts/score_olmo2_plane_holdout.py \
  --checkpoints artifacts/olmo2_plane_validation \
  --development results/olmo2_plane_validation --output "$holdout_output"
```
