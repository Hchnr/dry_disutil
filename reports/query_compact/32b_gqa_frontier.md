# OLMo 3 32B 的 GQA 裁剪扩展

本实验把已经通过独立 2K/8K 复评的 **1.588%** 配方作为参考，固定两档额外的零校准 Q/K 裁剪。两档使用相同的 40 个 Q 头、8 个 KV 头、原生分层 RoPE 和 BF16 推理，原保守档的权重和成绩单独保留。[32B 保守档结果](32b.md) · [新实验冻结协议](32b_gqa_frontier_freeze.json)

- **乘积阈值档（1.644%）** 保留原阈值删除规则，另外删除已知增益乘积小于 10⁻⁶ 的完整二维旋转平面。对 Q 侧使用它与共享 K 的较大坐标增益乘积。对 K 侧取对应五个 Q 头的最大乘积，该值也小于 10⁻⁶ 时才整平面删除。静态预算比保守档多删 2,844 行 Q 和 656 行 K，共 **17,920,000** 个投影参数。原 RMS 分母下，新增平面引起的直接注意力分数误差上界为 **2.94×10⁻⁴**。两侧各使用 16 行 PCA 草图。[实际增益和直接误差界](rope_gain_product_bounds.json)
- **权重矩档（约 3%）** 从 32B 的完整词嵌入和真实层权重递推残差的高斯均值与协方差。Q/K 的二阶矩使用 50% 归一化权重矩和 50% 各向同性先验。裁剪候选为单个 Q 头的完整平面，或一个共享 K 平面和所属的五个 Q 平面。优先级是所有受影响头的相位平均注意力分数能量、Value 和 Output 的权重能量，以及删除投影能量引起的 RMS 代价。评分在各层归一化。每个 Q 头的共同活跃平面下限为乘积阈值档剩余平面数和 8 的较小值。按保守掩码下每层各侧删去的各向同性能量，固定分配 8、16 或 32 行 RMS 草图，其中一行折叠对角补偿。真实权重的静态预算为 **188,868** 个净投影行，对应 **967,004,160** 个参数。

解析权重递推和构造实体张量均使用 **0 个校准词元、0 次语言模型前向、0 步训练**。这里的 Gaussian 递推把解码残差当作由参数诱导的随机变量。相位平均和 Value/Output 权重能量用于排序，不能直接给出经过整层传播后的语言建模误差。

两档先在与保守档相同的原始冻结 PG-19 和 C4 开发文档上评分，使用已验证的同一教师逐文档 NLL。每个开发集的配对 PPL 比值 95% 区间上界均不得超过 **1.02**。若两档都通过开发，参数量更小的实体进入留出。复评使用已固定的 PG-19 2K、C4 2K 和 PG-19 8K，三个上界都须通过同一门槛。两档的掩码和优先级在此次学生评分前固定。[评分脚本](../../scripts/score_olmo32b_gqa_frontier.py)

## 整模开发结果

| 实体学生 | 参数降幅 | PG-19 的 PPL 相对差［配对 95% 区间］ | C4 的 PPL 相对差［配对 95% 区间］ |
| --- | ---: | ---: | ---: |
| 增益乘积档 | 1.644% | −0.00144%［−0.01549%, +0.01262%］ | −0.00238%［−0.01177%, +0.00676%］ |
| 权重矩档 | 3.000% | +32.13%［+27.38%, +38.35%］ | +18.10%［+16.56%, +19.71%］ |

乘积档通过了两项门槛，两段短前缀的 48 个贪心词元也与教师逐位一致。权重矩档的 GQA 相位平均分数能量损失估计为逐层中位 **0.1803%**、最大 **0.4110%**，实体 PPL 依然大幅上涨。这个权重代理不能单独判断高预算的语言建模损失。按冻结门槛，乘积档进入复评。[开发评分及准入](32b_gqa_frontier_development.json) · [逐文档损失](32b_gqa_frontier_dev_per_document.csv) · [逐层权重映射](32b_gqa_frontier_mapping.json)

在机制对照中保留 32B 的原始 Q/K 投影和 RMS 分母，只将与 3% 实体学生完全相同的坐标增益置零。PG-19 开发 PPL 仍上涨 **+27.01%**（配对 95% 区间 **+23.01% 至 +31.99%**），C4 仍上涨 **+14.80%**（**+13.48% 至 +16.19%**）。原分母可以降低部分误差，直接拿掉这些坐标已足以引起大部分退化。调高 RMS 补偿秩无法修复这组掩码自身造成的损失。[原分母对照](32b_gqa_frontier_rms_oracle.json) · [逐文档 NLL](32b_gqa_frontier_rms_oracle_per_document.csv) · [复跑脚本](../../scripts/score_olmo32b_gqa_denominator_oracle.py)

## 冻结留出结果

| 留出集 | 目标词元 | 教师 PPL | 乘积档 PPL | PPL 相对差配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| PG-19 2K，100 篇 | 198,697 | 9.194505 | 9.195453 | ［−0.00070%, +0.02117%］ |
| C4 第二分片 2K，128 篇 | 224,231 | 9.444381 | 9.444681 | ［−0.00459%, +0.01097%］ |
| PG-19 8K，48 篇 | 509,362 | 8.044460 | 8.044360 | ［−0.00806%, +0.00526%］ |

乘积档通过三个固定门槛，得到 **31,703,607,296** 参数的物理学生，比此前的 1.588% 配方再省 **17,920,000** 个参数。最高配对 95% 区间上界为 **+0.02117%**。[完整评分和阈值判定](32b_gqa_frontier_results.json) · [留出逐文档 NLL](32b_gqa_frontier_holdout_per_document.csv)

## 复现

从仓库根目录测量权重矩和导出实体。原开发和留出目录沿用 32B 保守档的严格双卡运行，含已校验的教师逐文档结果和冻结工作区。[保守档的复跑步骤](32b.md)

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
frontier="$run_dir/gqa_frontier"
source="$run_dir/source"
mkdir -p "$frontier"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
.venv/bin/python scripts/olmo32b_gqa_moments.py \
  --source "$source" --output "$frontier/moments.safetensors"

cd "$run_dir/frozen_layer_rope/workspace"
"$project/.venv/bin/python" "$project/scripts/score_olmo32b_gqa_frontier.py" \
  --source "$source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --output "$frontier" --freeze-only

cd "$project"
for mode in product moment3; do
  .venv/bin/python scripts/olmo32b_gqa_frontier.py \
    --source "$source" --output "$frontier/$mode/overlay" --mode "$mode" \
    --moments "$frontier/moments.safetensors" --freeze "$frontier/freeze.json"
done

cd "$run_dir/frozen_layer_rope/workspace"
"$project/.venv/bin/python" "$project/scripts/score_olmo32b_gqa_frontier.py" \
  --source "$source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --output "$frontier"

"$project/.venv/bin/python" "$project/scripts/score_olmo32b_gqa_denominator_oracle.py" \
  --source "$source" --development "$run_dir/frozen_layer_rope" --output "$frontier"
```
