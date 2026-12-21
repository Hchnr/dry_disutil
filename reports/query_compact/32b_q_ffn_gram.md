# OLMo 3 32B 固定参数量下重拟合 Q 分母草图

这一对照检验恢复被删 Q 投影的跨坐标关联，能否改善 4.045168% 参数削减档的语言损失。上一档用一行对角补偿恢复了相对 1.703% 锚点新增删行的总能量，仍留下该批删行 **98.94%** 的 Gram 残差（64 层中位数）。上一档 PG-19 开发集对教师的 PPL 配对区间上界为 **+2.01848%**，比原 **+2%** 门槛高 **0.01848** 个百分点。[上一档同预算配对结果](32b_q_ffn_diagonal_exchange.md)

本次直接复用上一档 **30,929,622,016** 个 BF16 参数的实体布局。每层 Q 保留行、Q 归一化增益、K 投影及增益、FFN 通道和宽度逐值沿用。唯一改动是替换 Q 归一化分母已经使用的 **16** 行线性权重和 **1** 行对角权重。这些行仍把能量写到原零增益坐标，Q/K 的原生 RoPE 与 GQA 路径保持一致。[冻结构造](32b_q_ffn_gram_freeze.json) · [实现与实体核验](../../scripts/olmo32b_refit_q_gram.py)

## 权重目标

设 $D$ 是一层里相对官方教师**全部**省略的原始 Q 权重行，包括早期 Q/K 剪枝和后续交换省略的行。学生分母缺少的精确能量是 $h^\top D^\top D h$。使用 $S\in\mathbb R^{16\times5120}$ 与非负对角权重向量 $d$，逼近矩阵 $D^\top D$ 为 $S^\top S+\mathrm{diag}(d^2)$。其中 $h$ 是投影输入，$S$ 继承 16 行线性存储，$d$ 继承单行对角存储。

先用固定种子的秩 16 PCA 初始化 $S$，将各列未补足的平方能量填到 $d^2$。再从 $D^\top D$ 扣掉这份对角能量，做一次固定子空间修正并重新计算 $d$。每层按 BF16 写入后的同一相对 Frobenius 残差保留原解、初始化或修正步骤中最低的一项。构造只读教师权重，使用 **0** 个校准词元、**0** 次语言模型前向和反向。候选规则、结构、预算及门槛在模型评分前冻结。

这里的 Gram 残差分母是**同一层全部省略 Q 行**构成的 Gram 范数，并与原物理实体的草图同口径比较。上一档报告中的 **98.94%** 衡量的是它本身相对 1.703% 锚点新增删除的子集。Gram 目标没有用语料估计实际投影输入的协方差，因此接下来用同文配对评估其在真实输入上的作用。

## 实体核验

64 层合计省略 **110,329** 个原始 Q 行，和上一档完全相同。保存后的 Q 行数与注入位置都相同，64 层的 Q/K 索引、FFN 宽度和 **384** 个非 Q 替换张量已逐一核验。所有层都采用固定修正所得权重。

64 层相对 Gram 残差的中位数从 **66.5670%** 降到 PCA 初始化的 **45.0366%**，再降到修正后的 **44.8702%**。逐层计算相对降幅后再取中位数为 **29.2533%**。逼近矩阵的 BF16 迹对教师全部省略行的真实迹的最大相对偏差为 **0.01042%**。结果衡量了跨残差坐标的权重关联拟合和总能量误差。评测读取的实体清单 SHA-256 为 `7d1a2b3fcedec368a33d7f263e44964a5928f75d0a95a17650fa5fc09db38bf4`。

## 评分协议

官方教师与旧、新学生沿用双卡 BF16 原生前向。PG-19 与 C4 两项开发的文档配对 PPL 比值 95% 区间上界均需不超过 **+2%**，才打开原三项语言留出及固定通用评测。开发比较以教师决定门槛，同时对同参数、同删行的上一档直接计算逐文档配对区间。[原始 32B 协议](32b_freeze_layer_rope.json) · [本次整模评分冻结](32b_q_ffn_gram_scoring_freeze.json)

## 开发集结果

| 开发集 | 相对教师 PPL［配对 95% 区间］ | 相对同掩码对角草图 PPL［配对 95% 区间］ | 门槛 |
| --- | ---: | ---: | --- |
| PG-19，50 篇 | +1.71655% ［+1.45820%, +2.00119%］ | −0.01400% ［−0.02632%, −0.00192%］ | 未通过 |
| C4，128 篇 | +1.21614% ［+1.10832%, +1.32933%］ | −0.00683% ［−0.01495%, +0.00106%］ | 通过 |

固定尺寸的 16 行线性草图捕捉到了旧方案漏掉的权重相关结构，带来可区分的 PG-19 收益。相对原同掩码学生，**29/50** 篇 PG-19 文档的 NLL 更低。C4 有 **71/128** 篇更低，配对区间仍跨零。与最初同预算的条件成组档相比，PG-19 和 C4 的 PPL 分别降低 **0.13414%** 和 **0.13401%**，两域配对区间均低于零。后一个比较包含 Q 与 FFN 容量交换的影响。

PG-19 相对教师的未舍入区间上界为 **+2.0011931%**，仍高于门槛 **0.0011931** 个百分点。按冻结协议，本档未进入三个语言留出或通用质量评测。本次同掩码对照把分母草图的作用和结构交换隔离出来，权重 Gram 残差中位数下降约 **21.70** 个百分点，实际语言增益落在百分之零点零一级，说明这个权重目标在该预算下解释了部分 PG-19 损失。整模实测参数量为 **30,929,622,016**。[正式结果及历次配对](32b_q_ffn_gram_results.json) · [178 篇逐篇 NLL](32b_q_ffn_gram_development_per_document.csv) · [64 层 Gram 核验](32b_q_ffn_gram_layers.csv)

## 复现

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
out="$run_dir/q_ffn_gram"
base="$run_dir/gqa_bounded_axes/bounded_axes/overlay/overlay.json"
base_result="$project/reports/query_compact/32b_gqa_bounded_axes_results.json"
cd "$run_dir/frozen_layer_rope/workspace"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1

"$project/.venv/bin/python" "$project/scripts/olmo32b_refit_q_gram.py" \
  --source "$run_dir/source" --base-overlay "$base" --base-result "$base_result" \
  --reference "$run_dir/ffn_diagonal/freeze.json" --previous "$run_dir/q_ffn_diagonal_exchange" \
  --output "$out"

"$project/.venv/bin/python" "$project/scripts/score_olmo32b_ffn.py" \
  --source "$run_dir/source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --base-overlay "$base" --base-result "$base_result" \
  --output "$out" --profile "$out/profile.json" --mask "$out/mask.safetensors"
```
