# OLMo 3 32B 以整模输出敏感度分配 Q 和 FFN 预算

已通过独立留出的 **3.313229%** 实体与 **4.045168%** Gram 实体相比，同一批开发文档上的 PPL 差距为 PG-19 **+0.31016%**、C4 **+0.24504%**。先前同掩码分母校准及 Q 旋转轴换位能降低局部误差，均未稳定缩小这一整模差距。本轮从已通过的 3.313229% 实体出发，在原 4.045168% 预算内重新选择 Q 和 FFN 删减量及层级位置。[3.313229% 旧宽度对照](32b_ffn_diagonal_controls_holdout.json) · [原 Gram 等参结果](32b_q_ffn_gram.md) · [Q 旋转轴换位](32b_q_replay_swaps.md)

## 从最终词表向前测量结构敏感度

复用此前按哈希冻结的 WikiText-2 训练分区八个片段，各取固定的前 **256** 词元。每篇的 **255** 个下一词元预测使用一次原生 BF16 和 RoPE/GQA 前向，计算整个词表的交叉熵。对同一前向用两组可复现的随机正负号分别加权逐词元交叉熵，各做一次反传。对要删的每个轴或通道，取其激活与梯度沿位置的乘积和再平方，表示同一个结构门作用于整篇文档的输出敏感度。

候选 Q 使用归一化后的实际输出坐标，候选 FFN 使用 `down_proj` 的实际输入通道。反传经过后续各层与最终词表。六篇合计 **1,536** 词元分成两个三篇组进行分配，同时检查每个通道在两组中的风险并取较大值。另两篇 **512** 词元只观测旧预算和新预算的风险，各自也复用两组固定符号。模型权重保持冻结，反传只记录输出导数。VJP 在零草图能量处使用范数的零次梯度，校准前向值与原部署相同。[冻结训练输入与规则](32b_end_to_end_budget_freeze.json) · [实现](../../scripts/olmo32b_end_to_end_budget.py)

## 固定预算与实物对照

每组 **16** 个 FFN 通道与 **48** 个 Q 轴的权重参数相同。在同一目标下，从固定排序后的候选中一次求得总风险最小的组合。FFN 保留 3.313229% 实体的原删减掩码，沿用每层最多新增删 **480** 个、总共最多删 **1,152** 个通道的限制。Q 只能从原 Gram 的 **18,976** 个额外删轴中取子集，原有锚点删轴和全部 K 权重保持固定。每层仍用同一固定 Gram 拟合产生 **16+1** 行分母草图，全模型额外的对角行按 **64** 个 Q 行计算实物预算。

这个比较同时改变 Q/FFN 参数预算分配和 FFN 通道位置。按实际导出后的参数量约束总模型大小，按冻结的原开发集和独立留出判断效果。两项原开发集相对教师的 PPL 文档配对 95% 区间上界均需 ≤ **+2%**，满足后执行原三项 **2K/8K** 语言留出和通用质量协议。[原评分协议](32b_freeze_layer_rope.json)

## 实际预算与拟合外诊断

固定目标求解后，候选比 3.313229% 锚点额外省略 **15,328** 个 Q 行和 **10,272** 个 FFN 通道。同 4.045168% Gram 对照相比，返还 **3,648** 个 Q 行，净增加 **1,216** 个 FFN 通道的删除。实体预算仍为 **30,929,622,016**。新增 FFN 删减按每 16 层分成 **736 / 96 / 2,928 / 6,512**，其中 **63.4%** 落在最后 16 层。单层峰值为新增 **480** 个、合计 **1,152** 个，均在原冻结上限内。

| 文档组 | 旧 Gram 掩码的总导数风险 | 新掩码的总导数风险 | 相对变化 |
| --- | ---: | ---: | ---: |
| 三篇分配文档 A | 0.00984468 | 0.00033343 | −96.61% |
| 三篇分配文档 B | 0.01057490 | 0.00036267 | −96.57% |
| 两篇未参与分配的文档 | 0.00848736 | 0.01465183 | +72.63% |

在未用于分配的文档上，Q 掩码的导数风险从 **0.00071485** 降到 **0.00007029**，总风险升幅来自 FFN。第 46 层新增删除 **96** 个 FFN 通道，该层 FFN 风险从 **0.00007436** 升到 **0.00526514**，约占观测到的 FFN 风险净升幅的 **76.2%**。六篇选择文本上估计敏感度低的通道，在未参与选择的文档上可以有很大的输出影响。这一诊断未参与候选选择，实际整模效果由冻结评测判断。实体 SHA-256 为 `0b1c8ea009d2066cb545338744418ff1b33221f29bef3002fd0fb46ce1c9a299`。

## 开发集结果

| 开发集 | 相对教师 PPL［配对 95% 区间］ | 相对同参 Gram 实体 PPL［配对 95% 区间］ | 门槛 |
| --- | ---: | ---: | --- |
| PG-19，50 篇 | +2.295924% ［+1.997308%，+2.611705%］ | +0.569597% ［+0.425795%，+0.727561%］ | 未通过 |
| C4，128 篇 | +1.901247% ［+1.732110%，+2.074457%］ | +0.676875% ［+0.563330%，+0.795953%］ | 未通过 |

实际重载核验为 **30,929,622,016** 个 BF16 参数。相对等参 Gram 对照，两个开发域的整模 PPL 均上升，PG-19 只有 **6/50** 篇的 NLL 更低，C4 为 **11/128** 篇。少量训练文本上的端到端导数能找到在这些文档上风险很低的配置，但本次将这些估计直接用于跨层分配，遇到别的文本时出现了可观测的整模退化。两项开发上界均超过冻结门槛，本档没有运行独立和通用评测。[原生评分冻结](32b_end_to_end_budget_scoring_freeze.json) · [正式结果及同篇比较](32b_end_to_end_budget_results.json) · [178 篇逐篇 NLL](32b_end_to_end_budget_development_per_document.csv) · [64 层风险和预算](32b_end_to_end_budget_layers.csv)

## 复现

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
out="$run_dir/end_to_end_budget"
base="$run_dir/gqa_bounded_axes/bounded_axes/overlay/overlay.json"
base_result="$project/reports/query_compact/32b_gqa_bounded_axes_results.json"
cd "$run_dir/frozen_layer_rope/workspace"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1

"$project/.venv/bin/python" "$project/scripts/olmo32b_end_to_end_budget.py" \
  --source "$run_dir/source" --base-overlay "$base" --base-result "$base_result" \
  --reference "$run_dir/ffn_diagonal/freeze.json" --previous "$run_dir/q_ffn_gram" \
  --anchor "$run_dir/ffn_diagonal_controls" --output "$out"

"$project/.venv/bin/python" "$project/scripts/score_olmo32b_ffn.py" \
  --source "$run_dir/source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --base-overlay "$base" --base-result "$base_result" \
  --output "$out" --profile "$out/profile.json" --mask "$out/mask.safetensors"
```
