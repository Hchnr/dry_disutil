# OLMo 3 32B 4.045168% 的 Q 和 FFN 等参交换

先前的固定逐层宽度成组排序和小样本 FFN 残差折叠，在 **4.045168%** 都未使 PG-19 开发集达到原上界门槛。本实验固定 **30,929,622,016** 个物理参数，以未折叠的条件成组实体为起点，恢复 **4,608** 个 FFN 通道，改删 **13,824** 个 Query 投影行。每个 FFN 通道对应 gate、up、down 三个长度为 **5,120** 的切片，交换两边各 **70,778,880** 个参数。恢复量为相对已确认 3.313229% 锚点新增 FFN 删除的 **30%**。任何新评分前只登记了这一档。[同预算条件成组控制](32b_ffn_conditional_group.md) · [小样本折叠对照](32b_ffn_residual_fold.md) · [预注册设计](32b_q_ffn_exchange_freeze.json)

Query 排序只使用本项目前期冻结的官方权重矩。对每个尚保留的 Q 轴，用其增益加权二阶矩乘以 GQA 中同一旋转平面仍保留的共享 K 轴能量，再乘该 Q 头的 V/O 强度，得到层内相对分数能量。加上所删行对原 Q 层 RMS 分母二阶矩的份额，按合成代价从小到大选行。每层新增 Q 分母能量缺口限于其原权重估计的 **0.5%**，单层至多 **480** 轴、单头至多 **16** 轴，保留至少 **16** 个原本可用的共享 K 旋转平面。原先低于 16 的头保留全部原可用平面。全部 K 权重、原 rank-16 Q 分母草图及其注入坐标留用。该估计用于候选排序和设限。[原始权重矩构造](../../scripts/olmo32b_gqa_moments.py) · [Q/FFN 实体交换](../../scripts/olmo32b_q_ffn_exchange.py)

FFN 先按当前新增删除通道的逐层分布，以最大余数法在 **16** 通道的网格分配返还量。每层只从额外删除集合中恢复原对角双目标风险最高的通道，完整保留 3.313229% 锚点已验证的 **33,792** 个删除通道。构造使用 **0** 个校准词元、**0** 次语言模型前向和反向。原生 BF16 整模在两个开发集上的教师相对 PPL 配对区间上界都须 **≤+2%**，才继续三个原语言留出。[原冻结评分协议](32b_freeze_layer_rope.json)

## 物理预算审计

按每 16 层统计，新增删掉的 Q 行为 **4,861 / 2,882 / 2,882 / 3,199**，恢复的 FFN 通道为 **1,296 / 928 / 1,088 / 1,296**。64 层分别有 **43–480** 个 Q 行删除和 **32–144** 个 FFN 通道恢复。**128** 个 K BF16 张量和 **64** 份 Q 分母草图逐值一致，**192** 个 FFN 张量恢复了原教师切片。额外删掉的 Q 方差份额，按冻结权重矩估计单层最大 **0.49998%**，按各向同性行能量估计单层最大 **1.50926%**。V/O 加权的 Q/K 相对分数能量，单层删除份额最高为 **0.01171%**。两套 Q 分母能量估计显示这一组行对输入分布有不同敏感度。[冻结整模评分协议](32b_q_ffn_exchange_scoring_freeze.json)

## 冻结开发集结果

| 开发集 | 交换实体相对教师 PPL［配对 95% 区间］ | 相对同预算条件成组 | 相对同预算小样本折叠 |
| --- | ---: | ---: | ---: |
| PG-19，50 篇 | +1.75143% ［+1.48561%, +2.03564%］ | −0.09989% ［−0.14597%, −0.05253%］ | −0.09356% ［−0.13890%, −0.04634%］ |
| C4，128 篇 | +1.24041% ［+1.13001%, +1.35737%］ | −0.11006% ［−0.13581%, −0.08441%］ | −0.11011% ［−0.13653%, −0.08404%］ |

严格重载 **30,929,622,016** 个 BF16 参数，整模降幅保持 **4.045168%**。相对同参数的条件成组档，交换在 **37/50** 篇 PG-19、**103/128** 篇 C4 上降低了 NLL。两域 PPL 均有约 **0.1%** 的同文配对改善。对已通过留出的 3.313229% 旧宽度实体，PG-19、C4 PPL 仍分别高 **0.34456%**、**0.26907%**。[正式结果与配对](32b_q_ffn_exchange_results.json) · [178 篇逐篇 NLL](32b_q_ffn_exchange_development_per_document.csv) · [64 层实际交换](32b_q_ffn_exchange_layers.csv)

相对条件成组档，PG-19 相对教师区间上界下降 **0.11729** 个百分点。新文件的 **+2.03564%** 上界仍超过原 **+2%** 门槛，C4 通过，实体未进入留出。对照验证的是将容量从这些 Q 坐标返给这些 FFN 通道的组合效果。

## 复现

构造沿用缓存的零文本 Q/K 权重矩、官方源检查点和封存的 4.045168% 条件成组实体。导出只替换原生 32B 重载所需的物理层文件。

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
out="$run_dir/q_ffn_exchange"
base="$run_dir/gqa_bounded_axes/bounded_axes/overlay/overlay.json"
base_result="$project/reports/query_compact/32b_gqa_bounded_axes_results.json"
cd "$run_dir/frozen_layer_rope/workspace"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1

"$project/.venv/bin/python" "$project/scripts/olmo32b_q_ffn_exchange.py" \
  --source "$run_dir/source" --base-overlay "$base" --base-result "$base_result" \
  --reference "$run_dir/ffn_diagonal/freeze.json" --anchor "$run_dir/ffn_diagonal_controls" \
  --previous "$run_dir/ffn_conditional_group" --moments "$run_dir/gqa_frontier/moments.safetensors" --output "$out"

"$project/.venv/bin/python" "$project/scripts/score_olmo32b_ffn.py" \
  --source "$run_dir/source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --base-overlay "$base" --base-result "$base_result" \
  --output "$out" --profile "$out/profile.json" --mask "$out/mask.safetensors"
```
