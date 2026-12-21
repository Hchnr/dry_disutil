# OLMo 3 32B 4.045168% 的等预算分层风险修复

上一份 **4.045168%** 实体在 PG-19 开发集的相对教师 PPL 区间上界为 **+2.37170%**。它沿用了 3.313229% 的纯局部新宽度掩码，新增删除的 **86.35%** 集中在后半网络，22 层达到单层 **1,536** 个删除通道的上限。本实验固定上一份压力档的 **30,929,622,016** 个参数和 **1.703%** Q/K 锚点，改用三个语言留出表现最好的 3.313229% 旧宽度双目标实体作为扩展起点。在任何新评分前只登记了这一种修复。[上一份等参数压力档](32b_ffn_diagonal_pressure.md) · [旧宽度锚点与语言留出](32b_ffn_diagonal_controls.md) · [预注册设计](32b_ffn_balanced_pressure_freeze.json)

每层完整保留旧宽度锚点的删除掩码。就每层仍保留的 FFN 通道，沿用局部 RMS 输出风险和词表输出风险的较大值，用风险最低的 **240** 个通道的中位数归一该层的新增删减代价。跨层按 **16** 个通道为一档，求归一累计代价最低的分配，恰好再删 **15,360** 个通道。单层新增至多 **480** 个、总删至多 **1,152** 个。归一处理统一不同层低风险尾部的尺度，单层约束限制风险代理错误引起的极端缩窄。构造只读权重，校准词元及语言模型前向、反向次数均为零。[权重构造](../../scripts/olmo32b_ffn_balanced_pressure.py)

实体沿用原生 GQA、逐层 RoPE 和 BF16 双卡重载。只有 PG-19 与 C4 两项冻结开发集上的相对教师 PPL 配对 95% 区间上界都不超过 **+2%**，才可进入原三个语言留出。[原版 32B 评分协议](32b_freeze_layer_rope.json)

## 实际新增预算和通道重合

原旧宽度掩码重算后逐位一致，其 **33,792** 个删除通道全部保留。新增的 **15,360** 个删除通道按每 16 层分布是 **4,288 / 3,056 / 3,616 / 4,400**，后半占 **52.19%**，全部 64 层至少分得一档。各层的低风险中位数最大与最小相差约 **26,561 倍**，第 1 层最低、第 4 层最高。按深度每 16 层汇总，这些尺度的中位数依次为 **6.72×10⁻⁵、1.13×10⁻⁵、3.33×10⁻⁶、4.12×10⁻⁶**。

| 等参数实体 | 第 1–16 层总删减 | 第 17–32 层 | 第 33–48 层 | 第 49–64 层 | 单层最多 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原压力档 | 1,536 | 3,632 | 22,832 | 21,152 | 1,536 |
| 分层风险修复 | 11,440 | 10,640 | 13,104 | 13,968 | 1,152 |

两份等参数实体共用 **31,584/49,152** 个删除通道，各有 **17,568** 个独有。修复档把 **16,912** 个总删除预算从后半移至前半。第 **45、42、44** 层分别恢复 **1,088、1,008、912** 个通道，是物理宽度恢复最多的三层。修复同时改变了扩展锚点、风险尺度和单层约束，等参整模对照衡量这套组合策略。

## 冻结开发集结果

| 开发集 | 修复档相对教师 PPL［配对 95% 区间］ | 相对原 4.045168% 档 | 相对 3.313229% 旧宽度锚点 |
| --- | ---: | ---: | ---: |
| PG-19，50 篇 | +1.85385% ［+1.56358%, +2.16327%］ | −0.15389% ［−0.29940%, −0.01591%］ | +0.44557% ［+0.32807%, +0.56729%］ |
| C4，128 篇 | +1.35625% ［+1.23912%, +1.47775%］ | −0.15561% ［−0.23029%, −0.08397%］ | +0.38380% ［+0.32769%, +0.44556%］ |

在同参数量下，修复使两域 PPL 都下降约 **0.15%**，直接配对区间均低于零。相对原 4.045168% 档，修复档在 **32/50** 篇 PG-19、**76/128** 篇 C4 上降低了 NLL。PG-19 相对教师的配对区间上界下降 **0.20843** 个百分点至 **+2.16327%**，仍超出冻结门槛。C4 通过，该实体未获留出准入。相对旧宽度 3.313229% 锚点，完整保留其删除掩码后再加删的质量损失，在两域仍可用同文档配对观测到。[正式结果和直接配对](32b_ffn_balanced_pressure_results.json) · [178 篇逐篇 NLL](32b_ffn_balanced_pressure_development_per_document.csv)

实体严格加载了 **30,929,622,016** 个 BF16 参数。对全部 **256** 个 Q/K 张量逐值核对，64 层的 **192** 个 FFN 张量均通过真实缩窄形状检查。[64 层物理宽度、风险尺度及掩码重合](32b_ffn_balanced_pressure_widths.csv)

后续固定本档所有宽度与旧锚点，仅用条件成组代价更换 **1,252** 个额外删除通道。两域同文 PPL 相对本档分别变化 **−0.00067%**、**−0.00423%**，配对区间均跨零，PG-19 相对教师的上界仍为 **+2.15292%**。[同宽条件成组对照](32b_ffn_conditional_group.md)

## 复现

原检查点和两个实体对照可复用。先以权重生成冻结掩码，再使用同一 32B 原生协议评分。[冻结评分协议](32b_ffn_balanced_pressure_scoring_freeze.json)

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
output="$run_dir/ffn_balanced_pressure"
base="$run_dir/gqa_bounded_axes/bounded_axes/overlay/overlay.json"
base_result="$project/reports/query_compact/32b_gqa_bounded_axes_results.json"
cd "$run_dir/frozen_layer_rope/workspace"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1

"$project/.venv/bin/python" "$project/scripts/olmo32b_ffn_balanced_pressure.py" \
  --source "$run_dir/source" --base-overlay "$base" --base-result "$base_result" \
  --reference "$run_dir/ffn_diagonal/freeze.json" --anchor "$run_dir/ffn_diagonal_controls" \
  --previous "$run_dir/ffn_diagonal_pressure" --output "$output"

"$project/.venv/bin/python" "$project/scripts/score_olmo32b_ffn.py" \
  --source "$run_dir/source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --base-overlay "$base" --base-result "$base_result" \
  --output "$output" --profile "$output/profile.json" --mask "$output/mask.safetensors"
```
