# OLMo 3 32B 固定预算的 Q 旋转轴换位

在 **4.045168%** 参数削减档，上一轮用 **3,072** 个词元拟合 Q 分母，训练分区另两篇文档的能量均方根误差下降 **18.19%**，PG-19 和 C4 两域开发 PPL 基本相同。本轮把实验变量改为哪些 Q 轴实际进入注意力点积，保持每层和每个查询头的保留数与原 **30,929,622,016** 参数实体一致。主要对照是零校准、同预算的 Q Gram 实体。[分母激活校准](32b_q_energy_calibration.md) · [零校准 Gram 实体](32b_q_ffn_gram.md)

## 固定换位规则

在同一批冻结 WikiText-2 训练文本中，前六篇各取 512 词元，预先分成两个各三篇的组。教师使用一次 BF16 解码器前向取得归一化后的 Q/K 和该层实际 RoPE 表。对每篇文档，从 **0、1、8、32、128** 五个固定滞后回放全部可用的因果位置对，K 使用旧实体的共享 GQA 保留掩码。将已旋转的 K 乘以查询位置旋转矩阵的转置，使注意力分数写成各原始 Q 轴贡献的有符号和。每层估计贡献向量的二阶矩，由此同时计算单轴风险，以及某个掩码省略的所有 Q 轴的合计分数均方误差。

在每个查询头内，用一个现有 Q 权重行交换一个此前额外省略的 Q 权重行。先做同一旋转平面的方向交换，再考虑同头两个仍保持活跃的旋转平面。每次交换需在两个三篇文档组中都降低单轴风险和完整删轴分数误差，取最小相对改进最大的交换。保留原 1.703% Q/K 锚点要求省略的全部轴、原活跃旋转平面、原 Q 能量注入位置和每个头的删轴数。权重估计的 Q 分母能量损失不增加，V/O 加权的直接分数能量沿用单层 **0.025%** 上限。K、V、FFN、以及 KV cache 的结构仍使用旧实体配置。

另外两篇共 **1,024** 词元只测教师状态上的带符号分数误差，未参与任何轴选择。权重导出按新掩码恢复官方 Q 权重和归一化增益，并在改动层复用同一个固定 **16+1** 行 Gram 分母拟合。构造共用 **3,072** 个选择词元、**1,024** 个观测词元、一次教师前向。教师状态回放隔离了删轴和原生旋转的直接相互作用，整模独立评测仍以实际部署学生前向为准。[冻结构造及文本来源](32b_q_replay_swaps_freeze.json) · [构造实现](../../scripts/olmo32b_q_replay_swaps.py)

## 实体与教师状态回放

实体恢复并重新省略各 **375** 个 Q 轴，其中 **9** 对是同平面换方向，**366** 对是同一查询头的跨平面交换。每 16 层的换位数依次为 **73、123、80、99**。64 层的活跃旋转平面、Q/K 形状与 FFN 宽度保持一致。逐值核验了改动层中的 **305** 个非 Q 替换张量，另三层沿用旧文件。

| 训练回放文档 | 换位前分数 RMSE | 换位后分数 RMSE |
| --- | ---: | ---: |
| 三篇选择文档 A | 0.049042 | 0.045992 |
| 三篇选择文档 B | 0.047498 | 0.044732 |
| 两篇未参与选择的文档 | 0.047473 | 0.044802 |

误差按固定因果位置对和 V/O 头权重汇总。两篇未选择文档上的带符号分数误差下降 **5.63%**，61 个换位层均下降。物理实体清单 SHA-256 为 `dcd8eb808864b3ad4db394e2eba6f8cc8156c923b507b10bbcd1f2cad966c788`。

## 评分协议

原两开发集的教师相对 PPL 配对 95% 区间上界均需不超过 **+2%**，满足后执行原三项 **2K/8K** 语言留出、WikiText-2 通用 PPL 和固定 **5,934** 道选择题。开发集和留出均沿用真实 BF16、原生每层 RoPE 和 GQA。[原始评分协议](32b_freeze_layer_rope.json) · [本轮整模评分冻结](32b_q_replay_swaps_scoring_freeze.json)

## 开发集结果

| 开发集 | 相对教师 PPL［配对 95% 区间］ | 相对等参 Gram 实体 PPL［配对 95% 区间］ | 门槛 |
| --- | ---: | ---: | --- |
| PG-19，50 篇 | +1.721018% ［+1.463945%，+2.004579%］ | +0.004393% ［−0.011439%，+0.020386%］ | 未通过 |
| C4，128 篇 | +1.213231% ［+1.103526%，+1.327322%］ | −0.002874% ［−0.012186%，+0.006131%］ | 通过 |

整模通过原生重载核验，实测 **30,929,622,016** 个 BF16 参数。和等参 Gram 实体相比较，PG-19 有 **24/50** 篇 NLL 更低，C4 有 **67/128** 篇 NLL 更低，两个配对区间均跨零。教师状态回放能区分部分 Q 轴的实际分数贡献，但这次换位在两个开发域都没有带来可区分的 PPL 改善。PG-19 的教师相对区间上界超过门槛 **0.0045794** 个百分点，按冻结规则停在开发阶段。[正式结果及等参对照](32b_q_replay_swaps_results.json) · [178 篇逐篇 NLL](32b_q_replay_swaps_development_per_document.csv) · [64 层分数误差和换位数](32b_q_replay_swaps_layers.csv)

## 复现

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
out="$run_dir/q_replay_swaps"
base="$run_dir/gqa_bounded_axes/bounded_axes/overlay/overlay.json"
base_result="$project/reports/query_compact/32b_gqa_bounded_axes_results.json"
cd "$run_dir/frozen_layer_rope/workspace"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1

"$project/.venv/bin/python" "$project/scripts/olmo32b_q_replay_swaps.py" \
  --source "$run_dir/source" --base-overlay "$base" --base-result "$base_result" \
  --reference "$run_dir/ffn_diagonal/freeze.json" --previous "$run_dir/q_ffn_gram" \
  --moments "$run_dir/gqa_frontier/moments.safetensors" --output "$out"

"$project/.venv/bin/python" "$project/scripts/score_olmo32b_ffn.py" \
  --source "$run_dir/source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --base-overlay "$base" --base-result "$base_result" \
  --output "$out" --profile "$out/profile.json" --mask "$out/mask.safetensors"
```
