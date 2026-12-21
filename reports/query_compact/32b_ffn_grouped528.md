# OLMo 3 32B 的 3.313% 等宽 FFN 对照

在已经通过三个原生留出的 **1.703%** Q/K 基础档上，固定每层平均再删 **528 个 FFN 中间通道**，平均宽度从 27,648 减至 27,120。两份实体均新增移除 **519,045,120** 个参数，整模均有 **31,165,551,616** 个参数（减少 **3.31323%**）。528 行的预算高于已验证 2.679% 档的每层 320 行，两个方案都使用这一个更高预算。[32B 有界 Q/K 档](32b_gqa_bounded_axes.md) · [已验证的 320 行基准](32b_ffn_transport320.md)

## 相同逐层宽度下的通道选择

沿用 320 行档的权重传播。将词嵌入均值与协方差经真实 40:8 GQA 的 V/O 权重传播，近似 SwiGLU 二阶矩和 post-FFN RMSNorm 的方向影响。最终词表投影建立二次型，并沿残差雅可比做跨层权重传播。构造使用 **0 校准词元、0 次语言模型前向、0 次反向**。

每层先取局部单通道估计代价最小的 **2,112 个**候选。设通道子集为 (S)，其成组删减代价为 (	frac12sum_{i,jin S}W_{ij}+	frac12sum_{iin S}W_{ii})。(W_{ij}) 来自两个通道的输出方向内积、跨层度量及联合二阶矩。新方案每一步按 (W_{ii}+sum_{jin S}W_{ij}) 选代价最小的可追加通道，允许按相对方向保留或抵消关联扰动。对照采用候选池原有的局部单通道能量排序。

按新方案的前缀代价做 16 通道块整数分配，每层至多移除 1,056 个通道。两份实体使用同一组逐层宽度，原有 Q/K 张量逐值沿用，只改变各层删去的 FFN 通道。直接配对检验这一个通道选择差异。[构造脚本](../../scripts/olmo32b_ffn_group_profiles.py)

54 层分配了额外删减，两档各删 **33,792** 个通道，其中 **31,536** 个相同（Jaccard **87.48%**）。在同一分层宽度下，新方案的跨层代理代价为局部排序对照的 **99.36%**。两个权重排序在该预算下接近，实体公平对照衡量这部分差异能否反映到 PPL。每档逐值核对 **256** 个 Q/K 张量与基础档一致，并核对 **162** 个物理缩窄的 gate、up、down 张量形状。[成组权重预算](32b_ffn_grouped528_transport_profile.json) · [同逐层宽度的局部排序预算](32b_ffn_grouped528_control_profile.json) · [实体审计](32b_ffn_grouped528_overlay_audit.json)

两份检查点在任何新开发结果之前固定掩码和评分流程，各自在 PG-19 开发与 C4 第一分片上先评分。只有两个开发集的相对教师 PPL 配对 95% 区间上界均不超过 **+2%** 的实体才进入原定三项 2K/8K 留出。两个设计的留出判定独立应用同一门槛。[冻结方案](32b_ffn_grouped528_freeze.json) · [原生评分与准入](../../scripts/score_olmo32b_ffn_grouped.py)

## 两个实体的整模开发结果

| 钉住逐层宽度的方案 | PG-19 PPL 与相对教师 95% 区间 | C4 PPL 与相对教师 95% 区间 |
| --- | ---: | ---: |
| 教师 | 8.873743 | 9.913434 |
| 跨层成组排序 | 9.053598 ［+1.7839%, +2.2784%］ | 10.060066 ［+1.3448%, +1.6270%］ |
| 局部单通道排序 | 9.053909 ［+1.7953%, +2.2749%］ | 10.063616 ［+1.3818%, +1.6666%］ |

固定逐层宽度直接比较，成组排序使 C4 PPL 下降 **0.03527%**（配对 95% 区间 **−0.06128% 至 −0.01033%**）。PG-19 PPL 变化为 **−0.00344%**（**−0.04267% 至 +0.03600%**）。两档都通过 C4，都因 PG-19 上界超过 +2% 而未进入留出。这次比实际通过留出的 2.679% 档多移除 **204,472,320** 个参数。使用跨层成组排序在相同宽度下改善了 C4，PG-19 的小幅差异仍不足以把结果推进到冻结门槛内。[开发评分和准入](32b_ffn_grouped528_results.json) · [同宽直接配对](32b_ffn_grouped528_paired_local_order.json) · [逐文档 NLL](32b_ffn_grouped528_dev_per_document.csv)

## 复现

原始评分和检查点目录与 2.679% 档共用。实体导出写入专用输出目录，支持独立的 `--freeze-only`。[32B 原始运行和对照复跑](32b_ffn_transport320.md)

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
output="$run_dir/ffn_grouped528"
base="$run_dir/gqa_bounded_axes/bounded_axes/overlay/overlay.json"
base_result="$project/reports/query_compact/32b_gqa_bounded_axes_results.json"
mkdir -p "$output"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1

.venv/bin/python scripts/olmo32b_ffn_group_profiles.py \
  --source "$run_dir/source" --base-overlay "$base" --base-result "$base_result" \
  --original-freeze reports/query_compact/32b_freeze_layer_rope.json --output "$output"

cd "$run_dir/frozen_layer_rope/workspace"
"$project/.venv/bin/python" "$project/scripts/score_olmo32b_ffn_grouped.py" \
  --source "$run_dir/source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --output "$output" \
  --base-overlay "$base" --base-result "$base_result"
```

