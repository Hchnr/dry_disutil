# OLMo 3 32B 的零文本 FFN 宽度压缩

零文本 FFN 删减与先前的有界 Q/K 掩码组合后，OLMo 3 32B 的实际参数降幅达到 **2.67888%**，三项冻结留出均通过，PPL 相对教师的配对 95% 区间上界最高为 **+1.58232%**。严格重载后的实体有 **31,370,023,936** 个参数，较教师少 **863,498,240** 个，其中 FFN 新增移除 **314,572,800** 个参数。32B 的 3% Q/K 实验表明即使保留原 RMS 分母，只改 Q/K 掩码也会导致较大 PPL 损失。这次把追加预算用于 FFN，中间宽度从 27,648 平均缩到 27,328，Q/K 投影与增益逐值沿用 **1.703%** 档。[32B Q/K 基础档](32b_gqa_bounded_axes.md) · [3% 同掩码机制对照](32b_gqa_frontier.md) · [静态逐层预算](32b_ffn_transport320_static.json) · [整模冻结留出](32b_ffn_transport320_results.json)

## 用权重估计成组删减的贡献

从全部词嵌入的均值和协方差出发，按 40:8 GQA 重复共享 V 头，经过原始 Value 与 Output 权重和 FFN 权重传播矩。固定自身权重为 0.25，邻位按 8 个独立随机位置闭合。SwiGLU 通过一维数值积分和条件二阶矩估计通道响应，再用一阶雅可比近似 post-FFN RMSNorm。构造使用 **0 个校准词元、0 次语言模型前向、0 次反向**。实际评分仍用原始分层 RoPE。[权重公式与参考 7B 对照](layered6.md) · [32B 权重统计脚本](../../scripts/olmo32b_ffn_profiles.py)

将成组删除的联合 FFN 剩余层输出风险与忽略交叉项的风险等权混合。层间度量从最终归一化和去中心词表投影出发，沿残差雅可比反向传播。每一步重新归一，再与各向同性度量等权混合。每层最多删 640 个中间通道，按 16 个通道分组，用整数动态规划恰好分配 **20,480** 个删除通道。52 层分到删除预算，层宽介于 27,008 至 27,648。相同代理下，分配后风险为同预算均匀档的 **58.64%**。这个比例衡量权重先验对分配的估计。

物理导出对同一个删减集合切片 gate、up 两个矩阵的行和 down 矩阵的列。256 个已落盘的 Q/K 张量与 1.703% 基础档逐元素 BF16 一致，156 个变宽 FFN 张量逐个通过物理形状核验。严格装载要求变宽投影保持 BF16、旋转频率保持 FP32，并逐名核对 14 个原始分片索引和每个实际张量的形状。开发与留出保留与 Q/K 档相同的语料和配对程序。两个开发集的 PPL 比值配对 95% 区间上界均不得超过 **1.02**，方可进入三个原定 2K/8K 留出。[实体张量复核](32b_ffn_transport320_overlay_audit.json) · [预先冻结](32b_ffn_transport320_freeze.json) · [变宽导出及原生评分](../../scripts/score_olmo32b_ffn.py)

## 整模开发结果

| 开发集 | 教师 PPL | 2.679% 档 PPL | 相对教师的配对 95% 区间 | 相对 1.703% 档的配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| PG-19，50 篇 | 8.873743 | 9.015810 | ［+1.416%, +1.789%］ | ［+1.410%, +1.787%］ |
| C4，128 篇 | 9.913434 | 10.023278 | ［+1.007%, +1.214%］ | ［+1.011%, +1.217%］ |

两个开发集均通过冻结门槛。两条各 24 词元的固定贪心续写，分别在第 **17** 和第 **3** 个生成词元首次与教师出现差异。困惑度通过门槛与逐词元生成一致性是不同的观测。[开发评分及准入](32b_ffn_transport320_development.json) · [逐文档 NLL](32b_ffn_transport320_dev_per_document.csv) · [贪心生成词元](32b_ffn_transport320_generation.json)

## 冻结留出结果

| 留出集 | 目标词元 | 教师 PPL | 2.679% 档 PPL | 相对教师的 PPL 变化及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| PG-19 2K，100 篇 | 198,697 | 9.194505 | 9.326333 | +1.43377% ［+1.32518%, +1.54720%］ |
| C4 第二分片 2K，128 篇 | 224,231 | 9.444381 | 9.549195 | +1.10980% ［+1.00285%, +1.22653%］ |
| PG-19 8K，48 篇 | 509,362 | 8.044460 | 8.162988 | +1.47340% ［+1.37137%, +1.58232%］ |

三项均通过预设的 +2% 区间上界。对 1.703% 的 Q/K 基础档直接配对，PPL 变化依次为 **+1.42492%** ［+1.31710%, +1.53719%］、**+1.10753%** ［+0.99929%, +1.22550%］和 **+1.47566%** ［+1.37301%, +1.58554%］。这三个区间都在零以上，量化了额外减参的语言建模代价。[留出摘要](32b_ffn_transport320_results.json) · [逐文档 NLL](32b_ffn_transport320_holdout_per_document.csv) · [与 1.703% 档直接配对](32b_ffn_transport320_paired_axis_anchor.json)

## 复现

复用原始 32B 评分工作区、原冻结的逐文档 NLL 和 1.703% 档的实体权重。[Q/K 档复跑步骤](32b_gqa_bounded_axes.md)

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
output="$run_dir/ffn_transport320"
base="$run_dir/gqa_bounded_axes/bounded_axes/overlay/overlay.json"
base_result="$project/reports/query_compact/32b_gqa_bounded_axes_results.json"
mkdir -p "$output"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1

.venv/bin/python scripts/olmo32b_ffn_profiles.py \
  --source "$run_dir/source" --base-overlay "$base" --base-result "$base_result" \
  --original-freeze reports/query_compact/32b_freeze_layer_rope.json \
  --mask "$output/mask.safetensors" --output "$output/static.json"

cd "$run_dir/frozen_layer_rope/workspace"
"$project/.venv/bin/python" "$project/scripts/score_olmo32b_ffn.py" \
  --source "$run_dir/source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --output "$output" --profile "$output/static.json" \
  --base-overlay "$base" --base-result "$base_result" --mask "$output/mask.safetensors"
```
