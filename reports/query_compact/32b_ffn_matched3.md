# OLMo 3 32B 的近等参 Q/K 与 FFN 对照

零校准 Q/K 加 FFN 学生在 **2.999868%** 的实际减参率下通过全部三项留出，PPL 相对教师的配对 95% 区间上界最高为 **+1.81779%**。原来的纯 Q/K 权重矩档有 **31,266,518,016** 个实体参数。以它决定预算，在已验证的 **1.703%** 有界 Q/K 档上保留所有 Q/K 张量，用 FFN 完成余下的压缩。FFN 每个实际删去的中间通道同时省三个投影中的 **15,360** 个参数。最近的 16 通道分配格共删 **27,216** 个 FFN 通道，严格重载后有 **31,266,558,976** 个参数，比纯 Q/K 档多 **40,960** 个，差值占原模型的 **0.000127%**。256 个 Q/K BF16 落盘张量逐值等于基础档，162 个变宽 FFN 张量逐个通过形状核对。[纯 Q/K 3% 原始结果](32b_gqa_frontier.md) · [1.703% 有界基础档](32b_gqa_bounded_axes.md) · [物理张量审计](32b_ffn_matched3_overlay_audit.json) · [正式留出结果](32b_ffn_matched3_results.json)

候选沿用已通过独立复评的 **2.679%** 档方法。先按各通道的 SwiGLU 二阶矩与局部输出影响排序，再用包含交叉项的跨层传播权重代价，在 16 通道格上做整数动态分配。每层最多移除 848 个通道，54 层宽度变化，实体宽度为 26,800 至 27,648。构造使用 **0 个校准词元、0 次模型前向、0 步训练**。原生装载保持 BF16 权重、FP32 RoPE 频率，滑窗层与全局层使用各自的原生旋转规则。[零文本 FFN 权重传播](32b_ffn_transport320.md) · [固定逐层宽度](32b_ffn_matched3_static.json) · [匹配预算及评分脚本](../../scripts/olmo32b_ffn_matched3.py)

纯 Q/K 3% 档已经用相同教师逐文档结果、分片和原生分层 RoPE 评测，原两项开发记录和候选权重哈希在新评分前锁定。新学生在相同的 PG-19、C4 开发文档上与该实体直接配对。相对教师的两个开发 PPL 比值配对 95% 区间上界均需不超过 **1.02**，才进入原定 PG-19 2K、C4 2K 和 PG-19 8K 三项留出。纯 Q/K 档沿用原先的开发不通过结论。[本轮冻结协议](32b_ffn_matched3_freeze.json) · [原始对照逐文档 NLL](32b_gqa_frontier_dev_per_document.csv)

## 近等参整模开发对照

| 开发集 | 教师 PPL | 纯 Q/K 3% PPL | FFN 近 3% PPL | FFN 相对纯 Q/K 的 PPL 变化及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| PG-19，50 篇 | 8.873743 | 11.724709 | 9.032306 | −22.9635% ［−26.3958%, −20.1208%］ |
| C4，128 篇 | 9.913434 | 11.707373 | 10.044520 | −14.2035% ［−15.3607%, −13.0688%］ |

相对教师，FFN 学生的开发 PPL 增幅分别为 **+1.78688%** 和 **+1.32231%**，配对 95% 区间上界分别为 **+1.99689%** 和 **+1.46934%**，均通过预先冻结的门槛。两段贪心生成分别在第 **17** 和第 **3** 个生成词元与教师出现差异。[开发评分及准入](32b_ffn_matched3_development.json) · [逐文档配对 NLL](32b_ffn_matched3_dev_per_document.csv) · [贪心词元](32b_ffn_matched3_generation.json)

## 冻结独立留出

| 留出集 | 目标词元 | 教师 PPL | FFN 近 3% PPL | 相对教师的 PPL 变化及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| PG-19 2K，100 篇 | 198,697 | 9.194505 | 9.347418 | +1.66309% ［+1.54847%, +1.78586%］ |
| C4 第二分片 2K，128 篇 | 224,231 | 9.444381 | 9.566833 | +1.29656% ［+1.17934%, +1.42378%］ |
| PG-19 8K，48 篇 | 509,362 | 8.044460 | 8.181154 | +1.69923% ［+1.58494%, +1.81779%］ |

三个固定留出均通过，较已通过同一组留出的 **2.679%** 档再省 **103,464,960** 个参数。与该档直接配对的三项 PPL 增幅依次为 **+0.22608%**、**+0.18471%** 和 **+0.22255%**。三个配对区间下界均高于零，可量化增加这段减参预算的质量成本。纯 Q/K 档的直接对照限于原开发集。[冻结留出结果](32b_ffn_matched3_results.json) · [逐文档 NLL](32b_ffn_matched3_holdout_per_document.csv) · [与 2.679% 档直接配对](32b_ffn_matched3_paired_2679.json)

## 复现

原始权重、开发结果和参考教师留出记录沿用 32B 原先冻结的工作区。掩码和候选权重的输出目录独立于两种参照。[32B 原生复跑基础](32b.md)

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
output="$run_dir/ffn_matched3"
script="$project/scripts/olmo32b_ffn_matched3.py"
args=(--source "$run_dir/source"
      --base-overlay "$run_dir/gqa_bounded_axes/bounded_axes/overlay/overlay.json"
      --base-result "$project/reports/query_compact/32b_gqa_bounded_axes_results.json"
      --pure-output "$run_dir/gqa_frontier"
      --pure-result "$project/reports/query_compact/32b_gqa_frontier_results.json"
      --original-freeze "$project/reports/query_compact/32b_freeze_layer_rope.json"
      --development "$run_dir/frozen_layer_rope"
      --holdout "$run_dir/holdout_layer_rope"
      --output "$output")
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
"$project/.venv/bin/python" "$script" "${args[@]}" --mode profile
cd "$run_dir/frozen_layer_rope/workspace"
"$project/.venv/bin/python" "$script" "${args[@]}" --mode freeze
"$project/.venv/bin/python" "$script" "${args[@]}" --mode score
```

