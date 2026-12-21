# OLMo 3 32B 4.045168% 的纯局部风险压力档

在同一官方 BF16 实体和 **1.703%** Q/K 锚点上，只用对角前传和局部 FFN 输出扰动做一次超 4% 压力测试。沿用每层 16 个通道为一档的整数预算分配。全网平均每层删 **768** 个，单层上限 **1,536**。目标参数量为 **30,929,622,016**，比教师少 **1,303,900,160** 个，比 3.313229% 少 **235,929,600** 个。构造使用零校准词元、零次语言模型前向和反向。两个开发集继续使用相对教师 PPL 配对区间上界 **+2%** 的原门槛。[冻结设计](32b_ffn_diagonal_pressure_freeze.json) · [权重构造](../../scripts/olmo32b_ffn_diagonal_pressure.py) · [3.313229% 对照](32b_ffn_diagonal_controls.md)

## 新增的通道分布

实际得到的压力掩码严格包含 3.313229% 纯局部新宽度档的全部 **33,792** 个删除通道，额外删除 **15,360** 个，恢复通道数为零。按深度每 16 层统计，新增删除依次为 **480 / 1,616 / 6,848 / 6,416**，共 **86.35%** 落在后半网络。第 **36–54** 层均在原本已删 **1,056** 的基础上再删 **480** 个。第 **1、63、64** 层也达到新的单层 1,536 通道上限。

将同预算语言留出表现最好的旧宽度双目标实体作为参考，压力档恢复了原被删的 **10,672** 个前半网络通道，又删了 **26,032** 个不同通道。相对该参考，净预算增加最大的三层是第 **45、42、44** 层，分别多删 **1,312、1,264、1,168** 个。比较纯局部新宽度档可观察嵌套加删的影响，比较旧宽度双目标档同时包含层间预算调整。

## 冻结开发集结果

| 开发集 | 相对教师的 PPL 变化［配对 95% 区间］ | 相对 3.313229% 旧宽度双目标 | 相对 3.313229% 纯局部新宽度 |
| --- | ---: | ---: | ---: |
| PG-19，50 篇 | +2.01084% ［+1.69427%, +2.37170%］ | +0.60038% ［+0.41254%, +0.79828%］ | +0.50608% ［+0.38776%, +0.63014%］ |
| C4，128 篇 | +1.51422% ［+1.37014%, +1.66620%］ | +0.54025% ［+0.44660%, +0.63948%］ | +0.39428% ［+0.34525%, +0.44567%］ |

实际严格重载 **30,929,622,016** 个 BF16 参数。逐值核对了全部 **256** 个 Q/K 张量，校验了 **132** 个物理压窄的 FFN 张量。PG-19 的相对教师区间上界超出门槛，C4 通过，整个压力档未获留出准入。相对掩码完全嵌套的纯局部 3.313229% 档，压力档在 **46/50** 篇 PG-19 和 **122/128** 篇 C4 上的 NLL 上升。额外删减的退化在两域的大多数文档上出现。层宽表记录每层承担的预算，模型质量的直接配对以整份嵌套掩码为单位。[正式结果和比较](32b_ffn_diagonal_pressure_results.json) · [178 篇逐篇 NLL](32b_ffn_diagonal_pressure_development_per_document.csv) · [64 层实体宽度](32b_ffn_diagonal_pressure_widths.csv) · [冻结评分协议](32b_ffn_diagonal_pressure_scoring_freeze.json)

后续在相同预算保护已验证的旧宽度 3.313229% 掩码，并按层归一新增风险，使 PG-19 和 C4 开发 PPL 分别下降 **0.15389%** 和 **0.15561%**。PG-19 相对教师的区间上界为 **+2.16327%**，仍超出原门槛。[4.045168% 等预算修复](32b_ffn_balanced_pressure.md)

## 复现

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
output="$run_dir/ffn_diagonal_pressure"
base="$run_dir/gqa_bounded_axes/bounded_axes/overlay/overlay.json"
base_result="$project/reports/query_compact/32b_gqa_bounded_axes_results.json"
cd "$run_dir/frozen_layer_rope/workspace"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1

"$project/.venv/bin/python" "$project/scripts/olmo32b_ffn_diagonal_pressure.py" \
  --source "$run_dir/source" --base-overlay "$base" --base-result "$base_result" \
  --reference "$run_dir/ffn_diagonal/freeze.json" --output "$output"

"$project/.venv/bin/python" "$project/scripts/score_olmo32b_ffn.py" \
  --source "$run_dir/source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --base-overlay "$base" --base-result "$base_result" \
  --output "$output" --profile "$output/profile.json" --mask "$output/mask.safetensors"
```
