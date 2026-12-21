# OLMo 3 32B 的 GQA 有界逐轴裁剪

从已经通过三个独立留出检查的 **1.644%** 增益乘积档追加删除，学生实际减少 **548,925,440** 个参数，占整模 **1.70296%**，三个冻结留出均通过。固定原分母下的直接分数上限为 **log(1.02)/2 = 0.00990131**。在这个上限内，真实检查点可再删除 **2,989 行 Q** 和 **724 行共享 K**，共 **19,010,560** 个参数。如果只允许继续删完整平面，最多再删 **1,254 行**。逐轴方案实际删除 **3,713 行**，每侧每层保留 16 行 RMS 补偿。[原乘积档及留出结果](32b_gqa_frontier.md) · [静态逐层结果](32b_gqa_bounded_axes_static.json) · [评分前冻结协议](32b_gqa_bounded_axes_freeze.json) · [整模评分](32b_gqa_bounded_axes_results.json)

## 直接分数界

每个旋转平面取两轴。先枚举同组共享 K 的四种保留轴集合，再分别对五个 Q 头各枚举四种保留轴集合。Q 与 K 保留状态都继承增益乘积档的删除集合。固定一个 K 选择，各 Q 头选择在界内能删除最多轴的状态。组内删除数是五个 Q 的行数加一次共享 K 的行数。不同组和平面互相独立。在固定证书下，对这些选择逐组取最大值即得到静态整行上限。

直接差值沿用 OLMo 2 的二维正弦和余弦算子界。取原权重绝对增益和其 BF16 转换绝对值中的较大者，再按 Q 的 5,120 维、K 的 1,024 维和 128 维头宽换算。标准滑窗层的旋转幅值为 **1.0**，全局 YaRN 层为 **1.207944**，界按各层幅值的平方换算。已选平面中最大的直接差值界为 **0.00989478**。该结果约束相对于乘积档、原始 RMS 分母与输入给定时的直接注意力变化。模型传播、实体分母近似和 BF16 运算的端到端误差由实测评估。[OLMo 2 的原始逐轴定界](olmo2_bounded_axes/README.md) · [32B 的 GQA 枚举器](../../scripts/olmo32b_gqa_bounded_axes.py)

实体候选有 **31,684,596,736** 个参数，保留原有每个投影的 16 行 PCA 预算。3 个无新增删行的投影逐值重用乘积档的紧凑权重和归一化增益。新增删行的投影用相同种子和秩重建 RMS 草图。Q 侧新增删行能量占比最高的是第 20 层（**0.0690%**），K 侧最高的是首层（**0.9611%**）。滑窗层新增移除 **3,275 行**，全局层新增移除 **438 行**。先按文档配对评估原 PG-19 和 C4 开发集，两者的 PPL 比值 95% 区间上界均不得超过 1.02。通过后再运行原先冻结的 PG-19 2K、C4 2K 和 PG-19 8K，三个留出集各自使用同一门槛。[投影映射](32b_gqa_bounded_axes_mapping.json) · [原生评分脚本](../../scripts/score_olmo32b_gqa_bounded_axes.py)

## 整模开发结果

| 开发集 | 逐轴学生 PPL | 相对教师的 PPL 变化及配对 95% 区间 | 相对 1.644% 档的 PPL 变化及配对 95% 区间 |
| --- | ---: | ---: | ---: |
| PG-19，50 篇 | 8.874156 | +0.00465% ［−0.00907%, +0.01880%］ | +0.00609% ［−0.01023%, +0.02236%］ |
| C4，128 篇 | 9.913078 | −0.00358% ［−0.01217%, +0.00480%］ | −0.00120% ［−0.00947%, +0.00761%］ |

两项开发均通过冻结门槛，两段短前缀的 48 个贪心生成词元与教师逐位一致。[开发评分及准入](32b_gqa_bounded_axes_development.json) · [逐文档 NLL](32b_gqa_bounded_axes_dev_per_document.csv)

## 整模冻结留出

| 留出集 | 目标词元 | 教师 PPL | 逐轴学生 PPL | 相对教师的 PPL 变化及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| PG-19 2K，100 篇 | 198,697 | 9.194505 | 9.195307 | +0.00872% ［−0.00294%, +0.02061%］ |
| C4 第二分片 2K，128 篇 | 224,231 | 9.444381 | 9.444593 | +0.00224% ［−0.00571%, +0.01013%］ |
| PG-19 8K，48 篇 | 509,362 | 8.044460 | 8.044282 | −0.00222% ［−0.00831%, +0.00362%］ |

直接与 1.644% 档配对时，三个留出区间分别为 **［−0.01134%, +0.00860%］**、**［−0.00824%, +0.00638%］** 和 **［−0.00644%, +0.00430%］**。三个区间均覆盖零，支持在这些测试条件下再省 1,901 万个参数。[留出摘要](32b_gqa_bounded_axes_results.json) · [与乘积档直接配对](32b_gqa_bounded_axes_paired_product.json) · [逐文档 NLL](32b_gqa_bounded_axes_holdout_per_document.csv)

## 复现

在仓库根目录运行静态枚举，并复用已完成的 32B 原始冻结评分目录和产品档权重。[32B 乘积档复跑步骤](32b_gqa_frontier.md)

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
output="$run_dir/gqa_bounded_axes"
base="$run_dir/gqa_frontier/product/overlay/overlay.json"
mkdir -p "$output"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
.venv/bin/python scripts/olmo32b_gqa_bounded_axes.py \
  --source "$run_dir/source" --base-overlay "$base" \
  --base-result reports/query_compact/32b_gqa_frontier_results.json \
  --mask "$output/mask.safetensors" --output "$output/static.json"

cd "$run_dir/frozen_layer_rope/workspace"
"$project/.venv/bin/python" "$project/scripts/score_olmo32b_gqa_bounded_axes.py" \
  --source "$run_dir/source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --output "$output" \
  --static "$output/static.json" --base-overlay "$base" --mask "$output/mask.safetensors"
```
