# OLMo 3 32B 4.045168% 的对角分母补偿与追加等参交换

上一档 Q 和 FFN 等参交换只凭权重估计选择 Q 行，在原生 PG-19 开发集上的教师相对 PPL 区间上界为 **+2.03564%**。对同一删行集合，原 Q 分母的最大能量缺口按冻结输入权重矩估计为 **0.49998%**，按各向同性输入估计为 **1.50926%**。本档在原来每层 16 行 Q 分母草图后加一行对角补偿，检验可以在固定物理预算下返还更多 FFN 通道、同时保留新增删除的 Q 投影能量的对角部分。[前一档及同篇结果](32b_q_ffn_exchange.md) · [冻结构造](32b_q_ffn_diagonal_exchange_freeze.json)

设一层相对原 1.703% Q/K 锚点新增删除的原始 Q 权重子矩阵为 $R$。补偿行第 $j$ 项是 $\sqrt{\sum_i R_{ij}^2}$，写入 BF16。原生加载将这一行用于 $\sum_j h_j^2\sum_i R_{ij}^2$，与原 16 行草图的平方和相加。原注入坐标与所有 K 权重逐值沿用。这个构造保存 $R^\top R$ 的对角线至 BF16 量化误差，对角线以外的能量由真实权重的 Gram 残差复核。[构造和实体检查](../../scripts/olmo32b_q_ffn_diagonal_exchange.py)

新增 Q 行按照冻结的分母权重矩份额除以 **1.00%**、V/O 加权直接分数能量份额除以 **0.025%** 后相加排序，对每层分别应用这两个上限。单层和单头最多删 **480**、**16** 个 Q 轴，沿用原 GQA 旋转平面保护。先完整保留前一档的 Q 删行，沿此顺序遍历可取 **18,981** 个相对原 Q/K 锚点的额外 Q 行。扣除 **64** 行新对角补偿，本次所得集合在 16 通道网格上能精确支付 **6,304** 个 FFN 通道，对应 **18,976** 个 Q 行。前一档已经返还 **4,608** 个，因此本档再返还 **1,696** 个。两份 Q 和 FFN 掩码均严格嵌套，3.313229% 旧宽度锚点的 **33,792** 个原删除通道始终保留。

整模参数继续固定为 **30,929,622,016**。构造使用 **0** 个校准词元、**0** 次语言模型前向与反向。权重预算先冻结，开发集只用于同文配对与原门槛判定。两项开发的教师相对 PPL 配对区间上界都不超过 **+2%** 时，继续原三个语言留出和固定通用质量任务。[原 32B 协议](32b_freeze_layer_rope.json)

## 物理预算及分母误差

64 层新增 **64** 个 Q 对角能量行，**64** 份原 Q PCA 草图和 **128** 个 K BF16 张量逐值一致。相比前一档再删 **5,152** 个 Q 行，扣对角行后精确支付 **1,696** 个恢复的 FFN 通道，共 **26,050,560** 个交换参数。按每 16 层，额外返还 FFN 通道为 **480 / 352 / 416 / 448**，合计改变 **189** 个物理 gate、up、down 切片。冻结权重矩下单层 Q 原分母能量估计最大新增移除份额为 **0.99998%**，V/O 加权的相对直接分数能量最大减幅为 **0.02228%**。[冻结整模评分协议](32b_q_ffn_diagonal_exchange_scoring_freeze.json)

补偿后的 BF16 Gram 迹相对误差最大为 **0.01188%**。相对省略新增 Q 行能量，对角补偿后的 Gram 残差 Frobenius 范数仍为原误差的 **98.94%**（64 层中位数）。对角补偿恢复了这些删行的总平方能量，跨坐标项贡献了大部分 Gram 误差。

## 冻结开发集结果

| 开发集 | 新实体相对教师 PPL［配对 95% 区间］ | 相对上一 Q/FFN 等参档 | 相对最初同参条件成组档 |
| --- | ---: | ---: | ---: |
| PG-19，50 篇 | +1.73080% ［+1.46954%, +2.01848%］ | −0.02028% ［−0.05823%, +0.01701%］ | −0.12015% ［−0.17790%, −0.06010%］ |
| C4，128 篇 | +1.22305% ［+1.11399%, +1.33760%］ | −0.01714% ［−0.04105%, +0.00447%］ | −0.12719% ［−0.16527%, −0.09144%］ |

整模严格重载为 **30,929,622,016** 个 BF16 参数。相对上一已交换的 Q/FFN 实体，PG-19 与 C4 的 PPL 点估计都略降，两个配对区间均跨零。相对最初未做容量交换的同参条件成组实体，两域 PPL 均更低。PG-19 的教师相对区间上界仍超过 **+2%** 门槛 **0.01848** 个百分点。C4 通过，实体未进入原语言留出或通用质量评测。该对照评估追加 FFN 返还、Q 排序和分母对角补偿的组合变化。[正式结果与比较](32b_q_ffn_diagonal_exchange_results.json) · [178 篇逐篇 NLL](32b_q_ffn_diagonal_exchange_development_per_document.csv) · [64 层物理与 Gram 核验](32b_q_ffn_diagonal_exchange_layers.csv)

## 复现

构造只读官方权重、原权重矩缓存和前一档物理检查点。评分脚本继续使用原 BF16 双卡原生配置。

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
out="$run_dir/q_ffn_diagonal_exchange"
base="$run_dir/gqa_bounded_axes/bounded_axes/overlay/overlay.json"
base_result="$project/reports/query_compact/32b_gqa_bounded_axes_results.json"
cd "$run_dir/frozen_layer_rope/workspace"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1

"$project/.venv/bin/python" "$project/scripts/olmo32b_q_ffn_diagonal_exchange.py" \
  --source "$run_dir/source" --base-overlay "$base" --base-result "$base_result" \
  --reference "$run_dir/ffn_diagonal/freeze.json" --anchor "$run_dir/ffn_diagonal_controls" \
  --previous "$run_dir/q_ffn_exchange" --moments "$run_dir/gqa_frontier/moments.safetensors" --output "$out"

"$project/.venv/bin/python" "$project/scripts/score_olmo32b_ffn.py" \
  --source "$run_dir/source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --base-overlay "$base" --base-result "$base_result" \
  --output "$out" --profile "$out/profile.json" --mask "$out/mask.safetensors"
```
