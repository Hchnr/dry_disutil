# OLMo 3 32B 固定预算的 Q 分母激活校准

上一轮在 **4.045168%** 参数削减下保持整模删行固定，将原 Q 草图的权重 Gram 残差中位数从 **66.57%** 降到 **44.87%**。PG-19 开发 PPL 相对同掩码学生降低 **0.01400%**，相对教师的区间上界是 **+2.001193%**。这一轮保留同样的压缩实体，检验直接在真实教师激活上匹配被删 Q 行的能量，能否进一步降低语言损失。[上一轮同掩码对照](32b_q_ffn_gram.md)

## 固定构造

设 $u$ 为官方教师某个词元的 Q 投影输入。用原生 BF16 教师前向得到全部 Q 轴的平方能量 $E_{\rm full}$，再从中取原冻结掩码中被省略的轴，求得真实缺失能量 $E_{\rm omit}$。旧草图给出 16 个线性输出 $z$ 和一个对角能量 $e_d$。本轮拟合 $M$ 与 $a$，使 $\left(z^\top M z + a e_d - E_{\rm omit}\right)/E_{\rm full}$ 的均方误差降低。按完整 Q 能量归一化让每个词元的误差对应其 Q 分母上的相对扰动。

每层使用固定岭强度 **0.05**，在旧解 $M=I$、$a=1$ 附近解一次线性回归。岭惩罚系数进一步乘设计矩阵正规方程对角元素的平均值。将 $M$ 的 16 个特征值与 $a$ 限制到 **[0.75, 1.25]**，再把 $M^{1/2}$ 和 $\sqrt{a}$ 分别乘进已有的 BF16 草图尾部。部署仍是 **16** 行线性拟合与 **1** 行对角补偿，原生能量注入位置及增益保持不动。Q/K 的掩码、FFN 通道、各层宽度和总预算沿用上一轮。

输入复用此前按固定哈希冻结的 WikiText-2 训练分区八个片段。六篇合计 **3,072** 词元用于拟合，另外两篇合计 **1,024** 词元只检查误差。两组一起执行一次教师解码器前向，模型构造没有反向传播。诊断记录部署 BF16 草图算出的能量，位置在原生前向把能量平方根写入 BF16 注入坐标之前。教师状态上的误差用于观察拟合效果，原生学生前向负责开发和独立评测。[冻结构造与训练摘要](32b_q_energy_calibration_freeze.json) · [实现](../../scripts/olmo32b_calibrate_q_energy.py)

## 实体与激活误差

已复核 64 层 Q/K 投影索引和 FFN 宽度以及 **384** 个非 Q 替换张量，最终只改了 **64** 个原有 BF16 草图尾部。实体沿用 **110,329** 个被省略的 Q 行。清单 SHA-256 为 `4ca8cba1b37f33cd305b79243d69e491cd5ca0ed158f3c5799e22d0752b16f67`。

在六篇拟合文档上，按词元和层汇总的分母相对能量均方根误差由 **0.14796%** 降到 **0.11980%**。在未用于拟合的两篇同分区文档上，汇总误差由 **0.14846%** 降到 **0.12146%**，下降约 **18.19%**，其中 **57/64** 层误差更低。逐层误差的中位数由 **0.12916%** 降到 **0.11670%**。

## 评分协议

沿用双卡 BF16 原生 RoPE/GQA 与原冻结开发文档。PG-19 与 C4 的教师相对 PPL 配对 95% 区间上界均需不超过 **+2%**，满足条件后执行原三项 **2K/8K** 语言留出、固定 WikiText-2 通用 PPL 与 **5,934** 道英语选择题。主要因果对照是同参数、同掩码的上一轮 Gram 草图。[原始 32B 协议](32b_freeze_layer_rope.json) · [本轮整模评分冻结](32b_q_energy_calibration_scoring_freeze.json)

## 开发集结果

| 开发集 | 相对教师 PPL［配对 95% 区间］ | 相对同掩码 Gram 草图 PPL［配对 95% 区间］ | 门槛 |
| --- | ---: | ---: | --- |
| PG-19，50 篇 | +1.716606% ［+1.457862%，+2.001920%］ | +0.000055% ［−0.013026%，+0.013996%］ | 未通过 |
| C4，128 篇 | +1.216901% ［+1.107871%，+1.331752%］ | +0.000752% ［−0.006868%，+0.008257%］ | 通过 |

整模严格重载为 **30,929,622,016** 个 BF16 参数。相比同掩码 Gram 草图，PG-19 有 **25/50** 篇文档 NLL 更低，C4 有 **63/128** 篇更低。两个 PPL 配对区间都跨零。分母能量在独立的训练分区片段上更接近教师，整体 PPL 的改善在这两项开发集上均未观测到。

PG-19 的教师相对区间上界超出原门槛 **0.0019196** 个百分点，依冻结协议结束在开发阶段。本档未运行原三个独立语言留出或通用质量评测。[正式结果及其他等参比较](32b_q_energy_calibration_results.json) · [178 篇逐篇 NLL](32b_q_energy_calibration_development_per_document.csv) · [64 层激活误差](32b_q_energy_calibration_layers.csv)

## 复现

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
out="$run_dir/q_energy_calibration"
base="$run_dir/gqa_bounded_axes/bounded_axes/overlay/overlay.json"
base_result="$project/reports/query_compact/32b_gqa_bounded_axes_results.json"
cd "$run_dir/frozen_layer_rope/workspace"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1

"$project/.venv/bin/python" "$project/scripts/olmo32b_calibrate_q_energy.py" \
  --source "$run_dir/source" --base-overlay "$base" --base-result "$base_result" \
  --reference "$run_dir/ffn_diagonal/freeze.json" --previous "$run_dir/q_ffn_gram" \
  --output "$out"

"$project/.venv/bin/python" "$project/scripts/score_olmo32b_ffn.py" \
  --source "$run_dir/source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --base-overlay "$base" --base-result "$base_result" \
  --output "$out" --profile "$out/profile.json" --mask "$out/mask.safetensors"
```
