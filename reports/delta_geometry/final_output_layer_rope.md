# 只移植最后一层输出侧权重

上一轮在正确的分层 RoPE 下测试了全模型小步权重改动。三个候选都恢复了代码教师的诊断数学正确数，代码或指令跟随均未达到事先冻结的晋级门槛。本轮复用同一分层 RoPE 和全部已封存参照，只考查最后一层的局部改动在相同预算下能否转移 IF 教师能力。[全模型小步试验](anchor_layer_rope.md)

固定只改最后一个 Transformer 块的注意力输出投影和 MLP 下投影。两个矩阵共 61,865,984 个参数，占原模型约 0.85%。代码教师、IF 教师、公共底座分别记为 $C$、$I$、$B$，移植方向的全矩阵差值为 $D=I-C$。令 $P_C$ 为 $C-B$ 的前 64 个左奇异方向的正交投影，$P_I$ 为 $(mathrm{Id}-P_C)D$ 的前 64 个左奇异方向在其正交补中的投影。

| 候选 | 相对代码权重的改动方向 |
| --- | --- |
| 局部插值 | $D$ |
| 输出方向保护 | $P_I(mathrm{Id}-P_C)D$ |
| 反事实对照 | $P_C D$ |

反事实把同样的位移放进本应保护的代码方向。每张矩阵的预算取三种方向在各自步长上限下可达 BF16 平方位移的最小值，步长上限为朴素插值 0.5、另两种 1.0。按落盘后相对 $C$ 的平方位移二分匹配。若离散跳变跨过目标，在两侧 BF16 表示之间用固定种子的坐标顺序补齐预算。候选导出时要求每张矩阵的实际位移与预算相差小于 0.05%。其他权重直接保留代码教师张量。这是同源输出方向的有约束投影，和基于任务增量零空间的方法相邻。[Joint Null-Space Projection](https://arxiv.org/html/2611.17103v1) · [预冻结配置](../../configs/ifeval_output_layer_rope.json) · [锁定参照输出](ifeval_output_layer_rope_lock.json)

只在已经用于开发的 32 道 GSM8K、32 道 MBPP、128 道 IFEval 上检验。沿用上一轮的准入规则，为数学至少 17 道、MBPP 至少 14 道、IFEval 严格至少 36 道且对 Code 的配对差值 95% 区间下端高于零。合格之后才生成独立留出。[上一轮开发判定](ifeval_anchor_layer_rope_decision.json)

## 实际权重预算

| 候选 | 注意力输出投影的 BF16 平方位移 | MLP 下投影的 BF16 平方位移 | 注意力保护方向的位移占比 | MLP 保护方向的位移占比 |
| --- | ---: | ---: | ---: | ---: |
| 局部插值 | 0.0153549404 | 0.0284543243 | 27.99% | 16.00% |
| 输出方向保护 | 0.0153549439 | 0.0284543240 | 0.59% | 0.74% |
| 反事实对照 | 0.0153549443 | 0.0284543246 | 64.81% | 56.73% |

三个候选的两张矩阵均达到冻结的 BF16 能量预算。单张矩阵的最大绝对误差约 $3.52	imes 10^{-9}$。BF16 实际改动的坐标数约为 1,773 万至 1,783 万。输出方向保护截去大部分受保护方向上的变更，反事实有超过一半的位移集中在这些方向。三种模型仍各有 7,298,011,136 个参数。除两份链接分片外，改写分片的 105 个张量也已逐个按字节对照，只有指定的两张投影改变。[权重预算、逐矩阵改动及分量](ifeval_output_layer_rope_geometry.csv) · [张量审计](ifeval_output_layer_rope_tensor_audit.json)

## 开发集生成结果

| 模型 | GSM8K / 32 | MBPP / 32 | IFEval 严格 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 13 | 28 | 39.58% |
| IF 教师 | 9 | 15 | 106 | 52.60% |
| Code、IF 等权均值 | 11 | 14 | 96 | 51.04% |
| 局部插值 | 16 | 14 | 28 | 38.54% |
| 输出方向保护 | 22 | 13 | 28 | 43.75% |
| 反事实对照 | 17 | 12 | 31 | 38.28% |

在相同 BF16 位移预算下，输出方向保护相对局部插值的数学分提高 **18.75 个百分点**，95% 配对区间 [3.13, 34.38]。两组带显式正确答案标记的题目都为 7 道，净增的 6 道来自无标记时的数字提取。相对反事实，保护方案的数学差值为 +15.63 个百分点 [−3.13, 34.38]，三项等权差值为 +5.47 个百分点 [−0.78, 11.98]。[配对区间](ifeval_output_layer_rope_paired.csv) · [数学和代码逐题](ifeval_output_layer_rope_coding_per_item.csv)

反事实的 IFEval 严格通过数增加到 31 道，比 Code 教师高 +2.34 个百分点 [−1.56, 6.25]，仍低于准入的 36 道。保护方案的 MBPP 和 IFEval 正确数与 Code 教师相同。三个候选均未同时达到冻结的开发门槛，留出没有用于本轮候选生成或筛选。[IFEval 逐题](ifeval_output_layer_rope_ifeval_per_item.csv) · [冻结的判定](ifeval_output_layer_rope_decision.json)

## 复现

保留上一轮的分层 RoPE 诊断结果与锁，在独立实验副本运行。改动的原分片按 BF16 重新保存，其他分片链接到代码教师原件。

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_output_layer_rope freeze
.venv/bin/python -m scripts.ifeval_output_layer_rope export --device cuda:5
for model in code-if-final-blend code-if-final-private code-if-final-counter; do
  .venv/bin/python -m scripts.ifeval_output_layer_rope run "$model" --device cuda:5
done
.venv/bin/python -m scripts.report_ifeval_output_layer_rope
~~~
