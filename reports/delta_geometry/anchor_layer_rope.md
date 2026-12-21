# 分层 RoPE 下以代码教师为锚的等参数融合

分层 RoPE 的 512 词元正式评测中，代码教师通过 712 道 GSM8K，代码与 IF 的等权均值通过 301 道。两项综合由代码教师的 49.55% 降至均值的 35.19%。本实验缩小相对代码教师的权重改动，验证能否保住数学和代码能力并增加指令跟随。[分层协议复查](layer_rope_formal.md)

设 $B$ 为公共底座、$C$ 为代码教师、$I$ 为 IF 教师，使用冻结的小步系数 $alpha=1/8$。三种候选都在 FP32 计算，转回原 BF16 保存，检查点参数量为 7,298,011,136。构造时只读取权重。

| 候选 | 每个权重矩阵的计算 |
| --- | --- |
| 小步插值 | $C+alpha(I-C)$ |
| 小步 IF 增量 | $C+alpha(I-B)$ |
| 输入方向保护 | 保持 $C$，沿代码增量 $C-B$ 的前 64 个输入方向消除 IF 增量的分量，再对剩余增量恢复原平方范数并乘以 $alpha$ |

输入方向保护用于 32 层各 7 个注意力及 FFN 投影，其他权重沿用小步 IF 增量。在投影中，预先保留的是 $C-B$ 的右奇异方向。这个步骤是单边的权重子空间保护，和 Task Arithmetic、JNSP 的已有思路相邻。本试验同时记录 BF16 实际位移及保护方向上的泄漏，以便查明落盘后的两种小步是否仍满足假设。[Task Arithmetic](https://arxiv.org/abs/2212.04089) · [Joint Null-Space Projection](https://arxiv.org/html/2611.17103v1)

所有候选及 Code、IF、等权均值三个参照，在同一分层 RoPE 下真实生成。开发集为 GSM8K 32 道、MBPP 32 道和 IFEval 直接应答 128 道。推进留出要求同时恢复至少 75% 的 Code 到均值的数学差距、对 Code 至多少答对两道数学题、对 Code 的 MBPP 至少净增一道，以及 IFEval 至少净增八道且配对 95% 区间下端高于零。达到全部条件时只选择一个候选，GSM8K 1,319 道、HumanEval 164 道和 IFEval 留出 413 道仅用于独立确认。[预注册规则](../../configs/ifeval_anchor_layer_rope.json) · [来源和协议摘要](ifeval_anchor_layer_rope_lock.json)

## 权重实测

| 候选 | FP32 相对 Code 的全参数平方位移 | BF16 实际平方位移 | BF16 投影矩阵在受保护方向上的位移能量占比 |
| --- | ---: | ---: | ---: |
| 小步插值 | 0.63554 | 0.22796 | 7.12% |
| 小步 IF 增量 | 0.29057 | 0.07338 | 2.93% |
| 输入方向保护 | 0.29057 | 0.06866 | 1.15% |

输入方向保护在 FP32 达到同预算普通 IF 增量的位移范数，受保护方向上的位移能量占比约 $5.7	imes10^{-12}$。保存为 BF16 后，变更的一部分重新落到受保护方向，实测占比为 1.15%。两种小步 IF 增量的 BF16 全参数平方位移仍相差约 6.4%。这组对照测的是匹配 FP32 步长的投影效果，BF16 落盘的离散误差也进入了最终模型。[224 个矩阵的位移与泄漏](ifeval_anchor_layer_rope_geometry.csv)

## 开发集生成结果

| 模型 | GSM8K / 32 | MBPP / 32 | IFEval 严格 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 13 | 28 | 39.58% |
| IF 教师 | 9 | 15 | 106 | 52.60% |
| Code、IF 等权均值 | 11 | 14 | 96 | 51.04% |
| 小步插值 | 18 | 13 | 28 | 39.58% |
| 小步 IF 增量 | 23 | 13 | 30 | 45.31% |
| 输入方向保护 | 22 | 12 | 28 | 42.71% |

小步 IF 增量在数学上相对 Code 提高 **15.63 个百分点**，配对 95% 区间 [3.13, 28.13]。MBPP 的逐题通过状态相同。IFEval 严格通过从 28 道到 30 道，差值 **+1.56 个百分点** [−1.56, 4.69]。三项均分提高 **5.73 个百分点** [1.82, 10.42]，增加来自这批数学题。小步插值三项点估计和 Code 相同，数学和指令逐题并非全部相同。[配对分任务和综合分](ifeval_anchor_layer_rope_paired.csv)

输入方向保护的数学得分比 Code 高 4 道。带正确答案标记的题目由 9 道变为 7 道，无标记按数字提取答对的由 9 道变为 15 道。普通 IF 增量在这两个口径下分别答对 11 道和 12 道。输入方向保护相对普通 IF 增量的三项等权差值为 **−2.60 个百分点** [−7.81, 2.34]，匹配 FP32 步长的投影没有稳定收益。[数学和代码逐题](ifeval_anchor_layer_rope_coding_per_item.csv)

开发门槛实际为 GSM8K 至少 17 道、MBPP 至少 14 道、IFEval 严格至少 36 道并且对 Code 的配对差值下端高于零。三种候选都达到数学门槛，在代码和指令跟随两项都未达门槛。小步候选在 IFEval 仍有 60/128 道截断，Code 是 64 道，等权均值为 5 道。小步保留了 Code 较长的续写行为，IF 的直接应答行为只转移了很少一部分。[IFEval 模型与长度统计](ifeval_anchor_layer_rope_ifeval.csv) · [IFEval 逐题](ifeval_anchor_layer_rope_ifeval_per_item.csv) · [冻结的开发晋级判定](ifeval_anchor_layer_rope_decision.json)

这次诊断选不出进入确认阶段的候选，三个独立留出集没有用于本轮候选生成或筛选。

另有一轮只改最后一层的输出侧投影，在相同的实际 BF16 位移预算下比较局部插值、代码方向保护和反事实对照。[末层输出侧实验](final_output_layer_rope.md)

## 复现

从独立实验副本运行，先准备公共底座、两位教师、等权均值及分层 RoPE 的源锁。导出器将模型写到本地临时盘，生成轨迹写入 `results/ifeval_fusion/anchor_layer_rope`，报告保留逐题分数、长度和公开题号。

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_anchor_layer_rope freeze
.venv/bin/python -m scripts.ifeval_anchor_layer_rope export --device cuda:5
for model in olmo-code olmo-if code-if-mean code-if-anchor-step code-if-anchor-add code-if-anchor-project; do
  .venv/bin/python -m scripts.ifeval_anchor_layer_rope run "$model" --device cuda:5
done
.venv/bin/python -m scripts.report_ifeval_anchor_layer_rope
~~~
