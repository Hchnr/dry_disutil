# 只改一个既有终止读出行的阶段配对

定向 Math/Code 融合在原全量上比 Math3.1 多 78 道非截断数字正确，仍有许多已写出数值后触顶的轨迹。此前末层 FFN 的作答入口与停止映射同时改变了常规内容分布，也曾试过整个读出的互换。本实验保持定向实体整个主干、数字和正文词元读出，以现有的 \`<|endoftext|>\` 一行影响终止。另一枚合法 EOS \`<|im_end|>\` 保持原权重。数值答案只用于审计构造轨迹上的事件和评分，权重拟合不预测或替换任一答案数字。[定向融合的正式结果](math_delta_path.md) · [既有自然阶段映射](math_rollout_transfer.md)

## 冻结、保护和同剂量对照

20 道新编算术在原定向实体上自由生成，只在这些训练轨迹找相同正确数值的两个原生边界。前一位置是可复算等式，后一位置是明确陈述正确结论的结束位置，两者分别按原生实际输出词元重放。若有多个事件，按固定的检测规则选一对。优先纳入后来结论之后仍自然续写至少四个词元且短的路径。候选在后者提高 EOS，相同剂量的阶段对照在较早的等式之后提高 EOS。

保护样本是相同算术轨迹的较早状态、部分原自然终止状态，以及五条已执行通过的独立程序参考中的多个状态。用这组状态的右奇异向量，从目标隐状态投影掉受保护的主空间。对剩余方向求最小范数岭解，目标是使可编辑 EOS 越过当前最佳词元 0.8 logit。目标提高最大 14 logits，物理更新范数上限为原 EOS 行范数的 70%。对照逐 BF16 位匹配更新平方量级，两臂保持 **7,298,011,136** 参数，仅改一行输出权重。

开发与独立各 12 道算术和 6 道提供函数签名的程序，均为新编题。生成沿用原分层 RoPE、同一固定提示和 512/384 词元上限。候选需在两组都提高定向锚的非截断数学，同时保住原数字和原 Code/定向锚中的较好执行数，才适用原资格检查。[新增题面与阈值](../../configs/math_directional_terminal.json) · [冻结输入与来源（公开摘要）](math_directional_terminal_lock.public.json) · [实体脚本](../../scripts/math_directional_terminal.py)

额外对原正式 GSM8K、HumanEval、早期诊断，以及定向融合和前两条融合路径的旧题面做了离线查重。发现、保护、开发、独立分别比较 35,940、8,985、32,346、32,346 对，规范化整题、题面嵌入和连续八词重合均为零。源定向头的大张量在写回前显式克隆，以保持既有实体文件独立。该实现变动在发现轨迹生成之前已记录。[预发现实现锁（公开摘要）](math_directional_terminal_pre_discovery_lock.public.json) · [实际构造锁（公开摘要）](math_directional_terminal_lock.public.json)

## 物理写回的局部作用

20 道发现题有 16 道原数字正确。选出十对实际边界，其中七道在正确结论后仍继续自然生成，三道在明确正确最终行后停止。发现提示为 1,819 模型输入词元，完整输出共 9,098 词元。闭式拟合前向回放另有 **5,689** 模型输入词元。保护空间有 29 个程序位置、99 个算术位置，秩 128。数学标签只用来核对发现轨迹中的既有正确数和结论，两个更新实体均保留原来所有数字读出。

| 实际 EOS 写回 | 结论对齐 | 较早等式对照 |
| --- | ---: | ---: |
| BF16 更新平方和 | 0.19669516 | 0.19669566 |
| 改变坐标 | 4,083 | 4,071 |
| 已见程序保护位置的最大 EOS 偏差 | 0.00905 | 0.00780 |
| 已见算术保护位置的最大 EOS 偏差 | 0.01670 | 0.00787 |
| 在原本继续的七个明确结论位置翻成 EOS | 2 | 0 |
| 在十个较早等式位置翻成 EOS | 0 | 0 |

表中余量用实际 BF16 权重差与同前缀隐藏状态重新计算。较早等式对照在它的目标位置提高 EOS，最接近首选的位置仍差 2.16 logits。两个局部剂量极接近。实体自由运行用于检查终止是否在新题真正发生，以及任何新增终止的数值与代码能否继续通过。[十对状态、BF16 实际余量和保护记录（公开摘要）](math_directional_terminal_fit.public.json)

独立核验两份新实体的 355 张原权重。未改的分片文件哈希相同，改动分片中的其它张量与源逐位相同，只有 `lm_head.weight[100257]` 一行存在差异。原定向实体指纹仍为 `b9c67cc49ac64a2fa4d6f455d12efae05f46729eec40e9f08aec257a02399851`。

## 小组自由生成证实两次更早正确结束

| 每组 12 道数学、6 道已给签名程序 | 原定向 | 原 Code | 晚结论 EOS | 早等式 EOS |
| --- | ---: | ---: | ---: | ---: |
| 开发数学原数字正确 | 7 | 9 | 7 | 7 |
| 开发数学非截断正确 | 7 | 7 | 7 | 7 |
| 开发曾写显式正确最终行 | 8 | 7 | 6 | 8 |
| 开发代码执行通过 | 5 | 5 | 5 | 5 |
| 独立数学原数字正确 | 9 | 7 | 9 | 9 |
| 独立数学非截断正确 | 5 | 4 | 7 | 5 |
| 独立曾写显式正确最终行 | 5 | 4 | 4 | 5 |
| 独立代码执行通过 | 5 | 4 | 5 | 5 |

独立晚结论臂比定向锚和早等式对照均多两次非截断正确，配对差 **+16.67 个百分点 [0.00, +41.67]**。新增两题在 484 与 498 词元，以实际 EOS 结束在原自然轨迹的 `So the answer should be 179` 与 `So the answer should be 129` 之后，原轨迹均跑满 512。这两题均有可验算等式，新增结束保留了正确值以及自然语言结论。按更严的显式最终行识别规则，开发和独立分别少两道和一道。提早结束在这里增加正常结束，并可能截去后续格式化答案行。[逐题、配对区间、EOS 时刻](math_directional_terminal_scores.json)

晚结论臂相对定向锚的六处改变全是原生成词元的严格前缀。开发两条原本正确完成的算术分别缩短 63 和 11 词元，另一道已通过执行的程序缩短 8 词元后仍通过。两份候选在每组都保住原定向逐题相同的五道程序。早等式对照的 36 道程序和算术均与原定向生成的词元及停止方式完全相同。旧资格检查同时要求两组的非截断正确增加并保住算术原数字，两项在开发上未同时达到。[保持原题目的逐题比较](math_directional_terminal_scores.json)

## 固定 88 道的事后诊断

小组的真实终止变化发生在晚结论臂，代码集合保住，因而用更早封存的 64 道 ASDiv/SVAMP 算术与 24 道 MBPP 诊断是否外推。三份评估权重、已存定向锚票据、原生成器、原版本提示和执行器全部锁定。同一张 GPU4 重跑原定向锚和两个单行预设实体。新轮构造题和小组测试都与该批题做规范化整题、整段嵌入及连续八词的互斥核对，诊断所得保留为独立观察。[单行实体的外部诊断锁（公开摘要）](math_directional_terminal_external_lock.public.json) · [预先存在的题集（公开摘要）](math_delta_path_lock.public.json)

| 64 数学 + 24 MBPP | 定向重跑 | 晚结论 EOS | 早等式 EOS |
| --- | ---: | ---: | ---: |
| 数学原数字正确 | 51 | 52 | 51 |
| 数学非截断正确 | 47 | 48 | 47 |
| 数学曾写显式正确最终行 | 48 | 29 | 48 |
| 数学生成词元总量 | 24,454 | 23,729 | 24,454 |
| MBPP 执行通过 | 7 | 7 | 7 |

定向在同卡重跑的 **88 道**词元、结束方式和正确性与既有缓存逐题相同。早等式对照也与该组完全相同。晚结论臂只改变 19 道数学的停止，每道都是原定向轨迹的严格前缀，生成的数学词元少 **2.96%**。原数字和非截断正确均只多 **1/64**，差值 **+1.56 个百分点，95% 配对区间 [0.00, +4.69]**。唯一新增题 `chal-952` 在 310 词元的 `So the answer is 16` 后自然 EOS。原轨迹在此后还写过明确的盒式答案，再继续至 512 上限。两种单行编辑的 24 道代码输出和终止均与定向逐词元一致。[同卡三臂的精确变化与配对](math_directional_terminal_external_scores.json)

晚结论 EOS 多结束一次正确答案，同时提前截去 **19 道明确正确的最终行**。这个结果区分了提前停在正确数值后、按稳定格式写完答案和实质提高算术能力三个现象。直接在正确的暂定结论处提高 EOS 可以实现第一种行为，代价是第二种行为大幅减少。

## 严格显式答案边界的同剂量修复

回到原发现 20 道，用更严的 `explicit_final` 事件作为唯一正状态。原轨迹中 13 道出现正确显式最终行，这 13 道的第一次严格式边界都已经恰逢原自然 EOS 之前的最后一个发出词元。其余题没有可用的严格式正状态。因而这些样本可以验证严格阶段的几何选择，未直接给出“严格式写完后仍继续”的正例。

修复仍只改同一 EOS 行。明确正确最终行提供固定两 logits 的目标方向，保护同轨迹中早于最终行的可验算等式和泛结论，并保护可用的无严格式轨迹中的泛结论及五条原代码参考。实际 BF16 位移与宽结论臂匹配。原宽结论与原定向作为两个固定对照，另外新编 24 道数学和 8 道已给签名程序一次性确认。原发现、筛选、两套小组和全部已看 88 题均不进入该新确认集。[严格构造与全新确认锁（公开摘要）](math_directional_strict_terminal_lock.public.json) · [实体入口](../../scripts/math_directional_strict_terminal.py)

实际取十个严格式终点，并加入其前序数学状态、七条未出现严格式的数学轨迹及代码前缀作为保护。保护空间秩 198，写回后的最大保护位置 EOS 偏差为 0.0120。严格实体的真实平方位移是宽结论臂的 **99.985%**。为匹配该剂量，十个正位置的实际 EOS 提升平均 18.01 logits。它们原本已经自然停止，这个提升只证明写回了目标方向。严格修复额外前向重放共 **13,813** 模型词元，包含严格位置与保护位置对同一轨迹的重复回放，没有增加发现题。[严格实体的实际剂量与终点（公开摘要）](math_directional_strict_terminal_fit.public.json)

| 全新 24 数学 + 8 个带签名程序 | 原定向 | 宽结论 EOS | 严格显式 EOS |
| --- | ---: | ---: | ---: |
| 数学原数字正确 | 14 | 15 | 14 |
| 数学非截断正确 | 8 | 12 | 8 |
| 数学曾写显式正确最终行 | 8 | 6 | 8 |
| 数学生成词元 | 11,641 | 11,335 | 11,636 |
| 程序执行通过 | 5 | 5 | 5 |

严格实体和原定向逐题保住相同的正确、完成和清晰格式集合。相对原定向，严格臂只有五道已经正确完成的算术各少一个词元，另两道已通过的程序少 5 和 18 词元。三个实体所通过的五道程序一致。宽结论比严格多四道非截断正确，差 **+16.67 个百分点 [4.17, 33.33]**。严格比宽结论多两道曾写显式正确最终行，差 **+8.33 个百分点 [0.00, 20.83]**。严格约束恢复了书写格式，但这批独立题中没有增加自然完成。[严格确认逐题、区间与代码通过集合](math_directional_strict_terminal_scores.json)

确认题 `granite-hall` 的答案依赖其余长椅起初也坐满。这一题意问题在确认输出产生前已标记。三个模型都原数字正确且触顶，剔除后严格臂仍与原定向逐题同分，宽结论的非截断仍多四道、显式正确行仍少两道。[原冻结题面](../../configs/math_directional_strict_terminal.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.math_directional_terminal freeze
.venv/bin/python -m scripts.math_directional_terminal discover --device cuda:4
.venv/bin/python -m scripts.math_directional_terminal construct --device cuda:4
for name in directional olmo-code directional-terminal-eos directional-equation-eos; do
  .venv/bin/python -m scripts.math_directional_terminal evaluate "$name" --device cuda:4
done
.venv/bin/python -m scripts.math_directional_terminal report
.venv/bin/python -m scripts.eval_math_directional_terminal_holdout freeze
for name in directional-terminal-eos directional-equation-eos directional; do
  .venv/bin/python -m scripts.eval_math_directional_terminal_holdout run "$name" --device cuda:4
done
.venv/bin/python -m scripts.eval_math_directional_terminal_holdout report
.venv/bin/python -m scripts.math_directional_strict_terminal freeze
.venv/bin/python -m scripts.math_directional_strict_terminal construct --device cuda:4
for name in directional-explicit-eos directional-terminal-eos directional; do
  .venv/bin/python -m scripts.math_directional_strict_terminal run "$name" --device cuda:4
done
.venv/bin/python -m scripts.math_directional_strict_terminal report
~~~

发现、小组、事后 88 和严格确认分别保存 20、144、264 和 96 条真实生成。结果和实体分片指纹存于 `results/ifeval_fusion/math_directional_terminal/`、`results/ifeval_fusion/math_directional_strict_terminal/` 及对应的 `/tmp/dry_disutil_20261218/` 实体目录。
