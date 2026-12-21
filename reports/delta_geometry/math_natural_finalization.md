# 自然数学作答中的收束失分和完整读出交叉检验

后段注意力 V/O 互换未能搬走新区间的作答阶段偏好。两个先前通过数字提取多命中的例子，原 Code 在截断前也曾写对数字。本轮先用封存的自然生成把正文中的正确证据、明确最终答案和原评分分开，再在两位教师的相同自然前缀上交叉接入完整读出，检验输出端是否足以改变进入答案行的行为。[前一轮实体和功能追踪](math_content_circuit.md)

## 口径和候选

正文正确证据要求出现算术等式的右侧参考值且可以精确复算，或者通过 `the answer should be` 等明确结论短语写出参考值。单独出现相同数字不计。最终行另行检查 `Answer:`、`The final answer is` 和盒式答案。规则验证已公开的参考值，仅用于事后描述和选取同前缀重放位置。本轮构造不根据任何题目拟合或选权重。盘点原 32 道数学的 512 档，以及此前固定的 6 道题原样重放的 512 和 2,048 档。三组保持各自的输出摘要和数据口径。[固定模型与来源锁](math_natural_finalization_lock.json)

输出交叉检验让 Code 与 Math 主体分别读取同一个自然前缀，分别接入本身与另一位教师的最终归一化和全量词表读出。未到最终行的阶段，比较 `The final answer is` 与 `Let me double-check` 两个续写在共同词元之后的首差词元对数分差。已经写出正确最终答案的阶段，比较停止词元集合与最强续写词元的对数分差。第一次把单个隐藏向量手动送进词表矩阵时，BF16 输出与完整原生前向在少数项上超过预验容差。实际分相结果改用两遍原生分层 RoPE 前向，通过仅替换两个读出张量并逐位核对 RMSNorm 前隐藏状态来隔离读出效应。[原生交叉读出](../../scripts/math_natural_readout_crossover.py)

唯一实体保留原 Code 的完整主体，复制新版 Math 的最后 RMSNorm 与词表读出。两个 tokenizer 命名不同的 11 个保留或控制词元仍使用 Code 对应行。实体保持 **7,298,011,136** 参数，使用零校准词元，无外部路由。实体跑原始 32 道数学和 32 道 MBPP，沿用 512/384 档及执行器。交叉配对属于同前缀诊断，实际能力以实体自由生成和真实执行判断。[实体和口径配置](../../configs/math_natural_finalization.json) · [开发题协议（公开摘要）](math_code_revision_diagnostic_lock.public.json)

## 封存轨迹中，做到哪一步

| 共同题集和预算 | 模型 | 正文可找出正确证据 | 明确写出正确最终行 | 有正确证据后仍触顶且无明确最终行 | 原评分数字正确 |
| --- | --- | ---: | ---: | ---: | ---: |
| 原 32 题、512 | 原 Code | 24 | 12 | 12 | 18 |
| 原 32 题、512 | 新版 Math | 23 | 16 | 7 | 17 |
| 固定 6 题、512 | 原 Code | 3 | 3 | 0 | 4 |
| 固定 6 题、512 | 新版 Math | 5 | 3 | 2 | 5 |
| 同 6 题、2,048 | 原 Code | 4 | 4 | 0 | 4 |
| 同 6 题、2,048 | 新版 Math | 5 | 5 | 0 | 5 |

32 道中，两位教师都留下可定位证据的有 20 道。Math 首次留下证据的词元位置相对 Code 的中位数早 **44.5 词元**。Code 的 14 道原数字评分失败中有 7 道正文已给过正确证据，Math 的 15 道失败中有 6 道。增加预算后，固定六题上 Math 两道已有正确证据但未写完的轨迹都写出正确最终行。三批的条件与规模保持各自口径。规则为保守的文本判据，统计反映可定位的证据和收束行为。[逐题位置与原终止](math_natural_finalization_trace.json)

## 完整读出实体

| 每项 32 道 | 原 Code | 新版 Math | Math 读出接到 Code 主体 |
| --- | ---: | ---: | ---: |
| 数学原数字提取 | 18 | 17 | 19 |
| 数学非截断数字正确 | 12 | 16 | 13 |
| 数学标准标记正确 | 9 | 0 | 9 |
| 数学触顶 | 20 | 16 | 19 |
| MBPP 执行通过 | 13 | 12 | 13 |

候选的数字口径新增 5 道、丢 4 道，差值 **+3.13 个百分点**，配对 95% 区间 [−15.63, +21.88]。非截断新增 2 道、丢 1 道，配对区间 [−6.25, +15.63]。三个 Math 独有数字提取命中被候选取回，其中 `gsm_diag-4926` 确实正常完成。13 道代码通过集合与原 Code 完全相同。候选数学达到开发门槛，代码仍少 1 道，未晋级正式验证。[实体逐题、结束方式和配对结果](math_natural_finalization_scores.json)

`gsm_diag-4926` 上，候选 410 词元写下盒式 6,000 并自然结束，新版 Math 用 496 词元完成，原 Code 在正文已写过 6,000 但生成到上限仍继续复核。`gsm_diag-80` 上两教师都触顶，候选用 501 词元写出 `Answer: 100`。候选在 `gsm_diag-7447` 丢掉原 Code 已完成的答案。原 Code 和候选的标准标记通过数相同，逐题有三条新增和三条丢失。[逐题轨迹和输出指纹](math_natural_finalization_scores.json)

实体与两位参考沿用同一 Flash 分层 RoPE 评分流程。在预检的第二个词元，实体的原生 SDPA 与 Flash 首选不同，相对 logit 误差为 **0.335%**，处于冻结的 6% 预检接受范围。该项分歧和两个内核的使用位置均保留记录。[候选诊断和摘要](math_natural_finalization_scores.json)

## 同一个自然前缀如何决定继续复核

两教师的真实轨迹提供 **47 个已有正确中间证据**的位置和 **28 个已写正确最终行**的位置。每个位置由两个原模型主体和本身或对方的完整读出交叉重放。读出互换前后的 150 份 RMSNorm 前 BF16 状态逐位相同。[原生前向的所有位置与分差（公开摘要）](math_natural_finalization_readout.public.json)

| 原生主体 | 有正确中间证据时，原读出答案/复核分差 | 换后分差 | 已写正确最终行时，原读出停止分差 | 换后分差 |
| --- | ---: | ---: | ---: | ---: |
| 原 Code | −2.032 | −2.089 | +8.223 | +8.349 |
| 新版 Math | −0.841 | −0.772 | +8.932 | +8.836 |

在正确中间证据阶段，原模型间差 **1.190**，换读出仅使同一主体的均值移动约 **0.058** 或 **0.069**，两组均略向相反方向变化。47 个位置中 Code 主体只有一个换后改变答案/复核分差的正负号，Math 主体零个。已写明确最终行后的四种组合均有 26/28 停止分差为正，换头无正负号变化。自然前缀上的主要分歧出现在进入答案行之前，且跟随主干形成的状态。完整读出实体的小幅增益伴随逐题双向变化，尚未建立收束偏好转移。[逐位置成对明细（公开摘要）](math_natural_finalization_readout.public.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.math_natural_finalization freeze
.venv/bin/python -m scripts.math_natural_finalization trace
.venv/bin/python -m scripts.math_natural_finalization export
.venv/bin/python -m scripts.math_natural_finalization run --device cuda:4
.venv/bin/python -m scripts.math_natural_finalization report
.venv/bin/python -m scripts.math_natural_readout_crossover --device cuda:4
~~~

实体轨迹存于 `results/ifeval_fusion/math_natural_finalization/`，实体存于 `/tmp/dry_disutil_20261218/math_natural_finalization/`。
