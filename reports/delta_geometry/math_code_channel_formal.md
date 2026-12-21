# Math 通道候选的正式 GSM8K 与 HumanEval 对照

单一通道候选在固定开发诊断中取得 18/32 数学和 14/32 执行程序，达到原开发门槛。正式测试只评估该既有检查点，比较原 Code 和新版 Math。实体参数数为 **7,298,011,136**，仅改第 24 层 64 个完整 SwiGLU 通道，继承此前的 The/Let 阶段权重。本轮为冻结后的评估，未增加校准或权重选择。[开发逐题证据](math_code_channel_swap.md) · [正式锁定的权重、源文件与题号（公开摘要）](math_code_channel_formal_lock.public.json)

## 正式口径

完整运行原 **1,319 道 GSM8K 与 164 道 HumanEval**，数学和代码分别为 512、384 词元上限。使用原提示、分词器、分层 RoPE、BF16、贪心、批 24、缓存长 896，以及原答案提取和执行器。任务名、题号、词元序列、种子、评分器 SHA-256 均封存。新版 Math 原生分词器与共享分词器在 1,483 条输入上编码逐词元相同。[原分层正式协议](layer_rope_formal.md)

原 Code 的既有分层全量缓存有 1,483 条，不含续跑，任务与评分源码、模型指纹、分词器、提示、种子、批大小和缓存记录逐一核验。其原输出 SHA-256 为 `fc7d2a26f6024ddb97b9ac50494e6c96ab843934e9a813d441bd0ad5074a054d`。候选使用 GPU4、新版 Math 使用 GPU6，独立进行同一协议下的全量原生生成。[冻结配置及缓存指纹](../../configs/math_code_channel_formal.json)

主指标为 GSM8K 原数字提取准确率与 HumanEval 真实执行通过率的等权平均。95% 区间对各任务原题做 10,000 次独立同题配对重抽样。每一次复制都先对两个任务等权平均，再取该复制中最高的完整教师综合得分，与候选相减。数学明确正确最终行、原固定答案标记、未因长度截断的正确数字及两任务正常停止率按预锁作补充。最终行保守接受 `Answer:`、`The final answer is` 或盒式答案等匹配正确数值的形式。[正式聚合和补充口径源码](../../scripts/report_math_code_channel_formal.py)

## 正式结果

| 指标 | 原 Code | 新版 Math | 完整通道候选 |
| --- | ---: | ---: | ---: |
| GSM8K 原数字正确 / 1,319 | 712 | 695 | 671 |
| HumanEval 执行通过 / 164 | 74 | 67 | 74 |
| 两任务等权综合 | 49.55% | 46.77% | 48.00% |
| GSM8K 非截断数字正确 | 471 | 529 | 449 |
| GSM8K 明确正确最终行 | 474 | 532 | 453 |
| GSM8K 原标准标记正确 | 274 | 0 | 254 |
| GSM8K 正常停止 | 475 | 533 | 452 |
| HumanEval 正常停止 | 157 | 160 | 155 |

候选相对最佳完整教师的综合差值为 **−1.55 个百分点**，每次重采样先取最佳教师的配对 95% 区间为 **[−2.58, −0.61]**。相对原 Code，GSM8K 多答对 67 道、少答对 108 道，净差 **−3.11 个百分点** [−5.08, −1.21]。HumanEval 的 74 道通过集与原 Code 逐题完全一致。原 Math 相对原 Code 独有通过的 4 道 HumanEval 均没有迁移。开发集新增一道执行题的效果未在正式执行代码集延续。[原始指标、配对区间和教师逐题交集](math_code_channel_formal_scores.json)

非截断数学正确相对 Code 少 **22 道**，差值 **−1.67 个百分点** [−3.11, −0.23]。明确正确最终行少 **21 道**，差值 **−1.59 个百分点** [−3.03, −0.15]。在两位完整教师均答对的 507 道数学中，候选保有 459 道。Code 独有的 205 道保有 145 道，Math 独有的 188 道取回 31 道，两位教师都答错的题中答对 36 道。候选的 67 道数学独有正确与 108 道原 Code 失分同时存在，综合结果未达到更强单模型的目标。[分组和补充配对结果](math_code_channel_formal_scores.json)

两条新轨迹均完整生成、无续跑，正式预检的提示和增量步首选词元均与分层 SDPA 一致。候选原始轨迹 SHA-256 为 `4051a1ee3fcad77836615e268a5f4b5410358c693f84125ea696dc09db9432d0`，新版 Math 为 `2ade357f5f142fbae8c61abf7cbaebdf188783fc18bcc006f7c00b13d9244274`。正式归档包含三个模型各 1,483 条逐题结果。[正式评分及生成回执](math_code_channel_formal_scores.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.math_code_channel_formal freeze
.venv/bin/python -m scripts.math_code_channel_formal run math31-code-gated-channels --device cuda:4
.venv/bin/python -m scripts.math_code_channel_formal run olmo-math31 --device cuda:6
.venv/bin/python -m scripts.report_math_code_channel_formal
~~~

原逐题轨迹和完成校验位于 `results/ifeval_fusion/math_code_channel_formal/results/generation/`。原 Code 文件通过校验后链接到分层正式归档。
