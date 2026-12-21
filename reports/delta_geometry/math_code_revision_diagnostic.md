# Olmo 3.1 Math 与原版 Code 的原始诊断对照

先前六道数学里，新版 Math 在 2,048 词元档独自正确完成一道，六道代码的通过集合相同。这次把两位完整教师放到项目原来固定的 GSM8K 与 MBPP 开发诊断，各 32 道，确认短预算下数学和执行代码能否同时出现可用的独有覆盖。[六题版与权重来源](math_code_revision.md)

## 固定口径

保留原评测的数学提示与 512 词元预算、MBPP 描述及第一个示例断言与 384 词元预算。沿用 BF16、分层 RoPE、贪心生成、批大小 24、缓存长 896 和原结束条件。代码仍以运行全部断言判定。旧 Code 的 64 条轨迹均来自同一未续跑的分层 RoPE 评测，存档的检查点、提示、分词、数据、运行或评分代码以及轨迹 SHA-256 均核对。新版 Math 使用同样的生成入口独立运行。[协议、精确题号和去重锁（公开摘要）](math_code_revision_diagnostic_lock.public.json) · [预锁配置](../../configs/math_code_revision_diagnostic.json)

核对本轮 64 条与上一轮 12 条，共 768 对。Unicode NFKC 和大小写归一化后，精确提示、完整提示嵌入及连续八词共有片段均为零。分任务的原数据行号也零重合。新版的 64 条提示与原共享 tokenizer 输入逐词元相同。

数学分别计带标准标记的正确、原数字提取正确与非截断数字正确。最后一种只接受正常停止的输出，并另行检查新增的实际最终答案。代码的通过集合按执行逐题比较。配对区间按固定题目重抽样 10,000 次。教师互补必须各自贡献至少一道另一位没有完成的对应任务题。本轮使用零校准词元，未改权重。

## 实际生成和执行

| 每项 32 题 | 新版 Math | 原 Code | Math 独有 | Code 独有 | 理想逐题并集 | Math 相对 Code 差值及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K 原数字提取 | 17 | 18 | 5 | 6 | 23 | −3.13 [−21.95, 15.63] 个百分点 |
| GSM8K 非截断数字正确 | 16 | 12 | 5 | 1 | 17 | +12.50 [0.00, 28.13] 个百分点 |
| GSM8K 带标准标记正确 | 0 | 9 | 0 | 9 | 9 | −28.13 [−43.75, −12.50] 个百分点 |
| MBPP 执行通过 | 12 | 13 | 2 | 3 | 15 | −3.13 [−15.63, 9.38] 个百分点 |

GSM8K 触及长度上限的新版 Math、原 Code 分别是 16 和 20 道。新版 Math 独有的五道非截断正确均正常 EOS，用时 **388–497 词元**。四道用 `The final answer is …` 写出正确最终答案，一道用盒式标记。Code 在这五道全部触及长度上限，其中 `gsm_diag-7285` 截断前的原数字提取已正确。Math 在整批上未命中原 `Answer:` 评分标记。Math 在 `gsm_diag-7447` 的途中已出现正确数字，随后继续验算直到截断；Code 用 461 词元给出带标准标记的正确答案。这些逐题差异记录了作答是否及时收束，以及同一评分提取对不同最终答案格式的响应。[双方逐题记录及配对结果](math_code_revision_diagnostic_scores.json)

执行代码上，原 Code 独有的 `mbpp-val-540`、`mbpp-val-550`、`mbpp-val-562` 分别对应计数差、旋转有序数组最大值和子列表最大长度。新版 Math 独有的 `mbpp-val-581` 与 `mbpp-val-524` 分别正确给出表面积公式和最大和递增子序列。五条独有程序均通过真实断言。这组诊断观察到了数学正常完成和代码执行的双向互补。[执行通过逐题](math_code_revision_diagnostic_scores.json)

以数学原数字和代码执行两项等权，两教师理想逐题并集为 **59.38%**，最高单教师原 Code 为 **48.44%**，相差 **10.94 个百分点**。以非截断数学和执行等权，并集为 **50.00%**，最高单教师新版 Math 为 **43.75%**，相差 **6.25 个百分点**。以严格标记数学和执行等权，并集为 **37.50%**，最高单教师原 Code 为 **34.38%**。这是固定开发题上的选答上限，融合后的实体模型需要重新真实生成验证。[逐题并集计算](math_code_revision_diagnostic_scores.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.math_code_revision_diagnostic freeze
.venv/bin/python -m scripts.math_code_revision_diagnostic run --device cuda:5
.venv/bin/python -m scripts.math_code_revision_diagnostic report
~~~

新版完整响应位于 `results/ifeval_fusion/math_code_revision_diagnostic/olmo-math31/diag.jsonl`。原版 Code 缓存位于 `results/ifeval_fusion/anchor_layer_rope/results/generation/olmo-code/diag.jsonl`。
