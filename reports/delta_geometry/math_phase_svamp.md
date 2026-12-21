# 固定 The/Let 候选在 SVAMP 的自然生成复核

The/Let 候选在原 32 道诊断数学题上，比原 Code 多完成三道正确回答，程序通过集合相同。本轮固定同一份 BF16 权重，用独立公开的 SVAMP 算术题复核完整作答、数字提取和结束比例。[原始实体评测](math_phase_the_let.md)

## 题目与口径

使用作者仓库 `78e727689e1c1bebfc4be39c446898e8e10b0518` 的 `SVAMP.json`，原文件 1,000 条、SHA-256 `5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e`。论文报告测试集由 100 个种子题变换而来。公开 JSON 无种子家系 ID，作者同提交的有序 `dev.csv` 提供同一批变体的故事顺序。复核将能在两个文件间按规范化全文唯一对应的 942 条，按作者顺序和去数字后的故事词汇分为 100 个连续句群，每块用固定 SHA 排序选一题。句群是原始家系的词面代理。最终 100 道含减法 49、加法 16、乘法 15、除法 20。[作者固定数据](https://github.com/arkilpatel/SVAMP/tree/78e727689e1c1bebfc4be39c446898e8e10b0518) · [论文的题目生成方法](https://aclanthology.org/2021.naacl-main.168/) · [固定题号、题序、分段和预分词输入（公开摘要）](math_phase_svamp_lock.public.json)

对候选构造、受保护代码、旧独立提示和原两批诊断等 140 条原提示核查，题目精确重合、全文包含和连续共享八词均为零；选中题之间也没有连续共享八词。每题直接连接作者的 `Body` 和 `Question`，沿用项目原数学提示及经核对的共同词元输入。三模型使用 BF16 分层 RoPE、贪心、批 24、缓存 896 和 512 新词元上限。整个复核没有拟合参数。

主指标为非长度截断且数字正确，它同时计正常 EOS 和项目原答案行停止。次指标为包含截断的原数字提取、非长度截断比例。每个模型逐题配对，在同一 100 道题上按题重抽样 10,000 次报告差值区间。这批数据用于外部稳健性复核，正式 GSM8K、HumanEval 和既定晋级线按原协议。

## 三个固定模型的真实生成

| 每项 100 道 | 原 Code | The/Let | 新版 Math | The/Let 相对 Code 差值及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 非截断正确 | 61 | 58 | 53 | −3 [−8, +2] 个百分点 |
| 原数字提取正确 | 68 | 73 | 65 | +5 [−2, +12] 个百分点 |
| 非截断结束 | 61 | 58 | 53 | −3 [−8, +2] 个百分点 |

所有非截断输出均为 EOS，且数字正确。主指标相对 Code 逐题新增 2 道、丢失 5 道。原数字提取新增 9 道、丢失 4 道。候选相对 Math 的非截断正确差值为 +5 个百分点，配对区间 [−5, +15]，原数字差值为 +8 个百分点，区间 [−1, +17]。原 32 道诊断上的完整正确增益在本轮未复现。候选仍触顶时正确提取数字的题由原 Code 的 7 道增至 15 道，解释了原数字多 5 道与完整正确少 3 道同时出现。[逐题指标、配对和原输出摘要](math_phase_svamp_scores.json)

## 触顶轨迹里有什么

| 模型 | 触顶且数字正确 | 正文有可核对等式或明确结论 | 规则未确认 | 触顶前有明确正确最终行 | 全部 100 道生成词元中位数 / 均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原 Code | 7 | 6 | 1 | 0 | 455 / 408.31 |
| The/Let | 15 | 13 | 2 | 0 | 437 / 409.03 |
| 新版 Math | 12 | 10 | 2 | 0 | 488 / 418.07 |

沿用先前固定的保守算式与明确结论规则，对所有 100 道等权扫描。候选多出的 8 道触顶数字正确中，净增加的 7 道通过规则找到了可核对的正确正文证据。候选在 `chal-275` 多次写到每客 18 块饼干，但未匹配固定结论短语。`chal-94` 的候选和 Code 输出完全相同，均把正确数字 1 写成「留下 1 块」并继续追问，所指数量仍混乱。规则未确认的项需要结合原文阅读。[保守规则和逐题分类](math_natural_finalization.md) · [全 100 道的长度及证据明细](math_phase_svamp_trace.json)

Code 完成而候选未完成的五道题中，有四道在候选触及 **512 词元**前已经得到正确结果。`chal-169` 写到答案应为 21，`chal-416` 写到 `15 − 12 = 3`，`chal-349` 写到 `52 − 36 = 16`，`chal-257` 写到答案应为 14。原 Code 分别在 **486、370、468、482 词元**自然结束。候选增加了触顶前保留正确数值的次数，完成量没有增加。三模型全题生成长度范围，候选 **173–512**、Code **172–512**、Math **183–512** 词元。[成对正文证据及原始长度](math_phase_svamp_trace.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.math_phase_svamp freeze
.venv/bin/python -m scripts.math_phase_svamp run math31-the-let-phase-on-code --device cuda:4
.venv/bin/python -m scripts.math_phase_svamp run olmo-code --device cuda:1
.venv/bin/python -m scripts.math_phase_svamp run olmo-math31 --device cuda:0
.venv/bin/python -m scripts.math_phase_svamp report
.venv/bin/python -m scripts.math_phase_svamp_trace
~~~

完整逐题响应保存在 `results/ifeval_fusion/math_phase_svamp/`，源码校验和数据摘要见 [预锁配置](../../configs/math_phase_svamp.json)。
