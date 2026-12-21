# 预锁的 ASDiv 与 MBPP 独立配对

这组测试用于检查同参权重映射在另一批数学题和可执行 Python 任务上的迁移。题目和阈值在任何新模型评分前封存。ASDiv 数学只取作者公式和标签完全一致、至少需两次四则运算且答案是单个十进制数的三至六年级题。MBPP 只取原版官方测试区间 11–510，排除前一批已运行的 128 道题。保留的公开参考程序均通过与模型输出相同的执行器。两个任务各固定 **160** 道。[ASDiv 论文](https://aclanthology.org/2020.acl-main.92/) · [ASDiv 作者数据](https://github.com/chaochun/nlu-asdiv-dataset/tree/883f90a9a65bf00304ba8f37423910fe743abc47) · [MBPP 作者划分](https://github.com/google-research/google-research/blob/f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/README.md)

排除与既有 GSM8K、数学诊断、GSM-Hard 和 SVAMP 题重合的数学文本。代码排除与既有 HumanEval、MBPP 开发及前一独立测试文本重合的题。重合检查包括归一化精确文本与连续八词，数学的连续词项对数字做归一。对剩余题按哈希固定排序，再检查选中题相互之间的重复。GSM8K 题型提示、分层 RoPE、原 BF16 权重、贪心解码、数学 512 和代码 384 个新词元上限原样用于两位教师和学生。形式化 MBPP 签名示例和断言采用同一冻结评测器。[锁定题目、模型和协议（公开摘要）](math_code_external_lock.public.json) · [运行入口](../../scripts/eval_math_code_external.py)

原数学数字判据和未截断数字判据分别与真实执行代码等权。区间按任务内原题配对重抽样，每次取该复制下综合分最高的完整教师作为参照。ASDiv 的分数仅覆盖上述可核对的多步算术子集。本对照补充原 GSM8K 与 HumanEval 评测，不参与构造或选权重。

第一份协议沿用 896 词元缓存。MBPP 的 `mbpp-test-493` 因一条长示例断言有 1,038 个输入词元，加 384 个生成词元后超过缓存，首批运行未完成。纠正后仅这道题单独用 1,472 词元缓存，其余 319 道沿用原缓存。两份冻结文件核对确认所有题号、输入 ID、标签和生成上限均一致。最终三个模型都完成 320 道，没有使用首批中断输出。[初次锁定（公开摘要）](math_code_external_initial_lock.public.json) · [完成时的协议（公开摘要）](math_code_external_lock.public.json)

## 完整通道候选的独立结果

| 等参模型 | ASDiv 数字正确 / 160 | ASDiv 未截断且正确 / 160 | MBPP 执行通过 / 160 | 数字与执行等权平均 |
| --- | ---: | ---: | ---: | ---: |
| 原 Code | 123 | 101 | 59 | 56.875% |
| 新版 Math | 118 | 100 | 51 | 52.813% |
| 完整通道学生 | 128 | 103 | 60 | 58.750% |

学生的原数字与执行宏平均相对最佳完整教师高 **1.875 个百分点**，配对 95% 区间 **［0.000, +4.063］**，触及零。把数学换成非截断正确后，差为 **+0.938 个百分点［−1.250, +2.813］**。这些结果比此前正式 GSM8K 和 HumanEval 的点估计方向更好，原正式评测的 **−1.554 个百分点［−2.578, −0.607］** 仍是该协议上的判定。[外部配对和输出指纹](math_code_external_math31-code-gated-channels_scores.json) · [原正式全量评测](math_code_channel_formal.md)
