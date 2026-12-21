# 统一答案格式下的 Code3.1 与 Math3.1 数学互补性

前一次拟合集核查的 Math3.1 独有分数可以追溯到单位解析、结束时机或答案方框。本轮比较官方 Code3.1 和 Math3.1 的原生解答，固定提示要求先推理，再以单独一行 `Final answer: <number>` 提交整数或最简分数。预锁主指标是最后一个显式答案的精确有理数匹配。答案格式、自然停止和完整轨迹中第 512、1,024 个词元的读数各自统计。对所有有分数差异的答卷逐题查看两边的完整解题过程。[前一次核查](../rational_branch_scout/README.md) · [本轮冻结协议（公开摘要）](protocol.public.json)

从 MATH 作者训练集的 intermediate algebra、counting and probability、precalculus 分片抽取 36 道题，难度 4 和 5，各主题各等级 6 道。固定题目 ID 哈希排序，要求参考答案可精确解析为有理数。与 21,547 条已知题面的规范化词、数字模板和连续八词片段比对，范围涵盖全部官方测试题、MATH-500、此前拟合集探查及既有校准协议。三份训练分片均匹配上游文件摘要。模型可能在原训练中见过公开题目，实际覆盖范围未知。[作者数据](https://github.com/hendrycks/math) · [固定 Parquet 版本](https://huggingface.co/datasets/EleutherAI/hendrycks_math/tree/21a5633873b6a120296cce3e2df9d5550074f4a3)

两臂各读入 4,598 个相同提示词元，顺序使用 H100 GPU0 上原生 BF16 贪心解码，batch 12、上下文容量 1,792、最多 1,536 个生成词元。11 个词表差异 ID 均未进入提示。停止条件沿用自然终止 ID `100257` 和 `100265`。512 和 1,024 词元读数直接截取同一次生成轨迹。实验使用拟合集，零次反向或权重更新。

## 配对结果

Math3.1 的两道数值正确题也都由 Code3.1 解出。按题从两教师选择正确答案，36 道题的并集仍为 6 道。差异只有 4 对，四对均为 Code3.1 独有。Code3.1 的数值正确率高 11.11 个百分点，逐题 bootstrap 区间为 +2.78 至 +22.22 个百分点，精确双侧配对检验 (p=0.125)。样本较少，差异只用于描述这批题。[配对计数和逐题记录](scores.json)

| 指标 | Code3.1 | Math3.1 | 逐题并集 |
| --- | ---: | ---: | ---: |
| 最后显式数值正确 | 6/36 | 2/36 | 6/36 |
| 最后显式数值正确且自然停止 | 6/36 | 2/36 | 6/36 |
| 指定最终行格式且数值正确 | 2/36 | 0/36 | 2/36 |
| 512 词元处显式数值正确 | 2/36 | 0/36 | 2/36 |
| 1,024 词元处显式数值正确 | 4/36 | 1/36 | 4/36 |

Code3.1 的 6 个正确答案中，5 个来自计数与概率，1 个来自预备微积分。Math3.1 的 2 个正确答案均来自计数与概率。Code3.1 自然停止 7 次，29 次达到上限，共发出 49,016 个词元。Math3.1 自然停止 2 次，34 次达到上限，共发出 54,854 个词元。两臂均未发出差异保留 ID。仅 3 道 Code3.1 答卷采用了指定的最终行格式，其中 2 道正确。统一提示仍然留下很大的结束行为差异。[原始轨迹摘要](scores.json)

## 四道分差来自哪里

三道题的 Math3.1 解题正文已达到与 Code3.1 相同的正确结论，随后继续验算直到达到 1,536 词元。表中词元数定位到一处可复核的正确计算或结论，使用一基计数。首次词元差异使用零基索引。[四道题的冻结分差](scores.json)

| 题目 | 正确值 | 首次差异 | Code3.1 的正确计算位置 | Math3.1 轨迹 |
| --- | ---: | ---: | ---: | --- |
| `counting_and_probability-0241` | (11/16) | 22 | 111 | 第 108 词元已通过补集得出同一分数，继续验算至上限 |
| `precalculus-0537` | (1/3) | 2 | 834 | 第 1,352 词元已从倍角关系得到同一结果，继续带回检验至上限 |
| `counting_and_probability-0613` | (3600) | 2 | 335 | 第 594 词元已正确完成 (5040-1440)，转向小规模列举至上限 |
| `counting_and_probability-0183` | (4320) | 6 | 528 | 提出按宠物种类分配再乘选择数，反复怀疑是否需要去重，到上限仍未算出 (4320) |

`0241` 的 Math3.1 在第 108 个词元已经解出正确分数，比 Code3.1 中相同的计算式早 3 个词元，但从未提交最终答案。这也是长度和最后一行读数的主要局限。在两臂都未提交正确答案的题中，也有共同完成关键推导后反复核查的例子。`precalculus-0442` 的两臂均展开行列式并用三角恒等式得到 2。`intermediate_algebra-0159` 的两臂均比较相邻项比值，得到最大项索引 166。两题都未自然停止。此处没有观察到可直接用作 Math3.1 独有解题监督的正确完成轨迹。[逐题记录和原始生成摘要](scores.json)

原始输出 SHA-256 分别为 Code3.1 的 `402bfe0dd321579b301d3ac984bc1ef9abcaffb0c8db234706ec00d38741d8a1` 和 Math3.1 的 `18dfb995be8d844430a12160afcb09077a1176af387b030b478c71e577364f22`。CPU 对两臂共 72 条记录重新解码、评分和核对配对覆盖，结果一致。

## 复现

从仓库根目录运行。冻结协议 SHA-256 为 `a30807c894db5ade517722a7299e9030bd9f1a9b977442d00ae6506a94779a40`。两臂原始输出保存在下面的工作目录。[独立运行脚本](../../../../../../scripts/audit_olmo31_standardized_math_teachers.py)

```bash
math_work=/tmp/dry_disutil_20261218/olmo31_standardized_math_teachers
math_source=https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3
mkdir -p "$math_work"
for subject in intermediate_algebra counting_and_probability precalculus; do
  curl -fsSL "$math_source/$subject/train-00000-of-00001.parquet" -o "$math_work/$subject.parquet"
done
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u -m scripts.audit_olmo31_standardized_math_teachers freeze
flock -n /tmp/dry_disutil_20261218/cuda0.lease bash -c '
  .venv/bin/python -u -m scripts.audit_olmo31_standardized_math_teachers run --role code31 &&
  .venv/bin/python -u -m scripts.audit_olmo31_standardized_math_teachers run --role math31 &&
  .venv/bin/python -u -m scripts.audit_olmo31_standardized_math_teachers report
'
```
