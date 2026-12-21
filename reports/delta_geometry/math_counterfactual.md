# 先在原模型验证自然分支，再把它写进同参权重

先前的闭式编辑增加了几个原模型已经支持的算式词元分差，逐题正确集合没有变化。本轮先给 Code 同一个自然前缀，在两次重放中分别续上 Code 和 Math 的分支，然后交给 Code 自己完成，筛出能改变真实任务结果的词元跨度。确认后的分支才进入静态权重构造。按分歧分配监督已有相关工作，本实验的比较是**同参闭式写回、配对强制探针和自由生成的结果能否一起成立**。[上轮实体对照](math_branch_transfer.md) · [按分歧分配训练信号](https://arxiv.org/abs/2606.15576) · [短生成前缀的在线蒸馏](https://aclanthology.org/2026.findings-acl.1276/)

全量正式评测的两位完整教师均有独有正确题。GSM8K 中 Code 独有 205 道、Math 3.1 独有 188 道，HumanEval 分别为 11 道和 4 道。逐题从两个既有结果中取正确一侧可得到 **57.897%** 的等权分，比最佳完整教师高 **8.346** 个百分点，配对 95% 区间为 **[6.939, 9.869]**。这个数用答案事后选结果，只用于量化两位教师在现有输出上的互补程度。构造时没有使用正式题。[冻结评分协议及教师交集](math_code_channel_formal_scores.json)

## 冻结的新题和原始路径

从本地已校验的 ASDiv 中按固定哈希取 14 道算术构造题和 48 道诊断题，排除了项目用过的 ASDiv 样本以及正式 GSM8K、SVAMP 和上轮算术题的重合文本。诊断再加 16 道未用的 MBPP 程序。程序作者答案先逐题执行，通过后才入样。两个集合在第一次生成前已冻结。构造记录的是模型实际发出的词元 ID。Math 正常结束且数字正确、同题 Code 数字错误的构造题只有一道。[冻结的题目、原提示及版本（公开摘要）](math_counterfactual_lock.public.json)

两位模型在这道题的第 16 个生成词元分岔。Code 开始复读题意，Math 开始列出可计算的量。用 Math 的分支替换前 1 或 8 个词元后，Code 都自己算出正确值。固定 8 个词元时，314 个生成词元后自然结束。只固定 1 个词元时，仍用完原定 352 个词元。两条 Math 分支重放到第 151 个词元才出现不同，所以这道题不能据此断定 8 个词元有效而 1 个词元无效。长前缀通过同一次前向初始化缓存，后续 BF16 计算也可能改变近似并列的贪心选择。相同预算内重放原 Code 分支，两次都得到被判错的长度截断输出。[实际重放逐题记录（公开摘要）](math_counterfactual_replay.public.json) · [分支选取规则（公开摘要）](math_counterfactual_replay_lock.public.json)

## 在诊断题上重放分支

48 道诊断算术中，9 道满足 Math 自然结束且正确、Code 原数字错或用满预算。6 道属于 Code 原数字错，3 道属于数字正确但触顶。从两位教师真实路径最早的不同词元起，分别强制相同数量的词元。在强制段中出现了答案数字的配对剔除，即使该数字只是来源于题干。两个分支结束后都由原 Code 生成，全部词元计入原 512 上限。下表按“正确且未截断”统计。整个诊断使用的分支和输出都没有进入构造。

| 强制跨度 | 配对数 | 两种分支都正确完成 | 仅 Math 路径正确完成 | 仅 Code 路径正确完成 | 两种分支都未正确完成 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 个词元 | 9 | 1 | 5 | 1 | 2 |
| 8 个词元 | 9 | 2 | 3 | 1 | 3 |
| 32 个词元 | 8 | 3 | 4 | 0 | 1 |

在这批经过筛选的分歧题上，Math 分支有时能让原 Code 完成正确推导。原 Code 分支重新预填后也可能改变后续轨迹，因此结论来自相同强制长度的配对。三个跨度反复使用同一批题，成功数不能相加，样本少，输入级干预也没有改变权重。[输入级干预、成本与逐题锁定](math_counterfactual_horizon.json) · [诊断配对词元和排除记录（公开摘要）](math_counterfactual_horizon_lock.public.json)

## 闭式写回后的真实分支

用回放通过的 8 个词元拟合最后一层 FFN 下投影。固定原输出头，按两次 RMSNorm 的雅可比求每个正确词元相对当时最强竞争者的分差方向。对 Code 自然完成且正确的算术轨迹和纯代码提示，用原下投影输入构造保护子空间。完整分支和只拟合首个词元的对照共享保护规则，将由闭式解带来的 Frobenius 位移匹配到写回后的 BF16 格点。两臂各有 **7,298,011,136** 个参数，其余 354 个张量逐元素保持原样。[权重与数据的冻结计划（公开摘要）](math_counterfactual_fold_lock.public.json) · [闭式解和导出实现](../../scripts/math_counterfactual_fold.py)

构造共 **14,776** 个输入词元，其中自然筛选 12,040，配对重放 1,754，数学与代码保护 863，拟合线性化 119。下投影改动范数两臂均约 **0.072015**。在八个冻结位置中，只有第一个 Math 目标词元落后于原 Code 的首选，分差为 **−0.219**。两个写回实体都把它改到 **+0.250**。原始自然提示下，两个实体都走出了 Math 的完整 8 词元分支，但在第 36 个生成词元偏离成功重放路径，随后算出了正确值又继续生成，最终触顶并被原提取器判错。把分岔写进了权重，后续正确定稿还取决于下一串生成决策。[BF16 分差、保护漂移与构造原始输出（公开摘要）](math_counterfactual_fold_fit.public.json)

## 固定评测题的自然生成

| 指标 | Code | Math 3.1 | 经过回放验证的词元跨度 | 同剂量首词元对照 |
| --- | ---: | ---: | ---: | ---: |
| 原数字正确 / 48 | 37 | 39 | 37 | 37 |
| 非截断数字正确 / 48 | 33 | 33 | 33 | 33 |
| MBPP 程序执行 / 16 | 8 | 7 | 8 | 8 |

复用完全相同的未干预原提示，完整跨度的自然生成与原 Code 有 **55/64** 条词元序列完全相同。算术有一道从错误触顶变为正确且自然结束，另有一道反向变化。首词元对照有 **58/64** 条轨迹相同，所有题目的正误和结束类型均与原 Code 相同。两个实体都未过正式资格。这个结果把限制缩小到了分岔之后的轨迹，仅把一个可验证的早期分支写入权重，仍没有提高完整任务完成率。[配对分数、模型及逐题输出指纹](math_counterfactual_fold_scores.json)

## 复现

~~~bash
export PYTHONPATH=src:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.math_counterfactual_protocol freeze
for role in code math31; do
  .venv/bin/python -m scripts.math_counterfactual_protocol discovery "$role" --device cuda:5
  .venv/bin/python -m scripts.math_counterfactual_protocol screen "$role" --device cuda:5
done
.venv/bin/python -m scripts.math_counterfactual_replay replay --device cuda:5
.venv/bin/python -m scripts.math_counterfactual_fold fit --device cuda:5
for role in witness unfiltered; do
  .venv/bin/python -m scripts.math_counterfactual_protocol screen "$role" --device cuda:5
done
.venv/bin/python -m scripts.math_counterfactual_fold score
.venv/bin/python -m scripts.audit_math_counterfactual_horizon --device cuda:5
~~~
