# 从完整可执行轨迹与失败轨迹学习同参偏好

先前按固定前缀拟合 Q/K 的局部优先权，使分岔处正确词元的分数上升，但自然代码仍可能卡在例子注释。本轮在原 Math3.1 上比较同一提示的两个完整续写，保留能够实际通过执行器的 Code 作为偏好目标，直接压低原 Math 自己生成的失败路径。[前一轮自然重放](math_qk_verified_transfer.md)

## 冻结数据与优化

复用上一轮从未用于开发或独立评估的筛选池。六个程序任务各有一条 Code 真实执行通过的续写和一条 Math 真实失败的续写，无函数首行与已给签名各三对。两种路径共有 295 和 272 个实际发出词元，逐条重新分词核对保存文本、真实停止与执行结果。偏好优化使用从原提示之后直到模型实际停止的全部发出词元。原日志没有保存停止 ID，所以正负续写都按实际已发词元计分。另保留原 Math 自己正确自然结束的三条数学保护轨迹，以及自然结束后的词元分布。所有路径只计一次共 **2,246** 个真实输入词元。历史筛选另外花费 94 次真实生成、4,604 个提示词元与 12,496 个生成词元。[筛选原件（公开摘要）](math_qk_verified_transfer_selection.public.json) · [锁定完整正负续写（公开摘要）](math_full_sequence_dpo_lock.public.json)

每条程序轨迹独立取已发词元的平均对数概率。正负路径的差再减去原 Math 的同提示差，并以 \`beta=8\` 最小化负对数 sigmoid。偏好臂另加权重 0.25 的正例 NLL。参照臂以相同通过执行的正例直接 SFT，保留共同的自然数学保护目标。两臂固定 18 个优化步，只训练第 4、12、20、27 层 FFN down 和第 12、20 层注意力 O 的秩 8 因子。训练后把更新折叠回原 BF16 矩阵，对照逐矩阵匹配实际 BF16 位移。推理沿用原结构和 **7,298,011,136** 个参数。[优化配置](../../configs/math_full_sequence_dpo.json) · [折叠实现](../../scripts/math_full_sequence_dpo.py)

开发和独立各有 12 道新算术、5 道无函数首行程序和 5 道已给签名程序。两组分别对 152 条已知旧筛选、开发、独立和训练题做完整文本、整段嵌入和连续八词的比较，三类重合均为零。保留原分层 RoPE、贪心、512/384 预算及原执行器。评估资格要求在两组都比 Math 锚增加程序执行，通过两种代码分项和数学完整正确的保护条件，并且不降低数学原数字准确。[新评估和入围资格（公开摘要）](math_full_sequence_dpo_lock.public.json)

## 折叠后完整序列的分数变化

| 六对程序的每词元对数概率，先按路径平均 | 原 Math3.1 | 完整偏好 | 同剂量 SFT |
| --- | ---: | ---: | ---: |
| 可执行 Code 正例 | −0.26950 | −0.31440 | −0.00983 |
| 原 Math 失败负例 | −0.24502 | −1.28997 | −0.27442 |
| 相对原 Math 的正负差提升 | 0 | +1.00005 | +0.28907 |

真实 BF16 实体测得，偏好臂主要通过降低原失败续写的概率来改善正负差。原 Code 的绝对正例分数反而略降。SFT 对照明显提高可执行路径的绝对分数。在相同实际写回剂量下，六张矩阵的两臂更新向量余弦为 **0.128–0.359**，总平方位移为 **34.95178** 和 **34.94344**，单张误差不超过 0.051%。两臂对数学保护路径的末端分布在内的已见状态平均 KL 依次为 0.000594 和 0.000409。[折叠后的实际概率、范数和训练时损失](math_full_sequence_dpo_fit.json)

每臂临时优化的低秩因子为 **614,400** 参数，实际各做了 18 次更新。偏好臂 54 个训练前向批、36 个反向调用，共处理 40,482 个非填充输入词元和 15,876 个损失位置。SFT 对照是 36 个训练前向批、36 个反向调用，对应 31,122 个非填充输入词元和 10,980 个损失位置。三个 Math 终点的占位 ID 只用于索引自然结束后的软分布，已计入实际计算次数，但不计入 2,246 个真实校准内容词元。原模型参考分数与折叠后审计额外做了九个前向批。[构造的实际批次几何](math_full_sequence_dpo_fit.json)

## 原开发门槛未过，独立小集实际代码有增益

| 指标 | Math3.1 | 原 Code | DPO | 同剂量 SFT |
| --- | ---: | ---: | ---: | ---: |
| 开发数学原数字 / 12 | 9 | 10 | 7 | 6 |
| 开发数学非截断正确 / 12 | 5 | 8 | 6 | 5 |
| 开发自然程序执行 / 5 | 1 | 1 | 3 | 4 |
| 开发已给签名程序执行 / 5 | 1 | 1 | 2 | 3 |
| 独立数学原数字 / 12 | 8 | 6 | 11 | 11 |
| 独立数学非截断正确 / 12 | 8 | 5 | 10 | 9 |
| 独立自然程序执行 / 5 | 0 | 2 | 3 | 5 |
| 独立已给签名程序执行 / 5 | 2 | 3 | 2 | 2 |

DPO 在两组都比原 Math 多通过三道程序，独立程序配对差 **+30 个百分点 [0, +60]**。同剂量 SFT 在两组都比 DPO 多通过两道，独立差 **−20 个百分点 [−50, 0]**。在两组共十个无签名程序提示中，两种编辑实体都自然给出十个目标函数定义，原 Math 只有两个。从之前主要停在注释示例到能自然开始定义，SFT 和 DPO 都实现了。独立 SFT 可执行五道而 DPO 可执行三道，两者的区别在函数体。两种编辑同时进入函数的证据不能归因于 DPO 的失败轨迹损失。[逐题执行、同题配对和指纹](math_full_sequence_dpo_scores.json)

开发 DPO 数学同题的原数字少对两题。两道在原 Math 与候选上都达到 512 词元。其中 `drake-trestle` 的候选曾写出符合答案的可验算等式，最终提取变错。另有 `gossamer-rack` 从原 Math 正确但触顶变成候选完整正确。独立 DPO 新增两道自然定稿成功，另有一道仍触顶且文本没有可识别的正确等式或明确结论。冻结的开发原数字条件依然未达。[自由数学输出的配对结果](math_full_sequence_dpo_scores.json)

独立无签名程序 `lichen-roots` 和 `nacre-windows` 上两位原教师都未通过，DPO 在原提示下直接写出正确函数。开发 `bluestone-wicks` 和带签名的 `iris-forks` 也由两位原教师均失败变为 DPO 通过。样本小且参考 SFT 也能获得更高执行通过数，可归因于 DPO 的是对已见失败续写的更强抑制。[通过状态与模型输出归档](math_full_sequence_dpo_scores.json)

## 更大的前瞻诊断

在本实验出现任何 DPO 评估结果之前，另一个实验已封存的保留集含 62 道 ASDiv、2 道 SVAMP 和 24 道 MBPP。新增比较只加载已经折叠的四份权重，每个检查点完整核对分片 SHA-256，复用该协议的原提示分词、缓存、批 24 和 Flash 预检。与本轮九条构造提示的 792 个成对比较，以及与两套小测题的 3,872 个成对比较，规范化精确、整段嵌入和八词连续重合均为零。两位源教师与两个实体使用相同的题和生成器。按数学原数字和执行等权取宏平均。每个自助重采样内先取两位完整教师中较高的宏平均，再算 DPO 的差。这个诊断保留原开发门槛失败的记录。[前瞻诊断锁（公开摘要）](math_full_sequence_dpo_external_lock.public.json) · [预先存在的 64+24 封存题目（公开摘要）](math_delta_path_lock.public.json)

| 指标 | Math3.1 | 原 Code | DPO | 同剂量 SFT |
| --- | ---: | ---: | ---: | ---: |
| 数学原数字正确 / 64 | 48 | 50 | 52 | 52 |
| 数学非截断正确 / 64 | 44 | 42 | 46 | 42 |
| 预期代码函数定义 / 24 | 17 | 21 | 24 | 21 |
| 程序执行通过 / 24 | 4 | 7 | 7 | 5 |
| 数学原数字与执行等权宏平均 | 45.83% | 53.65% | 55.21% | 51.04% |

对两位原教师中同一重采样的最高综合表现，DPO 点估计 **+1.56 个百分点**，配对 95% 区间 **[−9.90, +12.51]**。相对同剂量 SFT 为 **+4.17 个百分点 [−4.69, +13.54]**。相比原 Math，DPO 有三道新增通过程序且没有丢失。相比原 Code 各有三道独有通过，合计均为 7/24。DPO 在进入预期函数定义上达到 24/24，原 Code 和 SFT 各自有两道停在例子注释且未进入函数。增加函数启动在这批题上没有带来高于原 Code 的程序通过数。DPO 的两项数学点估计都高于完整教师，执行达到较强教师的水平，宏平均配对下界仍未达到前瞻诊断资格。[真实逐题评分、配对与检查点哈希（公开摘要）](math_full_sequence_dpo_external_scores.public.json)

DPO 的 Flash 预填哨兵首选与 SDPA 一致。固定 40 词元前缀的增量哨兵中，SDPA 将 `problem` 排在 `question` 前，差 0.0078125 logit，Flash 将同一对词元反序。预填与增量的相对 logit 误差为 0.004679 和 0.004197，均在原解码验证的 0.06 阈值内。首次包装器错误地把哨兵首选不一致作为额外拒绝，未保存该次输出。重跑使用同一冻结模型与生成器，原样保存首选分歧、前两项得分和所有 88 条实际 Flash 输出。[哨兵明细及保存入口](../../scripts/audit_math_full_sequence_dpo_sentinels.py) · [外部生成票据（公开摘要）](math_full_sequence_dpo_external_scores.public.json)

## 单候选正式诊断

另行登记 DPO 的单候选全量对照。原开发和 64+24 前瞻诊断的两份资格均判失败，其结论保留。全量诊断加载同一个已封存实体，复用原 Code 与 Math3.1 的完整正式生成缓存，对同一批 **1,319 道 GSM8K、164 道 HumanEval** 运行 DPO。提示、数据版本、数学和代码 512/384 上限、批 24、缓存 896、BF16、原分层 RoPE 和原提取/执行方式按历史设置锁定。主指标仍是原数学数字提取与执行代码的等权平均，按同题重采计算相对两位完整教师中最佳者的差。

并行用相同 DPO 实体跑原有共同基础模型的通用基准，共 **14,256** 道 PIQA、ARC-Easy 和 HellaSwag。原始提示、选项、共同基础分词器、缓存标签、Unicode 长度归一化及基座缓存源均沿用此前协议。按前次门槛，三项宏平均配对下界至少 −1 个百分点、各项至少 −3 个百分点。正式综合相对最佳教师的配对下界还须严格大于 0 才形成联合达标证据。[单候选正式锁（公开摘要）](math_full_sequence_dpo_formal_lock.public.json) · [诊断运行入口](../../scripts/eval_math_dpo_formal.py)

| 原通用任务 | 题数 | 原共同底座 | 同参 DPO | 差值，百分点和配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| PIQA | 1,838 | 78.618% | 78.618% | 0.000 [−0.435, +0.435] |
| ARC-Easy | 2,376 | 80.808% | 80.471% | −0.337 [−0.758, +0.084] |
| HellaSwag | 10,042 | 74.637% | 74.995% | +0.358 [+0.139, +0.578] |
| 三项等权宏平均 | 14,256 | 78.021% | 78.028% | +0.007 [−0.212, +0.224] |

通用三个任务和宏平均均达到原门槛。14,256 条提示及 53,345 个拼接候选使用实体原分词器和共同底座分词器编码完全一致。HellaSwag 的变化区间为正，PIQA 和 ARC-Easy 的区间跨零。宏平均变化接近零。[原通用全部票据与逐题分数](math_full_sequence_dpo_formal_general/) 

| 原正式任务 | 原 Code | 原 Math3.1 | 同参 DPO |
| --- | ---: | ---: | ---: |
| GSM8K 原数字正确 / 1,319 | 712 | 695 | 706 |
| GSM8K 非截断数字正确 / 1,319 | 471 | 529 | 528 |
| GSM8K 明确正确最终行 / 1,319 | 474 | 532 | 533 |
| HumanEval 执行通过 / 164 | 74 | 67 | 63 |
| HumanEval 正常停止 / 164 | 157 | 160 | 164 |
| 数学原数字与代码执行等权综合 | 49.551% | 46.773% | 45.970% |

原全量正式中，DPO 相对逐重采样最佳教师的综合点估计为 **−3.581 个百分点**，原配对 95% 区间 **[−7.349, −0.031]**。考虑两次并行的单候选正式诊断，Bonferroni 对应的单候选 97.5% 区间为 **[−7.999, +0.448]**。正式的主要指标和校正区间均未给出超过两位原教师的证据，尽管通用项全部通过。全量在单 GPU4 从零开始，耗时 **1,267.9 秒**，1,483 道全部生成并逐题核验。预填哨兵相同，增量首选有一个前两名互换，数值误差与 88 题诊断所记录的同一模板前缀相符。[正式逐任务与配对结果](math_full_sequence_dpo_formal_scores.json) · [两次诊断的区间校正](math_full_sequence_dpo_formal_family_ci.json) · [联合机器判定](math_full_sequence_dpo_formal_decision.json)

DPO 比 Code 多 **57 道**非截断正确数学，差 **+4.321 个百分点 [1.592, 6.975]**，与其 Math 锚只差一道。程序方面，HumanEval 原题已经提供函数签名。DPO 把中位续写长度缩短到 **32 词元**，Code 为 48、Math 为 41.5。DPO 的 164 道均未触顶，仍有 81 道执行时给出错误答案。两位教师共同通过的 63 道里候选保留 49 道，两位都失败的 86 道里候选另通过 11 道。因而在自然 MBPP 能更稳定起函数、在正式数学保住原 Math 的完成，仍不足以保住两位教师共享的程序正确性。[正式停止记录和逐组覆盖](math_full_sequence_dpo_formal_scores.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.math_full_sequence_dpo freeze
.venv/bin/python -m scripts.math_full_sequence_dpo construct --device cuda:4
for name in olmo-math31 olmo-code math31-code-dpo math31-code-dpo-sft; do
  .venv/bin/python -m scripts.math_full_sequence_dpo evaluate "$name" --device cuda:4
done
.venv/bin/python -m scripts.math_full_sequence_dpo report
.venv/bin/python -m scripts.eval_math_full_sequence_dpo_holdout freeze
for name in olmo-math31 olmo-code math31-code-dpo math31-code-dpo-sft; do
  .venv/bin/python -m scripts.audit_math_full_sequence_dpo_sentinels run "$name" --device cuda:4
done
.venv/bin/python -m scripts.audit_math_full_sequence_dpo_sentinels report
.venv/bin/python -m scripts.eval_math_dpo_formal freeze
.venv/bin/python -m scripts.eval_math_dpo_formal run --device cuda:4
.venv/bin/python -m scripts.eval_math_dpo_formal report
PYTHONPATH="$PWD/src:$PWD/scripts" .venv/bin/python -m scripts.eval_math_dpo_formal general --device cuda:6
.venv/bin/python -m scripts.eval_math_dpo_formal finish
.venv/bin/python -m scripts.audit_math_dpo_formal_ci
~~~

权重和分片指纹在 `/tmp/dry_disutil_20261218/math_full_sequence_dpo/`。两套自编小测与外部保留集的原始输出在 `results/ifeval_fusion/math_full_sequence_dpo/`。前瞻诊断使用原生成器的误差门槛，另外保存首选词元一致性及出现分歧时的前两项得分，用于核查该状态。
