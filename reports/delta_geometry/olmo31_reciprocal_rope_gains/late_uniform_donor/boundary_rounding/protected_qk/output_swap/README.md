# 原预算内按实际注意力输出交换 Q/K 平面

同一 **4.950551%** 减参预算的 64 对交换实体通过预锁的参照分布门槛。对原紧凑模型，分离验证的代码 KL 降 **16.86%**、数学 KL 降 **9.87%**。答案 NLL 则是代码升 **0.00317 nat**、数学降 **0.000319 nat**。这些是参考续写上的词元指标，原题自由生成与执行的专项复核已经另行锁定。[冻结规则](protocol.json) · [分离验证](scores.json) · [原专项复核协议（公开摘要）](formal/protocol.public.json)

## 同参实物

固定 `d97b9eacac91…` 的保留掩码和 `e62b0e443ae7…` 的全尺寸融合权重。每次只在同层同头，把一个完整保留的四行 RoPE 平面换成完整已删的另一个平面。源先验按 Q/K 增益加权行平方能量的乘积建池，各取至多四选。**1,051 个保护平面**一律排除，单头 Q 和 K 的各自行数固定。权重只使用原精确物理行，受影响投影根据原种子重新计算 8+1 个分母补偿行。落盘 SHA-256 为 `3ae843473c95256f881feb43a573b2049182222bf54a0b6bd54020087f71a468`，实际参数 **6,936,719,360**。独立比较落盘的 BF16 存储位，**4,204** 条保护行与增益逐位一致，新增与裁掉各 **256** 行。FFN、V/O 及其他张量保持原值，分词器不变。[实体回执](checkpoint.json) · [物理位核验](support_audit.json)

在固定 **2,048** 个原训练词元的真实紧凑模型隐藏态上，每例选择参考答案区均匀的 16 个查询位置。逐个交换试算真实 softmax，再按原 V 和 O 计算同一层输出平方误差的变化，以全尺寸同态注意力输出能量归一化。回放固定当前紧凑分母尺度；最终物理模型会重新计算该层的近似分母。候选横跨多个头同时写回，单头各自的误差变化不能相加解释最终行为。**11,588** 个合法配对中有 **410 个头**找到两域同时改善的选择，每头最多一对，按较小域改善排序取 64 对。其中 **48 对**落在第 20–32 层，恢复平面的频率索引比删除索引高、低的各 **32 对**。16 次紧凑主干训练文本前向，无反向或生成。[拟合掩码与筛选记录](fit.json) · [实现](../../../../../../../scripts/eval_olmo31_protected_qk_output_swap.py)

## 预锁单次分离验证

验证另有 **1,024** 个训练划分输入词元，数学 **305**、代码 **401** 个实际答案词元。它们此前用于另一个固定掩码的精确分母对照，选择本候选时不读取这批逐例结果。冻结规则要求两域 KL 均降至少 5%，代码 NLL 增不超过 0.01 nat。复核从物理 BF16 检查点走普通结构加载器，重新计算全尺寸融合源输出并核对之前锁定的参考词元分数，再与原紧凑同题比较。[原冻结样本（公开摘要）](../denominator_oracle/protocol.public.json) · [验证分数](scores.json)

| 域 | 原紧凑 KL | 交换实体 KL | KL 相对变化 | 原紧凑 NLL | 交换实体 NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| 数学 | 0.004921 | 0.004436 | −9.87% | 0.536067 | 0.535748 |
| 代码 | 0.008501 | 0.007068 | −16.86% | 0.757578 | 0.760745 |

代码验证四篇均改善，按篇配对重采样的描述性 95% 区间为 **[−20.86%, −9.72%]**。数学四篇两升两降，区间为 **[−25.18%, +2.33%]**。此处每域只有四篇，验证门槛依预先规定的逐词聚合点估计，单靠小样本无法确定正式任务能力是否恢复。[逐词结果与校验值](scores.json)

正式原生预检按原 B24、上下文 896 加载 64 个紧凑投影，CUDA 图成功录制。原探针的预填和增量两步首选均一致，SDPA 与 Flash 路径相对 logits 差 **0.370% / 0.456%**。正式复核还维持原模型配对，额外增加完全同预算的原紧凑实体。逐题核验从保存的真实轨迹描述首次不同发出词元、停因以及回收和新增损失的题目关系。原通用题和补充 WikiText-2 各走原生入口，当前实体需要单独通过原通用门槛。[正式原生预检](formal/native_preflight.json) · [轨迹分析锁](formal/trajectory_diagnostic_protocol.json) · [通用与 WikiText-2 锁](utility/protocol.json)

## 原通用能力

当前实体独立通过原 **14,256** 道的三科与宏均值门槛。三科实际答对 PIQA **1,446/1,838**、ARC-Easy **1,949/2,376**、HellaSwag **7,490/10,042**，完整校验 67,601 组提示与选项词元。宏均值相对原公开底座 **+0.408 个百分点 [0.120, 0.706]**；按相同题面与评分逐题配对，相对同预算 `d97b` **+0.154 [0.055, 0.264]**，相对全尺寸融合 **+0.425 [0.122, 0.735]**。区间来自同题配对重采样。[原通用裁决](utility/decision.json) · [两份实物的附加配对](utility/additional_comparisons.json)

补充 WikiText-2 原测试 60 篇，三个模型均计入 **289,105** 个词元。全尺寸融合、原紧凑、换行实体的 PPL 分别为 **7.51668、7.55979、7.56325**。换行实体相对全尺寸 **+0.620% [0.444%, 0.828%]**，通过上界不超过 +2% 的独立语言建模门槛；相对同预算原紧凑 **+0.0459% [0.0202%, 0.0720%]**。区间按原文档配对，通用和专项裁决分别保留原门槛。[WikiText-2 三臂实测](utility/wiki_test.json)

## 原专项全量与能力变化

在原 **1,319 道 GSM8K、164 道 HumanEval** 上完成原生生成与执行。对应上限为 **512 / 384**，执行断言和数学金标不进入模型输入。换行使同预算模型的数学原数字增加 **21** 道，正确且真实 EOS 增加 **19** 道，代码少通过 **1** 道。相对最强完整教师，原专项等权 **+0.030 个百分点 [−2.368, +2.350]**，真实 EOS 专项等权 **−0.615 [−2.935, +1.668]**。通用与语言建模均过门槛，原专项上的教师优势未确证。[正式专项](formal/scores.json) · [原题、上限和逐题评分重跑](formal/original_scoring_replay.json)

| 模型 | GSM8K 原数字 / 1,319 | 正确且真实 EOS / 1,319 | HumanEval 实际执行 / 164 |
| --- | ---: | ---: | ---: |
| 4.951% 换行实体 `3ae8…` | 890 | 750 | 72 |
| 4.951% 原紧凑 `d97b…` | 869 | 731 | 73 |
| 全尺寸融合 `e62b…` | 886 | 739 | 79 |
| Code 3.1 | 849 | 726 | 77 |
| Math 3.1 | 695 | 529 | 67 |

相对同预算原紧凑，原数字等权 **+0.491 个百分点 [−0.994, +1.974]**，真实 EOS 等权 **+0.415 [−0.954, +1.745]**；相对全尺寸融合分别为 **−1.983 [−4.336, +0.302]** 与 **−1.717 [−3.963, +0.529]**。这是一次固定实体比较。原正式题此前已经在项目中用过，本候选仅使用冻结训练池做选行。[完全同预算配对](formal/vs_same_parameter.json)

逐题重读记录显示，数学原数字 **113** 道新答对中 **65** 道恢复了全尺寸模型原有成功，**48** 道两份原模型均错。**92** 道由对变错，其中 **41** 道两份原模型原先都对。真实 EOS 净增加的 19 道来自 **71** 道旧触顶、换行后真实结束且答对，减去 **54** 道旧真实结束且正确、换行后触顶，再加 **2** 道两者都真实结束、换行后由错转对。程序方面，**132** 道进入评分器的源码逐字相同，另 **7** 道 AST 相同；变化的三道一例由异常变为通过，两例由通过变为断言失败。两类质量的变化集中在不同现象，包括数学续写收束和程序行为变化。[真实轨迹与执行变化](formal/trajectory_diagnostic.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
runner=scripts/eval_olmo31_protected_qk_output_swap.py
.venv/bin/python "$runner" freeze
flock -n /tmp/dry_disutil_20261218/cuda4.lease .venv/bin/python -u "$runner" fit --device cuda:4
flock -n /tmp/dry_disutil_20261218/cuda4.lease .venv/bin/python -u "$runner" build --device cuda:4
flock -n /tmp/dry_disutil_20261218/cuda4.lease .venv/bin/python -u "$runner" verify --device cuda:4
formal=scripts/eval_olmo31_protected_qk_output_swap_formal.py
.venv/bin/python "$formal" freeze
flock -n /tmp/dry_disutil_20261218/cuda4.lease .venv/bin/python -u "$formal" preflight --device cuda:4
flock -n /tmp/dry_disutil_20261218/cuda4.lease .venv/bin/python -u "$formal" run --device cuda:4
.venv/bin/python "$formal" report
.venv/bin/python scripts/audit_olmo31_protected_qk_output_swap_trajectories.py audit
utility=scripts/score_olmo31_protected_qk_output_swap_utility.py
.venv/bin/python "$utility" freeze
flock -n /tmp/dry_disutil_20261218/cuda6.lease .venv/bin/python -u "$utility" common --device cuda:6
flock -n /tmp/dry_disutil_20261218/cuda6.lease .venv/bin/python -u "$utility" wiki --device cuda:6
```
