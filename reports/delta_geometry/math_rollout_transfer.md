# 从自然推导状态映射作答与停止

此前，按手写推导学习 The/Let 分岔的同参数学生在 32 道数学诊断中多完成三题，在独立 SVAMP 上却多命中截断中的数字、少完成三题。本轮换用原 Code 自己生成的推导，分别对齐已有可信计算证据后的作答入口和明确写完正确答案后的停止选择。模型参数、提示、解码方式及独立评分原样保留。[此前的独立诊断](math_phase_svamp.md) · [方案和校准题](../../configs/math_rollout_transfer.json)

## 构造输入和权重操作

12 道手写多步算术只用于构造。冻结题面和原诊断、GSM8K、HumanEval、SVAMP 及此前手写阶段题逐条查重。原 Code 用固定 384 新词元上限贪心生成并保存实际发出的词元 ID，历史状态不经文本重分词。

初次定位要求第 180 个生成词元前已有正确证据，12 条构造轨迹均无可用位置，求解在评测任何学生之前结束。修订把定位窗口扩到已封存的 384 词元，并补查用 “equals”“is” 或 “gives” 写出的精确等式。原提示和原始生成逐条复用。修订版取到 **5** 条符合条件的轨迹，有 2 条符号等式、1 条英文等式和 2 条明确暂定结论。较早状态取证据前 20 个词元。已写正确答案的状态接在同一真实前缀之后，采用固定答案句式和参考数值。5 条拟合轨迹本身都没有在限定邻域内自然写完正确答案。[初次锁定（公开摘要）](math_rollout_transfer_initial_lock.public.json) · [修订锁定（公开摘要）](math_rollout_transfer_lock.public.json) · [准确位置和用量](math_rollout_transfer_fit.json)

| 构造环节 | 模型输入词元 |
| --- | ---: |
| 原 Code 提示和有效生成轨迹 | 5,785 |
| Code 和 Math 对相同精确前缀的重放 | 8,680 |
| Code 的代码前缀及证据前状态 | 2,256 |
| 合计 | **16,721** |

用 The/Let 下一词元分差作为作答入口，以停止词元集合对最强非停止词元的分差作为已答阶段的目标。教师 Math 表现出更强的作答或停止倾向时才写入正补偿，分别限制在 3 和 2 logits 内。用末层两次 RMSNorm 的局部雅可比把这些分差映回下投影。在 211 个未解与代码键上加保护，直接做岭最小二乘和两步 BF16 格点校正。模型仍为 **7,298,011,136** 参数，只在末层下投影改变 **6,206,138** 个坐标，其余 354 张张量逐值一致。[求解与实体导出](../../scripts/math_rollout_transfer.py) · [真实 BF16 响应](math_rollout_transfer_probes.json)

## 固定诊断

训练前缀的三处有效入口补偿大部分写入实体，四个独立代码前缀的首选词元全部保留。对两处停止分差最低的前缀，Code 分别为 **−13.25、−11.00**，学生为 **−11.41、−9.09**。这两处即使已经接上正确答案，停止仍明显落后于继续词元，局部更新只能移动分差的一部分。[入口、停止和独立代码分布](math_rollout_transfer_probes.json)

| 模型 | 数字正确 / 32 | 非截断且正确 / 32 | 执行代码 / 32 |
| --- | ---: | ---: | ---: |
| 原 Code | 18 | 12 | 13 |
| 新版 Math | 17 | 16 | 12 |
| 手写配对 The/Let 学生 | 19 | 15 | 13 |
| 自然轨迹阶段学生 | 20 | 13 | 13 |

自然轨迹学生的原数字命中增加，完整正确比原 Code 多一道，比手写 The/Let 学生少两道。执行代码仍低于 14/32 的全量评测晋级线。[实机逐题和区间](math_rollout_transfer_scores.json)

## 独立 GSM-Hard 复查

根据题号哈希提前选出 96 题，排除与既有诊断、SVAMP、人工校准重复的题干和归一化连续八词。三份冻结权重按相同的分层 RoPE、贪心生成和数学词元上限各运行一次。这批题未参与选模型、拟合或原正式晋级。[选题、版本和完整设置（公开摘要）](math_rollout_gsmhard_lock.public.json) · [PAL 作者发布的 GSM-Hard 数据](https://github.com/reasoning-machines/pal/blob/9a51009fc45ab99b35955b49d89ba6091a904036/datasets/gsmhardv2.jsonl)

| 模型 | 数字正确 / 96 | 非截断且正确 / 96 |
| --- | ---: | ---: |
| 原 Code | 16 | 6 |
| 手写配对 The/Let 学生 | 14 | 6 |
| 自然轨迹阶段学生 | 12 | 4 |

自然轨迹学生相对原 Code 的数字正确率变化为 **−4.17 个百分点［−10.42, +1.04］**，非截断正确率变化为 **−2.08 个百分点［−6.25, +2.08］**。32 题上观测到的增益没有延续到这批难题。[配对与逐题结果](math_rollout_gsmhard_scores.json) · [独立复查脚本](../../scripts/eval_math_rollout_gsmhard.py)

## 复现

~~~bash
export PYTHONPATH=src:. OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.math_rollout_transfer verify-rollouts --device cuda:5
.venv/bin/python -m scripts.math_rollout_transfer construct --device cuda:5
.venv/bin/python -m scripts.math_rollout_transfer run --device cuda:5
.venv/bin/python -m scripts.math_rollout_transfer report
~~~

冻结的原始训练轨迹和 64 题完整输出位于 results/ifeval_fusion/math_rollout_transfer/。

独立复查将作者固定版本的 `datasets/gsmhardv2.jsonl` 保存为 `data/diagnostics/gsmhardv2.jsonl`。依次以 `freeze`、`run <模型名> --device cuda:设备编号` 和 `report` 调用 `scripts.eval_math_rollout_gsmhard`。模型名为 `olmo-code`、`math31-the-let-phase-on-code` 与 `math31-native-rollout-phase-on-code`。完整输出位于 `results/ifeval_fusion/math_rollout_gsmhard/`。[语料、模型和协议指纹（公开摘要）](math_rollout_gsmhard_lock.public.json)
