# 在旧新 Code 的低秩权重差内拟合真实分岔偏好

新版 Code 3.1 与旧版 Code 共用底座、结构和词元坐标。上一轮未放大的一维投影只在一个首次分岔提高约 0.008 logit，真实盲筛逐题同分。本轮在两版真实分岔上，以有限监督拟合最后四层 FFN 下投影的多维系数。投影结果一次写入实际权重，推理沿用原生模型入口。候选与对照各保有 **7,298,011,136 参数**。[前轮一维投影](../olmo_code_revision_paired_subspace/README.md) · [冻结协议（公开摘要）](plan.public.json)

## 可复算的构造与盲筛

把此前已公开的新旧 Code 原生比较用于本轮开发。共有 7 道旧版正确且 EOS、新版答错或触顶的真实分歧。两道是新版数字确实答错，一道正常结束、一道触顶。另五道是新版最终数字正确但触顶。每题取两路实际词元首次分岔之后的前 16 个词元或可用的较短部分，比较两条分支各自的平均逐词元对数概率。历史缓存只记录正常停止类型，重放中遇到轨迹末尾时统一补协议中的首个停止词元 100257。代码保护使用六条新版在官方 MBPP 程序上实际执行通过的续写，另保护四条新版正常结束且正确的数学路径。正式 GSM8K、GSM1k 与 HumanEval 的题面仅参与排除，所有构造原文和哈希均在协议中登记。[供体与锚的真实分岔（公开摘要）](plan.public.json)

最后四层对每层 FFN 输入先投影掉代码与算术保护样本的输入子空间，再从分岔位置的剩余状态取前六个右方向。每个方向的输出向量由原旧新下投影权重差乘该方向得到。使用冻结模型计算 24 个系数对新旧分岔优势的 VJP，做一次保护约束下的岭解。全部更新的连续 Frobenius 范数上限 0.40。匹配控制在保护子空间内选取与偏好梯度正交的随机系数，然后匹配实际 BF16 总平方位移。这同时提供同类低秩表示、同样保护条件和等实际剂量的控制。[拟合、对照及写回实现](../../../scripts/olmo_code_revision_branch_preference.py)

盲筛另从官方 SVAMP 保留 **40 道**前轮未用题，并冻结 **24 道**全新程序题。排除既有锁和并行保留组后，符合筛选规则的官方 MBPP 训练题为零，故本轮代码盲筛使用独立新编程序和逐条执行通过的参考断言。两位教师和两种实体使用同提示、同原生 BF16 解码、同数学 512 和代码 384 上限。四臂均在同一张共享 H100 上评质量。两任务的综合分取准确率等权平均，95% 区间按每任务配对重采样 10,000 次。候选晋级须同时超过两教师和同剂量对照，对新版综合差下界超过 0，并守住新版的正常结束数学和代码执行分数。[固定盲集及晋级门槛（公开摘要）](plan.public.json) · [官方 SVAMP](https://github.com/arkilpatel/SVAMP)

## 实际写回和开发回放

复用此前已生成的教师轨迹，本轮构造新发出 **0 个词元**。冻结 14 条分岔续写和 10 条保护续写，每遍共 **3,812 个输入词元**。构造共 5 遍、**19,060 个输入词元位置**，包含特征收集、导数、原模型实测及两实体实测。偏好使用 **213 个目标位置**，保护使用 **113 个目标位置**。只有 24 个局部系数参与 24 次 VJP，教师权重始终冻结。岭解的实测保护秩为 10、偏好秩为 7。[回放及系数审计](fit.json)

| 实际 BF16 写回指标 | 多维分岔偏好 | 同剂量随机方向 |
| --- | ---: | ---: |
| 平方位移 | 0.155960733 | 0.155960750 |
| 开发分岔旧−新对数概率间隔变化，nats/词元 | +0.005549 | −0.000172 |
| 提高间隔的开发题 / 7 | 7 | 4 |
| 保护续写均值变化，nats/词元 | −0.000694 | −0.000590 |
| 单条保护续写最大下降，nats/词元 | 0.005076 | 0.004239 |

两档实际平方位移的相对差约 **1.08 × 10⁻⁷**。线性代理预测定向候选提高 **0.005747 nats/词元**，写回回放与它基本一致。新教师原模型、定向和随机对照的旧续写平均对数概率更高的题数均是 **2/7**。开发分岔分数是在给定分岔前缀及后续已知词元时计分，实际生成效果由四臂盲筛判定。[定向实体](repair.json) · [等剂量实体](control.json) · [实际回放序列](fit.json)

逐块读取四份实体的原 BF16 下投影，旧版对新版的平方差总计 **0.997724**，四层逐层介于 **0.2440 至 0.2546**。原始权重值变化占这四块的 **55.35%**，定向和随机对照的写回分别占 **13.51%** 和 **14.08%**，总平方位移分别约为旧新原差的 **15.63%**。实际更新与整个旧新原差的余弦为 **0.00918、0.00529**。定向和随机对照的总剂量相同，零基第 28 和第 31 层分别合计用去两臂剂量的 **92.18%** 和 **81.21%**，层间分配随解出的方向变化。因此比较限定为总剂量和保护规则相同的两个实体。[两个冻结实体及分片哈希](repair.json) · [随机对照](control.json)

## 64 题独立盲筛

| 评测 | 新版 Code 3.1 | 旧版 Code | 多维分岔偏好 | 同剂量随机方向 |
| --- | ---: | ---: | ---: | ---: |
| SVAMP 原数字正确 / 40 | 36 | 33 | **39** | 38 |
| SVAMP 正常结束且正确 / 40 | 32 | 29 | 35 | **36** |
| 新编程序实际执行通过 / 24 | 11 | **12** | 11 | 11 |
| 原始两任务综合 | 67.92% | 66.25% | **71.67%** | 70.42% |

定向候选原始综合分相对新版提高 **3.75 个百分点**，配对 95% 区间 **[0, 8.75]**。相对旧版提高 **5.42**，区间 **[−3.33, 14.17]**。相对等剂量随机方向提高 **1.25**，区间 **[0, 3.75]**。计入正常结束时，定向候选对等剂量对照低 **1.25**，区间 **[−6.25, 2.50]**。新版对照的原始综合区间下界等于 0，固定晋级判定为 **未通过**。[四臂评分与原文 SHA-256](scores.json)

定向候选相较新版有 **19 道数学、1 道程序**的贪心词元轨迹改变。原数字数学是三胜零负，其中第 639 题从触顶错误变为 251 词元处正确结束，第 872 和 175 题从触顶错误变为触顶但数字正确。旧版答对其中两道，第 175 题两教师原本均错。另有两道从数字正确但触顶转为正确结束。定向与随机对照的 24 道程序均与新版逐题同分，随机对照也有两道数字新胜和四道完成新胜。这一盲筛观察到小幅定向收益，仍无法把收益与同剂量的普通权重扰动分开。新版轨迹（本地文件 `results/ifeval_fusion/olmo_code_revision_branch_preference/blind_new.json`） · 旧版轨迹（本地文件 `results/ifeval_fusion/olmo_code_revision_branch_preference/blind_old.json`） · 定向轨迹（本地文件 `results/ifeval_fusion/olmo_code_revision_branch_preference/blind_repair.json`） · 等剂量轨迹（本地文件 `results/ifeval_fusion/olmo_code_revision_branch_preference/blind_control.json`）

## 原全量协议的额外诊断

四臂判定封存后，单独冻结了同一 BF16 定向实体在 GSM8K 1,319 道和 HumanEval 164 道的额外诊断。以匹配同提示、同词元序列、同原生分层 RoPE 和执行判分的 Code 3.1 缓存作为主要配对参照，并在每次重采样重新比较 Code 3.1、旧 Code 和 Math 3.1 里的最高教师分数。原 64 题的晋级判定已冻结。全量成绩计算之前同时登记原样等剂量实体，严格匹配题目、词元、顺序、生成与判分，直接检验定向和随机扰动的差异。[全量诊断协议（公开摘要）](formal_protocol.public.json) · [等剂量追加登记](formal_control_registration.json)

| 原全量得分 | 新版 Code 3.1 | 旧版 Code | Math 3.1 | 多维分岔偏好 | 同剂量随机方向 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K 原数字正确 / 1,319 | **849** | 712 | 695 | 840 | 836 |
| GSM8K 正常结束且正确 / 1,319 | **726** | 471 | 529 | 721 | 716 |
| HumanEval 实际执行 / 164 | 77 | 74 | 67 | 77 | **78** |
| 原始两任务综合 | **55.66%** | 49.55% | 46.77% | 55.32% | 55.47% |

定向实体相较新版的 GSM8K 原数字为 **59 胜 68 负**，差 **−0.682** 个百分点，配对 95% 区间 **[−2.350, +0.986]**。HumanEval 有 **1 胜 1 负**，差 **0** 个百分点，区间 **[−1.829, +1.829]**。两任务综合差为 **−0.341**，区间 **[−1.521, +0.873]**，与逐次重采样取最高教师的比较一致。公开 SVAMP、GSM8K 和 HumanEval 的预训练重叠情况未知，项目内的题面隔离由各轮锁登记。SVAMP 64 题盲筛的提升未在原全量诊断中复现。[正式逐题归档哈希与结果](formal_scores.json)

定向相较随机同剂量对照的原始数学为 **77 胜 73 负**，差 **+0.303** 个百分点，区间 **[−1.516, +2.123]**。完成且正确的数学差 **+0.379**，区间 **[−1.213, +1.971]**。HumanEval 为 **1 胜 2 负**，差 **−0.610**，区间 **[−2.439, +1.220]**。两任务综合差 **−0.153**，区间 **[−1.521, +1.213]**。两臂分别在两张 H100 上运行，原生缓存的两次首选词元验证均通过，按相同题目和原评分逐题配对。以这次剂量和 7 条开发分岔构造，增大的局部偏好未带来超过随机同剂量的稳定综合收益。[等剂量正式结果](formal_control_scores.json) · [直接逐题比较](formal_control_comparison.json)

通用诊断已完成。在原 **14,256 道**英文选择题上，定向实体和同尺寸 OLMo 底座的三任务等权宏准确率为 **77.9608%** 和 **78.0209%**，差 **−0.0601 个百分点**，配对 95% 区间为 **[−0.2204, +0.0943]**。PIQA、ARC-Easy、HellaSwag 的差为 **−0.2720、+0.0421、+0.0498** 个百分点，每任务与宏均通过原保留门槛。该比较的基准是原 OLMo 底座，代码迁移的主比较仍使用 Code 3.1。[通用锁定协议](general_quality/protocol.json) · [通用判定与区间](general_quality/quality_gate.csv) · [逐题配对](general_quality/quality_gate_per_item.csv)

## 复跑

```bash
export PYTHONPATH=src:.
export HF_HUB_OFFLINE=1
.venv/bin/python scripts/olmo_code_revision_branch_preference.py freeze
flock -n /tmp/dry_disutil_20261218/cuda5.lease zsh -c '
  .venv/bin/python scripts/olmo_code_revision_branch_preference.py fit &&
  .venv/bin/python scripts/olmo_code_revision_branch_preference.py export &&
  .venv/bin/python scripts/olmo_code_revision_branch_preference.py blind --role new &&
  .venv/bin/python scripts/olmo_code_revision_branch_preference.py blind --role old &&
  .venv/bin/python scripts/olmo_code_revision_branch_preference.py blind --role repair &&
  .venv/bin/python scripts/olmo_code_revision_branch_preference.py blind --role control'
.venv/bin/python scripts/olmo_code_revision_branch_preference.py score
```

```bash
.venv/bin/python scripts/eval_olmo_code_revision_branch_preference.py freeze
flock -n /tmp/dry_disutil_20261218/cuda5.lease zsh -c '
  .venv/bin/python scripts/eval_olmo_code_revision_branch_preference.py run --device cuda:5 &&
  .venv/bin/python scripts/eval_olmo_code_revision_branch_preference.py report'
flock -n /tmp/dry_disutil_20261218/cuda7.lease \
  .venv/bin/python scripts/eval_olmo_code_revision_branch_preference.py general --device cuda:7
```

下列对照在定向全量评分存在前与定向臂并行启动，两臂均完成后计算直接配对。

```bash
flock -n /tmp/dry_disutil_20261218/cuda1.lease zsh -c '
  .venv/bin/python scripts/eval_olmo_code_revision_branch_control.py run --device cuda:1 &&
  .venv/bin/python scripts/eval_olmo_code_revision_branch_control.py report'
.venv/bin/python scripts/eval_olmo_code_revision_branch_control.py compare
```
