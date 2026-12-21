# 同一输入状态上的 Math 到 Code 中层 FFN 映射

以原生 OLMo 3.1 Code 为学生起点，从同底座 Math 3.1 选择实际正确结束的解题轨迹。此前只用四层末端 FFN 争取旧 Code 轨迹的 24 系数偏好在 GSM8K 和 HumanEval 全量上未见优势。两位 3.1 专长教师在长预算 MATH-500 上各有独有正确。这次研究更早的 FFN 计算能否提供可保持到自由生成的变化。[上一轮正式比较](../olmo_code_revision_branch_preference/README.md) · [两位专长教师的长轨迹](../math500_teacher_complementarity/README.md) · [新版少样本 TF-OPD 对照](../tf_opd_code31_reference/README.md)

## 构造与同预算对照

重用历史非正式的原生配对，数学正例要求 Math 正确且正常结束，Code 未通过同一条件。使用 4 条长 MATH-500 和 4 条正式测试之外的 GSM8K 训练题。按原数字分，Code 有 5 条真正答错、1 条数字正确但触顶、2 条数字正确且正常结束但没有通过长窗的严格显式判分。每条最多录入首个不同词元之后 512 词元。每条路径使用 16 个位置，包括预测两位教师首个不同词元的共同前缀，以及分岔后的固定间隔位置。保护状态来自 8 条 Code 实际执行通过的程序，其中 3 条是 Code 独有通过，另有 4 条 Code 正确自然结束的算术和 8 条正例对应的 Code 原续写。正式 GSM8K、HumanEval 和 GSM1k 题用于排除查重。[冻结选例与权重配置（公开摘要）](plan.public.json)

只修改零基第 7、15、23 层 FFN 的下投影。对每层的同一个 Code 状态 $z$，测量 Math 与 Code 原生 SwiGLU 输出的差 $Y=M(z)-C(z)$。修改前的 Code 下投影输入记为 $X$。先把 $X$ 投影到程序与错误路径保护状态的零空间，用 $Y$ 的前 16 个奇异方向、固定岭强度 0.025 和固定目标倍率 1.8 求闭式线性权重修补。每张矩阵写回前的更新 Frobenius 范数上限为 0.65。实体保留全部 **7,298,011,136** 参数，最后八层和输出头使用 Code 3.1 原权重，实际部署用原生模型入口。[闭式解与物理权重导出](../../../scripts/olmo_math_code_middle_transport.py)

同剂量对照保留每道题的预测位置结构、完全相同的保护输入以及实际 Math 输出差集合，将响应的题目对应关系循环错排一位。逐矩阵按实际 BF16 写回后的平方位移匹配，容差 0.1%。该比较检验获得成功路径的正确任务条件对应能否改善结果。[预冻结限制（公开摘要）](plan.public.json)

## 实际 BF16 回放

冻结的构造复用原已生成词元。本轮新发出教师词元 **0**。一次采集共 28 条输入、**12,452 个词元**，使用 128 个监督位置和 208 个保护位置。原 Code 和两实体各重放原始分岔共同前缀一次，每遍另计 851 输入词元。构造和回放累计 **15,005 个输入词元位置**，整模反向及 VJP 均为 **0**。[拟合回执](fit.json)

| 零基层 | 定向平方位移 | 错排平方位移 | 定向输出响应与 Math 差值余弦 | 错排响应余弦 |
| --- | ---: | ---: | ---: | ---: |
| 7 | 0.218130519 | 0.218130570 | 0.872 | 0.493 |
| 15 | 0.140711172 | 0.140711220 | 0.886 | 0.494 |
| 23 | 0.114198083 | 0.114198084 | 0.830 | 0.288 |

低秩近似保留三层目标差能量的 **76.7%、79.1%、69.5%**。总实际平方位移为 **0.473039774、0.473039874**，改变的存储坐标分别约 **5,386 万、5,584 万**。三层同输入的 Math 输出差 RMS 随深度从 **0.000662** 增至 **0.003705** 和 **0.015972**。原始分岔位置上，定向实体对 Math 实际首词元的相对优势 **8/8** 提高，平均 **+0.1282 logit**，错排为 **+0.0415**。写回后两臂的 Math 首词元分差仍全为负。输出响应余弦和首分岔分差都是在固定前缀上的直接实测。[逐层矩和原生回放](fit.json)

逐块读取两位教师在相同三层的原生 BF16 矩阵，以 FP32 相减后累计平方和。三层 down 的原始教师差分别为 **0.196774、0.198437、0.196948**，改变的坐标分别为 **50.94%、51.18%、50.54%**，相对各自 Code 权重的差值范数在 **0.299%–0.304%**。同三层 gate、up 的教师差平方和介于 **0.1891–0.1965**，同样接近。对同一批 8 条轨迹、128 个序列位置，每层两位教师都接受 Code 在该层的相同 MLP 输入 $z_l$，并计算 128×4,096 个下投影输出元素的差值 RMS。三层输入状态 $z_l$ 各自不同，响应 RMS 跨层相差约 **24.14 倍**，原 down 权重差能量只相差约 **0.85%**。此次定向写回总平方位移约为三层完整原下投影差的 **79.9%**。[权重来源与固定输入（公开摘要）](plan.public.json) · [真实响应](fit.json)

## 全新留出

数学使用原官方 MATH-500 的另 40 道难度 3–5 标量题。作者答案与最后一个方框值必须相等，题面排除项目此前使用的题及长预算教师互补性调查中的历史 64 题。程序是 20 道固定新编题，全部参考实现先通过其断言。统一使用实际 BF16 分层 RoPE、确定性贪心，数学上限 1,536 词元、程序上限 384 词元。主要数学分同时要求真实 EOS 与最后显式数字正确，主要代码分取原执行器断言通过数。晋级要求综合超过两位教师和同剂量对照，对每轮重采样中最高教师的配对 95% 下界大于零，并守住 Code 3.1 的代码通过数。[留出锁与评分规则（公开摘要）](plan.public.json) · [MATH-500 官方发布](https://github.com/openai/prm800k/blob/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/math_splits/test.jsonl)

| 独立盲测 | Code 3.1 | Math 3.1 | 中层定向 | 同剂量错排 |
| --- | ---: | ---: | ---: | ---: |
| MATH-500 原数字正确 / 40 | 25 | 21 | **27** | 24 |
| MATH-500 EOS 且显式正确 / 40 | **23** | 18 | 22 | 21 |
| 新程序实际执行 / 20 | **5** | 4 | 4 | 4 |
| 严格数学与代码等权综合 | **41.25%** | 32.50% | 37.50% | 36.25% |

定向相对重采样中较强教师的综合差 **−3.75 个百分点**，95% 配对区间 **[−11.25, +2.50]**。相对同剂量错排为 **+1.25 [−2.50, +5.00]**。单看严格数学，定向相对 Code 为 **−2.50 [−12.50, +7.50]**，相对错排为 **+2.50 [−5.00, +10.00]**。定向相对 Code 的程序差为 **−5.00 [−15.00, 0.00]**，定向与错排的程序逐题判定相同，尽管有四道程序的贪心词元不同。按预锁门槛，候选未晋级，验证止于本轮 240 条原生续写。[冻结综合判定](scores.json) · [分任务逐题配对](paired_intervals.json)

两位教师严格数学共同通过 16 道，Code 独有 7 道、Math 独有 2 道，两教师正确题的并集为 25/40。定向更新相较 Code 3.1 新增 4 道、丢失 2 道原数字正确。4 道新增中只有 1 道同时达到显式正确和 EOS，另有 1 道原数字已经正确的题新增严格通过。定向接住 Math 的 1 道独有严格正确题，另 1 道则恢复数字但仍触顶。局部真实分岔改善转成了部分新题的数值正确，当前规模下仍缺少稳定的自然完成和联合收益。Code 原文（本地文件 `results/ifeval_fusion/olmo_math_code_middle_transport/blind_code31.json`） · Math 原文（本地文件 `results/ifeval_fusion/olmo_math_code_middle_transport/blind_math31.json`） · 定向原文（本地文件 `results/ifeval_fusion/olmo_math_code_middle_transport/blind_repair.json`） · 错排原文（本地文件 `results/ifeval_fusion/olmo_math_code_middle_transport/blind_control.json`）

代码唯一相对 Code 的失分题 `trimmed_row_sums` 要求逐行去掉两端后求和，题面没有直接写明返回列表，冻结断言要求逐行结果。定向代码生成一个总值，并把不足三项的行也加入总值，与题目明确给出的短行规则冲突。程序结论适用于这批新编题及其原断言。公开 MATH-500 的预训练重叠情况未知，项目内隔离覆盖已登记试验。[原盲测题面和断言（公开摘要）](plan.public.json)

## 复跑

~~~bash
export PYTHONPATH=src:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/olmo_math_code_middle_transport.py freeze
flock -n /tmp/dry_disutil_20261218/cuda5.lease zsh -c '
  .venv/bin/python scripts/olmo_math_code_middle_transport.py fit &&
  .venv/bin/python scripts/olmo_math_code_middle_transport.py export &&
  for role in code31 math31 repair control; do
    .venv/bin/python scripts/olmo_math_code_middle_transport.py blind --role "$role" || exit $?
  done'
.venv/bin/python scripts/olmo_math_code_middle_transport.py score
.venv/bin/python scripts/report_olmo_math_code_middle_transport_pairs.py
~~~
