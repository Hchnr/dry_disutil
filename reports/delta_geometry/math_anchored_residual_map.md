# 从 Math3.1 底座向内移植 Code 的函数残差

原 Code 底座上的全层注意力投影在独立数学中少了两道非截断正确，已有 64 通道方案也未通过正式双任务评测。本轮以数学定稿较稳的 Math3.1 为底座，直接用 Code 教师在完整代码参考继续上的逐层响应，改写 Math3.1 原有 FFN 里的 down 矩阵。两臂均为 **7,298,011,136** 参数，并用同一权重自然生成全部任务。[上一轮独立对照](math_attention_phase_map.md) · [上一轮正式评估](math_code_channel_formal.md)

## 冻结构造和对照

构造数据共 1,209 个分词后的唯一输入词元，来自六个可执行 Python 参考解和六道完整算术推导。用于解矩阵的继续位置共 366 个，其中 163 个代码位置与 203 个数学位置。另留三条新程序参考和三条新算术参考测量完全未用于拟合的续写交叉熵。真实自由生成再使用两套完全独立的新编题，每套 12 道算术和 6 道函数题。四部分之间规范化精确重复、整段嵌入和共享八词均为零。训练与资格检查均未使用先前正式题或外部测试集。[数据与稠密实体配置](../../configs/math_anchored_residual_map.json) · [冻结词元和门槛（公开摘要）](math_anchored_residual_map_lock.public.json)

按层号 12、17、22、27 的顺序逐层拟合，从零计数。每一层重新以当前实体做原生分层 RoPE 前向，取 Math 的 SwiGLU 门控乘积作为下投影输入。代码目标取原 Code 教师在同一前缀的归一化 FFN 输出，先除以 Math 该层的归一化增益，再按当前 Math 的原下投影 RMS 调整幅度。这个目标保留教师的残差方向和学生的原径向尺度。数学保护目标则为未修改 Math 教师原下投影的输出。保护预算按域内词元均分，数学误差的总权重为代码的四倍。

闭式解在样本 Gram 矩阵上进行，有相对岭系数 **0.04**，每层 FP32 更新的范数上限是完整 Code−Math 下投影差的范数。每层写回原 BF16 权重，下一层按写回后的模型重新找实际作用状态。未保护臂用自己当前状态求同一代码目标，逐层匹配保护臂写回后的真实 BF16 位移能量。方法无参数增量，无运行时判断任务的逻辑。[逐层求解与 BF16 导出](../../scripts/math_anchored_residual_map.py)

## 实际位移和独立参考继续

四张下投影的真实 BF16 平方位移加总为 **1.15846** 和 **1.15890**，相差 **0.038%**。实际翻动坐标数为 89,566,717 和 89,056,648。保护臂的代码局部响应在四层分别转移了完整 Code 方向的 **12.8%、17.2%、20.2%、14.3%**。构造代码状态与 Code 的残差响应 RMS 距离缩短 11.6%–20.0%。同剂量未保护臂的四层代码方向分量约为 12.7%、16.3%、19.2%、14.1%。相对未保护臂，保护臂的数学状态局部 RMS 漂移减少约 33%–65%。这些是给定参考输入时逐层真实 BF16 写回的局部结果。[逐层位移和归一化响应](math_anchored_residual_map_fit.json)

| 独立参考继续的词元加权交叉熵，越低越好 | Math3.1 | 原 Code | 受保护 | 同剂量未保护 |
| --- | ---: | ---: | ---: | ---: |
| 三段程序，79 词元 | 0.433595 | 0.457762 | 0.435690 | 0.434789 |
| 三段算术，118 词元 | 1.413294 | 1.319677 | 1.411929 | 1.413349 |

拟合能拉近给定程序前缀上两位教师的层内函数作用。受保护候选的独立代码参考交叉熵比锚点高 **0.002095 nats/词元**，三条中两条提高、一条下降。原 Code 在三段固定程序参考上的平均交叉熵也高于 Math3.1。这批小样本显示，同一条参考实现的词元似然、教师的中间层仿真效果和自由生成执行是不同指标。[独立参考逐题交叉熵](math_anchored_residual_map_fit.json)

## 自由生成未通过联合晋级门槛

| 口径 | Math3.1 | 原 Code | 受保护 | 同剂量未保护 |
| --- | ---: | ---: | ---: | ---: |
| 开发数学原数字正确 / 12 | 10 | 8 | 9 | 9 |
| 开发数学非截断正确 / 12 | 7 | 5 | 7 | 6 |
| 开发数学触顶 / 12 | 5 | 7 | 5 | 6 |
| 开发程序执行 / 6 | 0 | 2 | 0 | 0 |
| 独立数学原数字正确 / 12 | 8 | 7 | 7 | 7 |
| 独立数学非截断正确 / 12 | 6 | 5 | 5 | 4 |
| 独立数学触顶 / 12 | 6 | 7 | 7 | 8 |
| 独立程序执行 / 6 | 0 | 1 | 0 | 0 |

受保护臂在两个分割都比同剂量未保护臂多完成一道正确数学。独立题相对原 Math 少一道非截断正确，差 **−8.33 个百分点 [−25.00, 0.00]**。其中一道从正确自然停止变为数字正确但触顶，另一道两者均触顶而候选的原数字提取变错。两个源模型各在自己擅长的任务占优。受保护候选在两个分割都未达到比原 Math 增加程序执行的预登记门槛。这轮能力结论来自两套新编题。[四个实体的逐题评分、配对区间和输出指纹](math_anchored_residual_map_scores.json)

两组共 12 道程序，保护候选的 11 道输出与 Math3.1 逐字一致，独立组 6 道全部相同。在原执行器截取的文本中，保护臂和 Math3.1 各有 2 道输出了预期的函数定义，两者的两个函数均未通过断言。原 Code 有 7 道输出了预期函数定义，其中 3 道执行通过。闭式拟合的 163 个代码位置中只有 6 个处在函数实现的第一个目标词元。观察到的主要失败发生在自然继续开始函数之前。[自由生成配对](math_anchored_residual_map_scores.json)

## 只补齐公开函数首行的反事实

在同一批已经评分的 12 道题重放原始词元，只在其后追加问题中公开的最短 `def name(args):` 和换行。追加 5–9 个词元，计入原 384 词元输出预算。模型仍自行生成全部函数体，使用相同早停判据和执行器。自由生成批次同时包含数学和代码，重放按分割只装入代码。CUDA 图早停仍每 16 个自由词元检查，因此检查位置相对原总长度有首行长度的偏移。实际 48 次重放的最长输出是 105 词元，全部在预算内结束。[反事实词元清单（公开摘要）](math_anchored_function_entry_lock.public.json) · [反事实逐题结果](math_anchored_function_entry_scores.json)

| 模型 | 自然输出预期函数定义 / 12 | 自然执行通过 / 12 | 固定函数首行后执行通过 / 12 |
| --- | ---: | ---: | ---: |
| 原 Math3.1 | 2 | 0 | 4 |
| 原 Code | 7 | 3 | 6 |
| 受保护候选 | 2 | 0 | 4 |
| 同剂量未保护候选 | 2 | 0 | 4 |

三份 Math 系检查点在固定首行后通过的是完全相同的四题。保护和未保护实体的 12 份输出逐字相同，与原 Math 则有 10 份相同。原 Code 通过这四题，还多通过两道。因此这 12 道题中，原 Math 的自由执行失分既有函数入口问题，也有真实实现差异。原 Math 本身在给定入口后就能解四题，闭式权重映射没有新增其中任何一道。该反事实是对现有题的机制复查。HumanEval 的原任务本来提供函数首行，把这里自然与强制之间的差异外推成 HumanEval 改善没有依据。[核验脚本及原执行方式](../../scripts/audit_math_anchored_function_entry.py) · [原 HumanEval 正式协议](math_code_channel_formal.md)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.math_anchored_residual_map freeze
.venv/bin/python -m scripts.math_anchored_residual_map construct --device cuda:4
for name in olmo-math31 olmo-code math31-code-residual-protected math31-code-residual-unprotected; do
  .venv/bin/python -m scripts.math_anchored_residual_map evaluate "$name" --device cuda:4
done
.venv/bin/python -m scripts.math_anchored_residual_map report
.venv/bin/python -m scripts.audit_math_anchored_function_entry freeze
for name in olmo-math31 olmo-code math31-code-residual-protected math31-code-residual-unprotected; do
  .venv/bin/python -m scripts.audit_math_anchored_function_entry run "$name" --device cuda:4
done
.venv/bin/python -m scripts.audit_math_anchored_function_entry report
~~~

两份同参权重实体在 `/tmp/dry_disutil_20261218/math_anchored_residual_map/`。144 条自由生成和 48 条仅固定签名的真实输出位于 `results/ifeval_fusion/math_anchored_residual_map/`，输出和任务锁的 SHA-256 均保存于结果 JSON。
