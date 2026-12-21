# 在原生缓存状态中定位教师权重的分岔影响

固定 OLMo 3.1 的现有等参融合，重放原训练侧的 **480 道代码题**。这批题已经有 4 个支持 Code 教师、6 个支持 Math 教师的单词元因果分岔。选择 12 个来自成功代码的普通词元作保护检查。在命中的 22 个位置，通过原 BF16 CUDA 图暂时替换一段下投影权重，保持原先已经形成的 K/V 和预测输入词元。每次恢复原权重后重跑同一步，整批完整词表逐位一致，最终 480 道的全部词元、停因和判分都复现。两位教师只替换现有矩阵，物理结构和参数量不变。[固定分岔与范围](protocol.json) · [独立扩展批次的逐状态复验](extension.json)

## 哪些层能翻转当前词元

表中分母是原来由该教师提供了因果分岔的题数。每次只替换对应区间的下投影，两位教师各自完整替换 32 层也作对照。

| 替换范围 | Code 教师支持的目标成为首选 | Math 教师支持的目标成为首选 |
| --- | ---: | ---: |
| 1–8 层 | 0/4 | 0/6 |
| 9–16 层 | 0/4 | 0/6 |
| 17–24 层 | 1/4 | 0/6 |
| 25–32 层 | 3/4 | 0/6 |
| 全 32 层 | 3/4 | 0/6 |

上述同来源教师的每个条件均保留 12 个普通代码位置的原首选。使用其他分岔选出一个八层区间，再预测被单独排除的分岔，正确教师为 **3/10**，同区间替换另一位教师也有 **2/10**。三次命中都来自 Code 支持的分岔，目标分差增加 **0.0234、0.0625 和 0.0625 logit**。这个结果未通过写出融合实体的预锁门槛。它将三个已知的近并列位置定位到后八层下投影的作用范围。[逐区间结果和留一冻结口径](aggregate.json) · [工程晋级协议](analysis_protocol.json)

## 当前词元与缓存历史各用哪份权重

对同样十个分岔，强制使用相同完整前缀和原生增量步骤。在每种已缓存历史上分别使用两份当前权重，得到四组。原融合的完整 BF16 词表向量与此前原队列在 **10/10** 个分岔逐位一致。后八层结果如下，较早的前八层四个条件均为 0/10。[历史、当前及逐位核对](history_factorial/result.json)

| 历史下投影 | 当前下投影 | 目标成为首选 |
| --- | --- | ---: |
| 原融合 | 原融合 | 0/10 |
| 原融合 | 教师 | 3/10 |
| 教师 | 原融合 | 2/10 |
| 教师 | 教师 | 1/10 |

两个 Code 分岔上，单独替换缓存历史或当前一步各使目标相对原首选增加 **0.0625 logit**。同时替换时，真实边际回到原来的 **0.0000 logit**，两次都保持原首选。这里的历史作用包括早先同一个缓存中较深层的 K/V 变化。对当前一步得到的局部增益，直接把相同的权重用于前缀和当前步骤会改变结果。

把干预拆成门控与上投影、下投影、全部三个 SwiGLU 矩阵后，在前八和后八层做相同四格。门控与上投影单独替换时两位教师的目标成为首选均为 **0**。全部三个矩阵合在一起时，后八层的翻转计数仍为 **3、2、1**，与只替换下投影相同。六个 Math 支持位置仍然没有翻转。这个定位只覆盖已知训练分岔，未评测新学生的整题表现。[SwiGLU 分解、全词表对照与逐案交互](history_factorial/swiglu_components/result.json)

## 用其他题的历史状态约束实际权重

对每个待测分岔，拟合时整条排除其题目和轨迹。从同一教师其余题的原生前缀，每题取最多 12 个提示位置和分岔前最多 8 个已发词元位置。由这些真实 SwiGLU 输入求行空间的正交投影 (P)。后八层下投影的候选为 (W_A+(W_D-W_A)(I-P))，其中 (W_A) 为原融合、(W_D) 为对应教师。对照等比例缩放原始教师差，逐矩阵匹配实际 BF16 平方位移，最大相对差 **0.0667%**。两臂用相同的强制前缀和原生 CUDA 图复算。[历史输入冻结与实际 BF16 剂量](history_factorial/history_projected_down/result.json)

在 80 个留出题和层的组合中，以原始教师改量为参照，实际 BF16 投影后的早期历史输出平方能量中位为 **50.71%**，同剂量比例对照为 **99.76%**。逐组合计算定向和对照的比值再取中位为 **50.86%**。当前分岔位置沿完整教师响应方向的投影中位保留 **62.38%**。同时在历史和当前步骤应用同一权重时，定向翻转 **2/10**、同剂量对照 **1/10**。若只应用于当前，分别翻转 **1/10 和 3/10**。减少历史扰动带来了一个额外的留一分岔，但每折各自构造权重，结果只证明这个保护子空间能迁移到未参与拟合的前缀。[逐题边际及层级能量](history_factorial/history_projected_down/result.json)

## BF16 写回后的约束残差

以固定题目 ID 从两位教师各取一个分岔，检查第 25 和第 32 层。保护子空间仍完全由本题之外的历史激活计算。在浮点权重上，训练历史的平方扰动小于原始教师改量的 **6.4×10⁻¹⁰**。直接写到 BF16 后回升到 **8.95%–63.94%**。做两次固定反馈时，每次从实际 BF16 写回测出保护方向残差，将它投回浮点权重的同一个保护空间再舍入。四处的训练历史平方扰动回到 **0.93%–25.78%**，留出前缀的扰动也都下降。与此同时，当前状态沿原教师方向的分量在四处都低于第一次直接写回。这里已经收集了实际张量的舍入结果，局部约束变好与当前决策增益分别计量。[四个真实权重切片的反馈前后值](history_factorial/history_projected_down/bf16_rounding/result.json)

将已定的两次反馈用于全部十个留一分岔后，80 个留出题层组合的历史平方扰动中位，从完整原教师增量的 **50.71% 降到 30.46%**，当前状态沿教师方向的响应投影从 **62.38% 降到 33.02%**。定向和新版比例对照的逐层实际 BF16 剂量最大相差 **0.0425%**。当历史和当前同时应用该版本时，定向为 **0/10**、匹配剂量的比例对照为 **2/10**。无反馈定向原为 **2/10**。因此这个具体修正改善了保护空间的量化误差，也削弱了有用的当前决策响应。本轮没有拿它生成一个正式候选。[全队列留一复演、BF16 剂量和逐层作用量](history_factorial/history_projected_down/bf16_rounding/native_replay/result.json)

Weight Patching 已用替换同构模型的部件定位指令行为，本轮把权重干预放进数学和代码教师融合的真实 BF16 决策中，区分已缓存历史和当前计算的作用，并用恢复原轨迹及留一检验限制解释范围。[Weight Patching 原文](https://arxiv.org/html/2604.13694v1)

## 复现

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m scripts.audit_olmo31_native_fork_down_bands freeze
.venv/bin/python -m scripts.audit_olmo31_native_fork_down_bands run cuda:0 seed fit extension
.venv/bin/python -m scripts.report_olmo31_native_fork_down_bands report
.venv/bin/python -m scripts.audit_olmo31_fork_weight_history run cuda:0
.venv/bin/python -m scripts.audit_olmo31_fork_swiglu_components run cuda:0
.venv/bin/python -m scripts.audit_olmo31_history_projected_down run cuda:0
.venv/bin/python -m scripts.audit_olmo31_projected_history_rounding run cuda:0
.venv/bin/python -m scripts.audit_olmo31_history_feedback_replay run cuda:0
```
