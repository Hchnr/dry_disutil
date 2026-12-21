# 少样本 FFN 宽度分配 · 2026-12-18

[首轮项目结论](../../docs/design/v0.0.1_kickoff/conclusion.md) · [冻结比较及修正说明](../compression_reference/README.md) · [融合增量的独立实验](../delta_geometry/README.md)

进一步排查发现变宽加载器默认也会把 RoPE 位置频率转为 BF16。下方冻结复核表采用修复后对同一权重的重新评分。历史分数和修正前重跑仍可用于核对。随后各开发实验中的变宽结果要按其加载器精度解读。[修复后正式分数](rope_replay/holdout.csv) · [修复前复跑](replay/holdout.csv)

同一个教师、相同的总参数量和 2,048 个校准 token，只改变各层 FFN 宽度。对 Qwen2.5-0.5B 和 SmolLM2-360M，按**单层宽度改动引起的最终输出 KL**分配预算，比均匀裁剪降低了 PG-19 的困惑度。这个方向通过同一测试集的导出修正复核，两组学生仍有显著的教师差距。

## 固定预算的复核成绩

只改 SwiGLU 的三个投影，保留残差宽度、注意力、层数与分词器。每个对照都导出并独立加载。Qwen 减参 10.03%，所有学生 444,487,552 个参数。SmolLM2 减参约 9.78%，所有学生 326,431,680 个参数。

| 模型 | PG-19 教师 | 均匀宽度 | 按局部 MSE | 按输出 KL | KL 相对均匀的 PPL 变化及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 20.85 | 28.94 | 30.93 | **26.97** | **−6.81% [−7.25%, −6.37%]** |
| SmolLM2-360M | 14.39 | 21.20 | 22.97 | **17.24** | **−18.72% [−20.16%, −17.50%]** |

ARC-Challenge 的 1,172 道题上，KL 方案相对均匀宽度的差值为 Qwen **+1.88 个百分点 [−0.09, +3.92]**、SmolLM2 **+0.43 个百分点 [−1.79, +2.73]**。目前能确认语言建模改善。相对教师，两组的困惑度仍高 **29.35%**、**19.76%**。

初次冻结后发现，程序从第二个候选宽度起，最终导出掩码把四篇的首位置统计与最后一个留一折的正文统计混用。各折真正用于比较的候选掩码符合留一规则，因此修正前后的两条输出 KL 宽度向量一致。修正后独立导出、逐张量重载、重新复核 PG-19 和 ARC-Challenge。初次数据继续保留。修正属于在已评分测试集上的回放，和首次封存的结果分开报告。

[每项分数和区间](rope_replay/holdout.csv) · [锁定的修正权重和语料哈希](../../configs/compression_replay.json) · [初次冻结成绩](../compression_reference/holdout.csv)

## 为什么局部误差会选错层

对四篇校准文本，每次用三篇按估计输出能量选通道，用第四篇测删除通道的代价。对每层、每个候选宽度都估两种曲线。一种在本层前馈输出上测相对均方误差，另一种只改这个 FFN，再经过后续全部层测教师分布到学生分布的 KL。整数动态规划在相同总宽度下分别求最小总成本，部署掩码用四篇完整文本重算。

在均匀学生的宽度档，跨层比较局部 MSE 与最终 KL 的 Spearman 相关为 Qwen **−0.243**、SmolLM2 **−0.198**。两组模型的局部指标在本轮都给出了反向偏差，并在书籍文本上选出比均匀裁剪更差的方案。这是当前两种小模型、给定剪法与样本的测量。四篇的每个验证折重复使用同一个教师，跨层相关没有当作独立重复试验。

另用两组四段校准种子比较留一和合并评分。最终学生的掩码都用完整四篇构造。第一组中，留一评分使 Qwen 开发集 PPL 从 **24.76 降到 24.00**，相对变化 −3.05% [−4.39%, −1.78%]。第二组从 **24.16 到 24.14**，变化 −0.07% [−0.82%, +0.68%]。同样的输出 KL 在两个种子上都有受益点，留一相对合并评分的额外收益会随选段变化。

Qwen 和 SmolLM2 原始网格的校准共用 125 和 229 次前向批次，含采集、逐宽度干预及三种布局的联合对照。它们都只读取同样的 2,048 个独立 token。变量宽度学生仍用标准稠密矩阵。模块形状按配置中的 `intermediate_sizes` 重建，具体见加载器。推理不读取教师或校准语料。

[每层成本及中选宽度](layer_curves.csv) · [跨层相关](cross_layer_rank.csv) · [实现和加载器](../../src/drydistill/width_search.py)

## 与强基线和原验收协议的对照

同样只用四段文本，按 LayerTrim 的块影响评分选部分层并均分其删减量。各层宽度按 128 对齐，补齐到相同整数参数预算。沿用该论文的通道能量评分，本轮使用 WikiText-2 校准文本。PG-19 开发集上，Qwen 的块影响方案为 **26.37**，KL 方案为 **27.03**。SmolLM2 上分别为 **18.88** 和 **17.49**。进一步给 Qwen 的 KL 搜索加入更窄和不裁剪的选项，PPL 到 **25.50**，再用联合交换把校准 KL 降低后，开发 PPL 回升到 **26.14**。宽网格开发实验需要在新测试集上独立确认。

按 v0.0.1 的 WikiText-2 测试集与三项通用任务协议，Qwen 的 KL 布局减参 10.03% 后为 **15.79 PPL、53.60% 均分**。相同预算下，块影响基线为 **16.14、53.25%**。KL 布局相对该基线的均分差为 +0.35 个百分点 [−0.44, +1.17]。在减参 5.01% 的宽网格探索上加入以原保留权重为中心的补偿，PPL 为 **13.73**、通用均分 **56.60%**，教师为 **12.93、60.12%**。该探索使用修正之前的宽度导出掩码。两档与保效要求仍有差距。

在参数量更大的 Qwen2.5-1.5B 上，使用同样的 2,048 个校准 token 并减参 **9.63%**，PG-19 开发集教师、均匀宽度、局部 MSE、输出 KL 的 PPL 分别为 **14.73、18.78、20.38、18.01**。KL 相对均匀下降 **4.10% [−4.85%, −3.39%]**。这是固定分词器下的规模复验，仍需要多项下游和更大模型的结果。[1.5B 开发比分](qwen15b_pg19.csv)

OLMo 3 7B 是一个规模和架构都变化的反例。减参 **9.66%**，PG-19 开发集的教师、均匀宽度、局部 MSE、输出 KL 的 PPL 分别为 **16.39、19.01、18.89、19.51**。KL 相对均匀上升 **2.59% [+2.04%, +3.16%]**。局部 MSE 和输出 KL 的跨层排序相关为 −0.127。仅凭两个量的排序不同，无法判断选哪一套宽度更好。收窄 KL 搜索网格后得到 19.34，提高输出位置采样密度得到 19.29，两种改动的 PPL 均高于均匀宽度。OLMo 的归一化位置也有差异，该对照没有单独识别它的影响。[7B 开发比分](olmo7b_pg19.csv) · [网格与采样位置对照](olmo7b_probe_positions.csv)

[原协议及题目配对区间](legacy_protocol.csv) · [Qwen 开发集](block_influence_pg19_qwen.csv) · [SmolLM2 开发集](block_influence_pg19_smollm2.csv) · [Qwen 宽网格](wide_grid_pg19.csv) · [等预算块影响基线](../../scripts/block_influence_baseline.py)

同样 2,048 个 token 和 FFN 参数预算下，另跑了官方 OSSCAR 求解器的 SwiGLU 适配。固定 OSSCAR 的通道选择和重建过程，仅换成按 KL 分配的层宽，两个模型的 PG-19 开发 PPL 分别比 OSSCAR 均匀宽度低 **13.36%** 和 **12.61%**。说明布局收益可迁移到另一种权重构造方法。当前小预算下，固定 KL 层宽时简单激活选配的 PPL 仍低于 OSSCAR，ARC-Challenge 也没有显示一致的布局增益。[等预算 OSSCAR 实验、区间和复跑](../osscar_reference/README.md)

## 降低搜索成本

单层干预只需要重跑该层和后续层。实现先保存教师的层入口残差、位置与注意力参数，再按候选替换对应的 FFN 输出。Qwen 在相同 120 个宽度干预上，加上共享前向和联合对照，解码层调用由 **3,000 次降为 1,620 次**。120 组逐折指标完全一致，三份导出权重的 SHA256 一致。

将每折排序复用于所有嵌套宽度后，在同一张共享 H100 上交错重跑三次。校准搜索耗时中位数在 Qwen 上由 **3.00 秒降为 2.10 秒**，在 SmolLM2 上由 **5.37 秒降为 3.42 秒**。这项计时含前缀缓存建立和宽度评分，排除下载、训练文本编码与权重导出，两组的每个 KL 值仍完全相同。[同卡计时](suffix_timing_nested.csv) · [计时命令](../../scripts/bench_width_search.py)

共享 Fisher 草图复用对教师的反向向量积来估计不同布局的 KL。两组模型各用 32 次向量积，估计曲线与真实单层干预的排序相关为 **0.967、0.934**，按加和分配得到的开发集 PPL 比逐格真 KL 方案分别高 **0.24%、0.34%**。草图估计的跨层联合项曾把两组的实际校准 KL 都带偏，当前保留精确干预用于关键候选。草图需要反向计算，尚未稳定缩短墙钟时间。所有构造都无梯度更新。[Fisher 实验和局限](../fisher_width/README.md)

部署测量使用同样的 BF16 稠密推理。三次交错复跑中，Qwen 的首 token 延迟中位数从 14.88 ms 降到 14.40 ms，解码从 73.82 到 74.11 token/s，SmolLM2 的吞吐变化也很小。报告保留单次结果，暂不据此宣称同质量推理加速。[推理测量](inference_timing.csv)

## 首位置机制的反事实

原始 Qwen 纯激活能量学生的开发 PPL 是 **26.043**。每层都把位置 0 的学生残差流替换成同一输入下的教师残差流，PPL 为 **26.027**。剔除三种干预所在的查询位置后，相对原学生的逐 token NLL 差为 **−0.000261**，配对区间 **[−0.001368, +0.000855]**。教师与原学生的差为 −0.272536。分层恢复位置 0，以及每层恢复位置 8 或 32，都未显示足以解释整模损失的改善。

完全忽略首位置并删除、重建通道时，PPL 升到 39.58。单独给首位置加线性等式约束并用正文拟合，在相同全位置能量选集上得到 26.40，普通保留权重为中心的岭回归得到 26.09。首位置统计应予核查，直接恢复它在这个学生中只挽回很小一部分损失。

[干预表](prefix_intervention.csv) · [同选集回归和额外探针对照](development.csv)

## 同源迁移与数据来源

把修正后的基座版宽度向量与通道集合直接用于指令版权重。构造目标学生使用 **0 个目标校准 token、0 个目标样本前向**。源映射用 2,048 个基座校准 token，已计入方法成本。相同 444,487,552 个参数，在 32 段 512-token WikiText-2 开发文本上得到以下分数。

| Qwen 指令版 | 开发集 PPL |
| --- | ---: |
| 完整教师 | 21.85 |
| 指令版自身做宽度搜索 | 26.89 |
| 按同编号复用基座宽度与掩码 | **26.67** |
| 固定基座宽度，打乱保留通道编号 | 39.95 |

26.67 与 26.89 是 Qwen 开发集上的点估计。相同宽度下重排通道带来的退化，提供了编号对应确有功能含义的证据。完全用词表均匀 ID 或由教师生成 2,048 个 token 的早期探索仍落后于真实语料。教师生成还额外使用 511 个增量前向批次。这部分探索沿用修正前的导出掩码，未用于任何冻结比较。

PG-19 开发集也观测到一致的量级。Qwen 指令版自身校准的 PPL 为 **28.78**，复用基座掩码为 **28.73**，打乱后为 **39.20**，原教师为 **22.09**。

独立的 SmolLM2 家族复现了这个结果。以相同宽度减参 9.78%，移植基座掩码和目标自身校准的 PG-19 开发 PPL 为 **19.389、19.379**，配对比值 **1.0005 [0.9964, 1.0046]**。WikiText-2 的两者分别为 **15.670、15.774**，完整目标模型为 **13.103**。ARC-Challenge 迁移相对自身校准为 **+2.34 个百分点 [−1.34, +6.02]**。这支持在同源版本间复用布局和保留索引。无样本约束针对目标模型，构造供体时付出的 2,048 个 token 仍计入总成本。

[Qwen 开发集](development.csv) · [Qwen PG-19](transfer_pg19.csv) · [SmolLM2 配对得分](../compression_reference/smollm2_transfer_contrasts.csv) · [迁移工具](../../scripts/transfer_channels.py)

## 相关工作与证据边界

LayerTrim 已用门控后输出能量评分和保留注意力的原生 FFN 缩宽。其预算优先安排到块输入输出方向变化较小的若干层。LEMS 已用最终 logit KL 测量低秩压缩敏感度，再经整数分配和整网复核。SPDY 也已有资源约束下的动态规划与局部调整。此处的可核验区别是用四篇文本做逐篇留一的原生 FFN 缩宽、观察完整候选宽度的真实干预曲线，并直接复现同宽度下局部评分与输出评分的差别。[LayerTrim](https://arxiv.org/html/2610.19121v1#S3.SS2) · [LEMS](https://arxiv.org/html/2610.32878v2) · [SPDY](https://proceedings.mlr.press/v162/frantar22a.html)

首位置的先验来自已有位置校准和首位置 KV 保持工作。闭式首位置约束、保留权重为中心的拟合、直接恢复教师残差流各自验证不同问题。当前证据适用于这里的固定学生、查询位置和评测；没有证明低数据方法达到教师保真，也没有在同预算下超过所有公开强方法。[位置校准](https://aclanthology.org/2025.findings-emnlp.1054/) · [IntactKV](https://aclanthology.org/2024.findings-acl.460/) · [GRAIL](https://proceedings.mlr.press/v328/tang26a.html)

## 复跑

从仓库根目录执行。语料与源权重下载及校验沿用项目配置。基准脚本按已保存的校验值读取测试集。

```bash
export PYTHONPATH="$PWD/src"
python -m drydistill.width_search --device cuda:0 \
  --results results/width_search_corrected --output artifacts/width_search_corrected
python -m drydistill.width_search --device cuda:0 --suffix-replay \
  --results results/width_search_corrected --output artifacts/width_search_corrected
python -m drydistill.width_search --device cuda:0 --model smollm2-360m --width 2176 --step 128 --depth 3 \
  --results results/width_search_corrected --output artifacts/width_search_corrected
python scripts/transfer_channels.py \
  --source artifacts/width_search_corrected/qwen_4096_kl --target data/models/qwen-instruct \
  --output artifacts/channel_transfer_corrected --results results/channel_transfer_corrected
python scripts/run_compression_holdout.py --config configs/compression_replay.json \
  --model qwen --device cuda:0 --output results/width_search_corrected/replay
python scripts/run_compression_holdout.py --config configs/compression_replay.json \
  --model smollm2 --device cuda:0 --output results/width_search_corrected/replay
python scripts/report_compression_holdout.py --config configs/compression_replay.json \
  --root results/width_search_corrected/replay --output reports/width_search/replay
python scripts/report_width_search.py
```

冻结清单包含本次产物的映射时间等元数据摘要。重新导出后应单独生成包含新文件摘要的运行清单，并保留本轮权重清单供核对。
