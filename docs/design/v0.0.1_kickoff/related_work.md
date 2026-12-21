# 能否直接从教师权重得到学生？

[项目首页](../../../README.md) · [目标与实验口径](goal.md) · [本项目提案](#本项目提案) · [验证与否证](#验证与否证)

调研更新于 2026-12-20，覆盖与本项目最接近的代表性论文和预印本。

**已有工作分别验证了直接映射权重、无样本压缩和多教师融合的可行性。** 其中一些方法需要训练映射器，一些需要用校准文本采集激活，还有一些确实只读权重。对本项目最有价值的问题是，去掉样本之后，还能从权重中推断出多少通道之间的替代关系？这些关系能否同时用于缩小一个模型和合并多个模型？

## 相关工作

### 直接生成或继承学生权重

| 工作 | 如何得到学生 | 还需要什么数据 |
| --- | --- | --- |
| [Weight Distillation](https://aclanthology.org/2021.acl-long.162/)（ACL 2021） | 在机器翻译 Transformer 上，用参数生成器把教师的多层权重映射到学生 | 先用教师预测和真实标签训练生成器，再微调学生。直接映射这个设定已有明确先例 |
| [Weight-Inherited Distillation](https://aclanthology.org/2024.findings-naacl.2/)（NAACL Findings 2024） | 学习行、列压缩矩阵，通过结构重参数化把它们折入小型 BERT | 省去了额外的表示对齐损失，仍需用语料训练压缩器 |
| [Low-Rank Clone](https://arxiv.org/abs/2505.12781)（NeurIPS 2025） | 用低秩投影压缩 Llama、Qwen 等教师的权重，同时对齐包括 FFN 在内的激活 | 论文主要实验使用约 200 亿个训练 token。适合对照映射形式，数据预算与本项目相差很大 |

这条路线最接近项目的输入和输出。我们要优先验证的是，能否对具体模块直接求出映射系数，省去学习映射器的过程。

### 不训练学生，能压缩到什么程度

| 工作 | 构造时的依据 | 与首轮实验的关系 |
| --- | --- | --- |
| [Neuron Merging](https://arxiv.org/abs/2010.13160)（NeurIPS 2020） | 用权重余弦相似度找可合并的神经元，在一定条件下把缩放系数吸收到下一层 | 已有无数据补偿先例。ReLU 的正齐次性不能直接套到 SiLU 门控上 |
| [SliceGPT](https://arxiv.org/abs/2401.15024)（ICLR 2024） | 用校准激活做逐层主成分分析，旋转表示后删除矩阵行列 | 可不做恢复微调，但仍需校准。它改变残差宽度，适合按模型总参数量对照 |
| [Model Folding](https://arxiv.org/abs/2502.10216)（ICLR 2025） | 依据权重做聚类，合并相似通道，论文覆盖 LLaMA-7B 的 FFN 与注意力 | 最接近的无样本合并基线。首轮应固定相同 FFN 宽度，单独对照通道折叠 |
| [LILA](https://arxiv.org/abs/2609.11163)（2026 预印本） | 对 FFN 权重做非负矩阵分解，用移除神经元前后的谱分布变化打分 | Abs、Split 两个版本只读权重。使用校准激活的 Act 版本和恢复微调结果应分开比较 |
| [FLAP](https://arxiv.org/abs/2312.11983)（AAAI 2024） | 用输入特征波动和权重列尺度衡量结构剪枝代价，用基线激活值补偿删除后的投影偏移 | 可对比按输入列评分的策略。补偿采用偏置，实际部署需要核算偏置存储及代价 |
| [GRAIL](https://arxiv.org/abs/2602.23795)（CPAL 2026） | 从校准激活 Gram 矩阵闭式拟合线性重建，把重建映射吸收入下游权重 | 闭式写回已有先例。可在相同删列、相同数据和相同精度下比较对两个 SwiGLU 投影共享重建能否改善整模 |
| [SARATHI](https://arxiv.org/abs/2610.15514)（EMNLP 2026） | 权重几何选取通道，再用局部校准执行 Adaptive OBS 权重重建 | 选掩码与重建用数据可以分开核算。与本项目的长文和多域保持门需要同条件复测 |

FTC 在 Qwen3‑32B 等模型上按已有层的压缩结果重新计算后续层激活，并对注意力投影做结构化 Tucker 分解。其主实验用 **256×2,048** 个 WikiText‑2 校准位置，压缩比例按注意力投影存储计算。本项目的 32B 实验报告整模真实参数，并保留 PG‑19 8K 门槛。两套条件下的减参数字和 PPL 需要同模型、同数据与同口径复跑才能直接比较。[FTC 论文与实验口径](https://arxiv.org/html/2610.00717v1)

**得到更小的模型之后，还要量化损失。** [Model Folding 的表 3](https://arxiv.org/pdf/2502.10216#page=13) 中，LLaMA-7B 在作者标为 20% 剪枝的设置下，无微调折叠使 WikiText-2 困惑度从 5.68 升至 13.33，四项任务平均分从 65.55 降至 50.17。该实验同时涉及注意力和 FFN，不能把这个降幅当作只改 FFN 的预期值。

[Mestre 等对 FFN 剪枝的比较](https://arxiv.org/abs/2612.05711)（2026 预印本）进一步发现，固定宽度后，用校准激活对下投影做最小二乘重拟合，会明显改变不同方法的相对表现。因此首轮实验要分别考察“选哪些通道”和“如何补偿被删通道”。

相关性感知结构剪枝把含通道交叉项的重建误差写成定基数二次形式。CoCurve 则从单单元消融构建跨注意力和 FFN 的可加近似，显式考虑联合删减的相互放大或抵消。本项目在 OLMo 3 32B 上固定真实逐层宽度和候选池，用实际状态的 FFN 后置 RMSNorm 雅可比构造解析二次型，直接对照同一个矩阵的对角与完整版本。这个比较隔离当前块的相关项，仍需真实整模的长短正文验收。[相关性感知结构剪枝](https://arxiv.org/abs/2609.22131) · [CoCurve](https://arxiv.org/abs/2607.17568)

闭式恢复和校准过拟合都已有实证。Greedy Output Approximation 将结构剪枝写成两层模块的输出逼近，并在剪后重建权重。Shin 等发现，更低的校准重建误差有时伴随更高的独立语料困惑度和更差的下游结果。RestoreLCC 从原模型与剪枝模型的注意力差中提取补偿信号，再把它注回激活。本项目在分组查询注意力中固定物理 V/O 宽度与原分词器，比较组内和跨组的真实 O 列写回，并用独立文档核验词表 KL 或困惑度。Qwen 1.5B 的同掩码实验里，一篇新 C4 正文已足以逆转顺序补偿在该域的均值。[结构重建](https://proceedings.mlr.press/v280/li25b.html) · [重建与留出过拟合](https://aclanthology.org/2024.emnlp-main.68/) · [注意力差激活补偿](https://arxiv.org/abs/2510.21834) · [本项目逐篇实测](../../../reports/query_compact/qwen15b_rank128_value_sequential_output_fold/README.md)

ZipLM 已将实测的目标运行时延引入结构化剪枝，并在给定推理环境内选择新的矩阵宽度。NVIDIA 的矩阵乘指南也把对齐和实际库的内核选择列为影响效率的因素。本项目在 OLMo 2 上把宽度约束加入已有 RoPE 平面误差界和 RMS 修补布局，直接导出对齐实体，分别检查线性层、整段预填和完整请求。这个实验验证的是已冻结质量界下的可行宽度和实测速度，矩阵库内部选用的内核仍需细粒度剖面确认。[ZipLM](https://arxiv.org/abs/2302.04089) · [NVIDIA 矩阵乘性能指南](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html) · [物理对齐实测](../../../reports/query_compact/olmo2_physical_qk_alignment/README.md)

词表压缩已有按词频分块拟合低秩矩阵的 GroupReduce，以及把低秩项和可训练二进制残差编码相加的 LightToken。这里的 OLMo 实验用已经精确存储的原词元行预测被压缩行，再用权重闭式拟合残差，保留原分词器和完整输出头。这几种研究的网络、任务与存储精度各异，目前的实体对照验证了 OLMo 同预算机制。 [GroupReduce](https://proceedings.neurips.cc/paper/2018/hash/a2b8a85a29b2d64ad6f47275bf1360c6-Abstract.html) · [LightToken](https://cdn.amazon.science/3e/8d/084149034badbd0e29dd16b17ea3/lighttoken-a-task-and-model-agnostic-lightweight-token-embedding-framework-for-pre-trained-language-models.pdf) · [OLMo 实体验收](../../../reports/query_compact/olmo3_vocab_tail_parent/README.md)

按词频保留常用嵌入，再借近邻精确行重建低频嵌入，也已有先例。Tamura 等用局部线性权重从常用词补全低频词，并以英日 DistilBERT 的下游分类任务验证。本项目的双基准行实验采用同一 OLMo 解码模型的首层响应度量，在共享低秩子空间的正交补中选择第二行，最后重新求共享残差系数。对照保留相同秩和第一行，分别测加第二行的机制与进一步降秩的总收益。 [频率感知的部分稀疏编码](https://aclanthology.org/2024.conll-1.29/) · [双基准行的冻结验证（公开摘要）](../../../reports/query_compact/olmo3_vocab_paired_parent/plan.public.json)

### 从权重结构到无损 KV 存储

ThinK 按实际查询筛选可裁剪的 Key 通道。KVSeal 与 ZipFusion 利用 BF16 指数分布，对常驻 KV 进行可逐位恢复的编码，并将解码与注意力结合。本项目从剪后权重的成对 RoPE 零增益确定固定轴，对相应 BF16 零只保存符号位，进入原生 SDPA 前恢复完整 K。实测覆盖同权对照、双请求和滑窗淘汰。各方测量范围不同，同模型、同后端的通用无损编码对照仍待复跑。[ThinK](https://arxiv.org/abs/2407.21018) · [KVSeal](https://arxiv.org/html/2611.40469v1#S3) · [ZipFusion](https://arxiv.org/html/2610.33719v2#S4) · [结构零与原生测量](../../../reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_shared_output_rows/signed_key_cache_runtime/README.md)

### 同样的参数量能否吸收多位教师的能力

| 工作 | 可借鉴的部分 | 适用边界 |
| --- | --- | --- |
| [Task Arithmetic](https://arxiv.org/abs/2212.04089) 与 [TIES-Merging](https://arxiv.org/abs/2306.01708)（2023） | 前者组合各教师相对基座的参数增量，后者先裁掉小更新，再解决符号冲突 | 适合同源微调模型。合并本身可只读权重，用验证集选比例则需另计数据 |
| [Git Re-Basin](https://arxiv.org/abs/2209.04836)（ICLR 2023）与 [Horoi 等](https://arxiv.org/abs/2511.10850)（2025） | 利用等价的参数变换，先对齐再融合。后者具体研究了分组查询注意力和 SwiGLU | 纯权重对齐与基于样本激活的对齐有不同成本。共享词表并不能消除通道置换 |
| [ZipIt!](https://arxiv.org/abs/2305.03053)（2023 初稿） | 允许在模型内和模型间合并特征，给不共享的特征留出容量 | 主要研究视觉模型，按样本激活相关性匹配。把多模型融合看成特征压缩已有先例 |
| [ACTMat](https://arxiv.org/abs/2604.01329)（COLM 2026） | 在一定假设下由微调权重差估计输入协方差，减少逐层融合时的任务干扰 | 是同源教师的强无数据对照。需要可比较的参数增量，协方差估计依赖假设 |
| [TF-OPD](https://arxiv.org/html/2610.22236v2)（2026 预印本） | 在 OLMo 3.1 7B Math 与 Code 教师各自生成的轨迹上收集输入二阶矩，以 RegMean 逐层求同参学生 | 无反向传播。原实验用每域 256 条长生成，筛到 175 条数学和 92 条代码，使用 FP32 保存融合权重、FP16 评分 |
| [CoMerge](https://arxiv.org/abs/2609.02273)（EMNLP 2026） | 用初始合并模型暴露的失败路径做负例，以序列偏好学习逐张量合并系数 | 在小系数空间求解。负例来源和合并目标与本项目使用完整教师和固定 BF16 端点的设置不同 |

目标 B 应与最强单教师和简单平均同时比较。[一项针对公开微调检查点的系统评测](https://arxiv.org/abs/2511.21437)覆盖 4 个基座、每个基座 12 个微调版本和 16 项基准，分别考察超越基座和超越最佳单模型的情况。前者不能代替后者。

用 Allen Institute for AI 的新版 Code 和 Math 原始检查点及两者模型卡标出的 Olmo-3-1025-7B 基座，新增全模型的 Task Arithmetic 和 TIES 实物对照。沿用固定系数 1.0 和已实现的 TIES 全局 20% 保留率，参数、原生 BF16 推理与正式输入次序同专项比较。在强基线的固定配方和独立评测得分齐全之前，局部精确的权重机制与原基准中的胜率各自记录。 [共同基座说明](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Code#model-tree-for-allenaiolmo-317b-rl-zero-code) · [Task Arithmetic](https://arxiv.org/abs/2212.04089) · [TIES](https://arxiv.org/abs/2306.01708) · [本地对照构造](../../../reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/standard_merges/README.md)

TF-OPD 是目标 B 的直接外部参照。论文在五个数学任务和两个代码任务上报告学生均分 **61.1%**，Math 与 Code 分别为 **59.8%、53.6%**。两位源模型用 BF16，学生用 FP16。样本来自长采样，单题上限约三万新词元，两位教师总计约 **10 GPU 小时**。论文使用 **Olmo 3.1 Code**，本轮正式诊断冻结的是 **Olmo 3 Code**，两边的 Math 教师均为 3.1。两个 Code 检查点来自同一预训练基座，三个权重分片的哈希均不同。直接比较时同时固定教师版本、分词、提示、精度和评分，并分别记录用于筛选轨迹和权重求解的词元。[TF-OPD 主结果与计算量](https://arxiv.org/html/2610.22236v2#S4) · [论文的 Code 教师](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Code/tree/1ca3bb30f0e51b7ef05f7d0fefcf0e6b14eefc90) · [本地正式比较的 Code 教师](https://huggingface.co/allenai/Olmo-3-7B-RL-Zero-Code/tree/a961af69d75f9c52b3ae4db7b1664d890229b7ca)

补齐两位 3.1 教师后，用 **10 条**执行验证或完全正确的教师续写、共 **3,628 个回放词元**构造了少数据 TF-OPD 参考。BF16 实体在项目另冻的 80 道数学与代码题上与两位教师、直接中点同题比较，保住较强 Code 的程序通过总数，数学原数字少对五道。该对照采用项目独立题和少样本前向约束，论文的长采样和七任务评估保留原口径。[新版教师闭式参考](../../../reports/delta_geometry/tf_opd_code31_reference/README.md)

Q/K 的倒数缩放有已有先例。QServe 在同一 RoPE 平面给两个坐标相同尺度，使缩放和位置旋转可交换，FPTQuant 也利用与 RoPE 可交换的变换保留注意力函数。SLOA 用小批校准输入对齐并重分解局部 Q/K、V/O 算子。本项目的距离干预使用一个平面内反号的对数尺度与 Q/K 倒数关系，保留零距离内积的实数系数，允许非零距离的交叉项随正弦变化。在等参的两位 OLMo 3.1 教师融合上，分别记录真实 BF16 位移、短长距离系数和生成结果。 [QServe 的 SmoothAttention](https://proceedings.mlsys.org/paper_files/paper/2025/file/fbe2b2f74a2ece8070d8fb073717bda6-Paper-Conference.pdf#page=6) · [FPTQuant](https://proceedings.mlr.press/v306/van-breugel26a.html) · [SLOA](https://arxiv.org/html/2610.06415v1) · [同剂量生成试验](../../../reports/delta_geometry/olmo31_reciprocal_rope_gains/README.md)

同文的 AIME25 消融中，全部数学续写得到 **34.2%**，去掉循环答案后为 **40.0%**，进一步只保留正确答案时仍为 **40.0%**。论文给出的“正确且无循环”与“全部”的同题配对区间为 **[−1.7, +13.3]** 个百分点。结果提示轨迹构成值得检验，具体收益仍有较大不确定性。[AIME25 消融与区间](https://arxiv.org/html/2610.22236v2#A3)

权重融合还要区分计划中的增量和实际存储的增量。TVQ 利用任务增量较窄的数值范围降低多个检查点的存储成本，实验也讨论了量化对任务增量方向的影响。AdaRound 与 DiscQuant 分别按层输出误差和激活子空间约束选择舍入方向，为这一问题提供了已有方法。在本项目的 BF16 设置中，半剂量增量产生的精确中点提供了另一种对照。利用中点的两个等距可存值，可以固定逐坐标舍入误差，再测改变已有教师方向的位移是否影响生成能力。[TVQ](https://arxiv.org/abs/2503.06921) · [AdaRound](https://proceedings.mlr.press/v119/nagel20a.html) · [DiscQuant](https://proceedings.mlr.press/v291/chee25a.html) · [BF16 落盘审计](../../../reports/delta_geometry/math_code_axis_merge.md)

AlphaEdit 将模型编辑约束在受保护键的零空间。本项目把保留代码和未解数学状态作为待保护键，把同一推导对两个提问范围产生的条件分差作为教师信号。首次试验显示，宽泛起始词集合的平均分差会改变教师之间的排序。固定实际答句的首差词元后，可以用相同输入和相同权重矩阵直接比较这两种监督量对真实收束的影响。[AlphaEdit](https://arxiv.org/abs/2410.02355) · [宽词集合与全句对照](../../../reports/delta_geometry/math_phase_transfer.md) · [单词元分岔的实体对照](../../../reports/delta_geometry/math_phase_the_let.md)

后续在 OLMo 的数学与代码融合中，将保护键扩展为十条完整成功轨迹的 **7,211** 个原生激活，按 BF16 回写后逐词元核查原生成与停止原因。两条作者功能修复得到验证，十条保护轨迹均精确保留。六臂独立对照中，定向、固定融合与等剂量置换的通过集合相同。全轨迹保护的效果因此有单独证据，教师能力的独立迁移仍需更广的写回信号。[AlphaEdit 原论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/29c8c615b3187ee995029284702d3f43-Abstract-Conference.html) · [完整轨迹保护与独立融合验证](../../../reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/teacher_skew_reciprocal/formal/transfer_budget/functional_null_merge/README.md)

Weight Patching 在相同输入下替换同构专家的头或神经元权重，用任务相关的指令向量衡量恢复，并按定位得到的部件分数做选择性融合。Chain of Merges 在逐层融合时使用已融合前层产生的状态，针对跨层输入分布变化求解。本项目在原始 BF16 生成队列和已缓存前缀上逐层段替换下投影，测量同一次原生决策的词元边际，随后恢复原权重并复验全部词表和原续写。另用固定同一输入词元的四格对照，测缓存历史上的权重变化和当前一步的权重变化各自有多大作用。这个分析检验局部移植能否稳定命中已有真实分岔，整模能力仍用独立自由生成与代码执行验证。[Weight Patching](https://arxiv.org/html/2604.13694v1) · [Chain of Merges](https://arxiv.org/abs/2508.21421)

### 从可验证的教师决策到权重

SPOT 用教师提出的词元触发学生的分支，通过验证器评分学生续写，再据此构造锚定教师分布的局部蒸馏目标。Demystifying On-Policy Distillation 在相同学生前缀上短暂引入教师选择，测量单次及多次干预的贡献，并用同一前缀的学生重采样作对照。BranchOPD 在共享前缀上产生多条学生续写，把分支加入逐词元蒸馏的训练目标。挑选分岔、用任务成败度量分岔和释放干预后继续执行已有这些先例。[SPOT](https://arxiv.org/abs/2608.04419) · [Demystifying On-Policy Distillation](https://arxiv.org/html/2610.19145v1) · [BranchOPD](https://arxiv.org/abs/2610.13481)

Trajectory-Refined Distillation 先由教师修订学生已经走入分歧的前缀，再用修订后轨迹训练学生。本项目的末层实验把经过执行验证的分岔写进一个 BF16 投影，并按相同实际位移做反向对照。一次写回能自主复现三个候选动作链，同时三个后缀仍各自在不同位置分岔。这为直接权重映射提出可独立验证的条件：写回幅度、入口决策和后续完成需分别验收。[Trajectory-Refined Distillation](https://arxiv.org/abs/2606.08432v2) · [局部写回、同剂量对照和自由续写](../../../reports/delta_geometry/olmo3_think_complementarity/causal_late_margin/README.md)

批次不变推理已有固定归约次序等工程实现。项目内的复验把 OLMo 3 逻辑队列与实际计算宽度分开，在固定槽数、预填桶和 FlashAttention 归约下比较完全相同的权重。此处固定形状用来控制融合评测，生产时延由独立的服务实验报告。[Thinking Machines 的批次不变实现分析](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) · [vLLM 批次不变文档](https://docs.vllm.ai/en/stable/features/batch_invariance/) · [本项目的换序实测](../../../reports/delta_geometry/olmo3_think_complementarity/masked_probability_qk/cold/fixed_shape_decode/README.md)

本项目验证的是后续的权重映射。将多位教师的可执行短分支变成同一减参学生输出矩阵的有限个 BF16 竞争约束，同时保护原有效续写，随后导出普通检查点。对照用同一批已有行和相近的逐行更新剂量，直接朝源教师权重行移动，也分别只用单一教师的分支求解。已有工作支持在生成过程中验证教师决策的价值。直接落盘能否复现多位教师的有效分支，以及这些分支能否迁移到新题，仍由独立生成与程序断言检验。[实验协议（公开摘要）](../../../reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/protocol.public.json)

### 结构不同和分词器不同是两类问题

| 工作 | 解决了哪一部分 | 仍需承担的成本或限制 |
| --- | --- | --- |
| [Transport and Merge](https://arxiv.org/abs/2602.05495)（2026 预印本） | 通过最优传输对齐异构模型的激活，再按对应关系向已有目标模型注入源权重 | 即使跳过后续适配，也需要一小批输入估计对应关系 |
| [基于正交匹配追踪的分词器移植](https://arxiv.org/abs/2506.06607)（2025 预印本） | 在提供新词表的模型里，用共享词元稀疏表示新词元，再把系数迁移到原模型的嵌入空间 | 无需梯度更新，但要有供体嵌入和共享词元。论文指出数字切分差异仍会损伤数学能力 |
| [FuseLLM](https://arxiv.org/abs/2401.10491)（ICLR 2024） | 在共同文本上对齐并融合多个异构教师的生成分布，继续训练目标模型 | 使用约 18 亿 token 的 MiniPile。可作为多教师能力迁移的参照，传递的是预测分布 |
| [Byte-Level Distillation](https://arxiv.org/abs/2604.07466)（2026 预印本） | 把教师输出转成字节概率，给学生接入轻量字节解码头，建立跨分词器监督 | 仍要在文本上训练学生。字节接口可用于检查切分差异，不能直接给出内部权重映射 |
| [Pruned BPE](https://arxiv.org/abs/2608.00837) 与 [LiteToken](https://arxiv.org/abs/2602.04706)（2026 预印本） | 前者把参与合并的内部节点与模型实际收到的词元分开，后者系统分析很少成为编码最终输出的中间合并残留 | 词元的最终使用频率与合并图中的角色需要分别衡量。保留原合并图允许压缩输出词表，质量仍取决于如何选择删除的模型行 |
| [The Vocabulary Tax](https://arxiv.org/abs/2611.19913)（2026 预印本） | 通过写字系统或目标文本限制词表，检查切分影响，并为 BPE 保留合并依赖 | 用目标文本估算切分影响和单语部署配置的成本需要单独说明。全局权重排序在不同写字系统的影响需要逐语种检验 |
| [In-Place Tokenizer Expansion](https://arxiv.org/abs/2607.15232)（2026 预印本） | 延续原 BPE 的合并规则，用原子词均值初始化新增行，再通过两阶段适配恢复模型质量 | 需要多语文本重新学习新增合并，并依次训练词嵌入和整模型 |

近似似然匹配与字节前缀边缘化都提供了跨词表比较预测分布的办法。本项目在同一 BPE 家族内缩减词表，利用删去一行时首片概率重新归集的 KL 代价来决定保留哪些原权重行。条件概率由少量输入提供，后续分片与同时删多行的相互影响仍通过同原文字节评测验证。[近似似然匹配](https://arxiv.org/abs/2503.20083) · [字节前缀边缘化](https://arxiv.org/abs/2607.22334) · [2,048 词元同预算选词实测](../../../reports/query_compact/olmo3_bpe_visibility/context_risk/README.md)

若两个词表只打乱了 ID，按词元对应关系同步重排输入嵌入、输出头和特殊 ID 即可检验等价性。若一个词元变成多个，模型会多走若干个位置，注意力上下文和下一步预测目标都会变化。即使嵌入初始化很好，也要独立检验切分改变带来的误差。

本项目的实测将合并图与模型可见词表分离，直接用教师权重传播出的输入矩估计哪些输出行更值得保留。固定权重和删除集合的控制测得，单独保留原合并图几乎没有改变英语开发损失。扩大允许删除的词元范围后，同参数预算的英语损失降低，伴随较大的非英语代价。保护字节表面能定向恢复五种非英语表现，英语上界仍要单独验证。[同参合并图控制](../../../reports/query_compact/olmo3_bpe_visibility/README.md) · [字节保护实测](../../../reports/query_compact/olmo3_bpe_visibility/ascii_language_repair.md)

Qwen 到 SmolLM2 的实验在固定 49,152 行内向完整汉字词分配容量，用四格对照分别测量新增词元边界与教师原行继承。原 Qwen 合并图接受同一批汉词、同一预算后，四域都优于跨图直接继承。两组中文相对各自的旧预算都大幅改善，说明原图内部也能得到主要收益。实验构造直接使用已有模型的词元表面与权重，评测用 96 篇另锁的原文。[跨图位移与原生生成](../../../reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/README.md) · [原图同汉词同预算](../../../reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/same_han_visible_control/README.md)

## 本项目提案

**从权重估算一个 SwiGLU 通道被另一个替代后，会损失多少输出。** 先用能精确算出的部分排除明显不合适的候选，再对剩余候选做低维积分，把补偿系数直接写进学生的下投影。这样可以让单教师压缩和多教师融合共用同一个映射。

神经元合并、参数对齐和利用权重估计统计量都有先例。[双线性 MLP 的可解释性研究](https://arxiv.org/abs/2410.08417)展示了从权重分析二次交互的方法。[Belrose 与 Rigg](https://arxiv.org/abs/2502.01032) 也在高斯输入假设下研究了如何用多项式近似门控网络。这里拟检验的具体组合是**保留完整的 SiLU 门控，用奇偶分解得到筛选下界，再按通道替代误差分配固定宽度**。这是待验证的研究假设，本次调研不足以断言该组合为首次提出。

### 为什么比较通道输出

对无偏置的 [SwiGLU](https://arxiv.org/abs/2002.05202) 前馈层，记 $g_i^\top$、$u_i^\top$ 为门控和上投影的第 $i$ 行，$d_i$ 为下投影的第 $i$ 列，$x$ 为该层输入。整个模块可以写为

$$
h_i(x)=\operatorname{SiLU}(g_i^\top x)(u_i^\top x),
\qquad F(x)=\sum_i d_i h_i(x).
$$

同时置换三个矩阵对应的通道，或把 $u_i$ 乘以任意非零数并把 $d_i$ 除以同一个数，输出都不变。门控 $g_i$ 在非线性函数内部，通常不能这样缩放。

考虑两个只有一个标量通道的教师。两者的门控权重都是 1，上投影和下投影分别为 $(1,1)$ 和 $(-1,-1)$。两者都计算 $x\operatorname{SiLU}(x)$，在 $x=1$ 时输出约 0.731。直接逐矩阵平均会把上、下投影同时变成 0。任何声称能识别等价通道的映射，都应先通过这个例子。

### 第一步，从替代误差算出如何改写权重

先保留通道 $j$ 的门控和上投影，用 $c h_j$ 近似待删的 $h_i$。以 $K_{ij}=\mathbb E[h_i(x)h_j(x)]$ 表示两个通道的二阶矩。在其余通道不变、$K_{jj}>0$ 时，最小化这一对通道的均方输出误差可得

$$
c^*=\frac{K_{ij}}{K_{jj}},\qquad
d'_j=d_j+c^*d_i,\qquad
E_{i\to j}=\|d_i\|_2^2
\left(K_{ii}-\frac{K_{ij}^2}{K_{jj}}\right).
$$

删去 $i$，把 $d'_j$ 写回下投影即可。若 $h_i=-h_j$，系数恰为 $-1$，上面的符号反例就能无损合并。直接删除、不做补偿的误差为 $\|d_i\|_2^2 K_{ii}$，可作为同一尺度上的对照。

实现时先把非零的 $u_i$ 归一化，将其原模长乘入 $d_i$。再跳过 $K_{jj}$ 接近零的替代者，避免仅因等价缩放就把有效通道排除。若 $u_i$ 本身为零，该通道可直接删除。

关键困难是没有文本时如何得到 $K$。首版假设 $x$ 服从中心高斯分布，先取单位协方差。若考虑前置 RMSNorm 的逐维增益，可在估计时将增益分别乘入 $g_i$ 和 $u_i$，导出时仍保留原归一化层。这只是输入分布的近似，后续要用独立评测验证。

### 第二步，先算误差下界，再复核完整门控

由于 $\operatorname{SiLU}(z)-\operatorname{SiLU}(-z)=z$，通道关于输入的偶部有精确表达式

$$
e_i(x)=\frac{h_i(x)+h_i(-x)}{2}
=\frac{(g_i^\top x)(u_i^\top x)}{2}.
$$

在中心对称分布下，偶部与奇部正交。对任意 $c$，完整误差等于偶部误差与奇部误差之和。因此把第一步的 $K$ 换成偶部二阶矩 $K^{(e)}$ 再求最小值，得到的是完整最小误差的**下界**。对标准高斯输入，利用四阶矩公式，只需权重内积就能算出

$$
4K^{(e)}_{ij}=
(g_i^\top u_i)(g_j^\top u_j)
+(g_i^\top g_j)(u_i^\top u_j)
+(g_i^\top u_j)(u_i^\top g_j).
$$

如果某一候选的下界已经高于当前最佳候选的完整误差，就可跳过它。反过来，下界很低并不保证可以合并。以下标量例子说明了复核的必要性。

| 通道 | 门控、上投影 | 偶部 | 在 $x=1$ 时的完整输出 |
| --- | --- | --- | --- |
| $i$ | $(1,1)$ | $x^2/2$ | 0.7311 |
| $j$ | $(-1,-1)$ | $x^2/2$ | 0.2689 |

这次变号的是门控和上投影。两者的偶部完全相同，只看偶部会取 $c=1$ 并预测零误差。对一维标准正态分布做 32 点 Gauss–Hermite 数值积分，得到 $K_{ii}=K_{jj}\approx1.19014$、$K_{ij}\approx0.30986$，最优系数约为 **0.26036**。这是标量算例，不能据此推断真实模型的表现。

**完整二阶矩也可以从权重求近似值。** 令 $z=(g_i^\top x,g_j^\top x)$，$v=(u_i^\top x,u_j^\top x)$。高斯假设下，四个标量的联合协方差由四个向量两两内积给出。利用条件高斯分布，写 $\mu(z)=\mathbb E[v\mid z]$、$C=\operatorname{Cov}(v\mid z)$，则

$$
K_{ij}=\mathbb E_z\!\left[
\operatorname{SiLU}(z_1)\operatorname{SiLU}(z_2)
\left(C_{12}+\mu_1(z)\mu_2(z)\right)\right].
$$

具体地，记 $\Sigma_{vz}$ 等为对应的协方差块，令 $A=\Sigma_{vz}\Sigma_{zz}^{\dagger}$，其中 $\dagger$ 表示伪逆。则 $\mu(z)=Az$，$C=\Sigma_{vv}-A\Sigma_{zv}$。在 $\Sigma_{zz}$ 的非零特征值对应的子空间内求积，至多二维，门控共线时降至一维。

只需在积分节点计算标量函数，无需构造文本、采样整层隐状态或运行教师。数值实现应检查积分阶数和近奇异情形，对误差接近的候选提高精度再复核。这里的下界只在选定的代理分布和局部目标下成立，不约束整网任务损失。

### 第三步，按学生宽度构造权重

**单教师压缩。** 对每层的候选通道对，分别评估 $i\to j$ 和 $j\to i$。按下界从小到大复核，直到剩余下界均不优于当前最佳值。确定一对后，两个通道都退出本轮匹配，其余候选留到下一次选择。把 4,864 个通道压到 4,096 个，需要选出 768 对互不重叠的通道，其余通道原样复制。这是贪心近似，多对合并造成的误差可能相互放大。

**同宽度多教师融合。** 先用主干相同、仅 FFN 有差异的两个教师。将各自下投影乘以 $1/2$，沿中间维拼接两组通道。在同一个输入 $x$ 上，这个临时宽层精确计算 $(F_1(x)+F_2(x))/2$。再将 $2m$ 个通道合回 $m$ 个，先按基座原通道编号配对，再对照允许跨编号和教师内部配对的版本。若教师经过等价置换，先恢复对应关系。导出后只保留原宽度的学生。

这里精确成立的是**同一输入上的单层平均**。经过前面各层后，教师与学生的隐藏状态已经不同，逐层平均没有整网集成的保证。能否超越最强单教师，要由独立任务评测回答。

**计算成本。** 宽度为 $m$、输入维度为 $d$ 时，全量计算两两内积需要 $O(m^2d)$ 运算。下界只能节省后续积分。先在单层测全量搜索，再用分块计算或每个通道只保留少量近邻来控制开销。近邻筛选可能漏掉好配对，需要同时记录漏选率、实际积分次数、耗时和峰值显存。

## 验证与否证

| 要检验的假设 | 实验和对照 | 哪种结果会改变方案 |
| --- | --- | --- |
| 映射尊重等价变换 | 把一个通道复制成两个，下投影各减半，再做置换和上、下投影互逆缩放。按已知配对合回，另测自动找回配对的成功率 | 已知配对仍不能在数值容差内还原输出，先排查公式、索引和导出。只有自动配对失败则检查搜索 |
| 权重能预测真实替代误差 | 固定一批候选，在独立诊断文本上对比预测误差与实际单层误差的秩相关，并比较只用偶部、完整积分、权重余弦相似度 | 若完整积分的排序没有改善，或节省的积分时间抵不过筛选成本，就简化打分。诊断数据参与方案选择时单列其成本 |
| 补偿比直接删除有效 | 同一学生宽度比较随机删、按范数删、Model Folding 和提案。固定保留通道后，再分别做无补偿、纯权重补偿、同预算校准重拟合 | 若仅校准版有效，就把收益归于校准，报告零样本方案的失败范围 |
| 局部改进能转化为整网收益 | 依次改一层、连续多层、全模型，测局部输出误差、困惑度和任务得分。多教师另对照公共基座、每位教师、直接平均、Task Arithmetic 和 TIES | 若单层误差降低但整网明显退化，检查误差累积与输入分布偏移。若只超过基座，目标 B 仍未达成 |

最先值得做的是**单层误差排序实验**。若纯权重估计连哪些通道更适合合并都无法预测，可以先用[少量校准预算](goal.md#数据预算如何计算)估计输入二阶矩或直接估计通道二阶矩，分辨瓶颈究竟来自高斯假设，还是来自单通道替代本身。

## 32B 对照中的数据量、存储量与物理形状

DDP 在 Qwen3-32B 等模型上训练结构掩码，稠密模型的候选单元是注意力头与 MLP 通道。论文默认用 **3,000 万 FineWeb-Edu 训练词元**学习掩码，按被移除单元比例报告稀疏率。这为少样本物理裁剪提供了更强但成本更高的参照。比较到本项目时需将单元比例换算为实际 BF16 参数数，并统一教师、文本长度及通用题。项目的 32B 四层组候选复用已冻结的物理掩码和历史筛选，本轮额外构造数据为零。[DDP 原文](https://arxiv.org/abs/2603.08065) · [本项目 32B 构造](../../../reports/query_compact/32b_quartet_ffn_protection/README.md)

TileWeaver 保留原有层与通道，通过让部分权重小块引用字典或可生成的小块，减小持久存储。论文报告 OLMo-2-32B 压到 **27.42 GB** 时，五项零样本均分为 **77.11%**、WikiText-2 PPL 为 **5.42**；文中对应原生 13B 为 **76.09%** 和 **5.00**。这提示同一大小预算可以检验保留方向和删除方向两类方案。引用块与索引的存储收益、BF16 矩阵实际形状缩小、解码时延分别需要测量。该论文的 32B 是 OLMo 2，主要按存储量比较，同本项目的 OLMo 3 教师相对门槛暂未形成配对胜负。[TileWeaver 原文及推理表](https://arxiv.org/abs/2612.10995)

## 联合压缩和融合的已有对照

**GPTailor 把模型融合和结构压缩放进同一次搜索。** 它允许删整层、从候选教师换整层或融合整层，再用多项选择题的验证准确率做多目标搜索。我们的 OLMo 7B 首个联合实验固定层数、残差宽度和原词表 ID，在已冻结的融合权重上直接缩小注意力投影、FFN 和输入词表张量。层级搜索与层内压缩保留的计算不同，参数比例和任务成绩需要在相同教师与协议上比较。[GPTailor 原文及校准消融](https://arxiv.org/abs/2506.20480) · [本项目等预算物理对照](../../../reports/delta_geometry/olmo3_think_complementarity/physical_compression_transfer/README.md)

**异尺寸加权平均提供简单而有力的小预算基线。** 《Rethinking Heterogeneous LLM Merging》在 Qwen 家族测扩大后插值和裁到小模型尺寸后插值，融合比例由下游验证选定。小比例可改善部分任务，多项低分仍会随权重比例出现。本项目要验证的联合构造应与同参数预算下的先压缩再融合、先融合再压缩分别比较，并完整披露构造数据及比例选择使用的题目。[异尺寸插值协议和分任务结果](https://arxiv.org/abs/2607.18026)

**RACE 为真实激活选择旋转坐标提供了对照。** 它用校准数据上的联合 Q/K 激活能量选择完整旋转对，得到可以直接执行的更窄注意力。我们首个联合实验用权重行范数和实际旋转频率构造局部代理，Q、K 允许各自保留不同坐标，执行时恢复原来的头坐标。这个代理与 RACE 的校准误差目标及执行开销不同。现有 OLMo 单教师的 RACE/RAP 适配对照只覆盖了匹配物理预算、两组原生正文评分和低数据构造。[RACE 原文](https://arxiv.org/abs/2610.28385) · [OLMo 同文适配对照](../../../reports/query_compact/olmo3_native_race_rap_audit/README.md)

**MeRoTune 训练与 RoPE 可交换的端点坐标变换。** 成对变换在原论文的打分模型中相消，训练所得坐标用于权重插值。我们的零样本 Q/K 实验在已插值的模型上直接拟合两个端点的复数打分核，正交变换在连续算术中逐输入保留原生 RMS 分母。整头方法允许跨频率的行混合。实测中，整头方案比逐平面方案更接近各向同性代理，逐平面方案在真实数学和程序输入上有更低的打分误差。[MeRoTune 原文](https://arxiv.org/abs/2609.07971) · [本项目同输入实测](../../../reports/delta_geometry/olmo3_think_complementarity/rope_rms_preserving_fusion/README.md)

**序列概率聚合与逐词元固定权重有不同的行为。** 自回归分布可以在已发前缀上更新供体责任，使算术混合对应完整序列分布的加权和。近来的 SMC 工作还对比了多种整串聚合目标及在线近似。我们使用共享词表上的后验与固定领域先验作为配对目标，以相同冻结状态和匹配的 BF16 剂量，把分布差异折回单个原生输出层。完整序列混合的性质解释的是分布，并行双教师贪心与单模型权重实物都另做实际评分。[序列聚合与 SMC 原文](https://arxiv.org/abs/2603.05432) · [本项同参读出实验](../../../reports/delta_geometry/olmo3_think_complementarity/prefix_posterior_transfer/README.md)

## 注意力概率与输出对压缩的约束

CurDKV 用注意力值和 CUR 选取需要保留的缓存词元，优化 softmax 乘以 V 后的重建。OptR 用经过输出投影的误差训练正交旋转，以改善低比特 KV 缓存。本项目在固定真实 V 和输出投影的条件下，对照按输出误差的一阶下降与按注意力 KL 选择 RoPE 平面。两臂恢复同样多的 Q/K 行，并物理写入 BF16 权重。[CurDKV 原文](https://arxiv.org/abs/2509.15038) · [OptR 原文](https://arxiv.org/abs/2608.02691) · [本项目等预算对照](../../../reports/delta_geometry/olmo3_think_complementarity/physical_compression_transfer_readout_budget/README.md)
