# DryDistill 权重蒸馏调研报告

单教师压缩与多教师融合　　文献检索截至 2026 年 12 月 17 日

**仅凭权重生成学生已有先例。** 若要求学生保持或超越教师，证据最强的场景是合并从同一底座微调出的专家。只给一份大模型权重就大幅缩小通用模型，同时维持原有能力，本次检索未找到足够证据。

### 两个目标分别走到了哪里

| 问题 | 已有证据 | 证据的边界 |
| --- | --- | --- |
| S　少参数，保效果 | [GatePrune](https://arxiv.org/pdf/2512.20636#page=8) 删除 LLaMA-2-13B 的 8 个注意力子层，七项均分从 67.83 降至 67.09。 | 局部删减有效。删掉 8 个注意力子层仍保留所有前馈层。 |
| F　同参数，融多师 | [ACTMat 表 1](https://arxiv.org/html/2604.01329v2#S4.T1) 在 OLMo-3-7B 上，权重平均 49.4，ACTMat 54.2，TSV 55.1。 | 同底座、同形状的三个专家。各任务能否超过对应专家要单看。 |
| S 与 F 的交集 | [跨尺寸加权研究](https://arxiv.org/html/2607.18026v1#S5.SS2) 把 32B 的部分权重注入 3B，16 项均分从 54.59 升到 57.16。 | 已有训练好的 3B，且用下游验证表现选择比例。 |

### 数据用量与效果的比较口径

**数据从拿到现成权重之后算起。** 分开记录四类成本，即学习映射、估计激活统计、选择超参数和压缩后恢复。教师原始训练成本不计入，已训练的小底座、适配器和统计文件则作为额外前提列明。纯评测样本单独处理。

**效果按原论文同表比较。** 参数量按最终单模型独立参数理解，另列局部缩宽、稀疏核与因子分解。困惑度（PPL）越低越好，准确率、BLEU 和文中任务均分越高越好。不同论文的均分不作横向排名。

范围以公开原论文、会议论文集和 arXiv 版本为主。蓝色文献名链接到原文。所有实验数字来自原论文。

## 01　教师权重到学生权重的四种关系

有些方法只输入一个检查点，有些还需要一整个预训练小模型。下表按生成学生需要的输入分类。这里的检查点指保存下来的模型权重。

| 映射关系 | 生成学生前必须拥有 | 论文如何构造学生 |
| --- | --- | --- |
| 单师直接变换 | 教师权重、目标尺寸或预算 | [Model Folding](https://arxiv.org/pdf/2502.10216#page=13) 对相似通道聚类，按簇重写相邻矩阵。[GatePrune](https://arxiv.org/pdf/2512.20636#page=8) 选择整支删除。 |
| 学习一个映射 | 教师权重、映射参数及优化数据 | [Weight Squeezing](https://arxiv.org/pdf/2010.06993v3#page=3) 学左右投影。[Weight Distillation](https://aclanthology.org/2021.acl-long.162.pdf#page=3) 还沿教师层的方向做压缩。 |
| 同底座多师融合 | 共同底座和各微调版本，简单平均可省去底座 | [Task Arithmetic](https://arxiv.org/pdf/2212.04089#page=24) 提取底座之上的变化，合成一份增量，再加回底座。 |
| 迁移到现成学生 | 源模型、已训练的目标模型，有时还需要源底座 | [Cross-LoRA](https://arxiv.org/html/2508.05232v1) 投影适配器增量。[Transport and Merge](https://arxiv.org/html/2602.05495v1#S4) 借助两边的激活找对应关系。 |

### 同一种矩阵形式为什么会有不同的数据成本

本报告用列向量表示一层的输入。若输入有 n 个维度、输出有 m 个维度，教师矩阵为 m 行 n 列。把输出方向压到 a 维、输入方向压到 b 维，可以得到下面的学生矩阵。

$$
W_{S} = L W_{T} R
$$

左矩阵 L 为 a 行 m 列，右矩阵 R 为 n 行 b 列。直接选行列、对行列分组求均值、旋转后截断、用训练学出投影，都可以用这个局部表达理解。**数据成本由 L 和 R 从哪里来决定。**

### 为什么形状吻合还不够

通道可以重新排序，只要相邻层执行对应的逆变换，模型输出就能保持不变。两份计算相同的网络，矩阵上同一个位置因此可能具有不同含义。Transformer 还要求残差相加的两个分支使用一致的坐标。[WID](https://aclanthology.org/2024.findings-naacl.2.pdf#page=3) 的共享映射和 [SliceGPT](https://arxiv.org/pdf/2401.15024#page=16) 的残差变换都在处理这个约束。

## 02　直接学习映射需要多少训练数据

### Weight Squeezing 用两个矩阵缩窄教师

[原文式 1–2、表 1–2 和表 5](https://arxiv.org/pdf/2010.06993v3#page=3) 采用前节的左右乘法。偏置和词嵌入按其存储方向只做单侧投影。用 GLUE 任务标签训练映射，也可加入教师输出蒸馏和隐藏态误差。训练结束后把乘积写入学生并丢掉映射器。

BERT-Medium 教师为 41.3M，学生保持八层。宽度为 32 的学生部署时约 1.1M，训练映射约 8.4M。MNLI 分数由教师的 81.3 降至 71.5，同尺寸直接训练为 65.0。论文按开发集选参，未给统一的训练 token 总数。

### Weight Distillation 同时压缩层数和宽度

[ACL 2021 论文第 3 节、表 1](https://aclanthology.org/2021.acl-long.162.pdf#page=3) 先把同类矩阵按相邻教师层分组。简写如下，Tⱼ 是组内第 j 个教师矩阵，aⱼ 是层方向的系数，A、B 是逐元素缩放和偏置。

$$
W_{S} = \tanh(\sum_{j} a_{j} L T_{j} R) \odot A + B
$$

先训练生成器，再直接微调生成的学生。两阶段都使用翻译标签与教师预测。三套训练语料分别约 61 万、180 万和 450 万平行句对。偏置 B 本身就有学生矩阵的大小，因此结果也包含额外参数和任务监督的贡献。

| WMT14 英德翻译 | 参数量 | 测试 BLEU | 相对推理速度 |
| --- | ---: | ---: | ---: |
| 原教师 | 96M | 27.47 | 1.00 倍 |
| WD Small | 80M | 28.18 | 1.95 倍 |
| WD Tiny | 55M | 27.12 | 2.57 倍 |

表中主要缩减解码器。论文同尺寸 Tiny 的普通输出蒸馏为 26.51 BLEU。结果说明训练过的映射能改善学生，不足以证明只靠权重就能保留翻译质量。

## 03　继承教师权重后，还训练了什么

### WID 把投影做进原模型

[WID，Findings of NAACL 2024，式 10–15、表 2](https://aclanthology.org/2024.findings-naacl.2.pdf#page=3) 在教师矩阵两侧接入单位矩阵初始化的压缩器。训练中以范数约束逐渐淘汰行列，相关残差路径共享或转置复用映射。最后裁去淘汰的部分，把剩余乘积固化成小矩阵。

原线性层也更新。论文用英语 Wikipedia 和 BookCorpus 训练 40 万步，批量为 960，再逐任务微调。BERT 从 110.1M 缩到 54.9M，论文综合开发集均分从 84.3 降至 83.4。**省去显式师生对齐损失，仍需要语料训练。**

### Low-Rank Clone 把权重投影和激活对齐绑在一起

[LRC 第 3 节、算法 1](https://arxiv.org/pdf/2505.12781v5#page=4) 对注意力、前馈层、嵌入和输出头中涉及残差宽度的维度作投影。按相容的矩阵方向，可写成教师矩阵右乘一个从教师宽度到学生宽度的投影。输出侧按存储方向调整，同一投影还约束中间激活。

映射阶段优化投影和学生 RMSNorm 参数。训练信号包括下一 token 预测、输出分布的 KL 散度及中间激活的均方误差。完成后用投影结果生成普通学生参数。

| Qwen2.5-3B-Instruct | [LRC-1.7B 案例，表 10、11、15](https://arxiv.org/pdf/2505.12781v5#page=27) |
| --- | --- |
| 压缩位置 | 残差宽度 2,048 降至 1,200。保持 36 层、16 个查询头、2 个键值头，前馈层中间宽度仍为 11,008。 |
| 映射及恢复 | Mixed 1.1 训练 200 亿 token，再用 UltraChat 做 2 亿 token 的监督微调。 |
| 结果解读 | 学生九项均分在微调前后为 63.43 和 64.98。表 1 中的 63.17 来自 Qwen3-1.7B，属于同尺寸参照。 |

映射器在部署时可移除，说明推理端不必保留教师。要判断训练数据能否省去，仍需看投影本身的学习过程。

## 04　纯权重能直接删掉哪些结构

### 折叠相似神经元

[Srinivas 与 Babu，2015](https://arxiv.org/pdf/1507.06149#page=4) 给出一个直观特例。若两个神经元对所有输入产生相同的标量激活，保留其中一个，把两个输出权重相加即可精确保留贡献。实际网络通常只有近似相似，误差取决于被删通道在真实输入上的行为。

[Model Folding 第 3.1 节、表 3](https://arxiv.org/pdf/2502.10216#page=13) 把一层的输入权重和下一层相应的输出权重拼成每个神经元的描述，再聚类。若 U 是每个原通道分配到一个簇的指示矩阵，前一矩阵对簇取均值，后一矩阵按簇求和。

$$
W_{1}' = (U^{T} U)^{-1} U^{T} W_{1}\qquad W_{2}' = W_{2} U
$$

[LLaMA 附录 I](https://arxiv.org/pdf/2502.10216#page=34) 联动处理 gate、up、down 投影，注意力按头处理。实验对部分层采用不同压缩比例。论文标称剪枝率 20% 时，LLaMA-7B 的 WikiText-2 PPL 从 5.68 增至 13.33，四项均分从 65.55 降至 50.17。这里取未做恢复训练的结果。

### 按权重判断整支注意力能否删除

[GatePrune 式 13、算法 1、表 2](https://arxiv.org/pdf/2512.20636#page=8) 用查询与键的乘积矩阵的 Frobenius 范数排序。按本文的列向量约定，乘积写成查询矩阵转置乘键矩阵。删除得分最低的注意力支路及对应归一化，保留残差和前馈层。评分无需前向或梯度。

| LLaMA-2-13B，40 层 | 七项零样本均分 | 论文报告的加速比 |
| --- | ---: | ---: |
| 未剪枝 | 67.83 | 1.00 倍 |
| 删除 4 个注意力子层 | 67.91 | 1.06 倍 |
| 删除 8 个注意力子层 | 67.09 | 1.12 倍 |
| 删除 16 个注意力子层 | 66.38 | 1.30 倍 |

四项与七项基准的任务集合不同。删 16 个注意力子层占该类支路的 40%，不能由此得到整模参数减少 40% 的结论。0.08 分的波动也不足以证明模型变强。

## 05　直接缩宽与低秩分解怎样计算参数量

### 只看前馈权重，也能导出稠密小层

[LILA 第 3 节、表 1 及附录 A](https://arxiv.org/pdf/2609.11163#page=7) 对前馈层的上投影权重取绝对值或将正负部分分开，做非负矩阵分解。依据删除某行前后奇异值分布的变化给神经元排序。同步删除门控和上投影的行、下投影的列，得到真正缩窄的前馈层。

Abs 和 Split 两版不需要校准，Act 版引入激活，恢复微调另计。以 LLaMA-2-7B 的 Spectrum-Split 为例，前馈层宽度减少 20% 和 30% 时，五项均分由 69.00 分别降至 62.70 和 57.57。该模型前馈层约占总参数的 64%，故前者对应整模约 13% 的参数削减。

### 把一张大矩阵拆成两张小矩阵

对 m 行 n 列的权重做截断奇异值分解（SVD），把奇异值吸收到两侧的任一因子中。保留秩 r 后，两张矩阵只需 r(m+n) 个标量。仅当这个数字小于 mn 且推理时直接使用因子，才实际减少存储参数。

| 原论文 | 映射和数据来源 | 同一实验内的变化 |
| --- | --- | --- |
| [权重压缩与去噪，表 1](https://arxiv.org/pdf/2402.16319#page=6) | 直接截断查询、键矩阵。更高压缩档还对部分层的 gate 和 up 作联合分解。无语料微调。 | LLaMA-7B 作者自测七项均分 61.36。标称 10% 档为 60.62，20% 档为 57.33。 |
| [LeSTD，表 1 与附录 G](https://proceedings.iclr.cc/paper_files/paper/2026/file/d695f1d2b37df1310f3b9d2bbc7e0a2f-Paper-Conference.pdf#page=9) | 把多头注意力的 Q、K、V 和转置后的 O 组织成张量，迭代求共享基并稀疏化核心张量。只拟合权重。 | 保留 80% 注意力参数时，GPT-J 的 PPL 为 8.86→8.92，Llama-2-13B 为 4.88→6.98。核的索引未计入。 |
| [Basis Sharing，表 1](https://arxiv.org/pdf/2410.03765#page=7) | 相邻两层共享基，用 WikiText-2 的 256 条、每条 2,048 token 估计激活。 | LLaMA-7B 在论文 20% 档的 PPL 从 5.68 增至 7.74。 |

同样是分解矩阵，选择保留方向时可以只看权重，也可以用输入加权。两者的数据要求和部署形式须分别说明。

## 06　少量校准如何帮助选择和补偿通道

### 用激活确定保留的坐标

[SliceGPT 第 3 节及附录 A.3](https://arxiv.org/pdf/2401.15024#page=16) 利用归一化网络的坐标变换性质，在残差流各位置以激活的主成分为基，改写读写这些坐标的矩阵，再删去低方差方向。保留完整基时旋转可保持计算等价，损失来自截断。主实验校准量为 1,024 条、每条 2,048 token，合计约 210 万个位置。

[DOTResize 第 3–4 节、表 1](https://arxiv.org/html/2507.04517v2#S4) 先选学生要保留的通道，再依据校准激活的相似度求离散最优传输，把原通道的贡献重新分配给保留通道。语言建模用 WikiText-2，零样本任务用同等 token 数的 Alpaca。每份校准为 128 条、每条 2,048 token。

| 同表对照，宽度减少 20% | Llama-3.1-8B | Mistral-7B |
| --- | ---: | ---: |
| 原模型 WikiText-2 PPL | 6.24 | 5.32 |
| 按激活幅值剪枝 | 29.33 | 15.68 |
| 幅值选择加 DOTResize | 16.57 | 10.08 |
| SliceGPT（同表基线） | 11.25 | 6.76 |
| PCA 加 DOTResize | 10.24 | 6.98 |

表中数字均引自 DOTResize 的比较，不能用来推断 SliceGPT 原论文采用相同的校准规模。Mistral-7B 上加入传输后未超过 PCA 截断。

### 用保留下来的通道补偿被删通道

[GRAIL 第 3 节、表 1](https://arxiv.org/html/2602.23795v1) 将教师原激活按样本排成 H，以同一批输入得到的压缩后激活记为 Z，求岭回归重建矩阵 B，再将它吸收到紧随其后的线性层。I 为单位矩阵，λ 控制正则强度。

$$
B = H^{T} Z (Z^{T} Z + \lambda I)^{-1}\qquad W_{S} = W_{T} B
$$

在 LLaMA-2-7B 上以 128×2,048 个位置校准。论文 40% 稀疏率下，Wanda 的 WikiText-2 PPL 从 15.16 改善至 9.98，Wanda++ 从 10.18 变为 10.44。补偿收益取决于已采用的剪枝方法。

## 07　多教师如何合成一份同尺寸权重

同一底座经过不同任务微调，通常沿用同样的层、词表和通道位置。设底座为 W₀，第 t 个教师为 Wₜ。下面的差分剔除了共同起点，保留该次微调引起的变化。

$$
\Delta_{t} = W_{t} - W_{0}\qquad W_{S} = W_{0} + \lambda \sum_{t} \Delta_{t}
$$

### 差分可以相加，也可以先处理冲突

**[Task Arithmetic](https://arxiv.org/pdf/2212.04089#page=24)**　直接相加时，λ 决定总更新强度。若有 T 位教师，λ 取 1/T 就等于直接平均教师。原论文附录 D.1 的合并实验在 0 到 1 之间按 0.05 的间隔用留出集选择系数。固定系数可只读权重。

**[TIES-Merging](https://arxiv.org/pdf/2306.01708#page=5)**　先按幅值裁去各教师的小更新。每个坐标以剩余更新之和的符号定方向，再只对同号的非零项求均值。分母是同意该方向的贡献者数。[TIES 附录 C.4](https://arxiv.org/pdf/2306.01708#page=22) 的固定设置保留 20%、缩放为 1，来自另一组 11 项任务的选择，可不再使用新任务的验证数据。

**[DARE](https://arxiv.org/html/2311.03099v3#S4.SS3)**　随机丢掉比例 p 的差分，把保留的差分除以 1−p，使每个坐标的期望不变，再接加和或 TIES。丢掉 90% 的微调差分仍要保存整个底座。第 4.3 节对解码器比较多个缩放和保留率。独立选参集的规模未明确。

### 保留各教师的主要更新方向

[TSV-Merge 算法 1](https://arxiv.org/pdf/2412.00081#page=6) 对每个矩阵的微调差分做 SVD。每个教师取约 1/T 的奇异方向，拼接左右奇异向量，分别做正交化，再将奇异值放回并重建合并增量。结果可直接加回原形状矩阵。

其初始研究以视觉模型为主，附录 B.2 在有验证数据时搜索整体缩放系数。迁移到 [OLMo-3-7B 的比较](https://arxiv.org/html/2604.01329v2#S4.T1) 时系数固定为 1。**同一算法可以有纯权重版和验证选参版，报告性能时必须指出采用哪一版。**

## 08　用权重推断教师看重的输入方向

### RegMean 让不同输入方向采用不同权重

[RegMean 式 2、算法 1 与附录 C](https://arxiv.org/pdf/2212.09849#page=4) 对同一线性层，选择一个学生矩阵，使其对每个任务输入的输出尽量接近相应教师。若各任务输入按行组成 Xₜ，对应的未中心化二阶统计量为 Cₜ。下式按列向量约定写出，† 表示伪逆。

$$
C_{t} = X_{t}^{T} X_{t}\qquad W_{S} = (\sum_{t} W_{t} C_{t})(\sum_{t} C_{t})^{\dagger}
$$

若各 Cₜ 相同且满秩，就得到简单平均。若某方向主要在数学任务上出现，该方向便更受数学教师影响。原文还对非对角项做缩减以稳定估计。其主实验统计最多 1,000 批，每批 16 条。接收方可以只拿到统计矩阵，但生成这些矩阵仍用过样本。

### ACTMat 从微调差分估计二阶统计

[ACTMat 第 3.1–3.3 节](https://arxiv.org/html/2604.01329v2#S3) 观察到线性层训练梯度由上游梯度和输入的外积构成。若跨步干扰、梯度与输入的相关性、训练中的分布漂移较小，微调差分的列间内积可近似反映输入方向。以如下代理量替换上式中的 Cₜ。

$$
\Delta_{t} = W_{t} - W_{0}\qquad \widehat{C}_{t} = \Delta_{t}^{T} \Delta_{t}
$$

这个映射只需要共同底座和各教师权重。论文对二维矩阵使用该规则，语言模型的嵌入和其余非二维参数仍取平均。验证集在同文中用于 RegMean 的统计和部分基线的选参，ACTMat 本身不需要这一步。

### 从多教师推广到单教师的障碍

**尺度不能忽略。** 上述近似一般带未知比例。只有各任务比例一致时，公共倍数才会在解中自动抵消。训练步数、学习率和更新幅度差异会改变实际贡献。

**缺少共同起点时信息不同。** 只有一份最终教师权重，通常无法分离底座和任务差分。直接用最终矩阵的自乘代替差分自乘，缺少这篇论文给出的推导依据。

## 09　同样大小的学生究竟超过了谁

### 三个同源专家合并的直接证据

[ACTMat 表 1](https://arxiv.org/html/2604.01329v2#S4.T1) 使用 OLMo-3-7B 的数学、代码和指令遵循三个 RL-Zero 版本。下面只摘录各任务的单次作答指标和论文所报均分，不混入多次采样结果。五项依次为 HumanEval、HumanEval+、AIME 2024、AIME 2025 和 IFEval。

| 模型或方法 | 代码 | 代码+ | 数学24 | 数学25 | 指令 | 均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原底座 | 50.8 | 47.3 | 22.1 | 21.6 | 30.7 | 34.5 |
| 简单平均 | 59.9 | 54.5 | 34.6 | 30.5 | 67.5 | 49.4 |
| RegMean | 59.1 | 54.8 | 30.8 | 27.8 | 74.7 | 49.4 |
| ACTMat | 62.7 | 56.9 | 39.9 | 29.8 | 81.5 | 54.2 |
| TSV | 62.6 | 58.4 | 39.7 | 32.1 | 82.8 | 55.1 |
| 各任务对应专家 | 62.0 | 57.0 | 38.2 | 30.7 | 82.4 | 54.1 |

**最后一行由不同专家组成。** ACTMat 的平均数略高，但HumanEval+、AIME 2025 和指令遵循均低于相应专家。TSV 的五项单次分数在这张表中均较高，多次采样的部分代码成绩仍低于专家。表内未给出足以断言微小差距显著的证据。

### 与固定的最佳单教师比较

[一项系统研究的表 2](https://arxiv.org/html/2511.21437v2#S3.T2) 对四个底座分别收集 12 个微调版本，比较 16 个基准的均分。合并全部 12 个版本时，按表中相对 Best FT 一栏的原值，Llama-3B 为 +0.82、Llama-8B 为 −0.58、Qwen-4B 为 +1.72、Qwen-8B 为 +1.49。

这支持“三组提高、一组下降”。表中四个差值的算术平均约为 +0.86，与论文平均行的 +1.13 不符。表注把参照写成固定最优单体，但单模型列仍有非零超越比例。因此这里只列分组数值，不将该表当作通用成功率。

[该研究附录 C](https://arxiv.org/html/2511.21437v2) 还说明启用了归一化，并在评测任务上分析超参数。等权、归一化的差分相加与直接平均密切相关，不能将这组结果外推到未经归一化的任意合并策略。

## 10　几百条样本如何改变多教师融合

### ProDistill 逐层学习哪些差分应该留下

[ProDistill 第 3–5 节、附录 B.3](https://arxiv.org/html/2502.12706v1) 从同一底座出发，让不同教师的差分分别乘以待学习系数。以各自领域的无标签输入为依据，逐层缩小学生和相应教师的中间表示误差。已经处理过的学生层参与后续层输入的计算。

论文在视觉和语言理解主实验中每任务使用 64 条无标签样本。生成任务从 AlpacaEval 2.0、GSM8K 和 MBPP 留出部分输入，再从评测中排除。不能把前述 64 条直接套用到 13B 生成实验。论文以 Adam 训练合并系数，还搜索学习率和轮数。

表 3 在数学和代码四个任务上，数学教师均分 0.2322，代码教师 0.1285，Task Arithmetic 为 0.2406，ProDistill 为 0.2806。在 HumanEval 上，融合模型 0.1280 仍低于代码教师 0.2378。综合改善和专长保留应分别判断。

### SLOA 合并两张矩阵共同完成的计算

[SLOA 表 4、第 4.3 节](https://arxiv.org/pdf/2610.06415#page=9) 先把 LoRA 的两张因子相乘并加回底座。注意力中值矩阵 V 读取信息，输出矩阵 O 把信息写回残差流。若各教师分别改变了内部基，单独平均 V 和 O 会产生教师之间的交叉项。

SLOA 利用校准激活对齐联合算子，再按目标秩分解。LLaMA-2-7B 使用旋转位置编码，论文在此设置中仅联合处理值和输出，查询与键单独处理。校准为每任务 256 条，三个任务共 768 条。

| 数学、代码、指令三个专家 | VO 秩 | 三项均分 |
| --- | --- | ---: |
| RegMean++ | 原尺寸 | 46.46 |
| SLOA-VO 原尺寸 | 128 | 48.17 |
| SLOA-VO 扩秩 | 256 | 48.64 |
| SLOA-VO 扩秩 | 384 | 49.19 |

同参数量的比较应取原秩 128。扩秩额外利用了表示容量，最高分不能直接归入 DryDistill-F 的固定参数结果。

## 11　跨架构映射还需要一个现成学生吗

### 直接截取大模型的权重

[跨尺寸加权研究式 8、表 6](https://arxiv.org/html/2607.18026v1#S5.SS2) 按目标小模型的形状复制兼容矩阵，裁切过大的矩阵，舍弃超出目标深度的层。设裁切结果为 P(W大)，与已训练好的小模型按系数 μ 插值。

$$
W_{S} = (1 - \mu) W_{\mathrm{small}} + \mu P(W_{\mathrm{large}})
$$

Qwen2.5-32B 向 3B 注入时，μ 在 1% 至 5% 之间取五个候选，用下游验证表现选择。16 项均分由 54.59 提高至 57.16，但 HumanEval+ 由 43.90 降至 43.29。小底座承担了大部分原有能力。该工作支持跨尺寸迁移，不证明从 32B 单独导出等效 3B。

### 用双方激活寻找层和特征的对应关系

[Transport and Merge 式 14、表 1、附录 B.1](https://arxiv.org/html/2602.05495v1#S4) 先确定源层对目标层的贡献，再分别将输入和输出方向投到目标坐标。按层加权后，仅修改目标中被选中的活跃神经元。默认每层选 128 个神经元，每个相关数据集抽取 2,000 条，另外区分是否做后训练。

例如 MalayMMLU 人文学科准确率从目标模型的 42.30 变为直接融合的 46.19，再经适配到 48.81。后一个增益有额外训练贡献。

### 只迁移增量，或者先对齐独立预训练模型

**[Cross-LoRA 算法 1](https://arxiv.org/html/2508.05232v1)**　对两个底座的对应矩阵分别做截断 SVD，以最小二乘关系对齐子空间，再映射源 LoRA 因子。迁移时不读训练样本，但需要两个已训练底座和源适配器，也没有生成目标模型的其余参数。

**[LMC-DM 第 4 节与附录](https://arxiv.org/pdf/2606.23607#page=15)**　学习保持端点函数的坐标变换，降低独立预训练模型之间插值路径的损失。Pythia-6.9B 和 OLMo-7B 的对齐均用 WikiText-103 训练 2 万步，批量 16、长度 512。低插值损失只能说明更容易连接两个端点，仍需单独证明能超过两端。

## 12　两项目标能否由一次映射完成

### 最接近的联合先例来自机器翻译

[Unfolding and Shrinking，EMNLP 2017，第 2–4 节、表 4–5](https://arxiv.org/pdf/1704.03279#page=7) 先并排组织三个翻译网络的隐状态，用分块权重保留各自的计算路径，再按层缩小这个联合网络。模型容量可以在不同层之间重新分配，同样的总参数量允许某些层变宽、另一些层变窄。

| 日译英模型 | 相对单网参数量 | 测试 BLEU |
| --- | ---: | ---: |
| 单教师参照 | 1.00 倍 | 23.5 |
| 三个模型集成 | 3.00 倍 | 25.9 |
| 联合后压缩，Normal | 1.00 倍 | 25.7 |
| 联合后压缩，Small | 0.50 倍 | 23.9 |
| 联合后压缩，Tiny | 0.33 倍 | 23.2 |

论文对线性嵌入用 SVD，对注意力用不依赖样本的合并，对 GRU 用真实激活重建并做随机梯度微调。它给出了两个目标都能成立的任务实例。训练依赖和循环网络结构限制了向现代 Transformer 的外推。

### 为什么“只做一次转换”也可能依赖大量数据

**[Weight Subcloning 第 4–5 节](https://arxiv.org/pdf/2312.09299#page=5)**　用 Pile 的 0.003% 对激活排序，保持残差坐标一致，切取权重、补偿尺度并删去部分层。GPT-2 从 36 层、宽 1,280 变为 24 层、宽 1,024 后继续做下一词训练。该比例仅代表排序所用的数据。

**[Boomerang Distillation](https://arxiv.org/abs/2510.05064)**　先压缩并蒸馏出小学生，再把教师的部分层放回去，得到多个中间尺寸。生成中间尺寸时无需额外训练，但最小学生已经通过训练与教师对齐。

### 对 DryDistill 的含义

联合路线最值得关注的是能否把各教师共用的能力只存一次，并把节省的参数留给互补能力。现有文献分别证明部分层可删、同源增量可合并，也有旧架构联合案例。三者合在现代通用大模型上，仍缺少同等强度的证据。

## 13　按能取得的数据和权重选择文献

下表按生成学生时可用的信息归类。论文没有披露的数据用量不计为零。

| 当前能拿到什么 | 最有参考价值的工作 | 它实际解决的问题 |
| --- | --- | --- |
| 一份教师权重 | [GatePrune](https://arxiv.org/pdf/2512.20636#page=8)、[Model Folding](https://arxiv.org/pdf/2502.10216#page=13)、[LILA](https://arxiv.org/pdf/2609.11163#page=7) | 直接选择或重组通道和支路。规模减幅、任务保持程度有明显差异。 |
| 教师权重，可改变推理形式 | [联合 SVD](https://arxiv.org/pdf/2402.16319#page=6)、[LeSTD](https://proceedings.iclr.cc/paper_files/paper/2026/file/d695f1d2b37df1310f3b9d2bbc7e0a2f-Paper-Conference.pdf#page=9) | 压缩矩阵或张量的存储表示。要另计因子、稀疏索引和执行开销。 |
| 一位教师及少量输入 | [DOTResize](https://arxiv.org/html/2507.04517v2#S4)、[GRAIL](https://arxiv.org/html/2602.23795v1) 各有约 26 万个校准位置的实验 | 用激活估计可替代关系，再把补偿吸收到最终学生权重。 |
| 同底座和多组微调权重 | [ACTMat](https://arxiv.org/html/2604.01329v2#S3)、固定系数的 [TSV-Merge](https://arxiv.org/pdf/2412.00081#page=6)、[TIES-Merging](https://arxiv.org/pdf/2306.01708#page=5) | 将差分映射回底座形状。ACTMat 直接估计统计，其他方法要注明超参来源。 |
| 每个教师还有少量领域输入 | [SLOA](https://arxiv.org/pdf/2610.06415#page=9) 每任务 256 条，[ProDistill](https://arxiv.org/html/2502.12706v1) 学融合系数 | 利用输入区分哪些变化在何种任务上有价值。后者仍要优化。 |
| 已训练的小模型或适配器 | [Cross-LoRA](https://arxiv.org/html/2508.05232v1)、[跨尺寸插值](https://arxiv.org/html/2607.18026v1#S5.SS2)、[Transport and Merge](https://arxiv.org/html/2602.05495v1#S4) | 将部分能力迁入已有模型，目标模型的预训练成本仍然存在。 |
| 具备大规模训练语料 | [Weight Distillation](https://aclanthology.org/2021.acl-long.162.pdf#page=3)、[WID](https://aclanthology.org/2024.findings-naacl.2.pdf#page=3)、[Low-Rank Clone](https://arxiv.org/pdf/2505.12781v5#page=4) | 可学习跨层和跨宽度的复杂映射，再固化学生。 |

### 对项目立项最有影响的两个判断

**DryDistill-S** 的关键缺口是用权重本身识别“删掉后仍能被其他通道补偿”的功能，并在实质性整模缩减下保住多类能力。仅提出左右投影或神经元合并已有明确先例。

**DryDistill-F** 最可信的起点是同底座专家。用微调差分代替激活统计已有先例。进一步的研究空间在于能否只凭权重判断哪些能力应共享、哪些冲突需要保留独立容量，并同时胜过简单平均与固定最佳单体。

以上为文献推论。文中“未找到”限定于本次检索，不能视作全球首创认定。近年预印本的结果应按所链接版本理解。

## 文献索引 A　单教师压缩与联合压缩

编号为 arXiv 标识或会议年份。点击英文题名可打开原文，具体章节和表号见正文。

| 编号或来源 | 论文题名 |
| --- | --- |
| 1507.06149 | [Data-free Parameter Pruning for Deep Neural Networks](https://arxiv.org/pdf/1507.06149#page=4) |
| 1704.03279 | [Unfolding and Shrinking Neural Machine Translation Ensembles](https://arxiv.org/pdf/1704.03279#page=7) |
| 2010.06993 | [Weight Squeezing: Reparameterization for Knowledge Transfer and Model Compression](https://arxiv.org/pdf/2010.06993v3#page=3) |
| 2009.09152 | [Weight Distillation: Transferring the Knowledge in Neural Network Parameters](https://aclanthology.org/2021.acl-long.162.pdf#page=3) |
| 2312.09299 | [Weight Subcloning: Direct Initialization of Transformers Using Larger Pretrained Ones](https://arxiv.org/pdf/2312.09299#page=5) |
| NAACL 2024 | [Weight-Inherited Distillation for Task-Agnostic BERT Compression](https://aclanthology.org/2024.findings-naacl.2.pdf#page=3) |
| 2505.12781 | [A Token is Worth over 1,000 Tokens: Efficient Knowledge Distillation through Low-Rank Clone](https://arxiv.org/pdf/2505.12781v5#page=4) |
| 2510.05064 | [Boomerang Distillation Enables Zero-Shot Model Size Interpolation](https://arxiv.org/abs/2510.05064) |
| 2502.10216 | [Forget the Data and Fine-Tuning! Just Fold the Network to Compress](https://arxiv.org/pdf/2502.10216#page=13) |
| 2512.20636 | [GatePrune: Data-free Pruning of Self-attention Layers via Query-Key Coupling](https://arxiv.org/pdf/2512.20636#page=8) |
| 2609.11163 | [LILA: Data-Free Structured Pruning of LLMs via Latent Spectral Geometry](https://arxiv.org/pdf/2609.11163#page=7) |
| 2402.16319 | [Data-free Weight Compress and Denoise for Large Language Models](https://arxiv.org/pdf/2402.16319#page=6) |
| ICLR 2026 | [LeSTD: LLM Compression via Learning-based Sparse Tensor Decomposition](https://proceedings.iclr.cc/paper_files/paper/2026/file/d695f1d2b37df1310f3b9d2bbc7e0a2f-Paper-Conference.pdf#page=9) |
| 2410.03765 | [Basis Sharing: Cross-Layer Parameter Sharing for Large Language Model Compression](https://arxiv.org/pdf/2410.03765#page=7) |
| 2401.15024 | [SliceGPT: Compress Large Language Models by Deleting Rows and Columns](https://arxiv.org/pdf/2401.15024#page=16) |

## 文献索引 B　激活补偿、模型融合与跨架构迁移

编号为 arXiv 标识或会议年份。点击英文题名可打开原文，具体章节和表号见正文。

| 编号或来源 | 论文题名 |
| --- | --- |
| 2507.04517 | [DOTResize: Reducing LLM Width via Discrete Optimal Transport-based Neuron Merging](https://arxiv.org/html/2507.04517v2#S4) |
| 2602.23795 | [GRAIL: Post-hoc Compensation by Linear Reconstruction for Compressed Networks](https://arxiv.org/html/2602.23795v1) |
| 2212.04089 | [Editing Models with Task Arithmetic](https://arxiv.org/pdf/2212.04089#page=24) |
| 2306.01708 | [TIES-Merging: Resolving Interference When Merging Models](https://arxiv.org/pdf/2306.01708#page=5) |
| 2311.03099 | [Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch](https://arxiv.org/html/2311.03099v3#S4.SS3) |
| 2412.00081 | [Task Singular Vectors: Reducing Task Interference in Model Merging](https://arxiv.org/pdf/2412.00081#page=6) |
| 2212.09849 | [Dataless Knowledge Fusion by Merging Weights of Language Models](https://arxiv.org/pdf/2212.09849#page=4) |
| 2604.01329 | [Model Merging via Data-Free Covariance Estimation](https://arxiv.org/html/2604.01329v2#S3) |
| 2511.21437 | [A Systematic Study of In-the-Wild Model Merging for Large Language Models](https://arxiv.org/html/2511.21437v2#S3.T2) |
| 2502.12706 | [Scalable Model Merging with Progressive Layer-wise Distillation](https://arxiv.org/html/2502.12706v1) |
| 2610.06415 | [Training-Free Transformer Merging via Sequential Local Operator Alignment](https://arxiv.org/pdf/2610.06415#page=9) |
| 2602.05495 | [Transport and Merge: Cross-Architecture Merging for Large Language Models](https://arxiv.org/html/2602.05495v1#S4) |
| 2508.05232 | [Cross-LoRA: A Data-Free LoRA Transfer Framework across Heterogeneous LLMs](https://arxiv.org/html/2508.05232v1) |
| 2607.18026 | [Rethinking Heterogeneous LLM Merging: A Weighted Model Averaging Perspective](https://arxiv.org/html/2607.18026v1#S5.SS2) |
| 2606.23607 | [Scaling Linear Mode Connectivity and Merging to Billion Parameter Pretrained Transformers](https://arxiv.org/pdf/2606.23607#page=15) |
