# 权重分布、激活与可迁移坐标

复算对象为 Qwen2.5-0.5B、OLMo 3 7B 基座与两个 RL 教师，以及 Pythia-160M 固定数据顺序对照。原有激活结果仍按相同样本、相同位置比较。本次新增的标量尾部与 Q 投影行统计均直接读取已校验权重，使用 CPU，未生成新学生。

## 权重接近零均值，尾部和谱随投影改变

对每个受测矩阵，用它自己的均值和标准差中心化及缩放。Qwen 样本取第 1、3、4、12、24 层，Pythia 取两份独立初始化的第 1、6、12 层。下表按观察矩阵取中位数。所有数字来自选定矩阵全量元素。

| 矩阵 | 平均值绝对值／标准差 | 超过 3σ 的元素份额 | 这些元素占中心化平方和 |
| --- | ---: | ---: | ---: |
| 标准正态理论参照 | 0 | 0.270% | 2.93% |
| Qwen 的 Q 投影 | 0.081% | 1.638% | 25.99% |
| Qwen 的 FFN 门控投影 | 0.144% | 0.551% | 6.97% |
| Qwen 的 FFN 上投影 | 0.046% | 0.413% | 5.10% |
| Pythia 两个独立种子的 FFN 上投影 | 0.302% | 0.408% | 5.08% |

Qwen 全部 24 层中，形状相同的 K 与 V 投影，前 16 个奇异方向约占 **36.9%** 与 **21.1%** 的 Frobenius 能量。形状相同的门控与上投影则约为 **7.8%** 与 **4.4%**。零均值、标量尾部、矩阵谱分别描述不同特征。[逐样本矩阵的标量尾部](scalar_tails.csv) · [全部 Qwen 层的权重与谱](../qwen/weights.csv)

## 行间尺度解释了大部分整矩阵厚尾

逐行中心化并缩放至单位方差，再把所有元素合并统计。两种口径都以各自标准差的 3 倍计尾部平方能量。逐行标准化给每个投影输出坐标相同的总平方能量，此处只改变统计口径。Qwen 取第 1、3、4、12、24 层，OLMo 3 7B 取第 1、2、8、16、24、32 层，覆盖各自选定矩阵的全部元素。

| 投影 | 行标准差 P99/P50 | 整矩阵标准化 3σ 外能量 | 逐行标准化 3σ 外能量 |
| --- | ---: | ---: | ---: |
| OLMo 3 7B 第 1 层 Q | 610.8× | 61.03% | 6.98% |
| OLMo 3 7B 第 1 层 K | 27.0× | 58.53% | 3.13% |
| OLMo 3 7B 抽测层 Q，中位数 | 1.52× | 15.43% | 5.53% |
| Qwen2.5-0.5B 抽测层 Q，中位数 | 2.60× | 25.99% | 7.80% |
| Qwen2.5-0.5B 抽测层 gate，中位数 | 1.51× | 6.97% | 4.66% |

OLMo 第 1 层 K 在逐行标准化后接近标准正态约 2.93% 的参照，Q 仍保留较多尾部。OLMo 其余五个受测层的 Q 行尺度 P99/P50 介于 1.39× 和 1.76×。整矩阵统一阈值同时反映了输出坐标之间的尺度差和坐标内部的分布，这两种现象在不同投影中的比重差异很大。[逐模型、逐层及逐投影复算](within_row_tails.csv)

对 OLMo 2 7B、OLMo 3 7B、Qwen2.5-0.5B 和 Qwen2.5-1.5B 的全部 116 层复算后，**232 个 Q/K 矩阵的尾部能量占比均在逐行标准化后下降**。下表各列在对应投影的全部层上取中位数，百分比表示超过 3σ 的元素占各自中心化平方和的份额。

| 检查点 | 层数 | Q 逐矩阵 → 逐行 | K 逐矩阵 → 逐行 |
| --- | ---: | ---: | ---: |
| OLMo 2 7B | 32 | 10.04% → 3.86% | 11.89% → 3.92% |
| OLMo 3 7B | 32 | 11.43% → 4.31% | 14.51% → 3.86% |
| Qwen2.5-0.5B | 24 | 18.56% → 7.46% | 16.13% → 7.83% |
| Qwen2.5-1.5B | 28 | 16.18% → 5.12% | 13.72% → 5.70% |

OLMo 首层 Q 行标准差的 P99/P50 在两代分别约为 **742× 和 611×**，之后 31 层各自最高 **1.73× 和 1.76×**。两份 Qwen 的 Q 投影全层最高约 **4.00× 和 3.14×**。两代 OLMo 都在第一层出现极强的行尺度差。两份 Qwen 的逐行标准化尾部仍明显超过正态参照，说明其行内还有较多异常值。逐行标准化在这里用于比较分布，实际裁剪依据还要计入所在模块的归一化和输出响应。[四个检查点的逐层全量统计](all_layer_qk_tails.csv)

OLMo 3 32B 首层 Q 也呈现强行尺度差。行标准差的 P99/P50 为 **420.76×**，其余 10 个抽测层中位为 **1.93×**，第 48、56 层分别还有 **25.63×、39.96×**。首层 Q 逐行标准化后，3σ 外的能量由 **71.28% 降至 4.70%**。相比之下，首层 K 的行尺度比从 7B 的 **27.00×** 降至 32B 的 **4.83×**。在 32B 首层，**3,479/5,120** 个 Q 行范数低于 0.01，只占该投影 **0.00565%** 的平方能量，其中 **2,375** 行的归一化 gain 绝对值小于 \(10^{-6}\)。这组复算直接读取原始 BF16 权重，未执行模型前向。[检查点回执](olmo32b_qk_transfer/summary.json) · [逐层尾部统计](olmo32b_qk_transfer/within_row_tails.csv) · [全部 RoPE 平面的配对 gain 统计](olmo32b_qk_transfer/gain_planes.csv)

## 近零权重行可以精确定位，整头仍在输出信号

OLMo 第 1 层 Q 投影的行范数 P50 约 0.00269、P99 约 1.641。底座和两位教师都有完全相同的 **2,964/4,096** 个行范数低于 0.01，这些行只占 Q 投影平方权重约 **0.00172%**。按头分组，**27/32** 个头的 Q 行范数中位数低于 0.01。在固定文本的三个复核域中，这些头仍占该层 O 投影前约 **46.6%–50.4%** 的平方激活能量。Q 权重描述查询路径，头输出还含实际聚合出的 V 向量。[Q 行与归一化 gain](olmo_query_rows.csv) · [对应头的实测激活](olmo_query_head_activations.csv)

用参数还能界定一部分弱坐标。设 $D_q,D_k$ 是 Q、K 各自整向量 RMSNorm 的维数，$d_h$ 是每头宽度，$a$ 是 YaRN 的旋转缩放因子。任一头的可见位置点积在实数算术中满足

$$
|s_h|\le a^2\sqrt{D_q D_k/d_h}\,\|g_{q,h}\|_\infty\,\|g_{k,h}\|_\infty .
$$

未乘 gain 的 RMSNorm 向量范数至多 $\sqrt D$。单位旋转保持 L2 范数。YaRN 将正弦和余弦同时乘以 $a=1.207944154$，点积界相应乘 $a^2$。表中以此作为全层保守上界。后续分层 RoPE 复评只对全局注意力层用 YaRN，滑动层的 $a=1$ 上界也保存在表中。三份检查点各 1,024 个头中，仅第 10 层第 3 头的保守界满足 $10^{-3}$ 阈值，其值为 **2.680×10⁻⁷**。第 1 层仅在 Q 归一化之后置零行范数低于 0.01 且 gain 绝对值低于 $10^{-6}$ 的坐标，三个检查点会选中 2,301–2,302 个坐标，单头分数扰动的保守界为 **1.118×10⁻³**。物理删除归一化之前的投影行会改变 RMS 分母，后 RMS 掩码的界适用于其定义的干预。[逐头全域上界](olmo_attention_logit_bounds.csv) · [行与 gain 的逐坐标条件](olmo_query_rows.csv) · [分层 RoPE 环境](../query_compact/frontier_layer_rope.md)

物理裁剪时可用少量权重投影近似被删部分的平方能量，在 RMSNorm 中补回分母。已用前两层的真实权重构造最坏方向，量出广义截断的保证与随机方向上的误差差异。[分母补偿推导与对抗方向检查](query_denominator.md)

在 OLMo 3 7B 的整模权重上，17.55% 的 RoPE 平面具有双方共同的低增益结构。阈值从 \(10^{-6}\) 收紧到 \(10^{-8}\)，这些平面仍保留 86.7%。保守实体学生按 Q/K 增益选择坐标并补偿分母，实际减参 2.691%，两个独立 2K 语料的 PPL 变化在 0.02% 以内。[共同平面与阈值扫描](../query_compact/rope_plane_stages.md#近零平面对阈值的敏感性) · [实体学生的配对复评](../query_compact/frontier_layer_rope.md)

## 等价的 FFN 权重可以给出迥异的范数排序

在 SwiGLU 的同一个通道里，将 up 行乘以 $c$、down 列除以 $c$，前者的线性输出与后者的变化相消。原始 gate、up、down 平方范数和却变为 $G+c^2U+c^{-2}D$。因此这个裁剪分数依赖同一函数的权重表示。

在 OLMo 2 7B 的 32 层实际 FFN 上，给每个通道独立施加从 $2^{-2}$ 到 $2^2$ 的固定种子二进制缩放。原始范数最小的每层 128 个通道，重参数化后与原集合只重合中位 **26 个**，全模型重合 **855/4,096 个**。在第 1、8、16、32 层用相同的固定合成输入执行两个 BF16 FFN，**131,072 个输出值逐值一致**。将范数分数对允许的缩放最小化，得到 $G+2\sqrt{UD}$，其 4,096 个选择则在这次缩放下全部一致。[逐层复算](../query_compact/olmo2_ffn_gauge_audit.json) · [复算脚本](../../scripts/olmo2_ffn_gauge_audit.py)

在未施加缩放的原检查点上，同预算实体对照进一步量出原始范数排序的后果。同为 3.343% 减参及直接切片，传播权重矩的方案相对原始范数方案，在 PG-19 和 C4 的开发 PPL 分别低 35.32% 和 31.58%。[真实同预算消融](../query_compact/olmo2_ffn_ablation/README.md)

## Qwen 的异常激活集中在位置而非单纯大范数行

Qwen 第 3、4 层的上投影行范数 P99/P50 只有 1.141 和 1.172，低于 24 层中位数 1.230。相同两层在 128-token 复核窗的前 1% 门控激活通道分别占了约 **99.66%–99.72%** 和 **99.35%–99.50%** 的激活平方和。用 32 个 512-token 片段复核并乘上下投影列平方范数后，位置 0 分别占约 **98.46%** 和 **97.18%** 的通道能量。移除位置 0 后，两层能量最高的 1% 通道占比降至 **8.80%** 和 **8.08%**。分母因此明确区分了整个片段与普通位置。这里相乘得到的是每通道单独贡献的能量，层输出还涉及通道交叉项。[128-token 激活](../qwen/activation.csv) · [512-token 位置对照](../qwen/drift.csv)

## 对齐取决于坐标与任务输入方向

- **Pythia 独立初始化。** 12 层上投影比较中，两个模型的标准差相对差异中位数仅 0.90%，前 16 个奇异方向的能量占比差异中位数仅 0.20 个百分点。同编号行范数秩相关中位数为 −0.0083，矩阵展平余弦为 0.00045。同编号 GELU 激活相关中位数 0.01033，打乱编号后 0.01052。尺度和谱相似没有提供可复用的编号。[权重对照](../pythia_weights.csv) · [激活对照](../pythia_summary.csv)
- **OLMo 共有底座。** 数学和代码教师完整投影矩阵余弦约为 0.99999，扣除基座后全模型增量余弦为 0.0183。两个更新的前 64 个输入奇异方向交叠中位数仍达 **26.24%**，保留每个输入坐标能量后随机翻转符号的对照为 1.58%。门控更新同期的输入交叠 **36.51%**，输出交叠 **1.52%**。更新可作用于相同输入子空间，并改变不同输出方向。这给逐模块融合提供了比整张量余弦更细的观察。[公共底座增量](../olmo/delta_norms.json) · [子空间交叠与零假设](../delta_geometry/subspaces.csv)
- **BF16 改动位置的重合很容易由权重尺度解释。** Math3.1 和 Code3.1 的主干中，约 **53% 和 58%** 的可见变化仅跨一个 BF16 刻度。共同改动占约 **30.3%**，按张量、指数和有效位区间配平的独立参照与实测仅相差 **0.03 个百分点**。共享能力的统计需要量方向和激活响应。[BF16 刻度对照](../delta_geometry/olmo3_think_complementarity/specialist_bf16_spacing/README.md)

## 哪些统计量对实际蒸馏有效

- **按裸幅值选择坐标会漏掉同源 Code3.1 与 Math3.1 的大部分已保存差量。** 两组对照各读五层和七种投影，合计各 **10.12 亿** 对参数。逐行按中点绝对值排序时，最高一成涵盖了 Code3.1 与 Math3.1 差量平方的 **1.84%**，数学融合端点与 Think 则涵盖 **10.71%**。前一组中，四张 FFN 下投影的实际权重误差有 **99.94%** 集中在恰好有两个等距 BF16 舍入值的位置。用真实激活联合选择能降低 FFN 局部误差，继承到全模型后，各任务域的概率变化方向仍不同。[权重直读、相同舍入误差的打乱对照和留出](../delta_geometry/olmo31_ffn_tie_rounding/README.md)

- **重复占主导的归一化向量仍可能把教师差量集中在单例。** Code3.1 与 Math3.1 的 **97.77%** 归一化坐标逐位相同。源 Q、K 中只出现一次的位型各占 **14.32%、15.45%**，却分别承载 **91.85%、88.23%** 的教师差量平方能量。实际用半数坐标学共享码本，另一半的 Q/K 权重误差高于直接复制。对两份已有检查点做精确共享，在保留逐坐标例外后，第二位教师的归一化载荷相对直接补丁再少 **4.65%**。[双教师载荷、单例和留出坐标](../delta_geometry/olmo31_joint_teacher_storage/shared_gain_maps/README.md)

- **BF16 重复值的集中度取决于归一化位置。** OLMo 3 32B 的 FFN 后增益中，一个典型向量最常见的 16 个位型覆盖 **74.91%** 的坐标。活动 Q/K 相应为 **18.71%/28.39%**。FFN 后增益的幅值 P95/P05 中位数为 **1.19×**，活动 Q/K 为 **2.98×/6.74×**。按向量检查索引开销后，共享 252 个向量可少存 **900,591** 个参数，完整检查点净少 **712,609 字节**，加载逐位复原原增益。[全体归一化向量分布、实物与质量复验](../../reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_gain_codebooks/README.md)

- **Q/K 的成对低增益比全矩阵尾部比例更接近可删信号。** OLMo 3 7B 同源分支复用同一批 **11,503** 个低增益平面。OLMo 3 32B 按单轴成对上界保护共享 K，构造时不读正文，实减 **1.7030%**。独立 PG-19 2K、C4 2K、PG-19 8K 的 PPL 分别变化 **+0.00872%、+0.00224%、−0.00222%**。[共用平面](../query_compact/rope_plane_stages.md) · [32B 实体和逐篇留出](../query_compact/32b_gqa_bounded_axes.md)
- **归一化增益能改进头内的候选初筛。** 在实际 BF16 学生隐藏状态上独立恢复 **25,223** 个可能缺失坐标的旋转平面，收益最高的 10% 平面占数学、代码正向 KL 改善的 **93.68%、93.94%**。在每头只复查约 20% 候选时，以平方增益修正权重行平方范数，召回的同头风险比裸范数多 **3.70、3.35 个百分点**。这两个数字衡量注意力概率，完整生成另用实际检查点验证。[逐平面干预与同层配对区间](olmo3_fused_qk_sensitivity/README.md)
- **FFN 通道需要核对实际激活和下游列的联合贡献。** Qwen 1.5B 倒数第二层恢复组和保留删除组的下投影列范数中位数为 **1.1257、1.1283**。恢复组在训练状态的加权能量占候选的 **69.04%**。固定词表，恢复最后两层 **94** 个通道后，困难 C4 PPL 下降 **1.035%［0.844%, 1.244%］**。[同文实体消融](../query_compact/qwen15b_late_ffn_exchange/native_and_ablation/README.md)
- **输出行的风险集中在少见的高响应上下文。** OLMo 32B 低秩尾词在 **97,678** 个 PG-19 目标中只命中 **4** 次，命中处的正确 logit 平均少 **13.54**。同预算校正在 C4 已见词元处补回 **72.6%** 的 NLL 差，在首次出现处补回 **7.7%**。重复命中共 22 次，其中 21 次来自同一篇的同一个词元。保留词表行时可分别统计普通曝光和条件峰值。[逐位置损失归因](../query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/README.md) · [合成干预及真实复查](../query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/synthetic_witnesses/README.md)
- **部分输出行的重复权重可按原 BF16 位模式共享。** OLMo 3 32B 原教师的 30 条稠密输出行在 **5,040/5,120** 个列位置逐位相同，每对只在 **11–38** 个位置不同。保存一条基准行与 **643** 个覆盖值后，检查点少存 **147,837** 个 BF16 值。加载恢复原读出矩阵，原生 logits 与已验收版本逐位一致。[原教师、精确存储与复评](../query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_shared_output_rows/README.md)
- **同一历史上平均偏移较小的权重，仍会改变完整生成的早期分岔。** OLMo 3.1 的读出保护版改动矩阵的 **0.4188%**，普通写回改动 **0.3404%**。前者在 360 个独立 MBPP 位置的平均 KL 约为后者的三分之一，HumanEval 功能通过却从 **77/164 到 75/164**。四道事后回退题各换回第一次分歧的一个词元，四个词元原本只落后 **0.03125–0.125 logit**，四题均恢复功能通过。这个对照限定在已发生的回退，候选权重的通用质量仍用完整程序评估。[物理矩阵、同历史复算与首次分歧回放](../delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/ordering_slot_transport/context_guard/signature_actions/ffn_margin_writeback/protected_readout_metric/README.md)
- **方向接近的教师与学生写回在独立措辞上均未改善。** 两条角色映射的秩一权重增量余弦为 **0.9786**。完整剂量教师版在来源冷载每种批形各新增 **12** 道严格通过，独立下标题仍为 **0/32**。在同一批新题上只换回来源措辞，实际执行通过 **11/32**。只换等价代码语法时，正确下标首选仍为 **0/32**。可用配对改写验证待迁移的方向是否覆盖同一规范的不同表达。[权重方向、新程序与措辞对照](../delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/ordering_slot_transport/context_guard/signature_actions/ffn_margin_writeback/gate_margin_transport/order_role_contrast/README.md)
- **配对可区分性、全局阈值和因果效应在新程序上分离。** OLMo 3.1 第 8 层返回处的激活方向正确排序 **11/12** 个盲题角色对，固定阈值逐题只判对 **13/24**，交换该投影无首选变化。末层实际改权后，原序和遍历角色的排序分差各抬高约 **3.42、3.04 logit**。源题保住的另一类动作在新题上仍失分。[逐层统计、原生干预和同状态冷载验证](../delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/ordering_slot_transport/context_guard/signature_actions/ffn_margin_writeback/gate_margin_transport/order_role_contrast/balanced_contrast/README.md)
- **V/O 谱尾适合初筛。** OLMo 3 32B 的 48 个滑窗层中，底部八轴的增益加权谱质量占比介于 **0.000914%–3.652603%**。在同样减少 **11,796,480** 个实物参数时，按四段旧训练前缀的整模响应选层，比纯权重谱选层在三个开发正文面板的 PPL 低 **0.058%–0.101%**，三个同文配对区间均低于零。两份实物的 PG-19 上界均超过预定的 **+2%**，相对已验收父件仍有质量代价。[同参实物、原生选层和独立开发正文](../query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/vo_nonlinear_tiles/README.md)

## 分布规律对成品的影响

- **静态代码写回的平方能量集中在正文竞争行。** 用 8 道旧函数的真实分岔拟合后，38 行合计 113,077 个 BF16 系数实际变化，` ending`、` if`、` counts`、` neighbors` 四行合计 **66.53%** 的平方位移，关闭围栏行只有 **0.34%**。旧题单独启用围栏增量仍为 **7/48**，启用其余行达到 **14/48**，完整写回达到 **20/48**。独立题的正向件为 **12/48**，原两行父件 **5/48**，同剂量反向 **3/48**。新算术未通过原非劣门，旧历史上的词元保护仍需独立检验。[实际更新和消融](../delta_geometry/olmo31_verified_stub_branch/README.md) · [逐行平方位移](../delta_geometry/olmo31_verified_stub_branch/readout/weight_footprint.json)

- 纯权重的 Q/K 选点把融合 7B 实减 **4.996%**。两个开发正文组相对密集教师的 PPL 增幅是 **0.626%、0.396%**。统一 BF16 SDPA 后端的严格程序却只有 **11/36**，密集教师为 **15/36**。正文整体统计和完整程序需要各自评估。[同预算实体、正文和自由生成](olmo3_fused_qk_sensitivity/fixed_weight_budget/README.md)
- 末层输出权重对能力的影响取决于当前位置的投影 `Δw·h` 和竞争分差。25 行变动在 **92,523** 个同历史算术决策中只翻转 **42** 次，**41** 次涉及三行。一次实际变化只有 **0.015625 logit**，就能将 `for` 推到与原首选并列。新轨迹保护只需微调这三行即可通过开发回放，独立算术仍可被 `total` 的一次分歧拖到上限。[行范数、同词元激活与单行对照](../delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/unseeded/answer_boundary/math_row_transplant/output_contract/completion_phase/static_body_transport/shared_row_modes/README.md) · [完整开发到独立生成的边界](../delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/unseeded/answer_boundary/math_row_transplant/output_contract/completion_phase/static_body_transport/observed_competitors/long_math_guard/README.md)

- 在归档开发向量上，`for`、`if` 两条新 BF16 行保留密集写回的 **97.23%、98.79%** 更新平方能量，仍能让 **124/124、43/43** 个候选算术投影恢复基座分数，并保住全部 **54** 个代码开发分数。同剂量零空间对照只恢复 **3/124、1/43** 个算术分数。这是 CPU 开发矩阵结果，原 488 处分差有三处需用相邻 BF16 格恢复兼容值，整模冷载结果仍待验证。 [方向约束、同剂量对照和精度口径](../delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/unseeded/answer_boundary/math_row_transplant/output_contract/completion_phase/static_body_transport/shared_row_modes/static_readout/README.md)

## 复算

~~~bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python reports/weight_statistics/recompute.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python reports/weight_statistics/recompute.py --all-layer-qk
~~~

命令使用仓库内已下载的官方检查点。对未重跑的激活、奇异值和任务评测，按上文链接使用既有结果。
