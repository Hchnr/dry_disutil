# dry_disutil

**能否直接从教师模型的权重算出一个更小或更强的模型？**

DryDistill 研究尽量不依赖样本的大模型蒸馏。输入是一份或多份教师检查点和目标网络结构，输出是一份可以独立推理的稠密学生权重。先测构造时不读取样本、不做训练的方案，再用少量校准文本定位误差来源。

[实测结论](docs/design/v0.0.1_kickoff/conclusion.md) · [执行记录](docs/design/v0.0.1_kickoff/record_20261217.md) · [复跑说明](docs/design/v0.0.1_kickoff/reproduce.md) · [全部结果表](reports/)

**约 5.098% 减参，原定通用压缩门通过。** 相对同输出头的稠密 Math 教师，WikiText‑2 困惑度 **+2.65%［+2.32%，+3.02%］**，14,256 道选择题任务等权差 **−0.40［−0.77，−0.02］个百分点**。全局共享秩版也通过同一质量门。 两套远版均提高的全局分立版同样通过，PPL **+2.67%**，选择宏差 **−0.36** 个百分点。[全局分立的同头稠密对照](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/program_math_margin_transport/larger_transfer/tail5098_math31_transplant/plane_exchange/lag_operator_swaps/global_high_band_ranks/independent_physical/common_utility/comparison.json) [逐层共享的同头稠密对照](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/program_math_margin_transport/larger_transfer/tail5098_math31_transplant/plane_exchange/lag_operator_swaps/shared_high_band_factor/physical/common_utility/same_head_dense.json) · [全局共享复验](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/program_math_margin_transport/larger_transfer/tail5098_math31_transplant/plane_exchange/lag_operator_swaps/global_high_band_ranks/shared_physical/common_utility/comparison.json)

**同参双教师融合的收益依赖评测任务。** 冻结的反向剂量版在 MATH 与 APPS 上，相对配对重采样的最佳完整教师两域等权高 **3.61［+0.31，+7.05］个百分点**。换到不重叠的 GSM-Symbolic P1 与 HumanEval+，同口径差为 **−1.24［−5.21，+2.66］**。继续以独立数学与代码两域作为同参融合的验收条件。[初次域外评测](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/channel_dose_reallocation/README.md) · [独立官方任务复验](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/channel_dose_reallocation/independent_recheck/README.md)

**等预算全局分立 Q/K 在两套独立题上复现远事实收益。** 由已冻结的同头动作件构造，约 5.098% 减参。严格远版从 **9/96 到 22/96**，分层配对 **+13.54［+6.25，+21.88］个百分点**。全局共享由 **9/96 到 18/96**，在两题库的近版合计也有正向差。新题的分立近版回退在旧题未重现。[两个原生题库及完整复判](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/program_math_margin_transport/larger_transfer/tail5098_math31_transplant/plane_exchange/lag_operator_swaps/global_high_band_ranks/original_distance/cross_cohort/comparison.json)

**6.477% 减参实物仍过同头教师通用门，专项代码下降。** 在 5.098% 分立父件上再减一亿 FFN 参数，直切和回折均留在同头教师 +5% 困惑度、−1 点宏均值的界内，固定 HumanEval 执行均为 **26/92**，父件 **31/92**。[6.477% 通用压缩门](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/program_math_margin_transport/larger_transfer/tail5098_math31_transplant/plane_exchange/lag_operator_swaps/global_high_band_ranks/independent_ffn_frontier/utility/comparison.json)

**权重统计已经改变了等预算的选法。** 四个 OLMo 和 Qwen 检查点的 **232/232** 个 Q/K 矩阵，逐行标准化后 3σ 外平方能量都下降。OLMo 3 7B 首层 Q 从 **61.03% 到 6.98%**。同样减参 3.343% 时，按权重矩选 FFN 通道，比裸范数排序的 PG-19/C4 开发困惑度分别低 **35.32%、31.58%**。对同源教师，公共底座绝对值最大的 10% 权重只涵盖约 **1.2%–1.4%** 的可见主干增量能量，融合时需单独统计各模块的教师差量。[权重和激活统计](reports/weight_statistics/README.md) · [等预算 FFN 对照](reports/query_compact/olmo2_ffn_ablation/README.md) · [同源教师差量](reports/delta_geometry/olmo3_think_complementarity/full_weight_geometry/README.md)

**同权配对执行消除了低秩 Q/K 实物的单请求开销。** 同一 H100 上，整请求相对因子件原生路径减少 **17.37%–20.47%**，并比普通 5.098% 动作件缩短 **3.53%–5.41%**。[四个固定请求和逐位复核（公开摘要）](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/program_math_margin_transport/larger_transfer/tail5098_math31_transplant/plane_exchange/lag_operator_swaps/shared_high_band_factor/physical/paired_native_b1/timing.public.json)

**共享低秩补回 Q/K，让两套独立远题均出现正向点估计。** 零数据构造、约 5.098% 减参。旧远题 **3/48 到 8/48**，新远题 **6/48 到 10/48**，新题两版等权差 **+10.42［0，+20.83］个百分点**。公开代码 **33/92 到 30/92**，同卡单请求多 **14%–21%** 时延。[BF16 实物、两套算术、代码和延迟](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/program_math_margin_transport/larger_transfer/tail5098_math31_transplant/plane_exchange/lag_operator_swaps/shared_high_band_factor/README.md)

**零数据等预算修复的两次独立复验仍存在算术差距。** 用 FFN 容量换回 1,536 个完整 Q/K 平面，旧题远版 **3/48 到 6/48**，新题远版 **6/48 到 8/48**，两次区间均跨零。新题同头 1.612% 参照远版为 **12/48**。仅恢复稠密 RMS 分母通过旧题远版 **2/48**；在同一分母上将原始 Q/K 内容放在原高频相位或同头低相位，分别为 **6/48、8/48**。[六臂新题复验](reports/delta_geometry/olmo31_distance_arithmetic_replication/README.md) · [相位与分母的受控试验](reports/delta_geometry/olmo31_distance_arithmetic_holdout/rope_phase_diagnostic/README.md)

只恢复稠密 Q/K 投影及其归一化增益，远事实严格通过从 **3/48 到 11/48**，近事实从 **23/48 到 20/48**。干预保留同一 FFN、V/O 和输出头，临时加回约 **3.66 亿**参数，仅比稠密教师少 **0.086%**。静态扫描中，原 5.098% 交换件删掉最高频四分位 **19.17%** 的 Q/K 增益加权权重能量，最低频四分位为 **2.10%**。完整恢复测量涵盖全部频带。[完整 Q/K 恢复](reports/delta_geometry/olmo31_distance_arithmetic_holdout/full_qk_diagnostic/README.md) · [逐频带权重统计](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/program_math_margin_transport/larger_transfer/tail5098_math31_transplant/plane_exchange/rope_quartile_static/README.md)

**5.098% Q/K 交换在公开代码题上取得执行收益，固定长度的远事实算术仍有明显退化。** HumanEval 预锁 92 题中，交换件较同预算父件执行通过 **26/92 到 33/92**，配对 **+7.61［+1.09，+15.22］个百分点**。新算术每对输入词元数相同，关键事实到提问的距离增加 58–68 个词元。交换件近版 **23/48**、远版 **3/48**，同头 1.612% 参照为 **21/48、16/48**。两者远近落差之差为 **−31.25［−52.08，−10.42］个百分点**。[公开代码配对](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/program_math_margin_transport/larger_transfer/body_head_factorial/qk_repair_transfer/three_arms/public_humaneval/README.md) · [独立远近算术](reports/delta_geometry/olmo31_distance_arithmetic_holdout/README.md)

**5.098% 等预算 Q/K 交换把独立代码由 7/48 提到 10/48、第五套算术由 21/72 提到 28/72。** 最终分差选位只用八条旧开发轨迹，交换 256 个完整 RoPE 平面，参数和整个 BF16 输出头保持原值。相对同预算父件，两项增益的配对区间均跨零。它通过原 **14,256** 道通用题门，HellaSwag 单项较父件下降 **0.53** 个百分点。第五套算术相对同头 1.612% 参照仍未通过 −5 门。[等预算实物、独立配对与通用质量](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/program_math_margin_transport/larger_transfer/tail5098_math31_transplant/plane_exchange/README.md)

**同为 5.098% 减参，保留 Math3.1 主干权重后，第四套算术由 2/72 到 32/72。** 两个模型使用同一分词器、同一压缩布局和逐位相同的分差输出头。Math3.1 这档换入分差头，Code24 由 **2/48 到 7/48**，五增零失，多重比较校正区间下界为零。新实物通过原 **14,256** 道通用题门。相较同头的 1.612% 实物，两套算术分别为 **32/72 对 33/72**、**21/72 对 25/72**，配对区间均低于预设门。[两类主干、两个输出头与第五套复验](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/program_math_margin_transport/larger_transfer/body_head_factorial/README.md) · [通用题回执](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/program_math_margin_transport/larger_transfer/tail5098_math31_transplant/original_utility/README.md)

**同一读出头迁入 5.098% 减参实物后，Code24 为 9/48 对 9/48，第四套算术均为 2/72。** 在同一个 OLMo Base 紧凑主干上换入两份完整 BF16 头，参数共 **6,925,971,456**，两臂相对只有原来改过的 38 行不同。代码两增两失，算术严格标签全部相同。来源不同的 1.612% Math3.1 压缩主干上，两头算术分别为 **34/72、33/72**。[5.098% 权重实物与配对](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/program_math_margin_transport/larger_transfer/tail5098_transfer/README.md)

**无标答探针修正了已测状态的词元竞争，独立算术严格判定持平。** 两种选点规则在同样的 242 个保护名额下，得到的两份 BF16 实物均逐词复现原分差保护头的 **48/48** 条代码输出和停因。留出的 **21,081** 个状态中，原头的 6 次首选翻转分别降至 4 次和 3 次。第六套独立算术上，原分差保护头和两份修正均为 **22/48**，严格判定逐题相同，同宽度原两行父件为 **23/48**，三者均未通过 −5 门。[无标答探针、物理实物和独立题](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/unlabeled_probes/README.md)

**同一个分差保护输出头在两档减参体上保住独立代码收益，第五套算术通过非劣门。** 实减 **0.466%** 和 **1.612%** 的 BF16 学生在 Code24 分别由 **5/48、4/48 到 12/48**，原有通过项均保留。新算术分别由 **22/72、20/72 到 25/72**，两组配对增益的 95% 区间下界均为零。较大减参件通过原 **14,256** 道通用题门，第四套算术仍低于预设门。较小件仍未通过前两套算术门。[两档权重实物、独立题配对和边界](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/README.md)

**极小的早期词元分差可以决定整题是否答对。** 六条旧算术失分的首处分岔上，父件胜词只领先 **0.0078–0.125 logit**。只在这一处替换成父件词元，随后自由生成，**5/6** 恢复正确末答和自然结束。分差版本的附加平方权重增量中，**96.57%** 集中在 ` result`、` -`、`)` 三行。[因果诊断和实际 BF16 逐行增量](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/margin_transport/README.md#权重为何影响整条轨迹)

**同一个正交输出头迁入 1.612% 减参实物后，代码增益、第三套算术和通用保真门保持。** 学生实减 **117,673,984** 个参数。独立 Code24 相对同拓扑原两行父件 **4/48 到 12/48**，八增零失，配对差 **+16.67［+6.25，+29.17］个百分点**。第三套独立算术相对同一父件均为 **48/72**，严格通过集合逐措辞相同。原 14,256 道通用题通过共同基准门。第四套算术为 **33/72 对 34/72**，配对下界为 **−5.56 个百分点**，低于预设的 −5 门。[实物、逐词核对和配对](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/larger_transfer/README.md)

**正交投影后的 0.466% 紧凑体保住了独立代码增益和第四套算术。** 去掉 514 个数学主方向后，实际 BF16 增量落入这些方向的范数份额为 **0.90%**。独立代码 **12/48 对同体旧父件 5/48**，配对差 **+14.58［+4.17，+27.08］个百分点**。独立第四套算术 **31/72 对 30/72**，配对差 **+1.39［−2.78，+5.56］个百分点**，达到预设 −5 门。[正交投影、物理实物和逐题对照](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/projected_axes/README.md)

**降低开发算术的 logit 偏移后，新题仍有算术回退。** 逐行竞争加权比同约束欧氏对照降低 **25.09%** 的开发算术 logit 偏移，两份增量方向余弦为 **0.99378**。减参 **0.466%** 的两份新实物均保持独立代码 **12/48**，加权件的 14,256 道通用题通过质量门。前瞻算术上，原两行父件为 **30/72**，原程序写回 **28/72**，加权件 **27/72**，欧氏件 **25/72**，程序写回三款均未过数学非劣门。[新旧方法匹配对照和逐题得失汇总](reports/delta_geometry/olmo31_verified_stub_branch/readout/competition_guard/README.md)

**低样本静态写回把新代码严格通过从 5/48 提到 12/48。** 用 8 道旧函数拟合，实际只改变 38 条输出行。相对原稠密两行版，24 个独立新函数和两种措辞的配对增益是 **+14.58［+4.17，+27.08］个百分点**，同剂量反向件只有 **3/48**。减参 **0.466%** 的同头实物逐词元复现全部 48 条代码输出，14,256 道通用题通过保真门。第二套算术上新稠密和紧凑件分别为 **27/72、28/72**，原两行件均为 **31/72**，两份新件均未通过相对旧单行的算术非劣门。[代码、方向对照和分布](reports/delta_geometry/olmo31_verified_stub_branch/README.md) · [通用保真](reports/delta_geometry/olmo31_verified_stub_branch/readout/compact/original_utility/README.md)

**第三套全新算术上，0.466% 两行紧凑实物逐题复现旧稠密基线。** 36 道新题各用两种措辞，严格通过均为 **44/72**，两模型逐题配对 **0.00［0.00，0.00］个百分点**。在相同读出头下，**1.612%** 大窄体严格通过 **48/72**，差 **+5.56［−1.39，+13.89］个百分点**，通过该新题组的 −5 非劣门。大窄体公开完整程序 **38/72**，签名补全 **17/36**。既有 48 道算术复用对照仍低于原门槛。[新题及四份锁定实物](reports/delta_geometry/olmo31_arithmetic_joint_holdout/README.md) · [1.612% 完整冷载和旧题边界](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/unseeded/answer_boundary/math_row_transplant/length_aligned_sided_qk/static_body_sensitive_compact/first_margin_guard/role_readout_fit_transfer/README.md)

**全新函数评测没有复现旧公开代码的严格通过增益。** 36 个新函数各用两种措辞，旧稠密基线、稠密两行版和 **0.466%** 两行紧凑版均为 **6/72**。紧凑版相对基线一得一失，严格配对差 **0.00［−4.17，+4.17］个百分点**。一条相同程序的执行标签不一致，重复隔离执行 32 次只成功 2 次，源于程序依赖无序集合的遍历次序。紧凑版与同头稠密件 **71/72** 条整段轨迹一致，严格通过集合相同。[新代码锁定、断言及直接比较](reports/delta_geometry/olmo31_independent_compact_code/README.md)

**两条输出行的定向保护通过两套独立数学的非劣门，代码收益保留。** 只从旧开发状态拟合 `for` 和 `if` 行，保持 7,298,011,136 个参数。两套不同题型的独立数学相对旧单行融合分别为 **53/72 对 52/72** 和 **31/72 对 29/72**，配对区间下界均为 **−4.17 个百分点**，高于预设 −5 门槛。公开完整程序仍为 **38/72**，签名补全 **16/36**，其中 **108/108** 条输出与原 25 行模型逐词元同停因。独立函数的三个主措辞严格通过 **7/72**，题号不变。[第一套独立数学](reports/delta_geometry/olmo31_native_math_holdout/comparison_math_forward_unprotected_sparse25_role_readout_fit.json) · [不同题型的第二套数学](reports/delta_geometry/olmo31_arithmetic_transfer_holdout/comparison_math_forward_role_readout_fit.json) · [公开代码逐条复跑](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/unseeded/answer_boundary/math_row_transplant/output_contract/completion_phase/static_body_transport/shared_row_modes/static_readout/native/public_code/comparison.json)

**两行保护迁入 0.466% 窄体后，同时保持代码收益和两套复用数学门。** 同头窄体实减 **3,401 万**参数。公开完整程序 **38/72**，签名补全 **16/36**。两套数学迁移复测分别为 **55/72** 和 **31/72**，原单行融合为 **52/72** 和 **29/72**，相对原单行的配对区间下界均为 **−4.17 个百分点**。两套题曾用于稠密件验证，因此这里衡量同一读出头迁到已冻结结构后的效果。[窄体实物和首套复用数学](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/unseeded/answer_boundary/math_row_transplant/length_aligned_sided_qk/role_readout_fit_compact/README.md) · [第二套迁移配对](reports/delta_geometry/olmo31_arithmetic_transfer_holdout/comparison_math_forward_role_readout_fit_minimum_shared_role_readout_fit_compact.json)

**联合模型减参 0.466%，公开数学与代码等权达 65.63%。** 保留原生 BF16 和相同分词器。完整程序从 **26/72 到 38/72**，签名补全 **14/36 到 16/36**，数学从 **53/64 到 52/64**，通过该公开补集的数学配对门。另 48 道不相交算术题的数学配对门未通过。独立作者主要措辞从 **3/72 到 7/72**。相对最强完整教师，两域等权差为 **+15.42［+10.01，+20.83］个百分点**。 [联合实体与冷载结果](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/unseeded/answer_boundary/math_row_transplant/length_aligned_sided_qk/static_body_overlay/README.md) · [公开配对](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/unseeded/answer_boundary/math_row_transplant/length_aligned_sided_qk/static_body_overlay/macro_comparison.json)

**零校准的 OLMo 3 7B 学生实减 3.72 亿参数（5.098%）。** 构造直接读取权重，校准文本、前向和反向均为零。PG-19 2K、C4 2K、PG-19 8K 的 PPL 分别增加 **1.54%、1.35%、1.79%**，都通过 +2% 上界门。14,256 道通用题等权均分变化为 **+0.226［−0.054，+0.518］个百分点**。[独立正文和长窗口](reports/query_compact/layered_ffn_holdout.md) · [通用能力配对](reports/query_compact/quality_gate.md)

**权重有强烈的行尺度差，同源教师差量又集中在不同坐标。** OLMo 3 7B 首层 Q 的行标准差 P99/P50 为 **611 倍**，逐行标准化使 3σ 外能量由 **61.03% 降到 6.98%**。在所测 Code3.1 与 Math3.1 的 10.12 亿对参数中，按每行原权重幅值取最高一成，只覆盖教师差量平方能量的 **1.84%**。缩窄时可先用 Q/K 的归一化增益与旋转配对定位候选，移植时需用原生隐藏态检查高风险词元分差。[分布、激活及同预算消融](reports/weight_statistics/README.md)

**保护完整开发轨迹仍未通过独立数学验收。** 三个输出行修正消除了 **13,485** 个开发决策上的全部 11 次首选翻转，并逐词保持 **108** 条公开代码。36 道新算术题两种措辞合计为 **50/72**，旧单行融合为 **52/72**。单独交换 `total` 行可在一道题上完整重现正确结束和触顶两条轨迹。另一份 **1.612%** 减参实物保住公开完整程序，但 48 道不相交算术由旧单行的 **67/96 降到 61/96**。[长轨迹、独立题和单行因果对照](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/unseeded/answer_boundary/math_row_transplant/output_contract/completion_phase/static_body_transport/observed_competitors/long_math_guard/README.md) · [1.612% 实体与失败分岔](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/unseeded/answer_boundary/math_row_transplant/length_aligned_sided_qk/static_body_sensitive_compact/first_margin_guard/README.md)

**把融合模型的一行输出权重差分加到原 Math3.1，公开数学与代码等权由 50.20% 提到 59.92%。** 参数量维持 **7,298,011,136**，数学 64 条和签名补全 36 条的输出逐词元保持。统一答案分隔符后，两种完整程序从 **1/36、4/36** 到 **10/36、16/36**，均要求自然结束。相对完整最强教师的配对差为 **+9.72［+5.56，+13.89］个百分点**。已见开发程序组仍有回退，PIQA、ARC-Easy 与 HellaSwag 的 14,256 道题通过原通用质量门。 [通用复核](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/unseeded/answer_boundary/math_row_transplant/utility_math_forward/README.md)。 [实物双格式配对](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/unseeded/answer_boundary/math_row_transplant/public_comparison.json) · [权重来源、载入及机制](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/README.md) 本地独立模型目录为 `artifacts/olmo31_math_row_transplant/`。

**同历史的 25 行静态写回把公开完整程序从 26/72 提高到 38/72。** 独立作者的三个主要措辞从 **3/72 到 7/72**，等剂量反向 **1/72**。公开数学和代码等权 **59.92% → 64.84%**，原两个数学措辞的同一道题都出现触顶，数学门的配对下界为 **−9.375 个百分点**。新实体无需推理时注入词元。 [独立题、等参实体与原门](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/unseeded/answer_boundary/math_row_transplant/output_contract/completion_phase/static_body_transport/README.md)

**正向融合模型减去 3,401 万参数，保留公开评测增益。** 按实际输入形状独立选择 Q/K 的低增益坐标，实体缩小 **0.466%**。32 篇独立正文的逐篇 ΔNLL 和 KL 均为零，数学 64 条严格判定一致、代码 72 条逐词元及停因一致，14,256 道通用题逐题选项一致。 [可复制权重、冷载与质量门](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/evaluation/signature_ladder/stub_clause/signature_state/shared_clause_effect/unseeded/answer_boundary/math_row_transplant/length_aligned_sided_qk/README.md)

**在同参融合模型上，多措辞首词写回把官方完整程序通过数从 1/36 提到 20/36。** 数学和签名补全得分持平，两域等权较融合父件高 **13.19 个百分点**，较最强完整教师低 **8.68 个百分点**。12 道新函数在两种完整程序提示上分别通过 **6/12 和 0/12**。只强制三个围栏词元，后者也只通过 **1/12**。[等剂量对照、新函数和官方配对](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/opening_dose/readout_writeback/paired_prompt_writeback/README.md)

**只改一个输出词元的权重行，Code3.1 在官方完整程序请求上从 3/36 到 16/36。** 签名补全和数学通过题号保持，两域等权相对 Code3.1 高 **9.03 个百分点**，仍低于完整 Math3.1。八道新编函数换用另一种完整程序提示，写回版为 **0/8**。直接交接一个开场围栏词元，同一 Code3.1 可以通过 **4/8**。实测首词分差上移在官方完整请求为 **2.625 logit**，在新措辞为 **0.922 logit**。[格式消融、单行实物和两套整题验证](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/cross_format_body/README.md)

**通过原质量验收的 7B 压缩模型，把两条长请求的整请求时延收窄到教师的 +0.24%–+0.34%。** 6.14565% 减参实体使用保留原归约次序的并行 Q/K 投影，在两条约 1,200 词元的全新提示上，比该学生上一版首词快约 **13%**。相对同样优化的完整教师，首词仍多用约 **14%**。固定输入与自由生成的 BF16 logits、输出词元和有效 KV 逐位一致。[原生验收、六个长度和瓶颈分解](reports/query_compact/olmo3_rank384_unique_prefill/README.md)

**根据自由生成的首次偏离加一条约束，可以多修好一道开发程序。** 同剂量无反馈版执行通过 **7/9**，闭环版 **8/9**，反向对照 **0/9**。闭环版只改写末层下投影，相对 Frobenius 位移为 **0.2261%**，保留 **137/137** 个原历史上的保护首选。排除直接来源和继承的保护题后，32 道数学与 36 道程序在两种格式下的通过集合与完整 Math3.1 逐题相同。[等剂量对照、权重谱与四臂留出](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/composition/closed_loop_writeback/README.md)

**全新提示中，独立提交预填缩短了首批最晚首词。** 同权重的 5.098% 减参学生在 PG-19 和 C4 两组各八轮配对中分别缩短 **11.22% 和 9.51%**，生成 ID、完整 BF16 logits 和有效 KV 逐位一致。与同样优化的完整教师比较，学生整队列用时少 **2.33% 和 2.15%**，最晚首词多用 **35.82% 和 34.87%**。两组独立正文续写仍高于 +2% PPL 上界。[端到端配对、同步消融与质量](reports/query_compact/olmo3_threaded_slot_prefill/README.md)

**同一代码历史上，前馈层的输入状态差比同层算子差大。** 九个分岔的零基第 23 层，两项归一化分支改动中位数分别为 **10.40% 和 1.18%**。联合四层算子能救回一道单层交换和最长 32 词元交接都失败的独立题。官方 HumanEval 的五道 Code3.1 独过签名题上，四层正向和反向都只救回同一道，八词元交接则为 **5/5**。[交叉执行和官方复验](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/natural_sources/ffn_factorial_replay/README.md)

**紧凑学生和完整教师同用 640 MiB 无损提示缓存。** 重复 PG-19 和 C4 队列中，学生首批命中 **5/8**，教师 **4/8**，学生整队列快 **9.30% 和 9.60%**，首批最后一条请求的首词仍更晚。全新提示上，学生对最快实测教师策略的整队列优势为 **2.35% 和 2.17%**，首批最后一条首词慢约 **33%**。缓存路径逐位复现同权重的 BF16 logits、交付 ID 和有效 K/V。四个质量面板中，只有重复混合 PG-19 通过 PPL 上界门槛。[重复与全新队列的端到端结果](reports/query_compact/olmo3_lossless_prompt_cache/README.md)

**从四条验证过的代码轨迹提取六个动作，可以写进同参 BF16 实物。** 末层矩阵改动 **0.15146%**，正常入口复现 **3/4** 条供体路径并执行通过，等剂量反向 **0/4**。另封的数学和双格式代码共 **46** 道题上，两域等权 **62.95%**，完整 Math3.1 **61.38%**。程序通过题号逐题相同，一道数学题因自然结束而新增严格通过。相对重采样中最强教师的区间为 **［−2.01，+4.69］个百分点**。[原生分岔和实物](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/lexical_code_branches/README.md) · [独立确认](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/code_writeback_confirmation/README.md)

**用分差下界保护早期决策，可以在原位移预算内写回九个拟合动作。** 7B 实物用 **0.3934%** 的矩阵位移翻转 **9/9** 个供体动作，保留 **137/137** 个用于保护的早期决定。外部复核中，旧写回 **27.50%**，加保护后 **30.00%**，完整 Math3.1 **32.92%**。新旧写回的配对区间跨零，完整程序提示四臂均为零。[单边写回、更新谱与外部冷载](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/physical_pair/output_rows/prefix_guard/README.md)

**减参 5.098% 的 7B 学生用合成 ID 预热四种已知长度。** PG-19 和 C4 首批首词中位分别从 **269.21 到 235.90 ms** 和 **198.00 到 116.34 ms**。整队列比各组最快的实测完整教师快 **5.15% 和 6.24%**。同权重路径的 BF16 logits、交付词元和有效 K/V 逐位一致，PG-19 自然续写 PPL 仍超出 +2% 门槛。[两域配对、建图显存和逐位复验](reports/query_compact/olmo3_shared_rms_rope/README.md)

**相同 640 MiB 作业缓存预算下，紧凑学生的重复提示更早交付。** 两组新请求中，学生比完整教师多命中一条首批提示。PG-19 首批首词中位为 **10.75 对 22.54 ms**，C4 为 **10.61 对 22.59 ms**，整队列分别短 **5.49% 和 5.61%**。预算充足且命中数相同后，教师首词中位略快。相同权重的生成及有效 K/V 逐位一致。新文档上的续写质量 PG-19 通过 +2% PPL 门，C4 未通过。[固定预算、命中条件与冷暖开销](reports/query_compact/olmo3_exact_prompt_cache/README.md)

**同前缀的教师差异主要来自隐藏态，写回响应也和大权重错开。** 在 27 个原生分岔上，只换隐藏态时 **27/27** 选中供体词元，只换输出头时 **1/27**。强制一个供体词元再由原模型续写，**14/27** 道原失败题通过。实际导出的同参数版只改末层 FFN 下投影的 512 行，原权重绝对值最高的一成有 **48.28%** 的原权重平方能量，却只占写回平方能量的 **10.46%**。[同前缀因果实验与 BF16 权重分布](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/README.md)

**局部写回能复现原动作，保留集的两域均分下降。** 同参版从原提示自由生成，**7/9** 个拟合样例同时复现供体动作并最终通过。与拟合题号分开的档案上，Math3.1 为 **55.75%**，同参写回为 **50.20%**，同剂量反向为 **51.12%**。两种代码提示的通过题号相同，数学共九失三得，九次失分有四次从第一个生成词元便发生分歧。[冷载、配对区间和得失明细](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/winning_prefix_splice/README.md#冷加载和自由生成)

**同样的权重位移可以在真实输入上互相抵消。** 保持 BF16 每行的移动次数、符号和步长，只交换舍入位置。留出函数的完整 FFN 响应偏差下降 **7.53%**。在输出舍入之前，下投影连续误差的改善中 **84.84%** 来自列间交叉项。完整词表的代码 KL 降 **2.40%**，配对区间跨零。[精确配平、激活分解与整模结果](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/code_guard/README.md)

**教师 FFN 的少样本写回未复现上一轮的算术增益。** 96 道 GSM8K 和 48 道 HumanEval 各用两种提示。写回的两域等权 **48.44%**，原中点 **50.52%**，同剂量打乱 **49.22%**，最强完整教师 **58.07%**。代码保护后的写回为 **48.18%**。[同参实体、双提示和完整教师对照](reports/delta_geometry/olmo31_ffn_tie_rounding/teacher_branch/official_replication/README.md)

**短请求优先并逐条发布首词，消除了混合预填中的主线程等待。** PG-19 半数请求回退的队列上，同权学生首批最早首词从 **297.56 ms 降至 44.13 ms**，首批中位从 **714.12 ms 降至 288.41 ms**，整队列约 **3.67 s**。同样优化的完整教师仍更早交付首词，学生整队列快 **4.90%**。生成 logits、词元和有效 KV 逐位一致。[原生执行、Nsight 归因及配对计时](reports/query_compact/olmo3_slot_prefill_wave/README.md)

**同源教师的最大权重很少承载可见差量，程度随教师对变化。** 在每组约 **10.12 亿** 对相同结构的投影参数上，逐行取绝对值最高一成，只涵盖 Code3.1 与 Math3.1 差量平方的 **1.84%**，换成数学融合端点与 Think 则为 **10.71%**。用 **1,536** 个无标签词元协调 FFN 的等距 BF16 舍入，在三个留出域降低完整 FFN 响应误差 **0.73%–1.78%**。数学前缀上，整模输出相对教师概率混合的 KL 由 **0.001254 到 0.001538**。逐模块误差和整模效果需要分别验证。[权重分布、实体和留出测量](reports/delta_geometry/olmo31_ffn_tie_rounding/README.md)

**5.098% 减参的 7B 学生将多长度预填图改为共享内存池。** PG-19、C4 的建图增量保留显存由 **3.78→1.01 GiB、1.34→0.28 GiB**，同权学生切换后的四组队列耗时变化均在 **0.1%** 内。半数请求回退普通预填时，两组队列相对同样优化的完整教师仍分别快 **4.86%、3.68%**。完整 BF16 logits、交付词元和有效 KV 均逐位核验，PG-19 的独立续写仍超出本批 2% PPL 门槛。[共享池、同优化教师及续写质量](reports/query_compact/olmo3_slot_prefill_pool/README.md) · [独占池与动态槽](reports/query_compact/olmo3_slot_prefill_graph/README.md)

**32B 第 45 层 K 分母支路从秩 16 实际缩到 4。** 第 45 层 K 投影少 **61,440** 个 BF16 参数，累计减参 **4.474195278%**，原开发、留出和通用任务全部通过。新变长检查中，超过 **6.35 亿个**原生 logits 与合格父件逐位一致。[物理缩宽与完整质量验收](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/k_denominator_block45/README.md)

**7B 的精确并行投影在新长度队列复现了提速，并将工作区限制在 64 MiB 内。** 两组独立 PG-19 和 C4 队列相对同样优化的完整教师分别缩短 **6.10% 和 2.15%**。PG-19 的同方案工作区从 **277.90 MB 降到 67.08 MB**。两组实际生成词元、完整 BF16 logits 和有效 KV 均与同权原路径逐位一致。另测本批文档的续写质量，C4 通过 +2% 配对上界，PG-19 超过门槛。[独立队列、资源和续写复评](reports/query_compact/olmo3_bounded_slot_projection/README.md)

**32B 的残差归一化向量中，向量内不同 BF16 值的数量合计只占位置数的 4.26%。** 按位型共享 252 个增益向量中的重复值，实体再少存 **900,591** 个参数，累计少存 **4.47400%**，完整检查点净少 **712,609 字节**。原生加载恢复相同增益，原来的六组正文与通用任务通过复验。收益体现在检查点存储。[权重分布与冷加载复验](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_gain_codebooks/README.md)

**5.098% 的 7B 学生用精确并行投影加速短输出服务。** H100 上 20–76 词元的 PG-19 与 C4 请求队列，相对相同优化基线的完整教师分别缩短 **7.12%、3.74%**，相对同权学生分别缩短 **4.97%、1.68%**。同权切换前后的完整 BF16 logits、交付词元和有效 KV 逐位一致。[八轮实测与适用形状](reports/query_compact/olmo3_slot_projection_dispatch/README.md)

**32B 将长上下文 KV 的物理预留改为按需增长。** 声明可续写 4,096 步、实际交付 24 个词元时，12,288 词元单请求和 8,192 词元双请求相对同图稠密均少约 **12.0%** 常驻 KV，整请求分别缩短 **1.29%、2.33%**，活跃分配峰值分别降低 **31.38%、25.72%**。相对上一版全额预留的压缩缓存，常驻 KV 分别少 **39.76%、44.20%**。另外实际交付 129 个词元，跨两次全局扩容及强制回退的完整 BF16 logits、有效 KV 和生成词元均逐位一致。[长上下文配对实测与复现](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_shared_output_rows/signed_key_cache_runtime/fused_append/folded_masked_sdpa/shared_sliding_bias/bounded_long_reserve/README.md)

**减参 4.4712% 的 32B 在长文中同时降低了 KV 占用和整请求时延。** 在保留 OLMo 原生滑窗 RoPE 的前提下捕获分段图，4,608 词元单请求在两张 H100 上分别比同图稠密缓存快 **2.59%、2.52%**。双请求在另一张卡上快 **4.11%**。实际常驻 KV 均少 **11.98%**，首词元比同图稠密多 **0.24%–1.15%**。完整 BF16 logits、有效 KV、输出词元和缓存耗尽后的回退均逐位一致。[三卡配对计时、逐位和回退](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_shared_output_rows/signed_key_cache_runtime/fused_append/folded_masked_sdpa/shared_sliding_bias/README.md)

**长滑窗请求省去了注意力中的 K/V 实体复制。** 已验收的压缩 32B 在 4,608 词元请求中，以零步长视图让五个查询头共享一组 K/V。整请求从上一版的 **2,237.67 ms 到 2,197.94 ms**，缩短 **1.72%**。有效 K/V、完整 BF16 logits 与输出词元逐位一致，常驻 KV 仍少 **11.98%**。同样采用共享视图的稠密缓存耗时 **2,010.45 ms**。[配对计时、显存与回退](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_shared_output_rows/signed_key_cache_runtime/fused_append/folded_masked_sdpa/README.md)

**32B 的无损 KV 节省已在两种常见请求上接近稠密缓存时延。** 将 Key 符号打包、KV 追加和稠密 Key 恢复合并到一次 CUDA 内核调用，保持同权完整 logits、有效 KV 和交付词元逐位一致。3,584 词元单请求、1,280 词元双请求的实际 KV 存储均减少 **12.33%**，相对同图稠密缓存的整请求时延点差为 **−0.06%、+0.09%**。跨滑窗的 4,608 词元请求实际 KV 减少 **11.98%**，整请求仍多 **5.84%**。[实测、复现和回退路径](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_shared_output_rows/signed_key_cache_runtime/fused_append/README.md)

**32B 将 30 条近重复输出行共享保存，完整验收的减参率推进到 4.471210711%。** 在原稠密教师上，435 对行各有 11–38 个 BF16 坐标不同，每行共 5,120 个坐标。共享代表行并保留所有差异，净少 **147,837 个 BF16 参数**，完整检查点少 **292,361 字节**。冷载逐位恢复原输出矩阵，所有原始验证评分和 5,994 条通用记录均与父模型逐字节一致。运行时重建原矩阵，尚无显存或延迟收益的证据。[几何、实物和正式验收](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_shared_output_rows/README.md)

**已验收的 32B 检查点具备分段图执行和无损 Key 缓存入口。** 两张 H100 上，分段图使 3,584 词元单请求从同权原生的 **3.756 s 到 1.435 s**，1,280 词元双请求从 **3.471 s 到 1.293 s**。相对原生完整教师，两种请求分别缩短 **41.23%、41.54%**。同权完整 logits、KV 与交付词元逐位一致。在相同单卡图路径中另开启 Key 打包，三种实测请求的常驻 KV 缩小 **12.321%–12.329%**，两项计时中的整请求开销约 **+2.7%**。[分段图与原生计时](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_shared_output_rows/split_request_runtime/README.md) · [逐位 Key 缓存、用法和配对计时](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_shared_output_rows/signed_key_cache_runtime/README.md)

**直接组合代码 FFN 与算术注意力矩阵，留出代码为 15/24，数学为 27/36。** 两处改动来自同一固定融合，组合未再拟合。原融合分别为 **6/24、27/36**，组合在代码上九得零失，数学通过题号相同。两域等权从 **50.00% 到 68.75%**，配对差 **+18.75［+8.33，+31.25］个百分点**。与重采样中重选的最佳完整教师比较为 **+12.50［−2.08，+25.00］**。四臂对照中仅代码矩阵为 **14/24、27/36**，全量 HumanEval 从原融合的 **79/164 到 76/164**。现有结果同时量到了局部代码迁移、数学保留和通用代码代价。[同参物理合成与两域配对](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/ordering_slot_transport/context_guard/signature_actions/ffn_margin_writeback/joint_arithmetic_code/README.md)

**固定输出头，在末层 FFN 中按真实分差拟合，独立签名程序从 6/24 到 14/24。** 同一面板的旧五行和较高剂量八行分别为 **11/24、12/24**。相对固定融合八得零失，函数族配对差为 **+33.33［+12.50，+54.17］个百分点**。HumanEval 为 **77/164**，原融合 **79/164**。实际只改写末层下投影，保持 **7,298,011,136** 参数，矩阵位移 **0.34037%**。原 32 道 MBPP 训练保护题逐词一致，独立 MBPP 仍通过 **8/23**，逐词一致为 **19/23**。[原生分差、实物和独立对照](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/ordering_slot_transport/context_guard/signature_actions/ffn_margin_writeback/README.md)

**32B 完整验收的减参率推进到 4.470752067%。** 精确移除输出锚中的 **3,631** 个 BF16 零增益，完整检查点少 **2,871 字节**。六组语言评分、生成、60 段 Wiki 和 5,934 道通用题均冷跑复核，原始评分与合格父件逐字节一致。[实物与正式验收](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_packed_output_anchor/README.md)

**7B 等参单行写回在独立排序任务上复现收益。** 以两位教师经执行核验的备选动作拟合一行 BF16 权重，给定循环前缀时，新函数的严格通过由 **5/16 提升到 12/16**，同剂量对照为 **11/16**。仅给函数签名和文档字符串时从 **1/16 提升到 6/16**。完全无代码前缀的文本任务仍未交付正确程序。[独立函数和三种提示入口](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/ordering_slot_transport/README.md)

**把改动分到五个实际竞争输出行，HumanEval 恢复到原融合的 79/164。** 旧单行版通过 **77/164**。五行版在 23 道独立 MBPP 上完整复现原融合的词元及结束位置。旧留出题有循环骨架时保持 **11/16**，只有签名时为 **2/16**，分别低于单行版的 **12/16** 和 **6/16**。五行中，原权重绝对值最大的 10% 坐标只承载 **14.97%** 的实际写回平方能量。[权重分布和留出实测](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/ordering_slot_transport/context_guard/README.md)

**7B 的签名补全从 6/24 提到 10/24，HumanEval 则从 79/164 降到 76/164。** 保持参数量不变，只改八个输出行。针对同一批签名决策的读出实验显示，相近隐藏态可要求同一对词元向相反方向变化。保留旧轨迹时，固定隐藏态线性映射的位移下界为原排序行范数的 **6.014%**。[实物、独立题和对偶证书](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/ordering_slot_transport/context_guard/signature_actions/README.md)

**已合格的 32B 检查点可无损再省约 239 MB。** 紧凑输入嵌入和 Q/K 增益的打包文件少 **239,251,950** 字节，完整恢复相同的 BF16 参数。两次独立冷加载核对了 256 和 3,584 词元的完整前缀 logits、后续解码、交付词元和全部 K/V，结果逐位相同。输入秩 359 的独立减参候选停在原质量门之外，该次实验使用的合格档为 **4.470740802%**。[无损存储和冷加载实测](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_packed_qk_gain/lossless_storage/README.md)

**7B 的双向循环一行修复能保护配对的单向程序，新 24 题通过数没有变化。** 实物重载通过 **5,764** 个原生位置，单行、四行都自然生成正确的双向程序。独立新题上两版均有 **14/24** 道在两个批次通过。同一任务的四行对照中，完整 Think 为 **16/24**，两个学生均为 **14/24**。[局部修复和独立题](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/causal_archive_graft/prompt_invariance/semantic_releases/physical_comparison/coordinate_support/restricted_weights/paired_loop_merge/README.md)

**之前完整验收的 32B Q/K 掩码实物累计减参 4.470740802%。** 从合格秩 128 和 4,096 新词元版出发，利用原 Q/K 掩码少保存 **128,236** 个无效归一化增益。严格入口恢复相同的归一化向量。重新运行的六组正文、60 段 WikiText-2 和 5,934 道选择题原始分数与父模型逐字节一致。更新没有使用新增校准。[严格重载、实际参数和完整质量门](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_packed_qk_gain/README.md)

**打包后的 32B 检查点可在加载时展开 Q/K 增益，保持原稠密增益的解码时延。** 在一张 H100 上，输入 256 或 3,584 词元时，与每步重建增益相比，后续 23 词元的时延分别低 **14.80%** 和 **14.75%**。所有前缀和解码 logits、交付词元和最终 K/V 逐位一致。一次展开保留磁盘压缩，实际常驻显存增加 **224,768** 字节。[逐位复核与同卡计时](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/exact_packed_qk_gain/runtime_cached_b1/README.md)

**压缩时优先保住成对方向的输出响应，融合时单独看同源教师增量。** 四份 OLMo、Qwen 检查点的 232 个 Q/K 矩阵逐行标准化后，3σ 外的平方能量占比全部下降。OLMo 3 首层 Q 在 7B 从 **61.03% 降到 6.98%**，在 32B 从 **71.28% 降到 4.70%**。7B 首层 27 个低 Q 范数头仍贡献 **46.6%–50.4%** 的注意力输出激活能量。相同 V/O 参数预算下，短探针选层比纯权重谱选层在三组正文的 PPL 低 **0.058%–0.101%**，两臂均未通过原 PG-19 开发门。[权重与激活统计](reports/weight_statistics/README.md) · [等预算 V/O 实物对照](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/vo_nonlinear_tiles/README.md)

**OLMo 3 7B 的纯权重融合在封存 80 题上超过最强完整教师。** 保持同样的 **7,298,011,136** 个参数，按原曝光题选定一个权重插值实体后，严格数学 **21/48**、闭合程序 **20/32**。两域等权 **53.125%**，相对分域重采样中重选的最强完整教师高 **11.46 个百分点［+0.52, +22.40］**。相对原固定融合的区间跨零，原固定融合的数学更强。原 14,256 道通用题对公共基座等权变化 **+0.96 个百分点**，通过原门。[封存综合与原始配对](reports/delta_geometry/olmo3_think_complementarity/reserved_closed_panel/paired_results.json) · [原通用验收](reports/delta_geometry/olmo3_think_complementarity/weight_only_row_transport/admitted_original_utility/scores.json)

**同结构教师的专长增量藏在相近的权重分布里。** 以同一基座为参照，Think 的全模型增量范数分别是 Math3.1 和 Code3.1 的 **114、137 倍**。在各约 634 万个主干坐标的两套采样中，基座绝对值最大的 10% 权重只承载这两份小幅增量的 **1.22%、约 1.38%** 能量。主干需要比较同坐标增量，输出头也值得单独检查。Think 的输出头 RMS 下降约 **7.8%**，同坐标位移却达到基座输出头范数的 **41.43%**。[全模范数、增量尾部与模块分布](reports/delta_geometry/olmo3_think_complementarity/full_weight_geometry/README.md)

**实减约 5% 的 7B 学生可以用两行读出权重叠加两个已定位的代码修复。** 从 10 道适配失败中找到两道只需改变一个词元决策的程序。两行联合写回后，同卡四行批的严格通过率从 **2/12 到 4/12**，两道旧修复逐词保持。另 12 道未参与构造的新程序保住同样的 **3/12** 道通过，其中一道原本失败的程序改为触顶。两道已拟合题的坐标消融中，按更新大小选前 10% 可逐词复现完整修复，按原权重大小做同预算选择则仍失败。[原生缓存干预、权重坐标消融及同卡配对](reports/delta_geometry/olmo3_think_complementarity/physical_compression_execution_panel/README.md)

**把这两行实际写回缩到 820 个 BF16 坐标，26 道题的执行判定与完整写回一致。** 只保留完整写回 **12.0%** 的改动坐标，原学生、完整写回、稀疏写回在新适配题上分别为 **2/12、4/12、4/12**，新留出均为 **3/12**，旧修复均为 **2/2**。三臂的 78 次同卡配对生成全部自然结束，稀疏和完整写回有 **22/26** 道生成词元和终止词元完全相同。[稀疏 BF16 实物与三臂复验](reports/delta_geometry/olmo3_think_complementarity/physical_compression_execution_panel/sparse_readout_physical/README.md)

**Math3.1 和 Think 的两个独有执行分支可以写入同一个减参学生。** 实减 **4.99622%** 的学生发现两处单词元决策后，只改输出头两行。原适配 **9/20**，两个单教师写回各 **10/20**，联合写回 **11/20**，按同等逐行剂量朝教师权重移动为 **9/20**。原提示下无干预生成，两道拟合题均通过。12 道独立留出仍是相同 **8/12** 道通过，两张 H100 分别复验，12 道生成均逐词一致。[两教师函数体对齐、实物与留出](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/README.md)

**重新定位两个教师动作后，同算法变体留出由 5/24 到 8/24。** 使用八道支持题选择和拟合分岔，保护协方差臂实际改写 12 行，参数仍为 **6,933,386,752**。与上轮两行模型配对差 **+12.50 个百分点［0.00，+25.00］**，保住六道历史修复。普通代价臂通过 **7/24**，自然结束 **17/24**，保护臂自然结束 **22/24**，上轮两行实体为 **24/24**。该组保护臂生成的词元仍比上轮两行实体多 **60.3%**。[跨提示分岔、物理审计和独立留出](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/README.md)

**第二套新程序未复现正确率提升。** 24 道题上两行母体、保护版、折半、完整轨迹回放的严格成功分别为 **12、12、11、11**。回放消除保护版两道围栏闭合前的循环触顶，生成词元由 **3,832 降至 2,495**，四行批生成轮数由 **2,079 降至 838**。八道无关程序四臂通过同样七道。本轮确认稀疏读出能控制停机和生成成本，局部回放匹配尚未带来独立程序正确率提升。[新留出、逐题成本与实际权重](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/README.md)

**完整 BF16 竞争约束把上一轮漏检的旧修复补回。** 相对近似回放仅再改两个输出行，重载后 **2,245/2,245** 个归档约束通过，17 条已成功轨迹全部自由复现。32 道另行冻结的程序上，两行母体、折半、近似回放和完整词表回放分别严格通过 **18、16、15、16** 道。完整词表回放比近似方案净多一道，保住原有通过集合。[两行修复、真实模型重载和新的 32 道程序](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/README.md)

**跨批次的首选变化来自上游隐藏态，归档约束需按真实批次复核。** 同一权重与相同归档前缀的 **2,245** 对位置上，固定隐藏态只换输出层布局，首选词元均相同。换成另一批次的真实隐藏态后有 **12** 处首选变化。联合离散修正只再改 **528** 个坐标，重载仍差两个归档条件。32 道此前未用于项目的官方 MBPP 程序上，两行母体与原 B4 写回的单行和四行严格通过集合相同，都是 **20/32**。[布局交叉、离散回执及公开程序对照](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/README.md)

**迭代修复 BF16 舍入后，同一 7B 实物在两种批次都保住 17 道归档程序。** 从上一版四行实物额外写回 **551** 个坐标，重载后 **4,187/4,187** 条归档约束通过。新排重的 **23** 道 MBPP 官方测试题上，联合实物与两份原减参对照通过相同的 **14** 道，两种批次均一致。联合实物与原四行回放在两种批次都逐词一致。[重载与自由生成](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/README.md#以完整归档反复检验舍入后的新违例) · [新公开题的四臂对照](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/remaining_public_mbpp/README.md)

**受约束投影收回 40.14% 的读出位移，同时保住全部归档决策。** 投影实物重载通过原 **4,187** 条约束，接近同位移的均匀回退出现 **47** 处违例。独立 17 道程序上，投影和原联合都通过相同的 **4** 道，四行交付量的差异区间跨零。一道已定位的旧循环里，对应行的权重偏移缩小 **56.7%**，触发处的词元领先余量由 **+0.125 升至 +0.375 logit**。[权重投影](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/parent_projection/README.md) · [独立生成](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/parent_projection/unused_author_programs/README.md) · [原循环复查](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/parent_projection/retrospective_public_mbpp/README.md)

**只改一个输出行，让两种批次都恢复归档正确程序。** 从学生真实前缀的分岔选择中找到可执行的 85 词元路径，再把竞争写回该输出行的 2,107 个 BF16 坐标。实物重载通过全部 **4,542** 条约束，单行和四行都自然执行通过。冻结的 24 道新作者题上，写回前后两种批次均逐题、逐词一致，严格通过 **11 道**。[实物写回与真实归档](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/causal_archive_graft/README.md) · [新作者题复评](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/causal_archive_graft/author_transfer/README.md)

**已验证的单行修复对同义改写没有带来收益。** 两个归档功能各换八种题面，原学生和写回版在单行、四行均通过同样的 **4/16** 个提示。另对上面的独立作者题回放，在四行的 2,059 个实际生成位置中，写回让 **1,852** 处目标词元的 BF16 分数发生变化，首选词元始终相同。该行在这组题上得到普遍抬分，竞争位置稀少。[同义改写和更名](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/causal_archive_graft/prompt_invariance/README.md) · [逐位置决策覆盖](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/causal_archive_graft/decision_coverage/README.md)

**第二份程序轨迹写入原实物，独立结构题少通过一道。** 复用旧供体轨迹后，第二道程序可在单行、四行均以 **79** 词元自然执行通过，旧修复也逐词保持。重载达到全部 **4,570** 个决策下限。20 道冻结的新作者题在两种批次都由 **5/20 到 4/20**，没有新增成功，单行和四行的交付词元分别增加 **8.04%、4.62%**。[物理写回](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/causal_archive_graft/second_archive/README.md) · [独立结构题](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/causal_archive_graft/cross_inventory_structural_transfer/README.md)

**局部比较修复只改一行，重载后可以复现同一正确程序。** 在学生原有控制流中把 `!=` 换成 `<`，两种批次都只需一次干预即可从错误变为正确；同位置的错误对照 `==` 实际更接近原首选，仍未通过断言。写回 `<` 行的 **2,634** 个 BF16 坐标后，重载保留原有 **4,542** 条下限，新增程序在另一张卡上两种批次都以 **94** 词元自然执行通过。[等剂量原生对照](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/causal_archive_graft/prompt_invariance/semantic_releases/README.md) · [物理验收](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/causal_archive_graft/prompt_invariance/semantic_releases/physical_comparison/README.md)

**限制重解把同一个比较修复从 2,634 个坐标缩到 16 个。** 原样截取 410 个坐标无法满足两处分岔余量。允许在选定坐标上重新拟合 BF16 值、使用 **1.25 倍**原更新 L2 后，实物经过独立重载通过 **4,856** 条决策。原分组的归档生成全部逐词复现，未参与拟合的 20 道已揭晓题在两种批次也与完整修复 **40/40** 条逐词一致，通过数保持 **13/20**。[等坐标预算对照、实物与复跑](reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/cross_prompt_action_transfer/trajectory_consolidation/full_head_native_margin/cross_shape/causal_archive_graft/prompt_invariance/semantic_releases/physical_comparison/coordinate_support/README.md)

**7B 融合权重可以直接物理压缩，数学质量取决于 Q/K 和生成预算。** 实减 **6.146%** 的学生在旧开发题上保持程序通过数；原 2,048 词元预算下严格数学为 **7/16**，母体 **10/16**。预算增至 3,584 后分别为 **15/16 和 16/16**。保留完整 Q/K 的 **1.134%** 减参权重已独立重载，在原预算为 **10/16 数学、12/16 程序**，母体为 **10/16、11/16**。这些是开发与机制结果。[6.146% 实物与同预算对照](reports/delta_geometry/olmo3_think_complementarity/physical_compression_transfer/README.md) · [长度诊断](reports/delta_geometry/olmo3_think_complementarity/physical_compression_transfer_extended_math/README.md) · [1.134% 实体复现](reports/delta_geometry/olmo3_think_complementarity/physical_compression_transfer_qk_restored/README.md)

**32B 同权解码通过分段 CUDA Graph 缩短整请求。** 两张 H100 的固定 C4 双请求，静态逆索引路径的输出间隔从 **76.03 ms 降到 41.02 ms**，整请求从 **2.105 s 降到 1.297 s**，轮内配对降幅为 **38.44%［38.27%, 38.54%］**。完整 BF16 logits、KV 和生成词元逐位相同。[请求计时与真实 CUDA 派发](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/balanced_local_basis/spectral_partition/split_decoder_graph/README.md)

**同一优化在已验收的 4.41916% 实体和独立 PG-19 长前缀上复现。** 双 H100 同批，整请求相对完整教师缩短 **31.57%［31.41%, 32.02%］**，首词慢 **9.75%**。与同权原路径比较，完整 BF16 logits、KV 与词元逐位相同。[长文双批次复验](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/joint_anchor_complement/sequential_gains/pg19_b2_split_decoder/README.md)

**同一 4.41016% 32B 谱分组实体的预填写回再经合并，首词相对上一条同权路径缩短 0.84% 和 1.63%。** PG-19 单请求整请求相对完整教师缩短 **2.12%［1.65%, 2.40%］**。C4 双请求点估计缩短 **3.26%**，配对区间跨零。真实逐层计时将剩余首词差距定位在奇数宽度的 Q/K 矩阵乘。仅对齐输出缓冲步长能保持逐位结果，CUDA 内核派发及耗时几乎相同。[完整 logits、KV、请求计时和 CUDA 内核](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/balanced_local_basis/spectral_partition/prefill_epilogue/README.md)

**保持 Q/K 奇宽投影的 BF16 算术顺序，进一步缩短了谱分组实体的首词时延。** 在两张 H100 的同轮对照中，PG-19、C4 相对上一条同权路径分别降 **6.58%、7.99%**。PG-19 教师与新学生的首词中位数为 **718.20、718.30 ms**，配对区间跨零。C4 新学生相对教师首词增加 **0.89%［0.67%, 1.11%］**，整请求增加 **0.21%［0.06%, 0.41%］**。两种形状的完整 logits、生成 ID 与有效 KV 均通过逐位检查。[逐层核验、内核适用形状及整请求计时](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/balanced_local_basis/spectral_partition/vector_split_projection/README.md)

**OLMo 3 7B 保留原分词器减参 6.146%，通过正文、六语和原通用验收。** 真实注意力引导的等参交换使用 **1,024 个拟合词元**和 **1,024 个独立校验词元**。困难 C4 相对教师的 PPL 配对上界降至 **+1.955%**，100 篇 PG-19 上界为 **+1.774%**，六语每字节损失上界最高 **+1.793%**。同一检查点的 WikiText-2 PPL 增 **1.157%**，14,256 道通用题等权变化 **+0.221 个百分点［−0.059, +0.508］**。 [真实激活交换、逐语复验与原通用](reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap/README.md) · [主干与词表消融](reports/query_compact/olmo3_vocab_paired_parent/backbone_factorial/README.md)

**OLMo 3 32B 实减 4.41916%，通过冻结正文和通用验收。** 将共享低秩基从 1,732 缩到 1,515 维，保留全部 100,278 个词元 ID，比上一个合格的共享基实体再少 **2,888,704** 个参数。三组独立正文 PPL 增幅的 95% 上界为 **+1.822%、+1.684%、+1.658%**，5,934 道通用题的宏平均变化为 **+0.021 个百分点［−0.350，+0.396］**。此轮复用已有校准状态，新增构造样本为零。[真实顺序拟合实体和冻结验收](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/joint_anchor_complement/README.md)

**OLMo 3 32B 的秩 1,280 权重实减 4.42887%，通过原全套验收。** 物理参数 **30,805,942,528**，比已验收的 1,515 秩档再少 **3,128,320**，输入、Q/K、FFN 和完整词元 ID 保持。三组独立正文的 PPL 增幅配对上界为 **+1.825%、+1.688%、+1.665%**。5,934 道原通用题的等权变化为 **+0.023 个百分点［−0.350，+0.411］**。[实体、正文和原通用门](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/nested_rank1280_guard/README.md)

**OLMo 3 32B 的减参前沿推进到 4.433339%。** 输出共享基由秩 1,280 降到 1,024，再恢复教师的 **128 个原始 SwiGLU 通道**，净少 **1,441,792** 个参数，实物为 **30,804,500,736**。三组独立正文相对完整教师的困惑度增幅上界分别为 **+1.812%、+1.689%、+1.668%**，5,934 道原通用题等权差 **+0.045 个百分点［−0.330，+0.432］**。选型复用 1,024 个旧目标词元，未做反向训练。[预算交换、分片审计与全部验收](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/rank1024_ffn_reinvestment/README.md)

**秩 528 的 OLMo 3 32B 通过原全套验收，实减 4.453824%。** 保留上一版的 FFN 权重和 100,278 个词元，复用 8,188 个既有隐藏状态重算较窄输出基的系数。实物 **30,797,897,984** 个 BF16 参数，较上一验收档再少 **6,602,752**。三组独立正文相对教师困惑度增幅上界为 **+1.820%、+1.713%、+1.695%**，5,934 道通用题等权差 **−0.036 个百分点［−0.424，+0.358］**，均通过原门。[秩与 FFN 预算对照、独立实物回读及正式验收](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/rank528_rank768_role_exchange/README.md)

**秩 256 的 OLMo 3 32B 实减 4.465057%，通过同一套验收。** 实物 **30,794,277,120** 个 BF16 参数，较秩 528 再少 **3,620,864**。三组独立正文的困惑度增幅上界为 **+1.829%、+1.737%、+1.719%**，5,934 道通用题等权差 **−0.053 个百分点［−0.445，+0.342］**。秩 128 的 PG‑19 开发上界为 **+2.006%**，越过原 **+2.00%** 门。秩 128 相对秩 528 的 PG‑19 额外损失集中在 **97,678** 个位置中的 **4** 次罕见词命中，涉及 **3** 个不同 ID。[权重分布、逐位置损失与正式验收](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/rank256_context_risk/README.md)

**用训练集中的真实尾词校准后，秩 128 正式过门，32B 实减 4.470343%。** 实物 **30,792,573,184** 个 BF16 参数，较秩 256 再少 **1,703,936**。复用原 **8,188** 个校准位置并新增 **14,144** 个独立 C4 训练前缀词元，PG‑19 开发上界由原嵌套秩 128 的 **+2.006140%** 降至 **+1.999609%**。三组独立正文的困惑度增幅上界为 **+1.825%、+1.727%、+1.700%**，5,934 道通用题等权差 **−0.004 个百分点［−0.392，+0.393］**。两份实物同卡测得的输出层时延下降 **0.15%–0.35%**。[训练集与独立集的排重、实物和正式验收](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/rank128_c4_train_tail/README.md) · [独立输出层计时](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/rank128_c4_train_tail/isolated_head_benchmark.md)

**秩 128 保持原减参率，新增模型前缀由 14,144 降到 4,096 词元。** 从同一训练注册表按原校准状态的读出风险选出 **64** 个尾词 ID，模型前向只读取各自一个 64 词元窗口。保留原 **8,188** 个校准位置，并复用前序约 **707 万**个训练词元的 CPU 筛查。三套独立正文和 **5,934** 道下游题均过原门，对较宽数据版的独立 PPL 配对区间均跨零。另将较宽数据版的词元与上下文做一一错配，词元出现次数、剂量和预算相同，三套独立正文的 PPL 均有小幅上升。[4,096 词元实物与资格回执](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/rank128_c4_fit_risk_4096/README.md) · [同预算错配](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/rank128_c4_target_derangement/README.md)

**秩 192 复用原 8,188 个校准位置，零新增模型输入通过原门。** 实减 **4.467700%**，三组独立正文困惑度增幅 95% 上界均低于 **+1.83%**，5,934 道通用题的预测与秩 256、秩 128 的 4,096 词元档逐题相同。同秩、同基底的条件重拟合提高了原始权重重构误差，同时改善两组开发 C4 的 PPL。单卡原生请求的速度差仍在测量波动内。[同参实物、权重分布与正式验收](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/rank192_archived_fit/README.md)

更低的均匀秩 176 使用同一批原校准值，PG‑19 开发上界 **+2.00002467%**，略高于原 **+2%** 门限。秩 128 和 160 的等字节分组读出也都停在开发门。[秩 176 边界](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/rank176_archived_fit/README.md) · [秩 160 等字节对照](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/rank160_capacity_match/README.md)

**秩 1,280 实体用零拷贝预填将首词时延降至同轮教师水平。** 双 H100、单请求 3,584 输入与 24 实际输出，首词从同权的 **501.18 ms 降至 459.91 ms**，配对下降 **8.21%**，同轮完整教师为 **459.78 ms**。完整 BF16 logits、有效 KV 与全部输出 ID 逐位一致。[73 个 Q/K 投影及 100 次真实请求](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/nested_rank1280_guard/guarded_refit_1280/runtime_exact_prefill_b1/README.md)

**OLMo 3 32B 实减 4.41016%，通过三组独立正文和原通用验收。** 保留全部 **100,278** 个原生词元 ID，用先前校准的 **8,188** 个有效隐藏态为 8,192 个罕见输出行拟合局部低秩基，比完整输出头的 4.35173% 档再少 **18,833,408** 个参数。PG-19 2K、C4 2K、PG-19 8K 的 PPL 增幅 95% 上界分别为 **+1.818%、+1.679%、+1.653%**。WikiText-2 PPL 增 **2.046%**，**5,934** 道多选宏平均变化 **+0.054 个百分点［−0.317, +0.429］**。[局部低秩实体、同容量随机分组与完整验收](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/balanced_local_basis/README.md)

**近等容量的单共享基实减 4.41020%，也通过同一套正文和通用验收。** 在同样的罕见行和精确参照上，单共享基的白化重建误差比谱分组低 **35.6%**，六组同文困惑度的点差均在 **0.00301%** 以内。C4 的 **14** 个首次出现罕见目标上，谱分组与单共享基的平均负对数似然分别为 **3.60、3.95 nat**，完整头为 **2.96 nat**。[近等容量对照、原通用验收及罕见目标回放](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/equal_budget_global_basis/README.md)

**4.41016% 谱分组实体的优化路径在两张 H100 实测长文整请求提速。** PG-19 单请求的配对整请求时延相对完整教师下降 **1.87%［1.58%, 4.18%］**。C4 双请求点估计缩短 **3.48%**，时延变化区间 **［−3.74%, +0.76%］**。首词分别慢 **7.67%、11.25%**。两种请求的同权优化均逐位复现完整 logits、真实交付 ID 与有效 KV。[4.41016% 实体的完整教师、同权与逐层计时](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/balanced_local_basis/spectral_partition/deterministic_runtime/README.md)

**保留完整输出头的 32B 档实减 4.35173%，静态重拟合可仅凭已有权重逐位重放。** 这一构造步骤零新增校准。PG-19 2K、C4 2K、PG-19 8K 的 PPL 增幅 95% 上界分别为 **+1.816%、+1.674%、+1.651%**，原通用任务也通过。[四参照独立分片、纯权重重放及通用验收](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/README.md)

**同一 4.35173% 实体在两张 H100 的确定性路径上缩短真实生成请求。** 成对 Q/K 预填与解码相对同权原生执行，将两个短 C4 请求缩短约 **38.90%**，4,608 词元 PG-19 前缀的请求缩短 **33.62%［33.31%, 34.21%］**。每个请求真实交付 24 个贪心词元，完整 logits、ID、64 层有效 KV 均逐位一致。[同权 32B 的确定性双卡复测](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/static_refit/deterministic_paired_runtime/README.md)

**与完整 32B 教师同卡驻留交替复测，4.35173% 实体的长文整请求缩短 1.39%。** PG-19 的 4,608 词元前缀加 24 步生成，整请求差为 **−1.390%［−1.642%, −0.212%］**，首词时延增加 **11.54%**，词间中位时延降低 **6.38%**。[完整教师、同权对照与逐轮实测](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/static_refit/deterministic_teacher_runtime/README.md)

**在独立 C4 双请求上复现相对完整教师的提速。** 保留同一 4.35173% 物理实体，双 H100 批量 2 的 1,280 词元前缀和每条 24 步生成，整请求缩短 **3.18%［2.68%, 3.76%］**，首词时延增加 **15.89%**，词间中位时延降低 **6.76%**。优化路径在同权校验中逐位重现 logits、生成 ID 和有效 KV。[双请求完整教师对照](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/static_refit/deterministic_teacher_runtime_c4_b2/README.md)

**在同一 4.35173% 实体上合并 Q/K 恢复与归一化，继续缩短首词时延。** 相对原学生执行，PG-19 单请求与 C4 双请求的首词时延分别降低 **3.12%、4.12%**。相对完整教师，两种整请求分别缩短 **2.11%［1.69%, 2.52%］、3.87%［3.05%, 4.20%］**，首词仍分别慢 **8.23%、11.07%**。两种形状的 logits、交付 ID 和有效 KV 逐位一致。[真实双卡请求与逐层耗时](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/static_refit/gqa_prefill_norm/README.md)

早期 **4.3512%** 词表方案已通过原通用任务，PG-19 开发 PPL 上界为 **+2.0445%**。新档固定参照系数，仅重拟合共享残差基后跨过了原开发门。[早期同词表对照](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/README.md) · [新档与同参上下文度量对照](reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/README.md)

**OLMo 3 32B 实减 4.045%，通过三组独立正文和原通用质量验收。** 真实参数减少 **13.039 亿**。两组 2K 和一组 8K 的 PPL 95% 上界为 **+1.696%、+1.507%、+1.571%**。14 分片独立权重包已完成原生重载。WikiText-2 PPL 增 **1.883%**，5,934 道通用题的宏平均变化 **+0.023 个百分点**。三张 H100 上的模型驻留少 **2.322 GiB**。初始原生驻留路径的批量 2 C4 整请求时延增加 **12.32%［+8.90%, +17.34%］**。[语言留出](reports/query_compact/32b_quartet_ffn_protection/README.md) · [通用验收](reports/query_compact/32b_quartet_ffn_protection/general_quality/README.md) · [独立权重包](reports/query_compact/32b_quartet_ffn_protection/standalone.md) · [三卡显存与计时](reports/query_compact/32b_quartet_ffn_protection/resident_streaming/README.md)

**空闲三张 H100 的固定请求复测中，4.045% 学生整请求快于完整 32B 教师。** C4 B2 及 PG-19 B1 的 24 步真实交付分别缩短 **3.45%、1.85%**，教师 A/A 在两种形状均通过稳定性门。同权优化在六个前缀上逐位复现 BF16 logits、有效 KV 和实际 ID。相对完整教师，首词时延仍增加 **15.98%、11.53%**。[空闲三卡正式交错复测](reports/query_compact/32b_quartet_ffn_protection/resident_streaming/combined_teacher/idle_replay/README.md)

**32B 的长单请求对齐预填进一步缩小首词差距。** 三卡 4,608 词元前缀的完整请求相对教师缩短 **4.50%**，首词只慢 **0.70%**。单请求长文专项在 48 本独立 PG-19 书上，相对同权模型的困惑度变化为 **+0.00306%**，相对完整教师的配对上界为 **+1.5743%**。双请求对齐的生成预检未通过。[实测时延、末位变化和长文留出](reports/query_compact/32b_quartet_ffn_protection/resident_streaming/combined_teacher/aligned_prefill_workspace/README.md)

**同权 32B 的精确 Q/K 路径改善了首词和解码。** 两卡长前缀预填的首词降低 **17.53%［13.49%, 21.73%］**。三卡 C4 双请求图将整请求比同权原生学生缩短 **8.42%**，逐词 P95 相对完整教师上界为 **+4.05%**。两组各自对照都通过 BF16 logits、真实 ID 和有效 KV 的逐位检验。[两卡首词](reports/query_compact/32b_quartet_ffn_protection/resident_streaming/prefill_restore/README.md) · [三卡真实解码](reports/query_compact/32b_quartet_ffn_protection/resident_streaming/qk_pair_stream/README.md)

**32B 同样减参 4.631%，按注意力组分配 V/O 宽度有独立正文收益。** 同一投影基下用 2,048 个校准词元估计真实响应，PG-19、C4 的开发 PPL 比固定宽度分别低 **0.911%、0.569%**。C4 相对完整教师的配对上界 **+1.529%**，PG-19 上界 **+3.132%**，两域开发门未全部通过。[原始 V PCA 对照](reports/query_compact/32b_quartet_ffn_protection/group_value_metric/README.md) · [等参变秩实物与逐篇评分](reports/query_compact/32b_quartet_ffn_protection/group_value_metric/postnorm_rank_budget/README.md)

**Qwen 0.5B 跨分词器的等参换词定位了中文质量差距。** 在减少 **18.64%** 参数的 49,152 行共享词表内，零校准换入 4,096 个完整教师汉词后，两组中文的 BPB 从 **4.63、4.59** 降至 **2.14、2.05**。同预算原 Qwen 图保留同一批汉词可到 **2.01、1.92**。新留出将配额从 4,096 提至 8,192，两组中文再改善 **0.311、0.325 BPB**，距离完整教师仍约 **0.41 BPB**。[四格和生成重载](reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/README.md) · [同汉词原图](reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/same_han_visible_control/README.md) · [8,192 档五域复评](reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/depth8192/README.md)

**保留完整 Qwen 0.5B 分词器时，精确父行加低秩残差能零文本减参 18.67%。** 尾部重构误差由 **62.24% 降至 50.33%**。同预算、同原生词元 ID 的独立三域正文上，英文、中文和阿语分别比无父行低秩档少 **0.123、0.243、0.272 BPB**，三域均仍落后于原图 49k。新实体已通过独立加载和原生生成。[五臂同文与真实重载](reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/depth8192/arabic1024/parent_residual_vocabulary/README.md)

**按文字系统分解词表残差后，完整 151,936 ID 的 Qwen 0.5B 在两批独立阿语正文上优于同字节预算的原图 49k。** 保留原分词器并零文本减参 **18.68%**，两批阿语分别少 **0.2393 和 0.2554 BPB**。在第二批中，逐行分秩较固定分组让英中各改善约 **0.013 BPB**，英中仍比原图 49k 多 **0.1265、0.1208 BPB**。两套磁盘实体均通过原生生成。[固定分组及逐词元归因](reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/depth8192/arabic1024/scriptwise_parent_vocabulary/README.md) · [逐行分秩及新留出](reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/depth8192/arabic1024/rate_distortion_parent_vocabulary/README.md)

**相同预算内校正尾部读出后，Qwen 0.5B 在两批异源中文和阿语上优于原图 49k。** 完整保留分词器、仍零文本减参 **18.68%**。OPUS100 的中文和阿语分别少 **0.0393、0.4429 BPB**，异源简中句子和阿语新闻分别少 **0.0552、0.5432 BPB**。两批英文 C4 仍落后。保持同权输出逐位一致的查表将 24 步整请求再缩短 **3.81%**，相对原图 49k 仍多 **4.70%**。[八臂正文与原生模型](reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/depth8192/arabic1024/vocab_moment_bias/README.md) · [异源复验](reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/depth8192/arabic1024/vocab_moment_bias/independent_ud/README.md) · [六条前缀交错计时](reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/depth8192/arabic1024/vocab_moment_bias/streamed_full_vocab/README.md)

**完整 Qwen 词表的 ASCII 组内校准用六个参数缩小英文差距，并保住中阿优势。** 用 **2,048 个训练词元**，无完整教师前向，实际参数预算与前一实体相同。两组新英语相对前一实体低 **0.0142、0.0284 BPB**，相对原图 49k 仍高 **0.0840、0.1822 BPB**。新中文、阿语相对原图 49k 仍低 **0.0282、0.4557 BPB**，均通过相对原实体的非劣界。[八臂正文、六个实际参数与独立原生重载](reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/depth8192/arabic1024/ascii_partition_calibration/README.md)

**用真实末层激活重建同预算 Qwen 词表，把两组英文与原图 49k 的差距缩小约一半。** 沿用 **2,048 个训练词元**做四次学生前向，只替换原有的一组词表尾部因子。相对同预算纯权重重建，C4、WikiText-2 分别改善 **0.0436、0.0714 BPB**。这两组英文相对原图 49k 仍高 **0.0549、0.0849 BPB**，中阿继续优于原图 49k。完整分词器、18.68% 减参与原生生成均已实测。[六臂配对、末层统计及物理重载](reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/depth8192/arabic1024/readout_metric_residual/README.md)

**固定读出度量，将 Qwen 的英语词首残差单独建基，在两组新英文继续缩小差距。** 同预算、同秩、同分组人数的哈希对照相比，C4 与 Wiki40B 分别低 **0.00494、0.00971 BPB**。相对原图 49k 仍高 **0.02699、0.04021 BPB**，中文和阿语仍低 **0.05428、0.46917 BPB**。保留全部原词元，构造无新增模型前向。[真实同预算控制与原生重载](reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/depth8192/arabic1024/lexical_residual_partition/README.md)

原词首模型在独立的英文 UD EWT 中比同预算原图 49k 低 **0.02692 BPB**，新 C4 仍高 **0.03390 BPB**。追加只针对首层 Q/K/V 的权重修正，把局部误差从 **23.62%** 降到 **13.41%**，C4 与 EWT 的实际读出质量均转差。[输入和读出的同码对照](reports/query_compact/qwen05_smollm2_tokenizer_mapping/han_row_exchange/depth8192/arabic1024/wordstart_input_geometry/README.md)

**同一 6.146% 检查点的单请求整图通过时延门槛。** C4 192 和 PG-19 640 词元的完整请求，相对同图教师的配对 95% 上界分别为 **+1.50%** 和 **+0.43%**，均低于预设的 +5%。双请求整图的对应上界为 **+24.49%** 和 **+38.65%**，均未达到门槛。各权重的运行时均通过全词表 BF16 logits、生成 ID 和有效 KV 的逐位检查。[单请求整图及双请求 eager](reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap/matched_runtime/README.md) · [双请求整图](reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap/matched_b2_graph/README.md)

**同一实体的双请求图少占 1.25 GiB 额外活跃显存，时延随输入长度变化。** 原位追加并让预填与解码共享 K/V 后，两张 H100 上的全词表 BF16 logits、计算出的词元和有效缓存逐位相同。最新 RMS 路径在共享 H100 上的 192 和 640 词元整请求区间上界为 **+1.18% 和 +2.30%**。换成两组独立的 1,280 词元前缀后，仍逐位一致，时延上界升至 **+13.97% 和 +16.03%**。两轮都未达到预设的低干扰测量条件。[共享 K/V 与显存](reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap/matched_b2_shared_prefix_storage/README.md) · [短、中前缀配对](reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap/matched_b2_rms_scalar_write/README.md) · [独立 1,280 词元复验](reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap/matched_b2_rms_long_requests/README.md)

**与完整结构的低数据 RACE 适配同文配对。** RACE 同时裁切 Q/K 与 V/O，比 6.146% 学生少 **17,920** 个参数。固定同分词器、文档和目标位置后，RACE 的 PG-19 与 C4 困惑度分别高 **7.67%** 和 **6.92%**。它使用 **2,048** 个校准词元，未运行论文的 KL 恢复。[两套语料逐篇配对及窄缓存](reports/query_compact/olmo3_native_race_rap_audit/README.md)

**同剂量的等参融合复现原专项优势。** 继承已选的晚层差量支持和总剂量，以统一系数与 BF16 舍入完成构造，随后叠加固定 Q/K 增益。无需新增拟合，GSM8K 和 HumanEval 的原专项等权分比最强教师高 **2.01 个百分点［+0.11, +3.99］**，14,256 道原通用题通过。将数学评分限定为正确且自然结束时，相对最强教师的等权差为 **+1.10［−0.69, +2.97］**。 [等参全量专项](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/boundary_rounding/formal/README.md) · [通用复评](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/boundary_rounding/formal/common/README.md)

**固定系数融合在两套独立题库上达到各项最强教师的点成绩。** MATH-500 标量子集上显式正确且实际结束 **73/93**，LBPP Python 通过 **14/101**，分别与 Math 3.1 和 Code 3.1 同分。两项严格等权相对最强单教师为 **+1.49 个百分点［−4.26, +4.80］**。数学样本主要覆盖难度 1–2。[未注册题组、三臂原生生成和实际执行](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/independent_domains/README.md)

**从教师注意力权重推导的旋转方向，在新题上提高了等参融合的实际完成率。** 仅从两位教师的 Q/K 权重推导低频 RoPE 交叉项方向，零新增数据、零样本前向。新数学题正确且自然结束为 **116/128**，原固定融合 **111/128**。程序通过 **42/96**，原固定融合 **41/96**。两域等权较固定融合高 **2.47 个百分点［+0.78, +4.56］**，较逐层合计剂量配平的反向控制高 **2.86［+0.91, +5.21］**。同一权重通过原 14,256 道通用题，在原 GSM8K 与 HumanEval 等权低于固定融合 **1.10 个百分点［−2.58, +0.27］**。[独立复测、全量与通用验收](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/teacher_skew_reciprocal/README.md)

**末层 FFN 的定向数学写回改善了局部词元概率，48 道独立题的整题分未提升。** 同参权重在 7 个独立参考位置的目标损失平均降 **0.02445 nat**。自由生成以数值正确且自然结束计，定向、原融合和同剂量对照分别为 **27/48、28/48、28/48**，定向相对原融合 **−2.08 个百分点［−8.33, +4.17］**。[实际权重、匹配对照和五臂原生生成](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/branch_transport/math_margin_ffn/README.md)

**统一等参写回使新数学题的原数字正确从 41/72 增到 48/72。** 用已有的 6,392 个历史词元保护晚层下投影，导出原生 **7,298,011,136** 参数学生。正确且自然结束从 **29/72 变为 30/72**，代码执行从 **22/96 降到 21/96**。在另 36 道减法与费率题上，原固定融合和保护写回分别正确结束 **32 道和 29 道**。严格综合未超过最强教师。[物理实体、168 道五臂配对与补充诊断](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/branch_transport/native_fork_down_bands/common_history_merge/README.md)

**新版 OLMo 3.1 的等参学生通过了数学、代码和通用验收。** 用同底座的 Code 3.1、Math 3.1 生成一个原生 **7,298,011,136** 参数 BF16 模型，GSM8K 正确 **892/1,319**，HumanEval 通过 **79/164**。数学原数字与代码执行等权分比最强来源教师高 **2.24 个百分点［+0.19, +4.37］**，14,256 道通用题宏平均相对公共底座变化 **+0.049 个百分点［−0.118, +0.216］**。零新增数据的低频 Q/K 增益更新继承少样本构造的供体。只计数学正确且自然结束时，相对最强教师的专项区间仍跨零。 [正式结果与复跑](reports/delta_geometry/olmo31_reciprocal_rope_gains/formal/README.md)

**Qwen2.5-1.5B 实际减参 2.505% 后通过了严格正文、六语和原通用验收。** 两组 C4 相对完整教师的 PPL 分别增加 **0.754% 和 0.809%**，95% 上界均低于 +1%。WikiText-2 PPL 增加 **0.953%**，14,256 道通用题宏平均变化 **−0.141 个百分点**。固定相同词表的消融表明，恢复末端 94 个 FFN 通道使困难 C4 的 PPL 降 **1.035%**。精确词表入口保留 **73.74 MiB** 权重节约，英文与俄文各一组 B1 完整请求相对原生完整教师慢 **1.46%** 和 **1.10%**，两组区间上界低于 +5%。 [模型与完整验收](reports/query_compact/qwen15b_late_ffn_exchange/README.md) · [秩消融](reports/query_compact/qwen15b_late_ffn_exchange/native_and_ablation/README.md) · [精确运行时](reports/query_compact/qwen15b_late_ffn_exchange/exact_vocabulary_runtime/README.md)

**Qwen2.5-1.5B 的 3.002% 减参档通过了原通用验收。** 将尾部共享因子降为 128 秩，恢复 400 个原型为精确行，并保留此前恢复的末端 FFN 通道。WikiText-2 PPL 相对教师增加 **1.31%［+0.87, +1.85］**，14,256 道通用题宏平均变化 **−0.20 个百分点［−0.60, +0.19］**。更严的留出检查中，新俄语、新中文和旧困难 C4 的区间上界仍高于 +2%。 [词表修复与严格留出](reports/query_compact/qwen15b_rank128_script_repair/README.md) · [原通用补评](reports/query_compact/qwen15b_rank128_script_repair/original_utility_supplement/README.md)

**同一 3.002% 减参预算的权重近邻实体通过了严格正文、六语和原通用验收。** 用已存精确词元的投影在相同文字系统内寻找尾词的权重近邻，新增写回不需要样本。严格 800 篇通过 **10/10**，最接近 +2% 门槛的中文上界为 **+1.99282%**，历史俄语上界为 **+1.667%**。同一检查点的 WikiText-2 PPL 相对教师增加 **1.010%［+0.734, +1.357］**，14,256 道通用题等权变化 **−0.176 个百分点［−0.552, +0.216］**。[实体、严格正文与通用复评](reports/query_compact/qwen15b_weight_parent_tail_residual/README.md)

**同一权重在三条逐位一致的 320 词元长请求上达到完整请求时延门槛。** 在两张 H100 上，以同等确定性原生教师为参照，俄语和两个独立 C4 请求分别得到 **+1.325%、+1.700%、+1.449%** 的配对时延上界。真实低秩输入在强制续写中逐位核验，三条计时均使用各自原生贪心轨迹，首词时延单列。[俄语长请求](reports/query_compact/qwen15b_weight_parent_tail_residual/exact_parent_long_input/README.md) · [跨卡两条 C4](reports/query_compact/qwen15b_weight_parent_tail_residual/exact_parent_long_input/c4_transfer/README.md)

**同一 Qwen 学生的双请求也通过完整请求时延门槛。** 英语与俄语在同一批的 64、320 词元前缀下，相对教师的整请求时延分别为 **+1.474%［+1.112%, +1.864%］** 和 **+1.239%［+0.818%, +1.681%］**。完整词表、续写词元和所有有效缓存逐位一致。首词时延的两组上界均高于 +5%，低秩输入的精度另用真实词元核验。[双请求逐位检查与三臂计时](reports/query_compact/qwen15b_weight_parent_tail_residual/exact_parent_batch2_input/README.md)

**同一 Qwen 学生的新预填入口使四组真实请求通过首词时延门槛。** 在分词阶段记录低秩词元位置，省去 GPU 查找引发的宿主同步。首词相对教师的 95% 时延上界为 **+0.229% 到 +3.575%**，其中一组 320 词元双请求实际包含 8 个低秩输入。与既有解码优化组合后，四组强制与自由续写的完整 BF16 词表、词元和有效缓存均逐位一致。[首词分段、四组同卡计时及组合精度](reports/query_compact/qwen15b_weight_parent_tail_residual/exact_parent_prefill/README.md)

**直接计时组合后的 Qwen 完整请求，四组的时延上界都低于 +1.42%。** 在同一卡分别测完整教师、只优化解码的学生和完整优化的学生。真实低秩混合双请求的完整时延比教师多 **0.884%［+0.638%, +1.418%］**，低秩前缀和低秩强制续写都实际进入计时。三组普通请求使用各自原生贪心轨迹。两组 320 词元双请求在这轮组合计时的首词上界仍略高于 +5%。[直接端到端计时及全量精度](reports/query_compact/qwen15b_weight_parent_tail_residual/exact_parent_prefill/combined_full_runtime/README.md)

**Qwen2.5-1.5B 的 3.041% 减参实体通过严苛正文和原通用质量门槛。** 保留原 128 秩词表，物理删除 132 个 FFN 通道，再用 3,584 个已有拟合词元做真实标签读出加权补偿。比此前合格档再省 **608,256** 个参数。新 256 篇通过四项准入，既定 800 篇通过十项严格检查，最紧中文配对 PPL 上界 **+1.9583%**。WikiText-2 PPL 增加 **1.0616%**，14,256 道选择题等权变化 **−0.245 个百分点［−0.654, +0.160］**。[权重、拟合成本和全量验收](reports/query_compact/qwen15b_rank128_ffn_target_fold/README.md)

**3.041% 检查点的精确词表入口通过两组双请求的整请求时延门槛。** 两组均预填 320 个词元。C4/俄语组固定续写，实际包含 8 个低秩前缀词元和 1 个低秩续写词元。英俄组运行自由贪心。两组相对同权原生入口的整请求分别缩短 **4.13% 和 4.56%**，相对完整教师的配对区间上界分别 **+1.96% 和 +1.06%**。首批交付的上界分别 **+4.90% 和 +9.29%**，后者高于原 +5% 门槛。四种请求形状的固定和自由轨迹共八组，logits、ID 与有效 K/V 均逐位相同。[冻结请求、原始配对与位级复核](reports/query_compact/qwen15b_rank128_ffn_target_fold/exact_combined_runtime/README.md)

**Qwen2.5-1.5B 的 3.081% 减参实体通过原严格正文和通用质量门槛。** 在 1,496,157,440 参数的跨层减宽实物上，用既有词表残差补偿输入，复用相同权重文件，本轮零校准。800 篇严格正文通过 **10/10**，历史中文 PPL 上界从同权重原入口 **+2.04881%** 降至 **+1.64170%**。WikiText-2 PPL 增 **1.1215%**，14,256 道选择题等权变化 **−0.242 个百分点［−0.633, +0.151］**。[输入补偿、自然留出与全量质量](reports/query_compact/qwen15b_rank128_ffn_input_complement/README.md)

**Qwen2.5-1.5B 的 3.109% 减参档通过同一正式质量验收。** 在前一档上从 FFN 再少 **442,368** 个参数，复用 **3,584** 个拟合位置决定哪些同层通道可以配对并写回一次权重。原 800 篇正文通过 **10/10**，相对完整教师的 PPL 上界最高 **+1.610%**。WikiText-2 PPL 增 **1.137%**，14,256 道通用题等权变化 **−0.299 个百分点［−0.713, +0.115］**。[一次权重写回和全量质量](reports/query_compact/qwen15b_rank128_ffn_matched_merges/README.md)

**Qwen2.5-1.5B 的 V/O 与 FFN 混合档实减 3.1762%，通过完整质量验收。** 恢复纯 V/O 档一半的 48 个删轴，用 112 个 FFN 通道支付。新盲 C4 的全词表 KL 从 **0.003016** 降到 **0.002242**，24 篇中 **23 篇**改善。原 800 篇十域全部通过，最大教师相对 PPL 上界 **+1.555%**。WikiText-2 PPL 增 **1.332%**，14,256 道通用题等权变化 **−0.297 个百分点［−0.702, +0.114］**。新高尾词暴露样本相对完整教师仍有差距。[同预算组件分配与完整验收](reports/query_compact/qwen15b_rank128_value_ffn_capacity_exchange/README.md)

**同一 3.1762% Qwen 实体在一张 H100 上，通过精确 V/O 解码图将真实整请求缩短 6.40%–7.37%。** 英俄和 C4/俄语双请求、C4 长单请求三组都实际向主机逐词交付 32 步。两条学生优化路径同原生逐位匹配完整 BF16 logits、实际 ID 和有效 K/V。首词较完整教师仍慢 **12.18%–15.50%**。[三组六臂交错实测](reports/query_compact/qwen15b_rank128_value_ffn_capacity_exchange/greedy_runtime/README.md)

给完整教师和学生同样的固定形状预填图后，学生的三组整请求仍快 **6.51%–6.71%**。教师首词为 **8.08–11.10 ms**，学生为 **15.89–23.47 ms**，各自优化入口逐位复现原生输出及缓存。[教师也捕获预填的验证](reports/query_compact/qwen15b_rank128_value_ffn_capacity_exchange/greedy_runtime/matched_teacher_prefill/README.md)

**同权首词对照定位到 FFN 的运算宽度。** 将 Qwen 1.5B 学生的 FFN 临时对齐，首词缩短 **15.57%–26.59%**，仅对齐 V/O 未观察到加速。全 FFN 对齐在三个请求上保留实际生成词元，仍有四个语种未过独立 800 篇的严格同权 PPL 门。通过固定请求逐位验证的 FFN 子集在两个双请求上缩短首词 **2.22%–2.51%**。[运算顺序、正文与工作区对照](reports/query_compact/qwen15b_rank128_value_ffn_capacity_exchange/greedy_runtime/aligned_prefill/README.md)

**3.081% 版支持从独立本地目录加载。** 运行时从已有张量和 **868 B** 清单重建输入补偿和输出残差，无需教师或预展开文件，输入投影新增 **0.75 MiB** 派生缓存。两个 320 词元双请求的固定与自由续写均通过逐位复核。相对已补偿的同权重原入口，优化整请求分别缩短 **7.95% 和 8.91%**。教师 A/A 两组均通过稳定性检查，优化入口相对完整教师的整请求上界仍为 **+7.12% 和 +5.54%**，高于原 +5% 门槛。[本地加载、位级验证与整请求计时](reports/query_compact/qwen15b_rank128_ffn_input_complement/deployment/README.md)

**3.081% 版在两组真实逐词流式双请求中通过整请求时延门槛。** 相对同样逐词交付的完整教师，英俄组和 C4/俄语组分别变化 **−0.65%［−1.43, +0.78］、+0.36%［−0.38, +1.34］**。混合组首词仍慢 **10.64%**。正常贪心及独立近似续词压力均通过全词表 BF16、生成 ID 和有效 KV 的逐位复查。[真实流式计时与精度](reports/query_compact/qwen15b_rank128_ffn_input_complement/deployment/actual_streaming/README.md)

同一权重的设备端解码可用无损输入缓存，两组整请求较旧优化入口均缩短 **4.26%**，相对教师的时延上界为 **+0.63% 和 +1.16%**。缓存计入后，参数与缓冲仍比教师少 **29.50 MiB**。混合组首词未过。[位级验证、指数分布与实际时延](reports/query_compact/qwen15b_rank128_ffn_input_complement/deployment/packed_decode_cache/README.md)

**Qwen 的 3.057% 实体在多语尾词上明显退化。** 固定主干和精确词表，将共享秩由 128 改到 96，实减 **854,592** 个额外参数。256 篇新文本中，俄中暴露组的尾词目标只占两个子集计分位置的 **1.87%**，却贡献了 **71.0%** 的净损失。[新增物理参数、逐篇配对和尾部损失](reports/query_compact/qwen15b_rank96_weight_parent/README.md)

**将额外预算移到 FFN 后，Qwen 3.059% 实体保住更多尾词能力，普通正文出现代价。** 在固定 128 秩词表下，从中段 12 层共裁去 192 个 FFN 通道。新独立俄中尾词位置的 PPL 相对 3.002% 实体为 **+0.754%［−1.863%, +3.191%］**，普通 C4 全文为 **+0.991%**。四项正文准入均未通过。[实际切片与同文预算对照](reports/query_compact/qwen15b_rank128_ffn_capacity/README.md)

**融合与压缩可在同一次权重构造中完成。** 来自旧 Code 与 Math 3.1 的 **5.0116%** 减参学生保留 69.32 亿参数，在全量 GSM8K 答对 **796/1,319** 道，HumanEval 通过 **77/164** 道。原数字与代码执行等权分相对最强来源教师提高 **4.10 个百分点［1.40, 6.73］**，相对稠密融合提高 **2.24［0.15, 4.41］**，同时通过原通用质量门槛。与更新版 Code 3.1 的等权分差为 **−2.01［−4.94, +0.85］**。[原全量生成和公共底座对照](reports/delta_geometry/math_delta_path_qk_ffn_budget/formal/README.md)

**同一旧版教师对也通过了原生等参融合验收。** 保持 **7,298,011,136** 参数，只减弱原压缩掩码所选通道，GSM8K 正确 **799/1,319** 道，HumanEval 通过 **77/164** 道。相对两位来源教师的最强者，原专项综合提高 **4.21 个百分点［+1.66, +6.76］**，共同底座的 14,256 道通用题差 **−0.087 个百分点［−0.370, +0.194］**。这次权重写回读取零新校准样本，继承早期少量校准得到的定向融合。相对更新版 Code 3.1 的原专项综合差为 **−1.90 个百分点［−4.68, +0.92］**。[同参、完整生成与通用对照](reports/delta_geometry/olmo_native_fusion_trajectories/README.md)

**Code 3.1 与 Math 3.1 的固定等参融合在 1,024 词元下提高了正确结束率。** 全量 GSM8K 的 **1,319** 道题中，固定融合正确且自然结束 **1,094** 道，最强源教师为 **1,030** 道，配对差 **+4.85 个百分点［+2.95, +6.82］**。与沿用的 HumanEval 成绩等权合并，差为 **+3.04［+0.94, +5.17］**，作为额外预算下的复评。新定向融合未超过原固定融合。原 512 词元判分仍单独保留。[两档真实原生生成与逐题配对](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/teacher_skew_reciprocal/formal/native_long_budget/README.md)

**换到 MATH 与 APPS 后，同一等参固定融合超过了项目的固定配方 TIES。** 新的 160 道数学题中正确且自然结束 **112** 道，Code 3.1 为 **105** 道。125 道程序题分别通过 **31、29** 道。两域等权相对 TIES 为 **+7.36 个百分点［+3.58, +11.20］**，相对最强源教师为 **+2.99［−0.36, +6.51］**。新程序子集单独比较时，两模型各通过 **8/45**。[六组同题对照和两批程序题](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/teacher_skew_reciprocal/formal/transfer_budget/README.md)

**完整移植 256 条 Math SwiGLU 通道通过代码预测保护，未达到留出数学迁移门。** 两组留出数学的预测得分都低于各自最佳拆分对照，局部挑选出的正交互没有在全网复现。[实际 BF16 四臂](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/coherent_donor_channels/README.md)

同一衰减规则迁到 Code 3.1 与 Math 3.1 的新版同参融合后，联合档在 GSM8K 正确 **906/1,319** 道，相对 Code 3.1 的 **849** 道增加 **57** 道，正确且未截断增加 **53** 道。HumanEval 从 **77/164** 下降到 **70/164**，数学与代码等权综合差 **+0.03 个百分点［−2.22, +2.12］**。三个衰减实体均通过通用验收；FFN 对完成数学的主效应为 **+2.96 个百分点［+1.40, +4.47］**。[等参四臂、正式专项和外部复核](reports/delta_geometry/olmo31_donor_topology_factorial/README.md)

同样的实际 BF16 权重位移下，定向衰减前 32 个奇异方向的能量从 **33.75% 升至 68.35%**，保留代码轨迹上的局部扰动下降中位 **45.3%**。独立生成的代码执行从同剂量均匀档的 **17/72** 降到定向档的 **15/72**。权重谱和固定路径响应解释了改动如何生效，未预测执行收益。[真实权重谱与五臂生成](reports/delta_geometry/olmo31_ffn_code_preservation/README.md)

在这份学生的同一物理权重上，合并 Q/K 恢复与 RMSNorm 写回，使两条 H100 前缀的 64 步完整请求缩短 **21.14%–24.43%**，固定词元续写的全词表 logits 与自由生成 ID 逐位相同。同轮相对稠密融合的耗时点差仍为 **+11.14% 至 +13.15%**。[同权重数值与计时](reports/delta_geometry/math_delta_path_qk_ffn_compact_norm/README.md)

在两条独立前缀上追加紧凑预填，相对仅优化解码使首词耗时分别下降 **44.18%** 和 **18.57%**，全词表 logits 与生成 ID 再次逐位一致。完整请求相对稠密融合的点差分别为 **+15.42%** 和 **−3.12%**，两条的 95% 区间上界仍高于 **+5%**。[独立预填组合对照](reports/delta_geometry/math_delta_path_qk_ffn_prefill_norm/README.md)

对逐词 Q/K 的八项能量做成组归约后，在另外两条新前缀的独立 20 轮实测中，完整请求相对稠密融合为 **−6.84%［−12.21, −1.47］**（PG-19）和 **+3.09%［−3.69, +7.90］**（C4）。两条前缀的全词表 logits 与生成词元逐位一致。PG-19 通过预设的 **+5%** 上界，C4 仍未确认。[独立精度与计时](reports/delta_geometry/math_delta_path_qk_ffn_short_rank_independent/README.md)

进一步融合预填的紧凑恢复与 RMS 写回，在另外两条独立前缀的 16 轮配对中，同一个 **5.0116%** 减参实体的完整请求相对稠密融合分别为 **+0.08%［−9.22, +4.75］** 和 **−5.40%［−9.95, +1.74］**，两条均通过预设上界。逐位结果再次复现。同轮旧预填路径也过线，新路径明确缩短的是 C4 的首词耗时。[共享 H100、B1、896 词元缓存复评](reports/delta_geometry/math_delta_path_qk_ffn_prefill_rms/README.md)

同一压缩实体扩展到两个真实并行请求后，与原生学生相比完整耗时降低 **28.35%–30.04%**。260 个全词表 BF16 输出与 256 个自由词元逐位相同。相对同 CUDA Graph 粒度的稠密融合，两条件耗时点估计差为 **+2.71%**、**+3.33%**，区间上界仍高于 +5%。[共享 H100、B2、1,024 词元缓存复评](reports/delta_geometry/math_delta_path_ffn128_b2/README.md)

将旧掩码迁移到单教师 Code 3.1，仍可零样本减参 **5.0116%**。相对完整 Code 3.1，WikiText-2 PPL 增加 **0.541%［0.318%, 0.749%］**，14,256 道多选宏平均变化 **+0.064 个百分点［−0.260, +0.394］**，通过原通用质量验收。全量 GSM8K 从 **849/1,319** 提高到 **893/1,319**，HumanEval 从 **77/164** 到 **74/164**。原数字与代码执行等权差 **+0.753 个百分点［−1.570, +3.074］**。两代纯 Code 模型的 FFN 删除掩码重合率从前八层的 **95.12%** 降至后八层的 **48.14%**。[同源掩码迁移、专项与通用评测](reports/delta_geometry/olmo31_ffn128_topology/README.md)

在 Code 3.1 的原结构原参数量上，只写入 Math 差量使 GSM8K 原数字从 **849** 增到 **870**，其中正确且未截断只从 **726** 增到 **727**。HumanEval 从 **77** 降到 **76**。原数字与代码执行等权差为 **+0.491 个百分点［−1.485, +2.507］**，综合增强尚未确认。[等参正式全量及通用验证](reports/delta_geometry/olmo31_sequence_weight_balance/donor_only/formal/README.md)

零样本直接映射在 **OLMo 3 7B 减参 5.098%、OLMo 2 7B 减参 4.033%、OLMo 3 32B 减参 3.313%** 时，通过了语言建模留出和各自的通用任务门槛。用 **2,048 个训练词元**辅助裁剪词表后，OLMo 3 7B 的 **6.937%** 档通过独立六语、四组英文文本和 14,256 道通用题复评。[独立六语与通用题](reports/query_compact/olmo3_bpe_visibility/context_rebalanced/README.md) · [实测结论](docs/design/v0.0.1_kickoff/conclusion.md)

保留 OLMo 3 7B 原分词器及全部词元 ID，可将物理减参提高到 **6.113%**。只压输入嵌入的实体在 WikiText-2 的 PPL 增加 **1.297%**，14,256 道通用题等权变化 **+0.164 个百分点［−0.129, +0.459］**，通过原门槛。新 C4 上只压输入比同参只压输出的 PPL 低 **1.971%**。固定权重叠加紧凑 Q/K 运行后，两组请求相对完整教师仍慢 **5.06%–6.74%**，全词表输出、生成词元及 KV 逐位通过复查。[同参结果与通用门槛](reports/query_compact/olmo3_vocab_tail_sides/README.md) · [运行时复查](reports/query_compact/olmo3_vocab_tail_qk_transfer/README.md)

同一只压输入实体在 Wiki-40B 的 768 篇原生六语文章上，每字节损失增幅的配对 95% 上界全部低于 **+2%**，最高是日语 **+1.826%**。同参压缩输出头的英语上界为 **+2.834%**。同词元的 PPL 也单列，日语输入档相对教师的 PPL 点差为 **+3.371%**。[六语逐篇结果与词元命中](reports/query_compact/olmo3_vocab_tail_multilingual/README.md)

Qwen2.5-1.5B 的三个 FFN 方案共享 **4,096 个校准词元**的教师前向，均匀档用其中 **2,048 个词元**排序，每层裁 128 个通道，物理减参 **1.070%**。通过 WikiText-2 的原 +5% 门槛及 14,256 道通用题的原项目门槛。PPL 增加 **1.501%**，三域通用均分变化 **−0.366 个百分点［−0.785, +0.053］**。PG-19 和 C4 开发结果均未通过更严格的 +2% 门槛。在相同教师续写的时延对照中，常驻显存少 **31.5 MiB**，完整请求差的区间均跨零。[原项目通用验收](reports/query_compact/qwen15b_ffn_ridge_fold/general_quality/README.md) · [同参数分配](reports/query_compact/qwen15b_ffn_ridge_fold/README.md) · [原生时延](reports/query_compact/qwen15b_ffn_ridge_fold/native_runtime/README.md)

叠加已验的词表行去重，把这份 Qwen 学生的物理减参提高到 **1.282%**，再省 **3,273,216** 个参数，组合阶段新增校准为零。14,256 道通用题的正式预测与 1.070% 学生逐题一致，仍通过原门槛。继续提高到 **1.549%** 后，整模读出使同预算 WikiText-2 PPL 降低 **0.135%**，但两份 1.549% 学生的通用宏平均区间均跨越原下界。[组合实体、等参读出和通用验收](reports/query_compact/qwen15b_ffn_tied_readout/general_quality/README.md)

固定 **1.549%** 的已有掩码，把整模读出的低秩修正写回原下投影后，新实体通过原通用门槛。WikiText-2 PPL 增加 **2.225%［2.001%, 2.484%］**，14,256 道通用题宏平均变化 **−0.518 个百分点［−0.967, −0.062］**。本轮新增 **1,536** 个校准位置，同掩码对照的宏平均差区间跨零，更严的 PG-19/C4 +2% 门槛仍未通过。[折回成本、配对和门槛](reports/query_compact/qwen15b_ffn_kl_fold/general_quality/README.md)

同样减参 **1.549%**，还可以恢复半数 FFN 裁剪，把预算转给共享词表的低秩子空间。这个实体在独立英文 PG-19 和 C4 上的 PPL 分别增加 **1.020%** 和 **1.200%**，区间上界均低于 +2%。WikiText-2 增加 **0.610%**，14,256 道通用题宏平均下降 **0.292 个百分点**，通过原门槛。按英语数据选出的词表行在其他语言上会高频出现，六语评测显著退化。[预算转移和六语风险](reports/query_compact/qwen15b_vocab_subspace/README.md)

在相同 **1.549%** 预算和 FFN 宽度上改用多语保护后，低秩词表相对同宽精确词表的六语 PPL 变化为 **−0.168% 至 +0.099%**。新实体再次通过英语严格留出与 14,256 道通用题，宏平均变化 **−0.234 个百分点［−0.612, +0.141］**。完整教师对照仍显示俄语 PPL 增加 **18.93%**，与同宽精确词表对照的 **+19.13%** 接近。全模型的六语门槛未通过。[分离词表与 FFN 影响的同预算复评](reports/query_compact/qwen15b_multilingual_subspace/README.md)

保持该词表和 **1.549%** 减参，用 **5,120** 个训练位置重选 FFN 通道后，两套 OPUS 共 **1,284** 篇的全部六语困惑度配对上界低于 **+1.03%**。原 14,256 道通用题均分变化 **+0.092 个百分点［−0.333, +0.513］**，WikiText-2 通过原门槛。英文独立 C4 的增幅为 **+1.899%［1.655%, 2.155%］**，较严的英语双域验收仍差一项。[同参多域排序、完整教师与英语独立确认](reports/query_compact/qwen15b_multilingual_ffn/README.md)

同预算的四臂试验将英语与俄语的取舍拆到了实际通道。第 2 层 13 对交换使俄语 PPL 增加 **1.41%–1.46%**，对新 C4 的配对区间跨零。只保留其他层 37 对交换后，新 C4 PPL 相对完整教师 **+1.695%［1.454%, 1.960%］**，新 OPUS 六语和原通用验收均通过。旧 C4 的上界为 **+2.056%**，仍超过更严门槛。[等参四臂、新旧留出、14,256 道原通用题](reports/query_compact/qwen15b_ffn_layer2_factorial/README.md)

同一份 **1.549%** 学生移除词表查找的主机同步后，英语和俄语四组请求均恢复逐位一致的固定词元 logits、贪心词元和最终 KV。相对原压缩入口整请求缩短 **4.82%–5.47%**，相对完整教师增加 **1.30%–1.77%**，最大置信区间上界 **+2.31%**。无图实现新增持久张量 **0 B**，仍比完整教师少 **44.46 MiB** 设备张量。这里的续写在批末回收，首词耗时单独报告。[同权重四格、五路径运行时](reports/query_compact/qwen15b_ffn_layer2_factorial_runtime/README.md)

固定这份 Qwen 的通道和词表映射，把既有词表子空间从 1,024 秩降至 512 秩，减参提高到 **2.505%（38,662,656 个参数）**，本轮新增训练词元为零。原 WikiText-2 PPL 增加 **1.969%**，14,256 道通用题等权变化 **−0.503 个百分点［−0.945, −0.056］**，通过原项目门槛。六语 OPUS 通过更严的 +2% 上界，两次独立 C4 确认的上界则为 **+2.431%** 和 **+2.681%**。[高秩对照、通用诊断和严格留出](reports/query_compact/qwen15b_rank512_subspace/README.md)

该 **2.505%** 学生复用同一个精确词表融合入口，在两个真实请求中，完整 BF16 logits、贪心词元与最终 KV 都与原生逐位相同。比完整教师少 **72.58 MiB** 设备张量，整请求约慢 **2.21%–2.22%**，最大区间上界 **+3.27%**。[直接部署实测（公开摘要）](reports/query_compact/qwen15b_rank512_subspace/native_runtime/results.public.json)

在 96 篇新 C4 文档上固定同一压缩主干，只恢复输出头使 PPL 降低 **0.615%［0.374%, 0.907%］**，只恢复输入的区间跨零。只恢复输出已取得两路同时恢复约 **96%** 的 NLL 收益。临时恢复用于定位误差。保持 2.505% 减参的另一份换行实体在新 C4 未见净改善。[输入与输出四臂归因](reports/query_compact/qwen15b_rank512_causal_vocab/README.md) · [同预算换行](reports/query_compact/qwen15b_rank512_web_exchange/README.md)

按目标词元和教师概率重拟合同一批 512 秩词表行后，在另 **128** 篇主机独立的 C4 上，相对原 2.505% 学生的 PPL 降低 **0.121%［0.079%, 0.168%］**。所有低秩行、FFN 权重和参数量均保持原值。六语确认通过，相对完整教师的新 C4 增幅上界仍为 **+2.154%**。[同参重拟合与新 C4](reports/query_compact/qwen15b_rank512_target_pca/README.md)

在相同 **2.505%** 减参下，将共享空间降到 **448** 秩并单独恢复 **1,200** 个精确输出行。实体通过原项目全量验收。相对同参数量的原 512 秩，WikiText-2 PPL 降 **0.209%**，14,256 道通用题等权提高 **0.206 个百分点［+0.046, +0.373］**。新 C4 相对同轮 Fisher 档降 **0.135%**，教师相对上界仍为 **+2.183%**。[实体与新 C4](reports/query_compact/qwen15b_asymmetric_vocabulary/README.md) · [全量同参配对](reports/query_compact/qwen15b_asymmetric_vocabulary/original_utility_supplement/general_quality/paired_archived_rank512.json)

将 Qwen 的主干裁剪提高到 **2.006%**，两种同宽掩码的 WikiText-2 PPL 增幅都低于 **3.5%**，但通用题宏平均分别下降 **1.875** 和 **2.015 个百分点**，两份学生均未通过原门槛。联合掩码将局部输出误差降低 **4.32%**，全量通用题仍未观察到同预算收益。[局部与整模对照](reports/query_compact/qwen15b_ffn_joint_mask/README.md) · [原通用验收](reports/query_compact/qwen15b_ffn_joint_mask/general_quality/README.md)

OLMo 2 7B 的 **4.007%** 减参实体把 Q/K 的物理 GEMM 输出宽度对齐到 16 行。零样本构造后通过 PG-19、C4、WikiText-2 和 **14,256** 道通用题复评，通用题相对教师均分差 **−0.31 个百分点［−0.64, +0.01］**。在相同学生权重上，把两路 Q/K 恢复合为一次调用后，两条 H100 前缀的 64 步请求比原学生图快 **18%–22%**，固定续写 logits 逐位一致。在同轮两臂均用整模型 CUDA Graph 的对照中，学生比完整教师慢 **7%–10%**。[物理对齐](reports/query_compact/olmo2_physical_qk_alignment/README.md) · [完整通用复评](reports/query_compact/olmo2_physical_qk_alignment_general/README.md) · [单词元热点与三臂整图](reports/query_compact/olmo2_decode_fusion/README.md)

在同一实体上融合坐标恢复和 RMSNorm 写回，并保留原 BF16 能量槽及归约顺序。两个原 H100 前缀中，64 步请求时延相对教师的点差分别为 **+0.51% 和 −0.12%**，配对区间上界仍在 **+6.90% 和 +7.40%**。固定续写全词表 logits 和自由生成 ID 逐位一致。[归一化融合数值与时延](reports/query_compact/olmo2_decode_norm/README.md)

另外两条独立前缀复现了逐位一致。相对旧恢复图，PG-19 的 64 步请求缩短 **5.59%［1.40%, 9.34%］**，C4 的缩短区间跨零。新路径相对教师的两组请求差上界分别为 **+5.02%** 和 **+7.30%**，两组均未通过预设的 +5% 上界。[独立精度与 12 轮计时复现](reports/query_compact/olmo2_decode_norm_independent/README.md)

从 WikiText-2 和 C4 的三个训练视图取共 **4,096 个词元**辅助重新选词，OLMo 3 7B **7.397%** 档通过四组固定英文留出和全部 14,256 道英文通用多选。四组每字节损失的增幅为 **1.394%–1.842%**，通用多选均分变化 **−0.145 个百分点［−0.474, +0.180］**。新 OPUS-100 验证划分的五种非英语通过，英语上界为 **+2.388%**，未通过六语联合验收。[三训练视图与独立评测](reports/query_compact/olmo3_bpe_context_envelope/README.md)

在同样 **7.397%** 的物理预算内恢复 3,072 个词元，相应裁去 2,048 个 FFN 通道，再交换其中 256 个删减槽位。用八组开发结果选出的未补偿实体，通过了独立 Wiki-40B 还原为原生文字后的六语复评、四组英文长短文本和 14,256 道通用题。六语相对教师的最高每字节损失上界为 **+1.924%**，四组英文最高为 **+1.558%**，通用题均分变化 **−0.054 个百分点［−0.401, +0.289］**。共享 H100 上的原生 BF16 单步生成计时比完整教师高 **30.0%**，实测加载显存少 **0.943 GiB**。[预算交换](reports/query_compact/olmo3_bpe_vocab_body_exchange/README.md) · [同宽对照、六语与原生运行](reports/query_compact/olmo3_bpe_vocab_body_channel_swaps/README.md)

对同一实体，仅在 CUDA Graph 中重放紧凑 Q/K 的原生单词元投影，保留原注意力和动态缓存。在共享 H100 的确定性、单请求设置下，英日两份原文各 4 次的 128 步交错测试中，**1,032 个生成 ID 全部与同一学生的普通路径一致**。稳态单步耗时逐对中位比原生学生低 **41.56%**，比完整教师高 **2.89%**。请求总耗时的中位数由原生学生的 **7.895 秒** 降到 **4.654 秒**，完整教师为 **4.527 秒**。首词仍慢于教师，图额外分配约 **33.0 MiB** 显存。[运行时剖面、交错结果及独立入口](reports/query_compact/olmo3_bpe_vocab_body_channel_swaps/runtime_mask_graph/README.md)

预填时把紧凑 Q/K 的散写恢复合成一次拷贝。英日两种文本、两种长度、两种批量的八个组合均验证了 Q/K 投影、完整预填隐藏状态和末位 logits 的逐位一致。确定性单请求测试中，四组首词耗时相对同一学生分别下降 **17.18%–28.88%**。普通 CUDA 配置下收益随文本变化，此优化保留为独立开关。[首词剖面、逐位验证与普通 CUDA 对照](reports/query_compact/olmo3_bpe_vocab_body_channel_swaps/runtime_mask_prefill/README.md)

权重统计给出了可操作的裁剪粒度。OLMo 3 7B 和 32B 的首层 Q 投影，逐行标准化后 3σ 外的平方能量分别由 **61.03% 降至 6.98%**、由 **71.28% 降至 4.70%**。7B 首层 Q 权重范数很小的 27 个头仍占 O 投影前 **46.6%–50.4%** 的平方激活能量。对 Q/K 裁低增益旋转轴并保护 RMS 分母，对 FFN 按实际输出扰动排序。[权重与激活统计](reports/weight_statistics/README.md) · [32B 原始权重复算](reports/weight_statistics/olmo32b_qk_transfer/summary.json)

以 Code 为锚，沿 Math 3.1 检查点选择四组权重写回，等参学生在正式 **GSM8K 答对 769/1,319 道**，原 Code 为 **712/1,319**。自然结束且答对 **607/1,319**，比该口径最强教师多 **78** 道。HumanEval 执行通过 **73/164**，原 Code 为 **74/164**。原数学与代码等权均分相对最佳教师为 **+1.86 个百分点［−0.50, +4.10］**，未通过综合增益门槛。14,256 道通用多选通过原非劣门槛。[等参全量评测](reports/delta_geometry/math_delta_path.md#正式全量生成) · [两个冻结候选的联合统计](reports/delta_geometry/math_formal_diagnostic_family.json)

在另一个预先排除项目旧题重叠的 **1,134 道 GSM1k** 上，同一学生答对 **549 道**，Code 为 **500 道**，Math 3.1 为 **490 道**，同位移能量随机对照为 **485 道**。自然 EOS 且正确分别为 **402、301、330、340 道**。定向档相对最佳教师的原数字、自然完成优势分别为 **+4.32［+1.06, +6.97］** 和 **+6.35［+3.79, +8.91］** 个百分点。[GSM1k 四臂独立配对](reports/delta_geometry/math_delta_gsm1k/README.md)

升级到 OLMo 3.1 Code 后，复用固定分组的学生在相同题目中从新版教师的 **849/1,319** 道 GSM8K、**77/164** 道 HumanEval 变为 **820/1,319、72/164**。原等权分差 **−2.62 个百分点［−5.02, −0.34］**，通用题通过原门槛。[跨检查点实测](reports/delta_geometry/math_delta_code_revision.md)

等参数融合在第 24 层复制 Math 的 **64 个完整 SwiGLU 通道**，以 **18/32 数学、14/32 执行代码**通过原开发晋级线。全量 HumanEval 通过的 **74/164** 道与原 Code 逐题相同，GSM8K 为 **671/1,319**，原 Code 为 **712/1,319**。两任务等权平均相对最佳完整教师变化 **−1.554 个百分点［−2.578, −0.607］**，融合未通过增强门槛。14,256 道通用多选相对共同基座变化 **−0.192 个百分点［−0.399, +0.015］**，通过非劣门槛。[正式评估](reports/delta_geometry/math_code_channel_formal.md) · [开发与独立 MBPP](reports/delta_geometry/math_code_channel_swap.md) · [通用多选](reports/delta_geometry/math_code_channel_swap_general_quality/README.md)

等参数融合中，直接调整 BF16 精确中点的舍入方向，将学生权重沿 Code 教师更新方向的位移能量降低了 **96.79%**。结果仍是 **12/32** 道数学题、**13/32** 道执行代码题，与普通半剂量合并相同。围绕 0.5 的 **0.00049** 系数差会改变 **32.32%** 的投影权重，围绕 0.51 的同幅度差只改变 **0.105%**。[几何与任务的实体对照](reports/delta_geometry/math_code_bf16_rounding.md)

用 **5,364 个模型输入词元**估计 Math 与 Code 在已算完时选择作答的差异，只改 Code 最后一层的 FFN 下投影。固定诊断的数学未截断且正确数从 **12/32 升到 15/32**，原 12 道全部保留，代码执行通过的 13 道也逐题相同。独立 SVAMP 100 题上，学生未截断且正确 **58 道**，原 Code **61 道**。学生按原数字提取多答对 5 道，主要来自触及长度上限的输出。[配对校准与执行代码](reports/delta_geometry/math_phase_the_let.md) · [独立数学复查](reports/delta_geometry/math_phase_svamp.md)

受控改变同一 BPE 词表后，7B **主干与词表联合减参 6.477%**，实际少 **4.727 亿**参数。独立 PG-19 与 C4 的每字节损失分别增加 **1.480% 和 1.417%**，512 个新 C4 主机增加 **1.217%**，超过 4K 词元的 52 本 PG-19 长窗样本增加 **1.468%**。14,256 道多选题的等权准确率变化 **+0.015 个百分点**，HellaSwag 单项下降 **0.418 个百分点**。三项原定通用多选门槛均通过。[零校准实体、真实切分与通用复评](reports/query_compact/olmo3_bpe_joint_frontier/README.md)

保留原 BPE 合并图并扩大可选词元范围后，7B **6.937%** 档通过四组英文同原文字节复评与全部 14,256 道英文通用多选。WMT24++ 的五种非英语每字节损失增加 **32.65%–56.28%**。固定整模预算只删 ASCII 词元，在独立 OPUS-100 上五种非英语的损失增幅收窄至 **0.66%–1.69%**。将部分减参预算转回主干后，Global-MMLU 的 384 道六语同题均分从宽词池档的 **38.15%** 升至 **41.36%**，完整教师为 **41.02%**。该重分配档通过四组英文复评与通用多选，OPUS-100 仍有语言的每字节损失上界超过 +2%。[中文实验报告](reports/query_compact/olmo3_bpe_visibility/ascii_language_repair.md) · [Global-MMLU 六语同题](reports/query_compact/olmo3_global_mmlu/README.md)

用 **2,048 个训练词元**的条件概率选择 ASCII 词元，在同一 **6.937%** 参数预算下，PG-19 和 C4 独立留出的每字节损失相对完整教师增加 **1.221%** 和 **1.083%**，比同主干的纯权重选词档分别低 **0.655%** 和 **0.493%**。OPUS-100 的英语通过，阿语与俄语的区间上界仍略高于 +2%。同一权重在 WMT24++ 复查中，五种非英语相对未裁词表的同主干锚点估变化均小于 **+0.030%**，日语相对完整教师的上界仍超过门槛。[选词方法、多语结果和物理核对](reports/query_compact/olmo3_bpe_visibility/context_risk/README.md)

保留同一排序，恢复 512 个 FFN 通道并额外删除 768 个 ASCII 词元，整模仍减参 **6.937%**。在排除原测试行、同语言重复文本的新 OPUS-100 样本上，六语每字节损失增幅的配对区间上界全部低于 **+2%**，最高的俄语为 **1.980%**。旧的等参分配在这批新俄语样本上的上界是 **2.010%**。同一实体的四组英文留出 BPB 增加 **0.963%–1.237%**，包含 512 个新 C4 主机以及 52 本 4K–8K 的 PG-19 长文。14,256 道通用多选的等权准确率变化 **−0.027 个百分点［−0.354, +0.298］**，各项通过原门槛。[独立六语、四组英文留出和权重审计](reports/query_compact/olmo3_bpe_visibility/context_rebalanced/README.md) · [通用多选逐题配对](reports/query_compact/olmo3_bpe_visibility/context_rebalanced/general_quality/quality_gate.csv)

2,048 词元辅助选词也降低了 OLMo 2 7B 和 SmolLM2-360M 的同参损失。相对各自的纯权重选词档，WikiText-2 的每字节损失各降低 **0.572%、0.686%**，C4 各降低 **0.376%、0.203%**。两档相对完整教师至少有一套留出未达到 +2%。SmolLM2 的训练词元位置上，删词的概率质量实测从 **2.856%** 降至 **1.849%**，两组的解析权重矩估计都约为 (10^{-97})。[OLMo 2 同图迁移](reports/query_compact/olmo2_context_vocab_transfer/README.md) · [SmolLM2 跨图迁移](reports/query_compact/smollm2_context_vocab_transfer/README.md)

对角权重矩在 32B 同预算、逐层同宽的 2.999868% 档使三项独立 PPL 比完整矩低 **0.419%–0.748%**，常驻权重下的构造排序从 **4.877 秒降到 1.875 秒**。进一步跨层分配 FFN 后，**3.313%** 档的三项独立 PPL 相对教师增加 **1.22%–1.30%**，5,934 道通用题的等权准确率变化 **−0.078 个百分点**。7B 的同词表 5.529% 档在两个 PG-19 留出通过，独立 C4 区间上界 **+2.119%**，整体未通过。[32B 对角矩](reports/query_compact/32b_ffn_diagonal.md) · [32B 3.313% 通用任务](reports/query_compact/32b_diagonal_dual_general_quality/README.md) · [7B 同预算分配](reports/query_compact/olmo3_position_budget_transfer/README.md)

受控改变同一 BPE 的词表后，0.460% 档的两套留出每字节损失增加 **0.159% 和 0.082%**，14,256 道通用多选的等权准确率变化 **+0.0033 个百分点**。[词表变化留出](reports/query_compact/olmo3_bpe_weight_trim/README.md) · [词表学生通用多选](reports/query_compact/olmo3_bpe_weight_trim_general/README.md)

第二轮完成了同预算的逐层宽度对照。Qwen 和 SmolLM2 在近 10% 减参时，按输出 KL 分配优于均匀宽度的 PG-19 困惑度，仍与原教师有差距。报告含掩码导出修正复跑、同源通道迁移与缩短搜索的对照。[第二轮报告](reports/width_search/README.md)

在 OLMo 3 7B 上，用传播得到的权重矩选择要保留的 RoPE 平面，无需校准文本或教师前向即可删去 **3.657 亿参数（5.01%）**。按原训练的分层 RoPE 配方复评，两个独立数据集的 PPL 分别增加 **1.42%（PG-19）和 1.25%（C4）**，两个配对区间上界均低于 +2%。本次使用原冻结权重，教师与学生同时纠正了旧版 Transformers 的滑动层 YaRN 行为。[5% 检查点与双域复评](reports/query_compact/frontier_layer_rope.md)

在相同 Q/K 权重上，继续按跨层扰动选择 FFN 通道，整模减参达到 **5.098%（3.720 亿参数）**。冻结后，2K 的 PG-19 和 C4 留出集 PPL 分别增加 **1.54% 和 1.35%**，8K 长文本增加 **1.79%**。三组 95% 配对区间上界均低于 +2%。[分配方式与复评](reports/query_compact/layered_ffn_holdout.md)

5.098% 档也通过了项目原定的通用压缩门槛。WikiText-2 测试集 PPL 增加 **0.89%**，PIQA、ARC‑Easy 和 HellaSwag 的等权准确率为 **78.25%**，教师为 **78.02%**。配对差的 95% 区间为 **−0.05 至 +0.52 个百分点**。 [完整任务与逐项成绩](reports/query_compact/quality_gate.md)

这类冗余有明确的结构。7B 有 17.55% 的 RoPE 平面同时具备极低的 Q、K RMSNorm 增益，共同平面在数学、代码和指令分支中完全一致，比例在各层间从 5.52% 到 53.03%。32B 的增益权重复现了配对，但层间分布不同。同减参 5.01% 的开发对照中，零校准方案与用 2,048 个 token 的 RAP 梯度排序适配接近。[低增益平面与训练轨迹](reports/query_compact/rope_plane_stages.md) · [同预算校准对照](reports/query_compact/race_rap_reference/README.md)

固定 5.01% 减参、相同的 RoPE 平面约束与 RMS 补偿时，各向同性的权重打分使开发集 PG-19 和 C4 的 PPL 分别增加 135.82% 和 86.65%。从词嵌入传播二阶矩后，增幅分别为 1.63% 和 1.05%。对 Qwen 的独立权重统计也显示矩阵类型之间的差异，同形状 K、V 投影的前 16 个奇异方向分别占 36.9% 和 21.1% 的平方能量。[等预算对照](reports/query_compact/race_rap_reference/README.md) · [权重厚尾、矩阵谱与激活反例](reports/weight_statistics/README.md)

把 5.01% 档的 Q/K 索引直接用于同源 Code 和 Math 教师，只用各自权重重算 RMS 补偿，两套开发语料上四组 PPL 增幅为 1.00%–1.59%。跨代统计中，OLMo 2 的 1B、7B、13B 的共同低增益平面分别占 0.12%、12.82%、32.73%。[同源掩码迁移](reports/query_compact/specialist_transfer/README.md) · [跨模型权重对照](reports/query_compact/rope_gain_families.md)

保守低增益规则迁移到 **OLMo 2 7B** 后，零校准减参 **2.214%**，独立 PG‑19 和 C4 的 PPL 分别变化 **+0.0040%、+0.0031%**。扩展到 5.01% 的权重矩档在该模型的两个开发域明显退化，恢复原分母后仍分别增加 35.26% 和 22.81%。**OLMo 3 32B** 的保守档物理减参 **5.12 亿（1.588%）**，PG‑19 2K、C4 2K 和 PG‑19 8K 留出 PPL 分别变化 **+0.0054%、−0.0022%、−0.0015%**，三项配对区间都覆盖零。[OLMo 2 留出结果](reports/query_compact/olmo2_7b_holdout.json) · [5% 退化定位](reports/query_compact/olmo2_denominator_oracle/README.md) · [32B 整模与长窗留出](reports/query_compact/32b.md)

按 Q/K 增益的实际旋转耦合选轴，**OLMo 2 7B** 的零校准减参达到 **2.6535%**，PG‑19 和 C4 的独立 2K PPL 变化分别为 **+0.0097%、+0.0014%**。将同一证书扩展到五个 Q 头共享一个 K 头的 **OLMo 3 32B**，实体减参达到 **1.7030%（5.49 亿参数）**，三个独立 2K/8K 结果的最高配对上界为 **+0.0206%**。32B 的 3.00% 二阶矩候选在两套开发数据上仍有明显质量损失。[OLMo 2 轴级裁剪](reports/query_compact/olmo2_bounded_axes/README.md) · [32B 轴级复评](reports/query_compact/32b_gqa_bounded_axes.md) · [32B 3% 对照](reports/query_compact/32b_gqa_frontier.md)

OLMo 2 7B 在上述 Q/K 裁剪上再加 FFN 裁剪，零校准共减参 **3.343%（2.44 亿参数）**。独立 PG‑19 和 C4 的 PPL 分别增加 **0.720% 和 0.704%**，配对 95% 区间上界分别为 **0.833% 和 0.796%**。每层按传播统计选出的 128 个 FFN 通道，与只按权重范数选出的最弱 128 个仅重合中位 3 个。[权重分布、初始映射与独立复评](reports/query_compact/olmo2_ffn_gaussian_fold/README.md)

在同一 3.343% 参数预算和直接切片方式下，权重矩排序相对原始权重范数排序，PG‑19 和 C4 开发 PPL 分别低 **35.32% 和 31.58%**，178 篇文档逐篇占优。固定同一批通道后，加回折叠补偿的变化分别为 −0.014% 和 −0.004%，区间均覆盖零。[同预算物理对照](reports/query_compact/olmo2_ffn_ablation/README.md)

沿用同一 OLMo 2 Q/K 掩码，将每层的 FFN 删减从 128 个通道扩大到 256 个后，零校准总减参达到 **4.033%（2.94 亿参数）**。独立 2K PG‑19、C4 的 PPL 分别增加 **1.550% 和 1.349%**，95% 配对区间上界分别为 **1.732% 和 1.497%**。[4.033% 档独立复评](reports/query_compact/olmo2_ffn_gaussian_fold_4pct/README.md)

OLMo 2 7B 的 4.033% 档也通过通用质量门槛。PIQA、ARC-Easy 和 HellaSwag 全部 **14,256 道题**上的等权准确率从 **81.53% 变为 81.34%**，配对差的 95% 区间为 **−0.529 至 +0.143 个百分点**。WikiText-2 测试 PPL 增加 **2.429%**。[全量任务与逐题结果](reports/query_compact/olmo2_general_quality/README.md)

同为 **4.033%** 减参，将 FFN 构造中的残差矩状态简化为逐坐标均值和方差，得到的学生仍通过两组独立 2K 留出，PG‑19 与 C4 的 PPL 分别增加 **1.275% 和 1.380%**。在同一张 H100 上交替测量，常驻权重下的统计传播与通道排序中位耗时从 **838 毫秒降到 321 毫秒**。[端到端对角传播、独立复评与匹配计时](reports/query_compact/olmo2_ffn_diagonal_propagation/README.md)

该对角矩学生在全部 14,256 道通用任务中的等权准确率为 **81.31%**，教师为 **81.53%**，配对差为 −0.221 个百分点 [−0.542, +0.098]。WikiText-2 测试 PPL 增加 2.463%，单项和三项均分都通过原门槛。[对角矩档的全量通用复评](reports/query_compact/olmo2_diagonal_general_quality/README.md)

OLMo 3 32B 也可以把追加的裁剪预算交给 FFN。固定 1.703% 档的 Q/K 权重，在 52 层缩窄 FFN 后，零校准总减参 **2.679%（8.63 亿参数）**。独立 PG‑19 2K、C4 2K 和 PG‑19 8K 的 PPL 分别增加 **1.434%、1.110% 和 1.473%**，最高配对 95% 区间上界为 **1.582%**。[32B 实体权重与独立复评](reports/query_compact/32b_ffn_transport320.md)

32B 的 2.679% 档也通过通用质量复评。PIQA 全集及固定抽取的 ARC‑Easy、HellaSwag 共 5,934 道题，三项等权准确率从 **81.47% 变为 81.43%**，配对差的 95% 区间为 **−0.349 至 +0.279 个百分点**。WikiText-2 全集的 PPL 增加 **1.273%**。[32B 通用任务与逐题数据](reports/query_compact/32b_general_quality/README.md)

用已有纯 Q/K 档的实际参数数确定预算，把追加删减分配至 FFN 后，32B 总减参达到 **2.999868%（9.67 亿参数）**。三个独立 2K/8K 的 PPL 分别增加 **1.663%、1.297% 和 1.699%**，最高配对上界 **1.818%**。与只差 40,960 个参数的纯 Q/K 档相比，开发 PG‑19 和 C4 的 PPL 分别低 **22.96% 和 14.20%**。[近等参对照及三项留出](reports/query_compact/32b_ffn_matched3.md)

近 3% 档沿用同一套固定通用题目也通过门槛。三项等权准确率从 **81.47% 变为 81.36%**，配对差的 95% 区间为 **−0.449 至 +0.225 个百分点**。与 2.679% 档直接配对，少 1.03 亿参数后，三项等权准确率变化 **−0.078 个百分点**。[近 3% 档通用任务与配对](reports/query_compact/32b_matched3_general_quality/README.md)

同一份 **6.00003%** 减参的 OLMo 3 7B 学生，保持 Q/K 掩码和 FFN，取 6,144 个训练词元拟合保留的 Q 增益，另取 2,048 个训练词元做局部校验。PG‑19 2K、C4 2K、PG‑19 8K 以及新的 512 主机 C4 上，PPL 比原 6% 学生降低 **0.089%–0.120%**，四个配对区间上界均低于零。原三项对教师的区间上界仍超过 +2%。[Q 增益方法和独立复评](reports/query_compact/gain_residual_fit/README.md)

两套 C4 的逐词元重放显示，6% 学生相对教师的净损失中，窗口内已出现的四元组各占不到 0.6%。Q 增益补偿挽回的损失有 **81%–84%** 集中在教师分给正确词元至少 37% 概率的位置，这些位置占约 39%。另用少量训练直接拟合最终 logits 时，C4 探针的 KL 下降 1.79%，低于预设晋级线。[逐词元分析](reports/query_compact/c4_copy_diagnostic/README.md) · [最终 logits 对照](reports/query_compact/folded_kl_repair/README.md)

只裁低增益 Q/K 减参 2.69%，两个独立数据集和 8K 长文本上的 PPL 变化绝对值均小于 0.02%。在 5.01% 检查点上，压紧 Key 使 H100 的 8K 批量 1 常驻 KV 从 2.503 GiB 降到 2.088 GiB，单步中位耗时从固定全宽 FlashAttention 的 10.33 ms 增到 10.89 ms。[注意力裁剪](reports/query_compact/frontier_layer_rope.md) · [8K 困惑度](reports/query_compact/long_rope_runtime/README.md) · [固定缓存性能](reports/query_compact/static_packed_decode.md)

在 5.098% 检查点上，新的紧凑 Key 布局在一张共享 H100 的 8K、批量 2 运行中，把常驻 KV 从教师的 5.013 GiB 降到 4.181 GiB，单步中位耗时从 28.75 ms 降到 25.33 ms。两组批量 1 测量相对教师的时延变化区间均跨零。[紧凑解码与复现](reports/query_compact/head_major_decode/README.md)

对同一份零校准 5.098% 检查点，直接把分块预填写入紧凑解码缓存，在 H100 的 8K、批量 2、保留显存分配器缓存的对照里，峰值已分配显存从 **22.73 GiB 降至 17.49 GiB**，首词时延中位数降低 **11.7%**。预填 logits 和之后的 8 步解码 logits 逐值一致。同一方法在 6% 档也保持逐值一致。[直接预填实测](reports/query_compact/direct_prefill/README.md)

用同一份 5.098% 检查点做 B8 变长请求时，教师和学生均使用整步 CUDA Graph 和融合的 RMS、RoPE 写回。20–76 个输出词元的 PG-19 与 C4 队列中，学生总耗时分别减少 **2.01%、1.64%**，固定 KV 分别减少 **16.40%、16.12%**。两种运行路径各自逐位复现原 logits 和有效 KV。[短输出的对称基准](reports/query_compact/olmo3_slot_prefill_fusion/README.md)

6% 档保留 512 个连续校准 token 的完整历史、只用最后 128 个查询评分时，PG-19 和 C4 开发集的 PPL 增幅分别为 2.05% 和 1.65%，区间上界超过 +2%。同一排序在 5.70% 档通过开发门槛。锁定权重后，两个留出语料与 8K 长文的 PPL 增幅分别为 1.85%、1.91% 和 1.92%，三个区间上界均超过 +2%。[校准对照与独立复评](reports/query_compact/calibration_diversity/README.md)

6% 档的平面在短校准文本上的误差变化对历史敏感。固定评分的 128 个查询、位置和原 Q/K RMS 分母，接回更早的 1,536 个 token 后，19 对交换的输出 KL 在两篇文章上的退化分别从 8.71% 和 15.49% 增至 74.33% 和 57.25%。[相同查询的长短历史对照](reports/query_compact/output_kl_transfer/README.md)

将固定权重通道顺序的 FFN 预算与长历史 Fisher 跨平面项结合后，6% 实体学生通过了原定通用质量门槛。WikiText-2 测试 PPL 增加 1.36%，PIQA、ARC‑Easy、HellaSwag 等权准确率变化 +0.02 个百分点。更严格的 PG-19、C4 和 8K 留出 PPL 的区间上界为 2.23%、2.74%、2.43%，都超过预定 +2%。[两组门槛与完整配对结果](reports/query_compact/history_cross_confirmation/README.md)

同为 6% 减参，将 0.2 个百分点的裁剪预算从 Q/K 转给 FFN，在此前留出集之外的 512 个 C4 网页上，PPL 相对教师增加 **1.338%**，95% 配对区间为 **1.129% 至 1.587%**。新样本与此前样本的主机名不重叠。相对上一份同参数学生，PPL 下降 **0.042%**，配对区间为 **−0.069% 至 −0.018%**。原先冻结的三个严格留出评估的区间上界仍高于 +2%。[新 C4 结果](reports/query_compact/c4_host_holdout/README.md) · [原留出复评](reports/query_compact/ffn_robust_budget/shift54/README.md)

代码教师和指令教师的等权融合保持 7,298,011,136 个参数。按 OLMo 训练时的分层 RoPE 复评，融合学生的 GSM8K 与 HumanEval 等权综合分为 35.19%，代码教师为 49.55%，公共底座为 36.09%。融合学生比最佳输入教师低 14.36 个百分点（配对 95% 区间 −16.94 至 −11.70）。早期所有层共用 YaRN 时曾测得高 4.46 个百分点。[分层 RoPE 复评](reports/delta_geometry/layer_rope_formal.md) · [旧口径分数](reports/delta_geometry/ifeval_fusion_formal_original_f.csv)

等参数的层移植能转移指令能力，也会改变数学作答行为。把指令教师第 9–16 层移植到代码教师后，IFEval 从 28/128 升到 78/128。同权重位移的分散层对照为 59/128。连续移植使 GSM8K 诊断集的中位输出长度从 512 降到 4 token，其正确数从 18/32 降到 12/32。[连续和分散移植的真实生成对照](reports/delta_geometry/layer_graft.md)

保留同一层移植学生，只改输出矩阵中 `Okay` 和 `Answer` 两个词元对应的行，原提示下 GSM8K 从 **12/32 升至 25/32**，同题配对增加 **40.63 个百分点** [25.00, 59.38]。IFEval 保持 **78/128** 且逐题判定一致，MBPP 32 道生成文本逐字相同，通过 **12/32**，距离联合门槛还差两题。模型参数量与推理输入均未变化。[双行权重映射与诊断](reports/delta_geometry/layer_natural_entry.md)

在这份学生上折叠低秩代码读出映射，仍保留两行数学入口权重。用 2,036 个独立合成输入词元，固定诊断为 **GSM8K 25/32、MBPP 13/32、IFEval 79/128**。MBPP 仍比预锁晋级门槛少一道，候选未进入正式联合复评。[低秩读出与实际执行诊断](reports/delta_geometry/layer_readout_transport.md)

在另外 128 道 GSM8K 题上，给同一份完整移植权重加 10 个词元的推理开头，正确数从 43 提升到 112，等长中性开头只答对 30 道。两位完整教师统一使用推理开头时分别答对 112 和 110 道。固定注意力移植并加入更多 IF 的 FFN 权重，指令能力上升，数学和可执行代码的分数下降。[数学开头的等长度复查](reports/delta_geometry/graft_math_prefill/README.md) · [等参数分支剂量对照](reports/delta_geometry/layer_intermediate.md)

## 两个目标

| 方向 | 学生模型 | 验收方式 |
| --- | --- | --- |
| 单教师压缩 S | 用更少的参数保留教师的能力 | 对照原教师，检查语言建模质量、通用任务均分与最差单项退化 |
| 多教师融合 F | 在单个教师的参数量内吸收互补能力 | 数学和代码综合分超过表现最好的完整教师，同时保留公共底座的通用能力 |

## 从统计共性开始

先固定分词器、结构、输入和位置，比较权重分布、同编号通道相关性、共享输入下的模块响应。用 Qwen2.5-0.5B 基座与指令版研究后训练的变化，用 OLMo 3 7B 的数学与代码教师检验专长差异，再用 PolyPythias 分别改变初始化和训练数据顺序。跨组只比较统计趋势。

- **Q/K 权重的尾部同时受行尺度和行内异常值影响**。两代 OLMo 和两种规模的 Qwen2.5 共 232 个 Q/K 矩阵，逐行标准化后的 3σ 尾部能量占比均下降。两代 OLMo 首层 Q 行标准差的 P99/P50 分别约为 742 倍和 611 倍，后续层最高不到 1.8 倍。[四个检查点的逐层复算](reports/weight_statistics/README.md)
- **同一个 SwiGLU 函数可以呈现完全不同的通道范数排序。** 对 OLMo 2 7B 的 up 和 down 做逐通道互逆缩放，四层实测的 131,072 个 BF16 输出逐值相同，全网按原始范数选择的 4,096 个通道仅重合 855 个。同样实减 **3.343%**、只切片的开发对照中，按权重传播二阶矩选通道的 PG-19 和 C4 PPL 比原始范数分别低 **35.32%** 和 **31.58%**。[互逆缩放及权重统计](reports/weight_statistics/README.md) · [同参实物消融](reports/query_compact/olmo2_ffn_ablation/README.md)
- **相近的 FFN 权重范数可以对应很不同的激活。** Qwen2.5-1.5B 倒数第二层，被恢复和保留删除的下投影列范数中位数分别为 **1.1257 和 1.1283**。恢复最后两层的 94 个通道，在固定词表的对照中使困难 C4 PPL 降低 **1.035%**。Qwen2.5-0.5B 第 4 层的权重路径前 1% 仅占 **3.21%** 的平方能量，实测首位置的前 1% 通道却承载超过 **99.99%** 的单通道输出能量。[末端 FFN 的真实消融](reports/query_compact/qwen15b_late_ffn_exchange/native_and_ablation/README.md) · [首位置与正文](reports/weight_moments/README.md)
- **在校准文本上响应很低的 FFN 通道，可能决定新题的长程生成。** OLMo 3.1 原通道 6461 的校准激活峰值为 **0.645**，数学回归题的实际分岔达到 **56.5**。在原答案的 1,524 次决策中，只撤该通道就复现七通道一共造成的 **7** 次动作和余量变化。保留原通道并迁移教师动作后，逐词复现原数学答案，其余作者题通过集合与原融合相同。[逐决策因果归因](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/teacher_skew_reciprocal/formal/transfer_budget/retired_channel_fork/README.md) · [同参实体](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/teacher_skew_reciprocal/formal/transfer_budget/rare_response_channel_relocation/README.md)
- **同结构、同分词器和相似的权重分布仍需单独验证通道对齐。** 两份独立初始化的 Pythia，FFN 上投影标准差的相对差异中位数为 **0.90%**，同编号 GELU 激活相关中位数为 **0.01033**，打乱后为 **0.01052**。固定初始化只变数据顺序时，同编号仍有对齐优势。[逐层统计](reports/weight_statistics/README.md) · [固定种子与变种子对照](reports/pythia_alignment.svg)
- **同底座两位教师的权重差值很小，差量能量仍分散在许多方向。** Math3.1 与 Code3.1 的 BF16 参数有 **50.48%** 逐位相同，**75.03%** 至多差一个相邻表示值。抽测 FFN 下投影的秩 128 只覆盖 **20.14%–35.01%** 的差量平方能量。七通道置换中的补偿把真实 BF16 拟合误差降低 **26.2%**，未拟合数学和代码仍为 **7/16、4/10**，与仅移除旧通道再补偿逐题一致。[全张量差量审计](reports/delta_geometry/olmo31_joint_teacher_storage/README.md) · [同参写回与自由生成](reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/teacher_skew_reciprocal/formal/transfer_budget/native_bf16_branch_compensation/README.md)
- **按 BF16 刻度配平的独立参照能复现同底座教师的改动重合。** Math3.1、Code3.1 主干约 **53%、58%** 的可见更新只跨一个 BF16 刻度。共同改动占约 **30.3%**，与按张量、指数及有效位区间配平的独立参照仅相差 **0.03 个百分点**。[原始分片复核及统计](reports/delta_geometry/olmo3_think_complementarity/specialist_bf16_spacing/README.md)
- **专长增量能量与数学题排名会分离。** Math3.1 只搬每个主干矩阵五分之一的实际更新时，按绝对增量保留 **57.36%** 的增量能量，按基座权重保留 **44.83%**。在 64 道与开发题排重的固定数学题上，两份模型分别通过 **36/64、38/64**，相比随机选位的 **33/64** 和完整教师的 **32/64**，六对严格差值区间均跨零。[固定四臂原生对照](reports/delta_geometry/olmo3_think_complementarity/math31_sparse_updates/frozen_public_math64/README.md)
- **归一化增益有助于找到值得恢复的 Q/K 旋转平面。** 在 OLMo 3 7B 压缩体实际隐藏状态中，收益最高的 10% 平面占约 **94%** 的正向注意力 KL 改善。每个头用权重行平方范数乘 RMS 增益平方筛出约 20% 候选，召回数学 **83.91%**、代码 **83.38%** 的同预算收益，比裸行范数高约 **3–4 个百分点**。[逐平面干预与配对区间](reports/weight_statistics/olmo3_fused_qk_sensitivity/README.md)
- **用增益修正的权重选平面，构造可零前向。** OLMo 3 7B 实物减参 **4.99622%**，相对完整融合母体，PG‑19、C4 开发困惑度分别增加 **0.62557%、0.39581%**。统一 BF16 SDPA 生成时，严格数学为 **24/64 对 22/64**，程序为 **11/36 对 15/36**。[纯权重实物和同文配对](reports/weight_statistics/olmo3_fused_qk_sensitivity/fixed_weight_budget/README.md) · [同路径生成](reports/weight_statistics/olmo3_fused_qk_sensitivity/fixed_weight_budget/frozen_generation_supplement/canonical_sdpa/README.md)
- **能用既有输出权重写回一个已经验证的代码决策。** 这份 7B 学生仅改输出头 **3 行**，整模仍为 **6,933,386,752** 个参数。原来须强制一次才能执行通过的分支，重载后可由模型在自由贪心中自行走到。已用于校准的 16 道旧题从 **13/16 到 14/16**，另 36 道未用于构造的程序逐题通过状态保持一致。[单词元干预、同参写回与原生执行](reports/delta_geometry/olmo3_think_complementarity/physical_compression_execution_prefix/README.md)
- **词表输出对同预算近似更敏感。** 固定相同压缩主干，Qwen2.5-1.5B 仅恢复输出头就取得输入与输出同时恢复时约 **96%** 的 C4 NLL 收益。OLMo 3 7B 的同参对照中，输出保留 **49.23%** 的权重能量、输入保留 **37.17%**，输出压缩的 C4 PPL 增幅却是 **3.317%**，输入压缩为 **1.281%**。[Qwen 四臂恢复](reports/query_compact/qwen15b_rank512_causal_vocab/README.md) · [OLMo 等参输入与输出](reports/query_compact/olmo3_vocab_tail_sides/README.md)
- **首轮 Qwen 单教师压缩**。22 个受测学生均未通过保效验收。主档实测减参 10.03%，三项通用任务均分从 60.12% 降到 42.83%。只用 16,384 个校准 token 选择配对后，均分回升至 54.60%。[任务分数、困惑度、区间和部署测量](reports/s_vs_qwen.csv)
- **等参数融合**。OLMo 两位教师的同编号通道激活相关中位数为 0.997，352,256 组没有一次交换符合收益条件。主方案的通用均分保持在 77.39%，数学和代码综合分为 32.60%，低于最佳教师的 43.79%。把数学上限从 512 提到 2,048 个 token 后，主方案和最佳教师分别为 41.01% 和 53.04%。数学截断仍多，结果只适用于本轮提示和生成预算。[正式成绩](reports/f_quality.svg)和[长度对照](reports/length_formal.csv)分开报告。联合压缩未满足[启动条件](reports/olmo/gate.json)。

## 复核实验结论

已有 NumPy 的环境可从仓库根目录复算配对置信区间和质量判定，无需下载权重或运行 GPU。输入为[按题和文档对齐的得分](reports/paired/)，不包含题文和生成内容。

```bash
PYTHONPATH=src python scripts/review_scores.py
```

## 快速开始

在已有兼容 CUDA 与 PyTorch 的 Python 环境，从仓库根目录运行。单元测试使用微型模型，无需下载真实检查点。

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
```

只构造 Qwen 的纯权重学生，不需要评测语料。

```bash
python scripts/fetch_models.py qwen
python -m drydistill.single_export --stage dry --device cuda:0
```

主档实验检查点位于 `artifacts/s/4096_weight_weight/`。可用 Transformers 的 `AutoModelForCausalLM.from_pretrained` 加载。映射记录、参数量和权重摘要在同目录的 `mapping.json`。校准选配版位于 `artifacts/s/4096_cal_weight32/`，OLMo 融合主方案位于 `artifacts/f/allocate/`。两条主方案都未满足保效或增强条件，检查点仅用于研究。完整构造和评测步骤见[复跑说明](docs/design/v0.0.1_kickoff/reproduce.md)。

## 仓库导航

| 路径 | 用途 |
| --- | --- |
| [configs](configs/) | 模型提交号、语料版本、校准预算、评分协议和随机种子 |
| [src/drydistill](src/drydistill/) | 权重与激活统计、通道替代、压缩、融合、生成和统计验收 |
| [scripts](scripts/) 与 [tests](tests/) | 下载、批量执行、重放检查、报告生成和回归测试 |
| [reports](reports/) | 便于复核的逐层统计、曲线、对照实验、成本与来源摘要 |
| `data/`、`artifacts/`、`results/` | 本地原始输入、学生检查点和逐题记录，体积较大，已排除在 Git 之外 |

设计背景见[项目目标](docs/design/v0.0.1_kickoff/goal.md)、[相关工作与 SwiGLU 推导](docs/design/v0.0.1_kickoff/related_work.md)、[第二份调研](docs/design/v0.0.1_kickoff/related_work2.md)与[首轮计划](docs/design/v0.0.1_kickoff/plan.md)。后续先在相同分词器下放宽结构约束，再研究不同分词器之间的迁移。
