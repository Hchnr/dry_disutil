# 从多个完整教师向同一减参学生写回程序决策

学生起点是上轮导出的 OLMo 3 实体，计 **6,933,386,752** 个 BF16 参数，比每个完整教师少 **4.99622%**。比较的教师是 Math3.1、Code3.1 和 Think，三者都是 **7,298,011,136** 个参数。使用同一题面与输入词元。固定原生 Transformers SDPA、逐层 RoPE、左填充四行批、贪心和 768 个新词元上限。严格成功要求自然结束且通过全部隔离 Python 断言。[固定协议与权重来源（公开摘要）](protocol.public.json) · [题面、测试和独立参考实现](../../../../scripts/olmo3_reciprocal_teacher_programs.py)

## 固定题册与构造边界

20 道适配题和 12 道留出题分别在整数运算和记录更新之间均分。32 道题各有 6 条断言，32 份参考实现通过同一生产评分器。和六套已有作者题册比较，函数名、规范化题干和连续八词片段均无重合。题册冻结后开始模型生成。留出题有独立的解封条件，需要物理候选与对照先完成冻结。

从适配中挑出学生严格失败、至少一个完整教师严格通过的程序。读取这些教师的贪心续写及短接续片段。参考实现只用于入组前验证测试本身，搜索和求解阶段使用固定断言。只在学生单行自由生成也失败时试验引入教师动作，先批量预填筛查，再用学生真实缓存重新验证。确认时仅引入一小段同词元坐标的教师续写，其后由学生自由贪心并通过全部任务断言。涉及分词器保留 ID 的续写不进入权重构造。

## 原提示下的教师覆盖率

| 模型 | 完整执行且自然结束 | 仅执行正确 | 自然结束 |
| --- | ---: | ---: | ---: |
| 压缩学生 | 9/20 | 9/20 | 19/20 |
| Math3.1 | 0/20 | 2/20 | 0/20 |
| Code3.1 | 0/20 | 0/20 | 0/20 |
| Think | 8/20 | 8/20 | 18/20 |

Math3.1 和 Code3.1 在原共享提示下的 40 道生成全部触顶，Math3.1 的两份可执行结果对应的题学生已严格通过。只有 Think 在 `count_cross_residue_pairs` 和 `ordered_audit_response_pairs` 上严格覆盖了学生失败；两题最早的差异在函数体之前，涉及生成格式。对这两个真实缓存状态试验短接续后，均未得到自然结束且所有断言通过的分支。[覆盖与筛查冻结](search_protocol.json) · [原生缓存结果](native_oracles.json)

## 给所有模型相同的函数开头

另在适配组中把同一段已有的 Python 函数签名和开启围栏作为模型前缀，前缀本身没有参考函数体。按模型自由生成的关闭围栏或实际 EOS 结束，再核对断言。这个口径和原提示要求自然 EOS 的口径各自计分。第一轮诊断错误地将题干里的 Markdown 反引号带进了函数签名。核对生成文本后已丢弃该轮数据，修正签名提取并在 AST 中核对函数定义后重新运行四臂。[统一前缀和结束规则（公开摘要）](closed_body_protocol.public.json)

| 模型 | 执行通过且有结束标记 | 生成关闭围栏 | 自然 EOS |
| --- | ---: | ---: | ---: |
| 压缩学生 | 9/20 | 19/20 | 0/20 |
| Math3.1 | 7/20 | 20/20 | 0/20 |
| Code3.1 | 7/20 | 20/20 | 0/20 |
| Think | 7/20 | 19/20 | 0/20 |

三个教师各通过七道，去重后的教师通过集合覆盖 10 道。其中 Math3.1 的 `repeated_carry_count` 和 Think 的 `count_cross_residue_pairs` 分别独有通过，且原提示下学生失败。两位专长教师从原提示的严格零分变为能交付七份可执行函数，说明模板交付和函数体能力需要分开测量。三个角色的条件诊断分别生成 **1,480、1,946、2,143** 个词元。原提示诊断的教师生成合计 **34,795** 个词元，两套诊断的花费分别统计。[条件覆盖率与筛查分配](conditioned_body_transfer/search_protocol.json)

将这两个教师的函数体接到学生原有输出边界时，保留学生真实生成的原始词元，只有替换尾部重新编码。这样避免重新编码 `</think>` 等表面相同的字符串时改变已有缓存前缀。两处均在 **GPU 0** 重放后确认只需替换一次竞争词元。进位计数在生成第 18 个词元后由 ` max` 一侧改选 ` carry`，原余量 **−1.0 logit**；跨余数配对在第 21 个词元后改选 ` from`，原余量 **−0.5 logit**。释放后两题仍由学生以原提示自由生成，各通过六条断言并真实 EOS。[两位来源的原生执行分岔](conditioned_body_transfer/native_oracles.json) · [保留原词元的迁移入口](../../../../scripts/olmo3_conditioned_teacher_body_transfer.py)

## 写回与对照的验收口径

固定学生宽度，仅允许改变已认证分岔中作为修复目标的读出行。实际缓存中提取分岔前的隐藏状态，联合维护目标词元对全词表竞争者的下界，并保护经验证的后续动作和原成功程序。求解局部二次问题，检查目标行实际 BF16 舍入后的竞争结果，再通过原生解码评分。

对照包括起点学生、每位完整教师、分别使用单一源的局部求解，以及按联合更新逐行范数配平的原教师读出方向。最后者仅向对应源教师的存储权重行靠近。实际 BF16 舍入会造成剂量误差，汇总保留各自向量范数。[权重求解](../../../../scripts/fit_olmo3_reciprocal_teacher_readout.py) · [指标和同卡复核入口](../../../../scripts/eval_olmo3_reciprocal_teacher_readout.py)

联合求解覆盖 **1,446 个实际状态**，含两个目标分岔、236 个成功后续动作，以及适配组原成功题和四道旧修复的 1,208 个保护动作。最后需要四个活动竞争约束，所有上述固定状态的 BF16 校验通过，单行相对 L2 更新最大 **2.00%**。独立审计全量 safetensors 字节，实物只改读出第 **505、6920** 两行中的 **3,519、3,687** 个 BF16 坐标，另外 **356** 个参数张量逐位相同，实际仍为 **6,933,386,752** 参数。原生运行时重载这份物理实体。[联合拟合](conditioned_body_transfer/joint_fit.json) · [独立实物审计](conditioned_body_transfer/physical_audit.json)

从最终 BF16 行作差，教师方向对照的 L2 剂量分别是联合写回的 **101.06% 和 99.75%**，两种更新向量的余弦分别为 **0.126 和 0.051**。两行的原始教师差向量与满足学生真实竞争约束的方向夹角都很大。[等剂量方向测量](conditioned_body_transfer/matched_readout_geometry.json)

两题的干预只用于发现和求解。重载后的联合实体使用原提示，无前缀填充或人工选词元，同卡四行适配评测从 **9/20 到 11/20**，新增恰好是上述两道教师独有题，原有九道全部保住。完整生成和实际停词在 20 道中有 **17** 道相同。另在 GPU 4 同卡四行分别重跑四道旧修复，两份物理权重都通过 **4/4**，并且逐词相同。[无干预的联合实体结果](conditioned_body_transfer/joint_teacher_readout_adapt.json) · [四道旧修复](conditioned_body_transfer/old_four_regression.json)

| 适配对照，同一张 H100 | 严格通过 | 联合写回相对该臂差值及配对 95% 区间 |
| --- | ---: | ---: |
| 原学生 | 9/20 | +10 个百分点［0，+25］ |
| 向原教师行移动的等剂量对照 | 9/20 | +10 个百分点［0，+25］ |
| 仅用 Math3.1 的分支写回 | 10/20 | +5 个百分点［0，+15］ |
| 仅用 Think 的分支写回 | 10/20 | +5 个百分点［0，+15］ |
| 两位教师联合写回 | 11/20 | — |

两个单源对照各只获得对应教师的那一道，两位教师的收益在联合实体中保留。直接向原教师权重移动的对照逐题保留了原通过集合，两道目标题仍失败。联合实体在单行真实缓存中也能自行选出所需动作，逐词复现两条释放干预时的成功生成。适配的两道成功均为整数算法，配对区间的下界含零。[五臂评分与逐题差](conditioned_body_transfer/paired_execution.json) · [单行无干预复验](conditioned_body_transfer/joint_native_witnesses.json)

12 道独立留出在 GPU 2 同卡分别重载完整教师、原学生与联合实体。原学生与新实体都通过同样 **8/12** 道，全数自然结束，含真实终止词元的 **12/12** 条生成逐词一致。GPU 4 对两份学生独立再跑，两份结果也逐词匹配 GPU 2。GPU 2 上的 Think 严格通过 **8/12**，Math3.1 与 Code3.1 严格各 **0/12**，沿用原提示自然结束口径。两处局部能力已经写入学生，本组独立题的整题得分与词元保持原样。[两张 H100 的逐词比较](conditioned_body_transfer/check_replica_comparison.json)

两组固定正文在各自同卡比较，均未参与本轮参数求解。PG‑19 50 篇的 PPL 相对原学生变化为 **+0.00131%［−0.00106%，+0.00369%］**。困难 C4 128 篇小幅增加 **+0.00199%［+0.00044%，+0.00355%］**，合计覆盖 **320,077** 个正文目标词元。[PG‑19 同文配对](conditioned_body_transfer/prose/pg19/paired.json) · [C4 同文配对](conditioned_body_transfer/prose/c4/paired.json)

## 复现

从仓库根目录配置 `PYTHONPATH=src:scripts:.`、`CUDA_DEVICE_ORDER=PCI_BUS_ID` 和 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。在各协议指向的模型、设备和题册可用时，依次运行以下入口。用角色参数 `student`、`math31`、`code31`、`think` 分别运行前两项的四个适配对照。

```text
scripts.olmo3_reciprocal_teacher_panel
scripts.eval_olmo3_reciprocal_closed_body
scripts.olmo3_conditioned_teacher_body_transfer freeze
scripts.olmo3_conditioned_teacher_body_transfer screen --gpu 0
scripts.olmo3_conditioned_teacher_body_transfer screen --gpu 4
scripts.olmo3_conditioned_teacher_body_transfer collect
scripts.olmo3_conditioned_teacher_body_transfer fit
scripts.olmo3_conditioned_teacher_body_transfer adapt
scripts.olmo3_conditioned_teacher_body_transfer check
scripts.olmo3_conditioned_teacher_body_transfer compare
```

这些入口使用 `.venv/bin/python -m` 调用。已有产物可用 [物理回读脚本](../../../../scripts/audit_olmo3_conditioned_teacher_readout.py)重新核验，可选 `--old-guards-gpu 4` 或 `--check-replica-gpu 4` 分别复跑旧修复和第二张卡的留出配对。[正文配对脚本](../../../../scripts/score_olmo3_conditioned_teacher_prose.py)的语料参数为 `pg19` 和 `c4`。
