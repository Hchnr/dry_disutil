# RoPE 平面的投影残差排序

这组对照固定 OLMo 3 7B 学生的 **6,860,128,256 个参数**、RMS 补偿秩和全部非 Q/K 权重。旧方案按注意力分数的扰动排序。本轮同时测量扰动经 softmax、V/O 投影、注意力输出 RMSNorm 后实际作用于残差流的方向，在每个头内保留不同平面之间的交叉项。两个候选都读取三篇独立 WikiText-2 训练文各 2,048 个 token，仅统计各篇最后 128 个查询与完整历史。共 6,144 个构造 token，比原档多 4,096 个。没有反向、优化器步骤或开发数据输入构造。[首次构造与晋级门槛](plan.json) · [受限交换方案](../projected_plane_guard/plan.json)

对一个头，先求每个平面删减造成的 score 方向 `δz_j`。在教师概率 `p` 附近，值向量的一阶响应为 `(p·δz_j)V − E_p[δz_j]E_p[V]`，再乘该头的 O 投影和当前输出处的 RMSNorm Jacobian。对末尾查询的两两响应内积求和，得到每个头的 Gram。三篇 Gram 按有效对角质量缩放，对角与原排序优先级的比值夹在 0.25 到 4 之间。直接重分配档将新的平均 Gram 以 30% 混入原目标，再进行精确行预算分配。[实现](../../../scripts/query_projected_plane_gram.py) · [物化 RMS Jacobian 的数值复核](../../../tests/test_query_projected_plane_gram.py)

| 同参档 | 改变的平面状态 | PG-19 困惑度相对原学生 | C4 困惑度相对原学生 |
| --- | ---: | ---: | ---: |
| 全局投影重排 | 3,247 | +0.553% [+0.409%, +0.695%] | −0.232% [−0.295%, −0.174%] |
| 受限投影交换 | 224 | −0.0086% [−0.0299%, +0.0125%] | −0.0032% [−0.0130%, +0.0064%] |

全局档在三个训练文上的投影损失分别下降约 65.6%、73.5%、72.7%，原目标代价升高 25.7%。在实际开发评分中，C4 相对教师的 PPL 增幅从 1.291% 降到 1.056%，PG-19 从 1.707% 升到 2.269%。该结果表明这项残差距离对两个域的迁移效果不同。[全局档配对](development.csv) · [逐篇分数](per_document.csv)

受限档继承原学生每头 Q 和 K 的行数及活跃平面数。接受的 112 对交换在三篇训练文上的投影损失同时下降，且原目标总升幅保持在 +0.5% 以内。三个投影损失分别下降 4.77%、5.77%、5.56%。两项开发集与原档的配对区间均覆盖零。全局档违反 PG-19 和双域质量门槛，受限档未达到预定 C4 明确改善门槛。本轮两个档位均未进入独立留出。[受限档开发配对](../projected_plane_guard/development.csv) · [受限档判定](../projected_plane_guard/development_decision.json) · [受限档实现](../../../scripts/query_projected_plane_guard.py)

从项目根目录以对应计划运行 `scripts/query_projected_plane_gram.py` 或 `scripts/query_projected_plane_guard.py`。随后在原 PG-19/C4 开发集用 `scripts/compression_nll.py --fused --olmo-layer-rope` 评分，仍用 2,048 上下文和同一教师逐篇分数；候选别名为 `historycorrffn2048`。用 `scripts/report_query_projected_plane_gram.py --plan 方案路径 --development 评分目录` 核对冻结记录并生成汇总。
