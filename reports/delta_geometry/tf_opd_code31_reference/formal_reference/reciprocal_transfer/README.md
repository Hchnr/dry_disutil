# 把固定的倒数增益规则移植到 10 轨迹供体

从等参的本地 TF-OPD 模型出发。该供体只用 **10 条**入选轨迹、**3,628 个回放位置**拟合。直接应用已冻结的低频 Q/K 倒数规则，保留掩码、频带、幅度和参数形状，新增构造样本、前向和反向均为 **0**。在读到本地 TF-OPD 原正式对照分数前，本次权重写回的构造规则已经封存。 [原供体成本](../../README.md) · [移植设计](design.json) · [原生 BF16 写回](checkpoint.json)

新实体保持 **7,298,011,136** 参数，**355** 个原生张量已经逐位回读。移动的是两份试验共有的同一批 **4,204 个**增益元素。两个起点的 Q/K 归一化增益相对 L2 差约 **8.83×10⁻⁶**，写入的两份 BF16 增量相对 L2 差约 **3.26×10⁻⁵**。总平方位移分别为 **144.268433**、**144.268430**。两份供体的其他权重来自不同构造，实际增益变化几乎重合。 [实际坐标和位移互证](gain_comparison.json)

用各层原始旋转频率和实际 BF16 系数计算距离半径界。移植与原倒数模型的逐层上界最大差 **4.25×10⁻⁹**。两者在半径 128 和 1,024 词元内的上界中位数分别为 **0.875% 和 6.338%**，适用于 Q/K 系数 Frobenius 变化。 [闭式界及全部整数距离复算](../../../olmo31_rope_radius_bound/README.md)

这份移植权重已通过原 **14,256** 道通用题，相对公共底座三项等权 **+0.046 个百分点［−0.121, +0.217］**。原专项的 1,319 道 GSM8K 与 164 道 HumanEval 另用同一原生 checkpoint 完整生成。相对未编辑 TF-OPD 的同题变化和相对最强原教师的原始验收分别汇总。 [同一指纹的通用质量](utility/README.md) · [原专项和比较设置（公开摘要）](protocol.public.json) · [原教师联合判定](teacher_comparison/plan.json)

## 全量同题移植结果

| 规则作用前后 | 未编辑 TF-OPD | 倒数增益 TF-OPD | 移植的配对变化及 95% 区间 |
| --- | ---: | ---: | ---: |
| GSM8K 原数字正确 | 745 / 1,319 | 741 / 1,319 | −0.30pp［−2.65, +1.97］ |
| GSM8K 原数字正确且自然 EOS | 572 / 1,319 | 587 / 1,319 | +1.14pp［−0.76, +3.11］ |
| HumanEval 执行 | 76 / 164 | 76 / 164 | 0.00pp［−2.44, +2.44］ |
| 原专项等权 | 51.41% | 51.26% | −0.15pp［−1.82, +1.53］ |
| 正确 EOS 数学与代码等权 | 44.85% | 45.42% | +0.57pp［−0.95, +2.13］ |

对应最强教师的正式专项等权差为 **−4.40 个百分点［−6.68, −2.08］**。通用质量通过，联合门槛没有通过。 [同一父模型的配对](scores.json) · [教师对照](teacher_comparison/scores.json) · [联合判定](teacher_comparison/decision.json)

相同的规则使原供体的原专项等权分提高 **1.75 个百分点［+0.34, +3.30］**，使 TF-OPD 供体变化 **−0.15［−1.82, +1.53］**。把相同题目上的两次效果直接相减，得到 **+1.90［+0.11, +3.80］**。以正确且自然 EOS 计算数学时，这个交互为 **+1.22［−0.41, +2.89］**。四臂观察到的移植效果依赖供体。两种供体的构造算法和轨迹预算同时不同，这组对照不能分离它们各自的贡献。 [四臂逐题配对和区间](parent_interaction.json) · [可复算入口](../../../../../scripts/audit_olmo31_reciprocal_parent_interaction.py)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/bench_olmo31_reciprocal_tf_opd_transfer.py freeze
.venv/bin/python scripts/bench_olmo31_reciprocal_tf_opd_transfer.py build
flock /tmp/dry_disutil_20261218/cuda5.lease .venv/bin/python \
  scripts/bench_olmo31_reciprocal_tf_opd_transfer.py run --device cuda:5
.venv/bin/python scripts/bench_olmo31_reciprocal_tf_opd_transfer.py report
.venv/bin/python scripts/report_olmo31_tf_opd_transfer_against_teachers.py report
```

三条后续命令保持同一个权重指纹。统计入口要求完整逐题 ID、原生解码前置检验，以及确切的公共基座通用门槛结果。 [构造、生成和父子对照](../../../../../scripts/bench_olmo31_reciprocal_tf_opd_transfer.py) · [原教师统计](../../../../../scripts/report_olmo31_tf_opd_transfer_against_teachers.py)
