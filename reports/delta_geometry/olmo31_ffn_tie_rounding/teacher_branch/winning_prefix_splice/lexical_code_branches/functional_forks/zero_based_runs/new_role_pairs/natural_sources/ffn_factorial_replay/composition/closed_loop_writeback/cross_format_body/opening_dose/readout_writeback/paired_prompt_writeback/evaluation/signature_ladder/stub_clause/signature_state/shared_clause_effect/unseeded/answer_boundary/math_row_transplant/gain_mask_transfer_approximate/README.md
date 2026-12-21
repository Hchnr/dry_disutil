# Math3.1 正向移植的约 2.69% Q/K 物理减参

结构来自已通过 PG19、C4 及长上下文验证的 OLMo 3 7B **2.691% 低 gain** 学生。原学生的被删索引用作候选，目标是含第 74694 行正向写回的独立 Math3.1 稠密父件。两者的架构轴和 tokenizer 哈希相同。目标原权重继续保有整套嵌入、FFN、V/O、全部输出头和非 Q/K 归一化。只重建 Q/K 物理行以及它们的 RMS 能量补偿。[原单教师证据](../../../../../../../../../../../../../../../../../../../../../../../../../query_compact/frontier_layer_rope.md) · [冻结转移协议（公开摘要）](protocol.public.json)

首臂沿源坐标保留每侧阈值 `|gain| < 10⁻⁶`，在目标权重上重算每投影 16 行无中心 PCA 补偿。目标 gain 超过阈值而恢复 **31 行**。第二臂仅保留可删的完整同侧 RoPE 平面，并保护每张投影里原始行范数最大的四个潜在平面，配 32 行 PCA 加 1 行对角能量补偿。两臂构造均为纯权重操作，零校准词元用于权重计算，零优化步；12 份不同作者/主机的独立 FIT 文本用于在两档之间选型。源模型论文、已验收 0.466% 实体以及本轮近似目标的权重和数据口径各自固定。[独立源与语料哈希（公开摘要）](corpus.public.json)

| 权重方案 | 实减参数 | PG19 FIT PPL 变化及配对 95% 区间 | C4 FIT PPL 变化及配对 95% 区间 |
| --- | ---: | ---: | ---: |
| 原坐标 + 16 行 PCA | **196,272,128** | −0.02956% [−0.09763%, +0.05575%] | +0.07012% [−0.02521%, +0.22609%] |
| 完整平面 + 32 行 PCA + 对角补偿 | 175,636,480 | +0.00773% [−0.11460%, +0.08389%] | +0.06110% [−0.03815%, +0.19262%] |

两档都过预锁 FIT 门。按所通过的最大参数预算写盘第一档。实际 BF16 实体 **7,101,739,008 参数，减参 2.689392%**。比已验收的 0.466061% 实体再减 **162,258,944 个参数**。独立可复制目录含 10 个普通单链接文件，共 **14,216,137,049 字节**，比原稠密少 **389,628,030 字节**。实际冷载参数与出厂一致，完整 12 篇 FIT 成绩精确复现。全部 355 个张量均完成 BF16 回读校验。[原生 FIT 和逐层权重几何](qualification.json) · [实物回执](physical_audit.json) · [便携目录及逐文件哈希](package_inventory.json) · [冷 FIT](cold_qualification.json)

当选档删除 **24,594 个 Q 行、24,348 个 K 行**，共补 1,024 行。被删行的平方权重份额逐层中位数分别为 **0.000183% 与 0.000508%**，但最重的 Q 层约占本投影平方能量 **1.0993%**，最重的 K 层约 **0.6265%**。这使低 gain 坐标在注意力分子弱的同时，个别投影仍需给 RMS 分母保留近似能量。

## 新独立正文

| 域 | 独立篇数 / 评分词元 | PPL 变化及配对 95% 区间 | 平均全词表 KL | 单页最大 ΔNLL |
| --- | ---: | ---: | ---: | ---: |
| PG19 | 24 / 8,256 | **−0.04999% [−0.08840%, −0.01517%]** | 0.00023087 | +0.003904 |
| C4 | 24 / 8,256 | **−0.00143% [−0.04406%, +0.04215%]** | 0.00018281 | +0.003640 |

新文本与排除清单中的早期构造、筛选与独立验证记录按作者、主机、文档编号及哈希消除重叠。两域达到原 OLMo 压缩研究使用的 **+2% PPL 上界**，也达到预先固定的独立单页 ΔNLL 和 KL 上界。0.466% 档的逐页零差异是单独验收口径，这里是带容差的压缩。[两域判定和逐页结果](independent_text.json) · [冷实体准入](admission.json)

[结构转移和评分程序](../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/olmo31_math_forward_gain_transfer.py)

## 官方生成和原通用门

| 原生题面 | 稠密父件严格通过 | 2.689% 实体严格通过 | 完整生成和停止原因相同 |
| --- | ---: | ---: | ---: |
| 数学原措辞 | 28/32 | 27/32 | 14/32 |
| 数学重排 | 25/32 | 25/32 | 11/32 |
| 代码原措辞 | 10/36 | 10/36 | 34/36 |
| 代码明示换行 | 16/36 | 16/36 | 34/36 |

代码 72 个严格判定相同，开场 token 原门过关。数学双措辞按题配对严格变化 **−1.5625 个百分点［−7.8125, +4.6875］**，区间下界低于原 **−5 个百分点**，联合数学门未通过。数学五条判定变化为两增三失。两道原本自然正确结束的回退题在新实体上分别从生成位置 55、54（零基）分岔，最终到达 2,048 token 上限。第三道回退发生在第一个生成 token，新实体自然结束，但答案错误。正文 PPL 过门与长程数学严格质量在这个大预算上限分离。[原公开质量裁决](public_quality.json) · [逐轨迹分岔、正确与停因](math_public_forks.json) · [数学原始轨迹回执](public_math_receipt.json) · [程序原始轨迹回执](public_code_receipt.json)

同一实体的 **14,256 道**通用题各项和宏平均均过原共同基准，宏平均 **+0.00750 个百分点［−0.17167, +0.18745］**。相对前一合格 0.466% 实体的宏平均变化 **+0.02813 个百分点**，共改变 37 个所选选项，答对净增 6 道。这里保留 2.689% 实体作为近似减参的边界证据，完成全部原联合门的提交物仍为 0.466% 档。[原共同基准与区间](original_utility/scores.json) · [稠密正向父件配对](original_utility/paired_dense_forward.json) · [0.466% 逐题比较](original_utility/paired_prior_exact.json)

## 复现顺序

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/prepare_olmo31_math_forward_gain_transfer.py
.venv/bin/python scripts/olmo31_math_forward_gain_transfer.py build --device 4
.venv/bin/python scripts/olmo31_math_forward_gain_transfer.py math --device 4
.venv/bin/python scripts/olmo31_math_forward_gain_transfer.py code --device 5
.venv/bin/python scripts/olmo31_math_forward_gain_transfer.py report
.venv/bin/python scripts/score_olmo31_math_forward_gain_utility.py run --device cuda:5
.venv/bin/python scripts/score_olmo31_math_forward_gain_utility.py report
```
