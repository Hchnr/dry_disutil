# 固定 5.0116% 裁剪预算，校准 Q/K 归一化能量

已有联合学生从 Code 和 Math 3.1 构造，使用共享 Q/K 旋转轴掩码和 9 行 RMS 分母补偿。在冻结的 64 道算术和 24 道程序上，裁剪后数学正确且未触顶仍是 47 道，程序执行从 7 降到 5 道。本轮固定删减掩码、保留坐标的权重、归一化增益及全部张量形状，检验被删坐标的分母补偿可否用少量真实状态改善。[原联合学生与逐题诊断](../math_delta_path_direct_qk/README.md) · [构造与评测锁（公开摘要）](protocol.public.json)

## 权重映射和控制

每个投影已有 8 行低秩补偿和 1 行对角补偿。在稠密融合对相同前缀的隐藏状态上，取这 9 项各自贡献的非负平方能量，拟合稠密投影中被删坐标的真实平方和。每条续写等权，误差按该位置完整 Q/K 平方和归一，带以 1 为中心的正则。非负系数限制在 0.25 至 4，平方根折叠进原补偿权重，再落盘为 BF16。最小二乘只拟合 576 个缩放系数，模型仍为 **6,932,262,912 参数**。在前向输入上做激活感知低秩近似已有 SVD-LLM 等方法，这里直接拟合被移除的二次能量并保持原保留行。 [拟合和部署收据](fit.json) · [SVD-LLM 原论文](https://arxiv.org/abs/2403.07378)

闭式构造使用此前从未用于裁剪的 **5 道成功算术和 5 道成功程序**，每条保留提示和最多 128 个真实生成词元，合计 **1,815** 个输入词元。另用 10 条相同口径的新续写仅估计局部误差，计 **1,747** 个输入词元。总共 20 次稠密前向，无反向、无额外轨迹生成。选用的续写来自已归档的原融合筛查，其 82 条原生请求另有 **5,262** 个提示词元及 **14,721** 个生成词元。576 个缩放系数写回后改变了 **2,328,712** 个 BF16 坐标。冻结补偿以外的保留行逐值不变。 [原续写筛查](../math_fusion_code_readout/README.md) · [输出参数和权重指纹](deployment.json)

对照包括原稠密融合、原联合学生、同参校准实体，以及一个诊断分支。诊断分支从稠密 Q/K 投影得到被删坐标的真实能量，写入相同的 BF16 能量槽，仍使用原联合学生的保留坐标。首次 CUDA Graph 捕获发现布尔索引需要动态分配，改为捕获前固定等价行索引。该分支需要额外权重和投影，只用于定位计算误差。实际部署实体另经逐位核对，全部非补偿参数与原联合学生相同。 [诊断捕获回执](oracle_capture_protocol.json) · [补偿范围物理核查](physical_audit.json)

## 固定状态回放

取每个投影、轨迹内的归一化乘数相对误差平方均值，再对投影和轨迹等权取均方根。

| 轨迹与领域 | 原联合 | 同参校准 | 真实被删能量 |
|---|---:|---:|---:|
| 拟合算术 | 1.0341% | 0.6737% | 0.0137% |
| 拟合程序 | 0.8372% | 0.5326% | 0.0137% |
| 独立回放算术 | 1.0081% | 0.6823% | 0.0136% |
| 独立回放程序 | 0.8312% | 0.5414% | 0.0140% |

独立回放的归一化误差分别缩小 **32.3% 和 34.9%**，算术 64/64 个投影、程序 56/64 个投影的误差下降。这些结果使用稠密模型在固定输入上的状态。

## 自由生成

各格依次为原数字正确、未截断正确和程序执行通过。新题为冻结测试构造池之外的 48 道 GSM8K 作者训练题和 40 道独立 MBPP 作者训练题。旧题沿用原联合诊断的 64 道外部数学和 24 道执行程序。

| 同题比较 | 稠密融合 | 原联合 | 同参校准 | 真实被删能量 |
|---|---:|---:|---:|---:|
| 新的 48 + 40 道 | 32 / 25 / 16 | 31 / 27 / 18 | 32 / 26 / 16 | 25 / 21 / 17 |
| 旧的 64 + 24 道 | 51 / 47 / 7 | 52 / 47 / 5 | 51 / 47 / 5 | 51 / 46 / 5 |

同参校准在新题相对原联合学生新增一道原数字正确，少通过两道程序，综合差 **−1.46 个百分点［−7.29, +3.96］**。与稠密融合在新题的程序通过数相同，但只保留其中 14 道，新增和丢失各两道。旧题的两道原先丢失程序也未修回，三个裁剪分支的 5 道通过题逐题相同。

真实被删能量在新题的原数字与代码等权分相比原联合学生下降 **7.50 个百分点［−14.38, −1.04］**，数学原数字少六道。完整分母误差的降低和自然生成的保真在这一实体上没有一致方向。旋转轴掩码同时改变了注意力分子，后续应检验补偿在掩码已经生效时的注意力分数。 [新题配对统计](development_scores.json) · [旧题配对统计](original_scores.json)

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.repair_fused_qk_energy freeze
.venv/bin/python -m scripts.repair_fused_qk_energy fit --device cuda:1
.venv/bin/python -m scripts.repair_fused_qk_energy development dense --device cuda:0
.venv/bin/python -m scripts.repair_fused_qk_energy development original --device cuda:0
.venv/bin/python -m scripts.repair_fused_qk_energy development calibrated --device cuda:1
.venv/bin/python -m scripts.repair_fused_qk_energy original calibrated --device cuda:1
.venv/bin/python -m scripts.repair_fused_qk_energy_oracle --device cuda:2
.venv/bin/python -m scripts.repair_fused_qk_energy score development
.venv/bin/python -m scripts.repair_fused_qk_energy score original
```
