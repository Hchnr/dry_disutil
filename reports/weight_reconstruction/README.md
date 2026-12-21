# 零文本压缩的 7B 验证与权重补偿

## OLMo 3 7B 固定宽度

从原教师的词嵌入权重计算均值和协方差，经每层的注意力和 SwiGLU 近似传播，再按估算的通道输出能量保留每层 9,216 个通道。用于传播的自身注意力权重固定为此前 Qwen 方案的 0.25。构造读取 0 个文本 token，运行 0 次教师前向和反向。验证用的真实输入仅在通道排序完成后测量相关性。物理裁剪后学生有 6,593,368,064 个参数，较教师的 7,298,011,136 减少 9.66%。[算法与小模型对照](../weight_moments/README.md)

| PG-19 | 原教师 | 权重范数，0 token | 传播统计量，0 token | 均匀宽度，2,048 token |
| --- | ---: | ---: | ---: | ---: |
| 开发，50 篇 | 16.39 | 50.78 | **18.77** | 19.01 |
| 测试，100 篇 | 16.05 | 50.71 | **18.46** | 18.64 |

表中为困惑度。100 篇测试的权重和数据清单在评分前锁定。相比同参数的权重范数，零文本统计传播的测试 PPL 低 **63.61%**（配对 95% 区间 −64.44% 至 −62.74%）。相对四段校准的均匀宽度低 **1.01%**（−1.93% 至 −0.10%）。相对原教师高 **14.99%**（+14.44% 至 +15.56%）。区间按相同文档配对重采样 10,000 次。四段校准的均匀基线使用真实输入进行通道选择，也考察了首位置。开发阶段另测的四段校准局部误差宽度分配取得 PPL 18.89。[开发分数](olmo_pg19_dev.csv) · [测试分数](olmo_pg19_test.csv) · [逐篇 NLL](olmo_pg19_per_document.csv) · [冻结清单](olmo_pg19_checkpoint_sha256.txt) · [宽度分配对照](../width_search/olmo7b_pg19.csv)

原样复用检查点，在 C4 的 128 篇独立网页文档上，原教师、零文本和四段校准的 PPL 分别为 **13.59、15.30、15.13**。零文本方案相对四段校准高 **1.12%**（+0.46% 至 +1.80%）。两域的小幅差异方向相反。[C4 分数](olmo_c4.csv) · [逐篇 NLL](olmo_c4_per_document.csv)

用相同检查点在 BoolQ 的 3,270 道验证题上比较，原教师、零文本和四段校准的准确率分别为 **80.28%、78.84%、80.70%**。零文本比四段校准低 **1.87 个百分点**（−3.09 至 −0.64）。分数沿用项目按答案字符数归一化的对数似然协议。[BoolQ 分数](olmo_boolq.csv) · [逐题结果](olmo_boolq_per_question.csv)

## 权重方向的对照

对 Qwen 的嵌入均值和协方差施加固定随机的坐标符号变换。新先验保留各维均值的绝对值、各维方差、协方差的全部特征值及嵌入向量范数。随后用原模型的全部权重做相同传播，按相同预算删通道。模型权重并未整体换基。PG-19 开发集的困惑度由 **39.56** 升到 **46.95**，增加 **18.68%**（+17.19% 至 +20.19%）。该对照同时改变了先验均值与非对角协方差相对下游权重的方向。一组符号变换足以显示仅匹配尺度和协方差谱会丢失信息，均值与协方差各自的贡献仍需进一步区分。[配对分数](qwen_embedding_orientation.csv)

## 固定保留通道后的重建

Qwen 用同一个已选好的 4,096 平均宽度掩码，以及此前选通道所用的四段校准文本。改下投影用以原权重为中心的岭回归。改上投影时，按 gate 与 down 的方向找候选，把被删上投影的方向重新组合到保留通道，共轭梯度只解线性组合系数。逐层刷新让学生先走完之前的裁剪层，再在学生当前输入上拟合教师 FFN。各方法均导出相同参数量的稠密检查点。

| Qwen 方法 | WikiText-2 PPL | PG-19 PPL | ARC-Challenge 准确率 |
| --- | ---: | ---: | ---: |
| 教师 | 13.41 | 20.76 | 33.44% |
| 直接删除 | 16.26 | 27.03 | 28.09% |
| 只改下投影 | 16.03 | 26.91 | 28.43% |
| 只改上投影 | 16.07 | **26.81** | 28.76% |
| 先改上投影再改下投影 | **15.98** | 26.91 | 28.76% |
| 逐层刷新 | 16.01 | 26.89 | 29.10% |
| 逐层拟合教师残差输出 | 16.02 | 26.97 | 28.43% |

只改上投影相对直接删除，PG-19 的 PPL 降低 **0.84%**（−1.00% 至 −0.68%）。ARC 的 +0.67 个百分点区间为 −1.00 至 +2.34。这里均为开发结果。OLMo 同样做逐层刷新后，PG-19 开发 PPL 从 19.01 升到 19.14。先将目标投影到经 RMSNorm 处理的方向，再拟合下投影的版本升到 20.82。[Qwen WikiText-2](qwen_repair_wiki.csv) · [Qwen PG-19](qwen_repair_pg19.csv) · [Qwen ARC](qwen_repair_arc.csv) · [OLMo PG-19](olmo_repair_pg19.csv)

零文本补偿也做了同掩码对照。利用传播的残差统计量估计通道间二阶矩，把遗漏的输出回归到保留的通道。除近似的通道残差方差，矩阵可写成均值与线性投影生成的低秩项，用较小维度的系统直接求解。Qwen 继续用完整教师的矩统计时，WikiText-2 和 PG-19 PPL 从 26.24、39.56 变为 26.33、39.62。改用学生上一层的矩统计得到 26.34、39.61。两者都没有提高语言建模质量。ARC 的点估计从 30.43% 到 31.10%、31.77%，目前只有 299 道开发题。[WikiText-2](qwen_moments_repair_wiki.csv) · [PG-19](qwen_moments_repair_pg19.csv) · [ARC](qwen_moments_repair_arc.csv)

## 复跑

数据准备见[冻结数据流程](../compression_reference/README.md)。四段校准均匀基线见[宽度分配报告](../width_search/README.md)。以下以预先准备的 OLMo 3 基座及 PG-19 为输入。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python -m drydistill.weight_moments --teacher data/models/olmo-base --width 9216 \
  --output artifacts/weight_moments_olmo_replay --report results/weight_moments/olmo-base-replay.json \
  --device cuda:3 --validation 0 --methods norm depth
python scripts/compression_nll.py --fused --device cuda:3 --task wiki_pg19_test --data data/pg19 \
  --output results/weight_moments/olmo_pg19_test_replay \
  --models teacher=data/models/olmo-base norm=artifacts/weight_moments_olmo_replay/olmo-base_9216_norm \
  depth=artifacts/weight_moments_olmo_replay/olmo-base_9216_depth \
  uniform4=artifacts/width_search_corrected/olmo-base_9216_grid256x7_suffix_uniform
```

Qwen 的方向对照在同一构造命令中设置 `--width 4096 --methods depth --embedding-orientation flip`，使用新输出路径。两种四段文本补偿见 [factor_repair.py](../../src/drydistill/factor_repair.py) 和 [state_repair.py](../../src/drydistill/state_repair.py)。零文本补偿见 [moment_repair.py](../../src/drydistill/moment_repair.py)，使用原学生目录作为 `--source`，分别设 `--mode dense` 与 `--mode rollout`。所有对照都使用相同的独立评分脚本加载学生。
