# 从词嵌入权重传播残差统计量的零文本 FFN 压缩

每层保持固定宽度，只物理裁剪 gate、up 的对应两行和 down 的一列。Qwen2.5-0.5B 从 4,864 缩到 4,096，学生为 444,487,552 个参数，减幅 10.03%。SmolLM2-360M 从 2,560 缩到 2,176，学生为 326,431,680 个参数，减幅 9.78%。

## 先验及对照

对词嵌入权重矩阵的每一行赋予相同质量，直接计算总体均值和协方差。权重先验需要零 token、零教师前向、零反向、零额外训练。记残差流的均值与协方差为 `μ,C`。RMS 分母用 `sqrt((μ·μ+tr(C))/d+eps)` 近似。注意力以 V/O 线性变换传播矩，固定自身权重为 0.25，其余权重等分给 8 个独立同分布的邻位。反事实将自身权重设为 1。

对每个 SwiGLU 通道，gate 和 up 的线性输入在高斯假设下服从二元正态。给定 gate 后可解析边缘化 up，以 24 点 Gauss–Hermite 积分求 `h=SiLU(g)u` 的一、二阶矩和期望梯度。用 `Cov(x,h)=C E[∇h]` 保留通道输出中解释输入方差的线性部分，在通道协方差对角线上补上剩余方差。将输出均值、协方差及输入输出交叉项加回残差。Qwen、SmolLM2 的评分为预测的 `E[h²]·||down_col||²`，OLMo 适配另外使用下投影后的 RMSNorm 局部导数近似。固定的注意力权重、RMS 分母以及非线性剩余项独立是模型近似。

- **范数、局部、对角、完整协方差。** 范数相加使用关联的三段权重平方范数。局部各向同性对照保留传播得到的规模和 RMS 增益，令均值与非对角协方差为零。对角对照保留均值和各坐标的方差，完整对照保留全部协方差。
- **真实数据。** 真实 32 token 和 512 token 来自同一篇 WikiText-2 训练文章的同一段，32 token 直接取 512 token 段的前 32 位。2,048 token 对照使用该段及另外三篇文章各 512 token。激活排序乘以下投影列平方范数。混合方法分别归一化真实激活和权重先验的能量总和，以先验相当于一篇文档加权。保留方法直接固定先验排名最靠前的约 1% 通道，再用真实激活补足宽度。
- **现有 0 token 对照。** Model Folding 的 FFN-only 改编对 gate、up、down 关联向量一起聚类，导出时无统计修复。LILA-Sensitivity Split 对 up 的正负分块做低秩 NMF，按重建行范数排序，相关的三组权重一起裁剪。原权重配对用局部高斯矩和候选通道相关性折入 down。三组检查点逐一核对教师来源、0 校准 token、0 前向和 0 反向。LILA-Spectrum 的逐通道随机 SVD 是论文的另一种算法，当前没有对应测量。 [Model Folding](https://arxiv.org/html/2502.10216v2#A4) · [LILA v2](https://arxiv.org/html/2609.11163v2#A1)

高斯矩传播本身已有用来分析残差网络的研究。这里验证的问题是从已训练词嵌入的总体参数矩出发，经注意力、归一化与 SwiGLU 传播，能否恢复对真实语言模型有用的通道排序。LILA 基于局部权重谱或 NMF，SARATHI 使用局部 NMF 探针并另以小批数据做恢复。 [残差网络高斯矩](https://arxiv.org/html/2601.22307v1) · [LILA](https://arxiv.org/html/2609.11163v2#S3) · [SARATHI](https://arxiv.org/html/2610.15514v1#S2)

## 开发结果

端到端评测使用 WikiText-2 的 60 篇开发文档、PG-19 的 50 篇固定开发文档和 ARC-Challenge 的 299 道开发题。全部物理检查点严格重载，同一模型内使用相同分词器、相同评测输入和完全相同的压缩参数量。PPL 和准确率区间配对重采样 10,000 次。压缩和机制研究均使用开发流程，区间仅描述给定检查点的评测样本波动。

| 教师 | 方法 | 构造用 token | WikiText-2 PPL | PG-19 PPL | ARC 准确率 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | 教师 | — | 13.41 | 20.76 | 33.44% |
| Qwen | 现有权重配对 | 0 | 296.64 | 455.48 | 26.09% |
| Qwen | FFN Model Folding | 0 | 85.34 | 135.06 | 27.76% |
| Qwen | LILA-Sensitivity Split | 0 | 2,986.49 | 5,336.67 | 23.41% |
| Qwen | 完整协方差，自身注意力质量 0.25 | 0 | 26.24 | 39.56 | 30.43% |
| Qwen | 完整协方差，自身注意力质量 1 | 0 | 39.65 | 49.69 | 29.10% |
| Qwen | 真实激活 | 32 | 20.53 | 31.99 | 30.43% |
| Qwen | 真实激活及先验混合 | 32 | 20.09 | 33.06 | 32.78% |
| Qwen | 真实激活及先验保留 | 32 | 20.49 | 31.93 | 29.77% |
| Qwen | 真实激活 | 2,048 | 17.22 | 29.01 | 26.09% |
| SmolLM2 | 教师 | — | 11.85 | 14.64 | 35.45% |
| SmolLM2 | 现有权重配对 | 0 | 1,748.33 | 773.00 | 27.76% |
| SmolLM2 | FFN Model Folding | 0 | 48.63 | 67.25 | 29.10% |
| SmolLM2 | LILA-Sensitivity Split | 0 | 305,353.40 | 737,891.35 | 24.75% |
| SmolLM2 | 完整协方差，自身注意力质量 0.25 | 0 | 88.81 | 114.86 | 26.76% |
| SmolLM2 | 完整协方差，自身注意力质量 1 | 0 | 45.19 | 53.69 | 27.42% |
| SmolLM2 | 真实激活 | 32 | 18.62 | 23.19 | 29.77% |
| SmolLM2 | 真实激活及先验混合 | 32 | 21.81 | 28.01 | 33.44% |
| SmolLM2 | 真实激活及先验保留 | 32 | 18.62 | 23.17 | 29.77% |
| SmolLM2 | 真实激活 | 2,048 | 15.74 | 21.55 | 32.78% |

- **Qwen 的零文本结果超过三组等预算零文本对照，教师差距仍大。** 自身注意力质量 0.25 时，相对 Model Folding，Wiki 和 PG-19 的 PPL 分别降低 69.25%（95% 区间 67.88%–70.62%）和 70.71%（69.68%–71.71%）。相对原教师 PPL 则分别高 95.68% 与 90.57%。ARC 比教师低 3.01 个百分点（区间 −8.36 到 +2.34 个百分点）。
- **SmolLM2 对注意力近似敏感。** 自身权重从 0.25 改到 1 后，Wiki 和 PG-19 PPL 相对同预算 Folding 分别降低 7.08%（区间 3.02%–10.54%）和 20.15%（16.06%–24.26%）。相对原教师仍高 281.16% 和 266.71%，ARC 低 8.03 个百分点（区间 −13.04 到 −3.01 个百分点）。两家族对照使用同样的两个预设，表中的各族较优预设来自开发结果，当前没有可独立决定预设的规则。
- **32 token 混合收益随模型和数据域变化。** 相对同一篇文本的纯激活基线，Qwen 的 Wiki PPL 降低 2.18%（区间 1.57%–2.86%），PG-19 提高 3.32%（2.17%–4.39%）。SmolLM2 的 Wiki 和 PG-19 分别提高 17.14%（15.74%–18.77%）和 20.80%（18.96%–22.66%）。两种模型在 ARC 分别提高 2.34 和 3.68 个百分点，两个区间均跨零。固定保留约 1% 先验通道的版本，PPL 变化均在 0.25% 以内。

## 首位置与正文

教师机制测量使用独立的四篇 WikiText-2 开发文章各 512 token。每段从文章中抽取，分词时关闭特殊 token，首位置是切段后的第一位。正文指同段剩余 511 位。以下均为先逐层测量再在所有层平均。能量指单通道真实的 `E[h²]·||down_col||²`，保留比例针对实际部署的通道索引。

| 教师及通道选择 | 首位置排序 Spearman | 正文排序 Spearman | 首位置能量保留 | 正文能量保留 |
| --- | ---: | ---: | ---: | ---: |
| Qwen 范数 | 0.044 | 0.115 | 83.6% | 79.9% |
| Qwen 零文本完整协方差，0.25 | 0.781 | 0.076 | 99.3% | 86.0% |
| Qwen 512 token 激活 | 0.074 | 0.633 | 91.6% | 92.4% |
| SmolLM2 范数 | 0.110 | 0.069 | 77.4% | 79.3% |
| SmolLM2 零文本完整协方差，1 | 0.921 | 0.106 | 99.1% | 87.2% |
| SmolLM2 512 token 激活 | 0.091 | 0.563 | 94.4% | 92.1% |

Qwen 的第 9–16 层首位置相关达到 0.974，局部各向同性对照全层平均仅 0.045。SmolLM2 将自身注意力质量从 0.25 改到 1，首位置相关从 0.192 上升到 0.921。两种架构较好的先验都能恢复首位置的主要通道，正文的通道排名仍大幅偏离实测。仅比较首位置能量不足以解释不同模型的 PPL 差距。

### 实际激活幅度与能量集中

下表取逐层中位数。RMS 比值先在同一篇文档内相除，再在四篇文档上取平均。通道能量占比使用当前层实际能量最高的 1% 或 5% 通道，并分别在首位置和正文计算。

| 教师 | 首位/正文 SwiGLU RMS | 首位/正文 FFN 输出 RMS | 首位/正文前 1% 能量 | 首位/正文前 5% 能量 |
| --- | ---: | ---: | ---: | ---: |
| Qwen | 0.573× | 0.785× | 41.44% / 13.37% | 60.64% / 27.97% |
| SmolLM2 | 0.567× | 0.779× | 51.77% / 11.72% | 67.91% / 27.20% |

多数层的首位置总幅度比正文低，能量却集中在更少的通道上。极端放大集中于少数层。Qwen 第 3、4 层的首位置 SwiGLU RMS 分别达到正文的 217.4×、138.1×，下投影输出 RMS 为 186.5×、178.6×。SmolLM2 第 4 层分别达到 574.3× 和 729.9×。这三层的首位置前 1% 通道承载 99.99% 以上的孤立输出能量。

### 权重本身的通道分布

下表取逐层中位数。gate、up 使用行的 L2 范数，down 使用列的 L2 范数。路径幅值为同一通道的三个范数乘积，对 up 和 down 的相反缩放不变。元素峰度是中心四阶矩除以方差的平方，高斯基准为 3。

| 教师 | 通道范数 P99/P50，gate / up / down | 路径幅值 P99/P50 | 路径幅值平方前 1% 占比 | 元素峰度，gate / up / down |
| --- | ---: | ---: | ---: | ---: |
| Qwen | 1.75 / 1.23 / 1.20 | 1.96 | 4.60% | 4.97 / 4.29 / 4.57 |
| SmolLM2 | 1.60 / 1.27 / 1.18 | 1.73 | 3.99% | 3.89 / 3.47 / 4.17 |

两个模型里，gate 的范数离散度都高于 up 和 down。部分层的路径范数本身已高度集中，Qwen 第 22 层和 SmolLM2 第 4 层的前 1% 路径分别占路径幅值平方的 57.70% 和 41.03%。Qwen 第 4 层的对应占比仅 3.21%，实测首位能量前 1% 却超过 99.99%。权重幅值统计少了输入方向与 gate、up 的耦合，无法单独推断这类首位置异常。Qwen 的 V 投影带有偏置，其逐层 RMS 中位数为 0.179，SmolLM2 的 V 投影无偏置。当前结果仍无法确认偏置与最合适的注意力近似之间的因果关系。

[Qwen 实际幅度与权重统计](qwen_statistics.csv) · [SmolLM2 实际幅度与权重统计](smollm2-360m_statistics.csv)

[完整开发分数](development.csv) · [配对差与区间](contrasts.csv) · [分层及分位置的机制指标](mechanism.csv) · [模型摘要与构造用量](cost.csv)

## 复跑

~~~bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python -m drydistill.weight_moments --teacher data/models/qwen --width 4096 \
  --output artifacts/weight_moments --report results/weight_moments/qwen.json --device cuda:1 \
  --methods norm local diagonal depth activation blend
python -m drydistill.weight_moments --teacher data/models/qwen --width 4096 \
  --output artifacts/weight_moments_32 --report results/weight_moments_32/qwen.json \
  --device cuda:1 --calibration-length 32 --methods activation blend guarded
python -m drydistill.weight_moments --teacher data/models/qwen --width 4096 \
  --output artifacts/weight_moments_self --report results/weight_moments_self/qwen.json \
  --device cuda:1 --attention-self-mass 1 --methods depth
python scripts/compression_nll.py --fused --device cuda:1 --task wiki_validation --data data/eval \
  --output results/weight_moments/qwen_wiki_validation \
  --models teacher=data/models/qwen norm=artifacts/weight_moments/qwen_4096_norm \
  local=artifacts/weight_moments/qwen_4096_local diagonal=artifacts/weight_moments/qwen_4096_diagonal \
  depth=artifacts/weight_moments/qwen_4096_depth activation1=artifacts/weight_moments/qwen_4096_activation1 \
  blend1=artifacts/weight_moments/qwen_4096_blend1 activation4=artifacts/fisher_width/qwen_4096_uniform
python scripts/compression_nll.py --fused --device cuda:1 --task wiki_validation --data data/eval \
  --output results/weight_moments_references/qwen_wiki_validation \
  --models folding=artifacts/s/4096_fold lila_sensitivity=artifacts/s/4096_lila \
  weight_pair=artifacts/s/4096_weight_weight
python scripts/weight_moment_stats.py --teacher data/models/qwen \
  --output reports/weight_moments/qwen_statistics.csv --device cuda:1
python -m pytest -q tests/test_weight_moments.py
~~~

SmolLM2 用 `smollm2-360m` 和宽度 `2176` 替换模型及宽度，现有无样本对照目录为 `artifacts/v002_benchmark/smollm2`。PG-19 开发评测将任务和数据替换为 `wiki_pg19_validation`、`data/pg19`，ARC-Challenge 替换为 `arc_challenge_validation`、`data/compression_arc`。分别在 `results/weight_moments_32` 下用 `activation1,blend1,guarded1` 评分 32 token 的检查点，在 `results/weight_moments_self` 下用 `depth,single_position` 评分 0.25 与 1.0 的自身注意力权重对照。完成两组模型三个开发集后运行 `python scripts/report_weight_moments.py`。
