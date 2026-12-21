# 四段语料下的 OSSCAR 基线

对每个教师固定四篇 WikiText-2 训练文章，每篇 512 个 token。所有学生只缩小 FFN 中间层，在同一模型内使用相同分词器和完全相同的 FFN 通道总数。Qwen2.5-0.5B 的学生有 444,487,552 个参数，SmolLM2-360M 有 326,431,680 个参数。

## 对照定义

[OSSCAR 论文](https://proceedings.mlr.press/v235/meng24a.html)通过下投影的重建损失删除成组参数，再求剩余权重的最优线性重建。原版语言模型驱动针对 OPT。这里参照 [FFN 基准的移植说明](https://github.com/jmiravet/FFN-Structural-Pruning-Benchmark/blob/955e4a00506dd68128b5e75dd5111128de92dd10/bench/methods/osscar.py)，保留 [OSSCAR 官方求解代码](https://github.com/mazumder-lab/OSSCAR/tree/0bd78871ac3730dbd31154620f0a2b759081d76f)，将待剪第 2 个线性层对应到 SwiGLU 的下投影。每层用已经缩宽的上游模型激活估计 Gram，按 10 个通道左右的组做贪心移除，最后用保留子矩阵求解。阻尼为 Gram 平均对角线乘 0.01，关闭可选的额外通道交换。下投影更新后物理删除对应的 gate、up 两行及 down 一列。

统一宽度的 OSSCAR 是当前四段数据协议的公开方法对照。另一组把已独立拟合的 KL 层宽固定后，再运行相同的 OSSCAR 选通道和重建，用于检验分配结果是否能和另一种构造方法配合。涉及参考层宽的检查点明确计入分配搜索的额外工作。原论文的 OPT 原生方案还修剪注意力，2026 基准默认校准量也远大于本轮。下表只对比同预算的 FFN 实验。

## 开发结果

下表每行使用相同分词器、相同评测数据和严格重新加载的物理缩宽检查点。WikiText-2 为 60 篇开发文档，PG-19 为固定抽取的 50 篇开发文档，ARC-Challenge 为 299 道开发题。PPL 越低越好，准确率越高越好。配对区间对文档或题目重抽样 10,000 次。

| 教师 | 开发指标 | 教师原模型 | 统一宽度 + 激活筛选 | KL 宽度 + 激活筛选 | 统一宽度 + OSSCAR | KL 宽度 + OSSCAR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | WikiText-2 PPL | 13.41 | 17.22 | 16.26 | 17.75 | 16.67 |
| Qwen2.5-0.5B | PG-19 PPL | 20.76 | 29.01 | 27.03 | 33.89 | 29.37 |
| Qwen2.5-0.5B | ARC 准确率 | 33.44% | 26.09% | 28.09% | 26.76% | 25.75% |
| SmolLM2-360M | WikiText-2 PPL | 11.85 | 15.74 | 14.22 | 17.81 | 16.79 |
| SmolLM2-360M | PG-19 PPL | 14.64 | 21.55 | 17.49 | 24.59 | 21.49 |
| SmolLM2-360M | ARC 准确率 | 35.45% | 32.78% | 31.77% | 26.42% | 25.42% |

- **层宽的语言建模收益可以复用。** OSSCAR 改用 KL 层宽后，Qwen 在 WikiText-2 与 PG-19 上的 PPL 分别下降 6.12%（95% 配对区间 5.20%–7.23%）和 13.36%（12.42%–14.33%）。SmolLM2 分别下降 5.72%（4.17%–7.68%）和 12.61%（10.84%–14.59%）。
- **在当前四段设置，激活筛选的语言建模效果更好。** 固定 KL 层宽后，OSSCAR 的 PPL 在 Qwen 两个数据集上分别高 2.48% 与 8.64%，在 SmolLM2 上分别高 18.10% 与 22.90%，四个 95% 配对区间都在零以上。统一宽度下也是如此。当前实验同时改变通道选择和下投影重建，因此两者各自的贡献仍待拆分。
- **下游没有获得可确认的宽度迁移收益。** 两个教师的 OSSCAR 在换用 KL 层宽后，ARC 都降了约 1.00 个百分点，两个区间均跨零。SmolLM2 固定 KL 层宽时，OSSCAR 比激活筛选低 6.35 个百分点（95% 配对区间为低 2.01–11.04 个百分点）。教师在所有这六项开发评测中均有更高准确率或更低 PPL。

四次 OSSCAR 构造阶段耗时 5.55–10.67 秒，CUDA 峰值已分配显存 1.08–2.23 GiB，统计和传播合计调用 99–159 次 decoder block，反向次数为零。统计调用单篇文档，传播调用四篇文档，调用数按 decoder block 计。KL 宽度版本还使用已经计算好的层宽，额外的估计开销见 [宽度测量报告](../fisher_width/README.md)。当前数据能支持四段、FFN-only 预算下的开发结论。更充足的数据、可选局部交换及原生 OSSCAR 的联合注意力剪枝属于不同配置。

完整的 [开发分数](development.csv)、[配对比较](contrasts.csv) 和 [构造开销与模型摘要](cost.csv) 可直接复核。

## 复跑

从仓库根目录检出官方参考实现并固定版本。脚本在导入参考代码之前验证两个文件的 SHA256。示例使用 GPU1，可按环境调整设备。

```bash
git clone https://github.com/mazumder-lab/OSSCAR.git /tmp/drydistill_oss_reference
git -C /tmp/drydistill_oss_reference checkout 0bd78871ac3730dbd31154620f0a2b759081d76f
export PYTHONPATH=src OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python scripts/osscar_ffn.py --upstream /tmp/drydistill_oss_reference --device cuda:1 --width 4096
python scripts/osscar_ffn.py --upstream /tmp/drydistill_oss_reference --device cuda:1 --width 4096 \
  --profile artifacts/fisher_width/qwen_4096_true_kl/mapping.json
python scripts/osscar_ffn.py --upstream /tmp/drydistill_oss_reference --device cuda:1 \
  --teacher data/models/smollm2-360m --width 2176
python scripts/osscar_ffn.py --upstream /tmp/drydistill_oss_reference --device cuda:1 \
  --teacher data/models/smollm2-360m --width 2176 \
  --profile artifacts/fisher_width/smollm2-360m_2176_true_kl/mapping.json
python scripts/compression_nll.py --fused --device cuda:1 --task wiki_validation --data data/eval \
  --output results/osscar_reference/qwen_wiki_validation \
  --models teacher=data/models/qwen uniform=artifacts/fisher_width/qwen_4096_uniform \
    width_kl=artifacts/fisher_width/qwen_4096_true_kl \
    osscar_uniform=artifacts/osscar_reference/qwen_osscar_uniform \
    osscar_kl_profile=artifacts/osscar_reference/qwen_osscar_profile
python -m pytest -q tests/test_osscar_ffn.py
```

PG-19 的同预算开发评测使用 `--data data/pg19 --task wiki_pg19_validation`。ARC-Challenge 使用 `--data data/compression_arc --task arc_challenge_validation`。SmolLM2 的对应五个路径用 `smollm2-360m` 和 `smollm2-360m_2176` 替换。每组评测保留独立 `--output`，可复核 checkpoint、协议及数据摘要。
