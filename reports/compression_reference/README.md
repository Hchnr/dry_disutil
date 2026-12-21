# 等参数预算的压缩开发对照

Qwen2.5-0.5B 和 Qwen2.5-0.5B-Instruct 将 FFN 宽度从 4,864 缩到 4,096，学生为 444,487,552 个参数，减幅 10.03%。独立模型族 SmolLM2-360M 从 2,560 缩到 2,176，学生为 326,431,680 个参数，减幅 9.78%。每个压缩模型与使用相同分词器、相同提示的本模型教师比较。

[机器可读的结果](validation.csv) · [模型和数据摘要](provenance.json)

> **首轮层宽结果的实现说明**
>
> 事后复查发现，首轮层宽搜索导出通道掩码时，从第二个候选宽度起误用了最后一折的正文激活，并保留了全体四段的首位置激活。预定的做法是用四段完整激活生成最终掩码。逐层留一干预曲线未受影响。下文的层宽开发结果和首次留出结果均对应实际冻结、重载的首轮检查点，结果表原样保存。修正后的导出和重跑将另行报告。四段文本的固定宽度基准使用独立实现。

## 四段文本能达到的基准

| 教师 | 验证数据 | 教师 PPL | 纯权重配对 | 四段校准配对 | 四段激活能量排序 | 四段激活能量排序及旧岭回归 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | WikiText-2 | 13.41 | 296.64 | 17.15 | 17.22 | 51.29 |
| Qwen-Instruct | WikiText-2 | 14.71 | 517.53 | 18.75 | 18.67 | 55.26 |
| SmolLM2 | WikiText-2 | 11.85 | 1,748.33 | 15.74 | 15.75 | 37.62 |
| Qwen | PG-19 | 20.76 | 455.48 | 29.84 | 29.01 | 218.09 |
| Qwen-Instruct | PG-19 | 22.09 | 536.39 | 30.83 | 30.49 | 216.87 |
| SmolLM2 | PG-19 | 14.64 | 773.00 | 20.78 | 21.55 | 80.19 |

简单幅值对照按 SwiGLU 激活平方均值乘下投影对应列的平方范数排序，保留固定个数的通道。相同选择再用原项目下投影岭回归做第二个对照，正则系数为保留激活 Gram 矩阵的平均对角线值乘 0.01。两种方案共用 WikiText-2 训练集四段，每段 512 个 token。表中“校准配对”对应原先的 `cal_weight4`，配对使用校准统计，系数仍用纯权重估计。

幅值对照在三个模型和两个文本域中接近原配对算法的 PPL。在 ARC-Challenge 验证集上，三份幅值筛选学生的准确率分别比本模型教师低 8.03、9.36 和 3.34 个百分点。WikiText-2 和 PG-19 的困惑度改善不足以单独判断下游质量。

四段校准只提供 2,048 个样本，Qwen 需要拟合 4,096 列的下投影。以零为中心的岭解在校准激活张成的空间之外不保留原下投影响应。实测这版岭回归后，Qwen 基座和指令版下投影范数相对直接裁剪的逐层中位数为 0.705 和 0.707，第 3 层仅为 0.383 和 0.377。该对照采用当前仓库的单次固定输入回归，不能代表所有采用逐层重建的方案。后续对比需包含以原保留权重为先验的残差回归。

## 固定开发集和留出两项测试

WikiText-2 验证集包含 60 篇全文。PG-19 验证集每本书固定抽 8,192 字符，共 50 本，和 WikiText-2 校准分开。ARC-Challenge 使用官方 299 题验证集，按选项字符数归一化评分。PG-19 的官方 100 本测试书和 ARC-Challenge 的 1,172 题测试集用于方案冻结后的首次评估。隔离要求针对压缩阶段，教师预训练语料与这些公开测试集的重叠未知。

## 相同参数量的层宽分配，首轮记录

用同一套激活能量公式和总通道数，比较均匀层宽、最小化单层相对重建误差、最小化逐层干预在模型输出造成的 KL 散度。宽度搜索用每一段以其他三段选通道的四折交叉拟合。最终导出的掩码有上文记录的偏差。表中区间按同一篇文章或同一道题配对重采样 10,000 次，ARC-C 两个模型的点估计方向不同。

| 教师 | 验证数据 | 均匀层宽 | 输出 KL 分配 | KL 相对均匀，95% 区间 |
| --- | --- | ---: | ---: | --- |
| Qwen | WikiText-2 PPL | 17.269 | 16.276 | −5.75% [−6.53%, −5.08%] |
| Qwen | PG-19 PPL | 28.779 | 27.221 | −5.42% [−6.02%, −4.83%] |
| Qwen | ARC-C 准确率 | 25.08% | 27.42% | +2.34 个百分点 [−1.67, +6.35] |
| SmolLM2 | WikiText-2 PPL | 15.715 | 14.201 | −9.63% [−10.93%, −8.60%] |
| SmolLM2 | PG-19 PPL | 21.093 | 17.540 | −16.84% [−18.65%, −15.24%] |
| SmolLM2 | ARC-C 准确率 | 34.11% | 31.44% | −2.68 个百分点 [−7.36, +1.67] |

同样的参数预算下，局部重建误差方案在四组 WikiText-2 和 PG-19 开发评估中全部提高 PPL，表明局部误差和输出损伤的层间排序有差别。统计表包含局部重建误差对照和完整置信区间。[层宽对照](width_validation.csv)

## 首次留出评估，已封存

首次评分前冻结两份教师和六份候选的权重、配置、来源或映射文件摘要，以及两项评测输入的摘要。首轮六份候选使用带有上述偏差的导出器。训练输入固定四段 WikiText-2 文本，各段 512 token。Qwen 和 SmolLM2 的各组导出分别执行 125 和 229 批前向，分配方案共用搜索结果。四段是独立校准数据量，搜索会重复计算这些输入。全部候选严格重载后评分。[冻结清单](../../configs/compression_holdout.json)

| 教师 | 留出指标 | 教师 | 均匀层宽 | 局部重建误差 | 输出 KL | KL 相对均匀，95% 区间 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen | PG-19 PPL | 20.851 | 28.800 | 30.827 | 27.123 | −5.82% [−6.27%, −5.37%] |
| SmolLM2 | PG-19 PPL | 14.391 | 20.794 | 21.526 | 17.279 | −16.91% [−18.47%, −15.61%] |
| Qwen | ARC-C 准确率 | 32.42% | 25.85% | 27.39% | 28.67% | +2.82 个百分点 [+0.77, +4.86] |
| SmolLM2 | ARC-C 准确率 | 38.05% | 29.01% | 29.95% | 29.27% | +0.26 个百分点 [−1.79, +2.30] |

相同参数预算下，KL 分配在两个独立模型族上都降低了外域困惑度。相对原教师，Qwen 和 SmolLM2 的 PPL 仍分别高 30.08% 和 20.06%，ARC-C 仍分别低 3.75 和 8.79 个百分点。置信区间反映给定检查点的样本波动，四段校准样本更换带来的波动需另测。

[结果及两组参照的差值](holdout.csv) · [Qwen 逐篇](qwen_wiki_pg19_test_paired.csv) · [SmolLM2 逐篇](smollm2_wiki_pg19_test_paired.csv) · [Qwen 逐题](qwen_arc_challenge_test_paired.csv) · [SmolLM2 逐题](smollm2_arc_challenge_test_paired.csv)

## 复跑

```bash
export PYTHONPATH=src
python scripts/fetch_models.py qwen qwen-instruct smollm2-360m
python scripts/prepare_pg19.py --split validation
python scripts/prepare_arc_challenge.py
python scripts/activation_pruning_baseline.py \
  --teacher data/models/smollm2-360m --width 2176 \
  --output artifacts/v002_benchmark/smollm2 --device cuda:0
python scripts/compression_nll.py --fused --device cuda:0 \
  --data data/pg19 --task wiki_pg19_validation \
  --output results/v002_benchmark/smollm2/pg19_validation_example \
  --models teacher=data/models/smollm2-360m \
    energy=artifacts/v002_benchmark/smollm2/2176_activation_energy4 \
    energy_ridge=artifacts/v002_benchmark/smollm2/2176_activation_energy4_ridge
```

要重跑原剪枝和原配对对照，从 `configs/single.json` 复制一个独立配置，修改 `models.qwen.path` 和目标宽度，在新输出目录运行 `python -m drydistill.single_export --stage all --config <配置文件>`。以 SmolLM2 为例，`main_width` 为 2,176，`short_widths` 为空，`calibration` 为 `[4]`。上表的 `energy`、`energy_ridge` 与 `calibration4` 均按四段数据预算比较。PG-19 的出处和拆分见[原始仓库](https://github.com/google-deepmind/pg19)，SmolLM2 架构与训练见[模型论文](https://arxiv.org/abs/2502.02737)。

层宽分配在 Qwen 上用 `python -m drydistill.width_search --model qwen --width 4096 --step 256 --depth 2 --output artifacts/width_search_repaired`，SmolLM2 用 `python -m drydistill.width_search --model smollm2-360m --width 2176 --step 128 --depth 3 --output artifacts/width_search_repaired`。修正重跑使用独立输出目录。以下命令复核首次留出评估，读取冻结清单锁定的原始检查点。

```bash
python scripts/prepare_pg19.py --split test
python scripts/run_compression_holdout.py --model qwen --device cuda:0
python scripts/run_compression_holdout.py --model smollm2 --device cuda:0
python scripts/report_compression_holdout.py
```
