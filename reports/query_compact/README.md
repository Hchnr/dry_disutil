# OLMo 3 7B 的零文本注意力裁剪

后续用来自权重的残差矩按 RoPE 平面分配预算，纯 Q/K 实测减参达到 **5.01%**。同一冻结检查点以分层 RoPE 在两个独立数据集上通过 +2% 门槛，PG-19 测试 PPL 上升 1.42%，独立 C4 第二分片上升 1.25%。下面的早期表格保留了原评分口径。[冻结检查点](frontier.md) · [分层 RoPE 复评](frontier_layer_rope.md)

同一 5.01% 检查点在分层 RoPE 的 8K 长文本复评中，PPL 上升 1.64%（区间 +1.55% 至 +1.74%）。教师和学生在 32 个长上下文反事实记录检索中都给出正向差值。[8K 长文本困惑度](long_rope_runtime/README.md) · [8K 反事实检索](long_retrieval/README.md)

从完整模型的 Query、Key 投影和对应 RMSNorm 的增益出发，导出可独立加载的学生。构造使用 0 个文本 token、0 次教师前向和 0 次反向。参数统计来自严格重载后的模型，也和物理权重文件逐项核对。

## 权重中可识别的低增益旋转平面

在 OLMo 3 7B 中，Query 和 Key 都在全投影维度上做 RMSNorm，再进行位置旋转。以增益绝对值小于 10⁻⁶ 为标准，Q 与 K 分别有 24,609 和 24,364 个低增益坐标。按照实际的 RoPE 坐标配对，Q 侧有 11,506 个完整低增益平面，K 侧有 11,505 个，两侧重合 **11,503 / 65,536** 个，占 17.55%。这三套平面掩码在基座、Math-RL、Code-RL 和 IF-RL 的 32 层中逐位置完全一致。Q 与 K 的低增益行范数中位数分别是 0.000396 和 0.011319。同一批低增益坐标仍需分别估算 Q、K 的平方分母贡献。[同源权重审计](family_gain_rope_audit.json) · [分母推导与对抗方向](../weight_statistics/query_denominator.md) · [OLMo 归一化架构](https://allenai.org/blog/olmpool)

官方预训练检查点中，第 50 万步的共同完整平面数为零，第 100 万步已有 10,612 个，之后观测到的平面集合逐次包含此前的集合。独立预训练的 OLMo 3 32B 使用 GQA。其 8,047 个完整低增益 K 平面中，8,045 个在同组五个 Q 头也全部低增益。32B 的证据来自官方增益权重，物理学生和任务评分来自 7B。[预训练轨迹与 32B 复核](rope_plane_stages.md)

只保留原投影的有效行。为了重建被删行对全投影 RMS 分母的贡献，在被删权重行上做低秩分解并附加少量仅用于恢复能量的投影行。把这些投影的平方和开根，放到一个增益为零的坐标中。原来的 RMSNorm 便可以继续计算原维度的分母，辅助坐标乘以零增益后消失。候选也比较了直接忽略被删能量、保留少量原始大行、使用对角能量补偿等设置。已有 RACE 工作通过校准激活选完整旋转平面。本实验的低增益条件与分母补偿完全由教师权重决定。[RACE](https://arxiv.org/abs/2610.28385) · [实现](../../src/drydistill/query_compact.py)

## 物理检查点验证

| 固定检查点 | 减参 | PG-19 测试 PPL | C4 PPL | BoolQ 准确率 |
| --- | ---: | ---: | ---: | ---: |
| 原教师 | — | 16.0493 | 13.5855 | 80.28% |
| 只裁 Q，忽略被删能量 | 1.381% | 16.0511 | 13.5898 | 80.40% |
| 联合裁 Q/K，各层最多 16 个能量投影 | 2.691% | 16.0479 | 13.5848 | 80.18% |

联合候选物理移除 **196,399,104** 个参数。100 篇 PG-19 测试文档的相对 PPL 变化为 −0.0086%（95% 配对区间 −0.0296% 至 +0.0129%）。C4 128 篇为 −0.0051%（−0.0157% 至 +0.0057%）。BoolQ 3,270 题低 0.09 个百分点（−0.37 至 +0.15）。区间针对固定检查点和对应样本，覆盖零代表测量允许小幅正负变化。[PG-19](query_key_pg19_test.csv) · [C4](query_key_c4.csv) · [BoolQ](query_key_boolq.csv) · [联合模型评分前冻结](query_key_freeze.json)

单裁 Q 在 BoolQ 比原教师高 0.12 个百分点（−0.12 至 +0.37）。[PG-19](query_pg19_test.csv) · [C4](query_c4.csv) · [BoolQ](query_boolq.csv) · [评分前冻结](query_frozen.sha256)

开发集上，K 单独减参 1.339%，PPL 16.3793。Q/K 联合版本为 16.3822，原教师为 16.3888。只裁 Q 的六种候选都接近教师，包括将增益阈值放宽到 10⁻³ 并只用一行对角补偿的版本。低阈值下，16 行低秩补偿相对直接裁剪或多保留 16 个大行没有显示稳定的整网收益。[Q 对照](query_pg19_dev.csv) · [Q/K 对照](query_key_pg19_dev.csv)

## 与 FFN 通道压缩合并

将纯权重传播选出的 10,880 宽度 FFN 与 Q/K 压缩合并。所有组合在评分前锁定。两档仍然读取 0 个构造用 token。

| 结构 | 总减参 | PG-19 测试 PPL 相对教师 | C4 PPL 相对教师 |
| --- | ---: | ---: | ---: |
| 仅缩 FFN | 0.690% | +1.75% [+1.62%, +1.88%] | +1.08% [+0.97%, +1.19%] |
| FFN 与 Q/K，10⁻⁶，16 行低秩补偿 | 3.381% | +1.76% [+1.63%, +1.89%] | +1.08% [+0.96%, +1.19%] |
| FFN 与 Q/K，10⁻³，1 行对角补偿 | **3.982%** | **+1.77% [+1.63%, +1.90%]** | **+1.10% [+0.99%, +1.22%]** |

3.982% 档移除 290,607,104 个参数。相对较小的 FFN 裁剪，两份联合版的困惑度几乎相同。PG-19 测试集 100 篇和 C4 128 篇都通过预设的 PPL 上限，配对区间上限小于 +2%。C4 数据此前参与过独立 FFN 预算的比较。[PG-19 测试](combined_pg19_test.csv) · [C4](combined_c4.csv) · [提前锁定权重](combined_frozen.sha256) · [FFN 单独边界](../weight_moments/scaling.md)

3.982% 档的 BoolQ 准确率为 79.91%，相对原教师低 0.37 个百分点（−1.13 至 +0.40）。3.381% 档低 0.28 个百分点（−1.01 至 +0.46）。按下降至多 1 个百分点的标准，两组组合版在该任务的区间都跨过门槛。[BoolQ 及逐题对照](combined_boolq.csv) · [逐题分数](combined_boolq_per_question.csv)

## KV 缓存原型

联合 Q/K 学生中，若 K 的一个完整旋转平面在 RMSNorm 后为零，可从常驻缓存中省去对应坐标。缓存读取时重建标准头形状，再沿用原注意力。1024 个真实前缀 token 的 KV 存储从 **512.0 MiB** 降至 **467.1 MiB**，减少 **8.78%**。H100 上强制 SDPA math 后，预填充及 8 步解码的 logits 逐值一致。默认 SDPA 下预填充逐值一致，8 步解码的首选词都相同，logits 最大绝对差 0.1875。[缓存实现](../../src/drydistill/compact_cache.py) · [Math 诊断](packed_cache_math.json) · [默认诊断](packed_cache_default.json)

后续实现直接从压紧的 Key 做解码。加上投影和 RMS 归一化融合，批量 1 的同检查点 8K 对照中，单步中位耗时从展开 Key 的 34.46 ms 降到 25.82 ms。24 步首选词有 23 步与稠密缓存相同。[直接解码实现与测量](packed_decode.md)

单裁 Q 的 4 篇 × 512 个 token 诊断中，首选词一致率为 98.0%–99.4%。同一 H100 的分批计时中，原教师与学生预填充中位数分别为 71.16 ms 和 85.61 ms。当前接口把保留的坐标散回原形状后调用原注意力，计时只适用于这次分批比较。[诊断及各轮计时](query_diagnostics.json)

## 两个必要的对照

首先隔离加载器误差。旧结构化加载器会把原生 FP32 的 RoPE 频率一并转成 BF16，例如将 0.8146172 变为 0.81640625。所有 Query 变体在旧加载器下的 PG-19 开发 PPL 都比教师高约 0.7%。修复权重与缓冲区类型处理后，绝大部分差距消失。已用同一权重重新评测，并记录结构化加载器指纹。[旧结果](obsolete_rope_query_pg19_dev.csv) · [修复后结果](query_pg19_dev.csv) · [Qwen 和 SmolLM2 历史模型复跑](../width_search/rope_replay/holdout.csv)

Value/Output 的小奇异值给出另一个直接权重对照。把每头的 Value 投影和对应 Output 列块相乘，按同样的参数预算改变其秩。物理减参 1.379% 时，跨头按每层相对算子能量分配，只移除 0.80% 的总算子平方能量。平均宽度相同的逐头均匀裁剪移除 3.39%。真实 PG-19 开发 PPL 分别上升 8.15% 和 10.52%。局部算子的低秩尾部无法解释整模的裁剪代价。[同预算数据](value_output_pg19_dev.csv) · [实现](../../src/drydistill/value_compact.py)

## 复跑

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python -m drydistill.query_compact --source data/models/olmo-base \
  --output artifacts/query_compact/qk_replay --method gain --projections q k --rank 16 --device cuda:3
python scripts/compression_nll.py --device cuda:3 --fused --task wiki_pg19_test --data data/pg19 \
  --output results/query_compact/qk_replay \
  --models teacher=data/models/olmo-base compact=artifacts/query_compact/qk_replay
```

模型和数据准备沿用[项目复跑文档](../../docs/design/v0.0.1_kickoff/reproduce.md)及[冻结数据流程](../compression_reference/README.md)。PG-19、C4、BoolQ 的同一评分命令分别使用对应的任务名和数据目录。

同一裁剪方法用于已经锁定的 Code-RL 与 IF-RL 融合学生时，减参 2.69%，短预算数学和代码综合分为 48.71%。[融合后裁剪的验证](joint/README.md)

同一裁剪方法用于已锁定的 Code-RL 与 IF-RL 融合学生时，减参 2.69%，短预算数学和代码综合分为 48.71%。[融合后裁剪的验证](joint/README.md)

复跑 3.982% 联合版本时，先用 [FFN 复跑流程](../weight_moments/scaling.md)导出宽度 10,880 的均匀学生。使用该学生作为 attention 裁剪命令的 `--source`，将 `--rank 16` 改为 `--gain .001 --rank 1 --rms-repair diagonal`。使用 [compact_cache_diagnostics.py](../../scripts/compact_cache_diagnostics.py) 可比较联合 Q/K 检查点的标准缓冲与打包缓冲，分别指定默认或 math SDPA。
