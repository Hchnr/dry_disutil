# OLMo 6.113% 输入词表的首层注意力度量

固定原 **100,278** 个词元 ID、**21,248** 个低秩输入行、512 秩、词表输出及全部主干权重。两份实体都以 **6,851,915,776** 个参数独立加载。对照为已经通过原 WikiText-2 和通用题门槛的普通欧氏分解；本轮只改输入尾部的两个因子。行集合继承原实验的 4,096 个校准位置，本次拟合仅用权重，零新增输入词元、零教师前向、零反向。[原等参输入实体](../olmo3_vocab_tail_sides/README.md) · [构造与评分脚本](../../../scripts/eval_olmo_vocab_tail_attention_metric.py) · [冻结方案（公开摘要）](plan.public.json)

以第一个注意力块构造输入度量。Q、K 各用实际保留的投影行乘相应 RMS 增益，计算各自的列 Gram。值侧分别计算每头的 V/O 复合映射，并乘注意力输出 RMS 增益，再求各头 Gram 之和。四项单位迹归一后的权重为残差恒等 **0.50**、Q **0.125**、K **0.125**、值到输出 **0.25**。保留独立的值头响应而忽略上下文决定的注意力系数，RMS 增益按固定权重使用。该度量近似首层响应，并未模拟实际注意力或整模。

令 $E$ 为原输入词表的所选行，$G=LL^\top$ 为该度量，直接对 $EL$ 截断到 512 秩，再右乘 $L^{-1}$ 得到两个可落盘 BF16 因子。下面的数值按实际 BF16 重构计算，分母为真实选中行在该度量映射下的平方能量。真实落盘除两个因子外，其余张量全部逐值核验。[实际权重与两种重构指标](metric.json)

| 度量相对平方误差 | 原欧氏分解 | 首层注意力度量 |
| --- | ---: | ---: |
| 原嵌入空间 | 62.83% | 67.73% |
| 组合加权指标 | 18.11% | 13.71% |
| 保留 Q 行的投影 | 9.91% | 3.66% |
| 保留 K 行的投影 | 5.91% | 2.23% |
| 分头 V/O 响应 | 13.64% | 4.65% |

固定 PG-19 和 C4 原参考组沿用同协议教师与欧氏学生的逐篇成绩。另用 **96** 篇独立 C4、合计 **131,776** 个目标词元重测教师、欧氏和新实体，按已登记的 **2,075** 个旧主机和正文去重。严格门槛要求三组相对教师的上界都在 +2% 内，同时新 C4 相对同预算欧氏学生的配对上界低于零。[冻结语料与门槛（公开摘要）](plan.public.json)

## 整模配对结果

| 文本 | 相对同参欧氏学生 PPL | 相对完整教师 PPL |
| --- | ---: | ---: |
| 固定 PG-19，100 篇 | **−0.119%［−0.176%, −0.065%］** | +1.889%［+1.739%, +2.042%］ |
| 固定 C4，128 篇 | **−0.045%［−0.082%, −0.011%］** | +1.585%［+1.191%, +2.093%］ |
| 新 C4，96 篇 | −0.001%［−0.039%, +0.038%］ | +1.393%［+1.078%, +1.883%］ |

相同新 C4 样本上，原欧氏实体相对教师为 **+1.395%［+1.088%, +1.882%］**。两个固定参考组的收益没有在该新组复现。严格判定未过，固定 PG-19 和 C4 的教师相对上界略超过 +2%。冻结原权重另测原通用门槛，两个标准分开报告。[严格分数](summary.csv) · [逐篇记录](paired.csv) · [严格门槛](decision.json)

新 C4 与本 OLMo 以前的所有纳入名单同主机和原文去重。与同期独立的 Qwen 共享词表测试有两篇跨模型交集，两套构造均在评分前冻结。

## 原通用验收和六语留出

冻结实体通过原项目通用门槛。60 篇 WikiText-2 的 PPL 相对完整教师增加 **1.246%［0.941%, 1.671%］**。14,256 道通用题的三项等权准确率变化 **+0.206 个百分点［−0.079, +0.503］**，三项分别为 PIQA **+0.054**、ARC-Easy **+0.842**、HellaSwag **−0.279** 个百分点。对原同参欧氏实体逐项校验同题标签和教师原始记录后，WikiText-2 PPL 变化 **−0.050%［−0.167%, +0.017%］**，通用题等权 **+0.042 个百分点［−0.003, +0.098］**。这两项直接配对的区间都含零。[原门槛逐项与成绩](original_utility/quality_gate.csv) · [归档欧氏学生的同题配对](original_utility/paired_euclidean.json)

同一份权重在六种语言、各 128 篇 Wiki-40B 上与完整教师及同参欧氏模型逐篇保持同词元与同字节。相对教师的每字节损失区间上界全部低于 +2%，最高是日语 **+1.825%**。六语的 BPB 和 PPL 相对欧氏模型的配对区间均含零。日语相对教师的每词元 PPL 为 **+3.372%［+2.884%, +3.936%］**，两种归一口径分别列示。[六语汇总](multilingual/summary.csv) · [逐篇损失](multilingual/paired.csv)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.eval_olmo_vocab_tail_attention_metric freeze
.venv/bin/python -m scripts.eval_olmo_vocab_tail_attention_metric build --device cuda:4
for role in metric old teacher; do
  .venv/bin/python -m scripts.eval_olmo_vocab_tail_attention_metric run --role "$role" --device cuda:4
done
.venv/bin/python -m scripts.eval_olmo_vocab_tail_attention_metric report
.venv/bin/python -m scripts.score_olmo_vocab_tail_attention_original freeze
.venv/bin/python -m scripts.score_olmo_vocab_tail_attention_original run --device cuda:4
.venv/bin/python -m scripts.score_olmo_vocab_tail_attention_original report
.venv/bin/python -m scripts.score_olmo_vocab_tail_attention_multilingual freeze
.venv/bin/python -m scripts.score_olmo_vocab_tail_attention_multilingual run --device cuda:4
.venv/bin/python -m scripts.score_olmo_vocab_tail_attention_multilingual report
```
