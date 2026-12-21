# 用最终 logits 恢复 6% 压缩损失的少样本对照

以已完成 Q 增益补偿的 OLMo 3 7B 6% 学生为起点，在每层的 Q、K 投影上只更新保留行。临时使用秩 8 的因子拟合，更新矩阵的 Frobenius 范数不超过每个投影保留行的 1.2%。24 个优化步后，将更新折回既有 BF16 权重再评分。教师给出概率最高的 64 个词元和其余词元的合计概率。拟合使用训练库的三篇 WikiText-2 文章和三个不同主机的 C4 网页，共 12,288 个唯一输入词元。另有 4,096 个词元来自两篇训练库探针文档，独立于优化。实际共用 8 次教师前向、24 次学生反向，学生前向处理 57,344 个输入词元（不含激活重算）。[封存方案](plan.json) · [训练来源](training_provenance.json) · [优化记录](steps.json)

事先要求两篇探针的 KL 各至少降低 3%，并且 NLL 增加不超过 0.0005 nats/词元。下表在折回 BF16 权重后得到，每篇取最后 768 个预测位置。

| 探针 | 折叠前 KL | 折叠后 KL | KL 相对变化 | NLL 变化，nats/词元 |
| --- | ---: | ---: | ---: | ---: |
| WikiText-2 | 0.013940 | 0.012749 | −8.55% | −0.004795 |
| C4 | 0.009638 | 0.009466 | −1.79% | −0.000615 |

C4 的 KL 改善低于晋级线，这一档未导出新的正式候选，也未在项目开发集或固定留出评分。两个独立探针的响应有明显差异。此前通过四个固定留出对照的是只校准 Q 增益的解法，其 PPL 比原 6% 检查点降低 0.089%–0.120%。[真实探针结果](replay.json) · [先前的无反向 Q 增益补偿](../gain_residual_fit/README.md)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/prepare_folded_kl_pool.py
.venv/bin/python scripts/query_folded_kl_repair.py \
  --plan reports/query_compact/folded_kl_repair/plan.json --device cuda:0
```
