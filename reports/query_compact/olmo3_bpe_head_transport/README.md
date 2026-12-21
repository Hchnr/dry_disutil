# 7.397% 实体的等参输出头补偿

从已通过独立复评的 6.937% 实体再删 **4,096 个 ASCII 词元**。沿用原排序，保留原先删掉的 17,152 个词元，在输入嵌入和输出头额外各去除 4,096 行，合计再减 **33,554,432** 参数。两个新实体均为 **6,758,199,296** 参数，保持同一主干、分词图、可见词表和输入嵌入。直接切片作为等参对照，补偿档只更新输出头。[原 6.937% 实体](../olmo3_bpe_visibility/context_rebalanced/README.md) · [冻结规则](plan.json)

## 用真实上下文估计首片段的概率变化

在最终可见词表中拆解被删词元，将其概率分配给首个保留片段。若某片段原概率为 $p$，归入它的被删概率合计为 $c$，需要的 logit 补偿为 $\log(1+c/p)$。从四篇额外 WikiText-2 训练文档取 2,048 个位置，用降到 32 维的原生末端隐藏态加权求解线性输出行。权重按分布局部 KL 曲率取值，逐行更新范数至多是原行的 3%。每个可更新片段的被删概率质量须在至少两个文档达到固定下限。拟合不读取正确下一个词元，不做反向传播。沿用排名时另外使用的 2,048 个词元，实际构造共使用 **4,096** 个词元。两篇未拟合的训练文档提供 1,024 个额外检查位置。[构造脚本](../../../scripts/olmo_bpe_head_transport.py) · [实体和语料收据](construction.json)

BF16 写回后，只改变 **249 个输出行**中的 **806,186 个坐标**，其余 354 张权重保持逐值一致。拟合位置上，首片段目标分布对学生的 KL 从 **0.030623 降至 0.029637 nats/位置**。在未拟合的两个文档上，KL 从 **0.010677 增至 0.010915**。该目标只衡量首片段边际，后续片段仍由整模生成。[拟合与探针](construction.json)

## 固定原文实测

| 开发语料 | 直删相对完整教师［配对 95% 区间］ | 补偿相对完整教师［配对 95% 区间］ | 补偿相对直删 |
| --- | ---: | ---: | ---: |
| PG-19，50 篇 | +1.831%［+1.598%, +2.060%］ | +1.835%［+1.603%, +2.061%］ | +0.00405%［−0.00638%, +0.01296%］ |
| C4，128 篇 | +1.481%［+1.298%, +1.685%］ | +1.484%［+1.300%, +1.686%］ | +0.00266%［−0.00037%, +0.00561%］ |

两对等参变化的区间均覆盖零。相对原 6.937% 档，直接删除在 PG-19 和 C4 各增加 **0.672%、0.479%** 的每字节损失。两份新实体的 PG-19 教师相对上界都超过 +2%，本次不开放独立留出。这次拟合改善了训练位置的首片段概率，新增删词的实际原文损失未收回。[逐篇分数](development/per_document.csv) · [冻结判定](development/decision.json)

## 复现

```bash
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/olmo_bpe_head_transport.py --plan reports/query_compact/olmo3_bpe_head_transport/plan.json --device cuda:5
.venv/bin/python scripts/score_olmo_bpe_head_transport.py seal
.venv/bin/python scripts/score_olmo_bpe_head_transport.py run --arm direct --device cuda:5
.venv/bin/python scripts/score_olmo_bpe_head_transport.py run --arm folded --device cuda:5
.venv/bin/python scripts/score_olmo_bpe_head_transport.py report
```
