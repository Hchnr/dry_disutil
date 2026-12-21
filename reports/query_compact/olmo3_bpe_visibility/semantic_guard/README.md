# 固定 6.937% 减参时，保护短 ASCII 词元和词族代表

在相同的 5.098% 主干和 **6,791,753,728** 个参数下，加入短 ASCII 保护、词族保护和拆分代价后，PG-19 开发 BPB 相对原 45k ASCII 档增加 **0.277% [0.137%, 0.420%]**，C4 增加 **0.154% [0.073%, 0.237%]**。PG-19 相对完整教师的上界达到 **+2.227%**，开发未过门槛。冻结流程停在开发阶段，英语留出、OPUS-100 和长窗均未打开。[方案冻结](plan.json) · [开发判定](development/decision.json) · [逐篇分数](development/per_document.csv)

## 零文本选择

45k ASCII 档保住了 OPUS-100 五个非英语的 BPB，英语 PG-19 留出上界仍为 +2.131%。将候选范围扩大至 25k 后，输出质量代理减少 19.07%，PG-19 开发上界为 +2.038%。新对照固定原 45k 范围、原合并图和 16,384 个删除行，直接检验词法覆盖和拆分代价是否能改善相同原文上的损失。六语 Global-MMLU 曾验证 ASCII 保护重分配模型的宏准确率恢复。该结果来自另一份主干和词表的组合，作为保留非 ASCII 字节约束的背景。[ASCII 对照](../ascii_language_repair.md) · [六语同题验证](../../olmo3_global_mmlu/README.md)

1. 通过原 ByteLevel 字母表解码词元表面。保留所有控制词元及含非 ASCII 或无法映射字节的词元。同样保留去掉至多一个首空格后不超过三个字节的 ASCII 词元。
2. 对只含 ASCII 字母及可选首空格的表面，按去掉该空格后的不区分大小写拼写分组。有多个变体的组保留首次合并排名最早的成员，排名相同取原 ID 较小者。这个定义是可复核的词法分组。
3. 对其余候选，用主干锚的权重矩得到词元质量代理 $p_i$。在冻结的 45k 可见词表中先恢复刚才规定保留的词元，再对每个待删候选确定原合并图的最短可见拆分 $D_i$，等长沿用原规则顺序。按 $p_i\log(1 + p_i / \prod_{j\in D_i} p_j)$ 由低到高选足预算，相同代价取原 ID 较小者。乘积把拆分视为近似独立的路径，代价按解析权重质量加权。

Pruned BPE 用语料中的末端曝光和继续训练分配词表容量，LiteToken 研究低频中间词元。这里沿用保留词法图的做法，实际删行由词法规则、固定拆分和权重矩共同决定。最短切分本身与下游效果之间的差异也有独立研究记录。[Pruned BPE](https://arxiv.org/abs/2608.00837) · [LiteToken](https://arxiv.org/abs/2602.04706) · [Tokenization Is More Than Compression](https://aclanthology.org/2024.emnlp-main.40/)

相对 45k 档保留了相同的 13,645 个删除项，互换 **2,739** 项。其中 2,488 个恢复项受硬规则约束，短词元和词族代表各有 2,129 和 438 项，两组有交集。剩余 251 个恢复项来自重新排序。被删词元的质量加权拆分长度从 2.0307 降到 2.0128，被删质量代理从 **0.13160% 升到 0.17577%**，在各自最终掩码上计算的分裂代价代理从 **0.01263 升到 0.01516 nats/原词元**。

完整保留 5,034 个非 ASCII 或未映射词元、18,818 个短 ASCII 词元和 13,328 个重复拼写组的代表。两档的 353 个主干张量与原锚逐位相同，新档两个词表矩阵各 83,894 行与原锚对应行逐位相同。构造使用零校准词元、零模型前后向，解析权重矩约 0.51 秒，构造主体约 27.55 秒。[逐位和掩码差集审核](construction_audit.json)

## 相同原文的实际差异

分数为 BPB 相对变化，括号内是按文档配对的 95% 区间。评分前锁定同一原始 UTF-8 前缀、BF16、分层 RoPE 及既有 +2% 配对上界规则。45k、25k 均使用同一主干和整模预算。[完整配对表](development/summary.csv)

| 开发语料 | 相对完整教师 | 相对 5.098% 主干锚 | 相对 45k ASCII | 相对 25k ASCII |
| --- | ---: | ---: | ---: | ---: |
| PG-19，50 篇 | +1.975% [1.711%, 2.227%] | +1.204% [1.011%, 1.397%] | +0.277% [0.137%, 0.420%] | +0.184% [0.004%, 0.357%] |
| C4，128 篇 | +1.520% [1.348%, 1.705%] | +0.834% [0.697%, 0.986%] | +0.154% [0.073%, 0.237%] | +0.117% [0.005%, 0.234%] |

在同一开发文本的原 BPE 最终切分上，被新隐藏的词元在 PG-19 出现 **96** 次，恢复的词元出现 **41** 次。C4 上相应次数为 **148** 和 **80**。类型预算相同，但被互换的两组在实际原文上的曝光不同。新隐藏项的拆分增加的词元数超过恢复项节省的数量，净增 **53** 和 **69** 个词元。

按解码前可见词元序列分组，PG-19 的 44 篇变化文本和 C4 的 77 篇变化文本相对 45k 档的 NLL 分别增加 **0.309%** 和 **0.254%**。序列一致的 6 篇和 51 篇分别变化 **+0.020%** 和 **−0.009%**。这是开发集上的事后分组，差异主要集中在实际切分变化的文本中。短词元、拼写族代表或静态拆分长度能约束删减形态，这次配对里它们没有补足被替换词元的真实曝光差异。[开发切分复核](development_tokenization_diagnostic.json)

## 复现

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
plan=reports/query_compact/olmo3_bpe_visibility/semantic_guard/plan.json
dev=reports/query_compact/olmo3_bpe_visibility/semantic_guard/development/plan.json
.venv/bin/python scripts/prepare_olmo_bpe_semantic_guard.py --plan "$plan" --device cuda:2
.venv/bin/python scripts/seal_olmo_bpe_semantic_guard.py --plan "$plan" --stage development
.venv/bin/python scripts/score_olmo_ascii_bpe.py --plan "$dev" --arm ascii --device cuda:2
.venv/bin/python scripts/score_olmo_ascii_bpe.py --plan "$dev"
```
