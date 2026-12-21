# SmolLM2-360M 的跨 BPE 图等参选词对照

在 SmolLM2-360M 上，加入 2,048 个训练词元的真实预测分布后，同参静态档的每字节损失（BPB）在两套英文留出分别降低 **0.686%** 和 **0.203%**，配对 95% 区间均低于零。两档均从 361,821,120 减至 **353,956,800** 个物理参数，减参 **2.173538%**。条件档相对完整教师仍分别高 **5.184%** 和 **3.952%**，两套留出的区间下限均超过 +2%。[完整配对结果](summary.csv)

## 预先固定的比较

- SmolLM2 使用 32 层原生 Llama 主干、960 隐藏宽度、15 个查询头和 5 个 KV 头。它的原 BPE 图含 49,152 个编号和 48,900 条合并规则，无后处理器，图指纹与此前两代 OLMo 不同。此前的 OLMo 2 对照已更换主干，两代 OLMo 仍共享 BPE 图。[此前 OLMo 2 对照](../olmo2_context_vocab_transfer/README.md)
- 两档保留原图及其合并顺序，在首合并排名不早于 22,005 的范围各隐藏 8,192 个 ASCII 图编号。共同保护原图已有的 235 个单字节编号、904 个非 ASCII 或未映射编号、17 个控制编号及所有未合并的原子编号，去重后共 1,043 个保护编号。此原图少 21 个独立的字节字母表符号，导出沿用原覆盖范围。所有评测原文均通过精确编码、解码往返检查。[冻结规则和校准样本](plan.json) · [物理参数及图审核](physical_audit.json)
- 两档用相同的最短拆分参照、同一套首片 KL 与后续片段熵，以及同一解析质量上限。权重矩从原始嵌入出发，穿过原生 pre-RMS GQA、SwiGLU 和最终 RMS，再计算共享输出头的解析分布。权重质量限制将 26,324 个合规候选缩至 9,428 个。静态档按解析代价排序。条件档取解析代价与真实训练位置代价的几何平均。两档共同隐藏 7,747 个编号，各自另有 445 个。
- 条件档只读取 WikiText-2 官方训练集固定的前四篇文章，每篇使用 512 个原生词元。四篇合做一次 BF16 主干前向、八次分块输出头运算，无反向或权重更新。解析权重矩与条件前向及输出头分别用时 0.411 秒和 0.397 秒。包含加载、写盘及重新加载检查的单次构造总计 6.083 秒。[冻结的排序与构造时间](construction.json)

实体共享词表由 $49{,}152\times960$ 缩到 $40{,}960\times960$。每行移除的 960 个参数只计一次。两档磁盘各存一份嵌入矩阵，重新加载和评分时输入输出引用同一权重张量及存储地址。每个保留行和全部 289 个非词表张量与原教师逐位相同，原图也逐字节一致。[实体审核和工件指纹](physical_audit.json)

## 固定原文上的结果

使用 WikiText-2 官方测试集 60 篇与独立 C4 主机 512 篇。每篇取同样的前 4,096 个原始 UTF-8 字节，移除尾端不完整的字符。三档以原生 Llama 默认 RoPE、BF16 和 SDPA 评分，用原文 UTF-8 指纹核对逐篇配对。以每个语料的总对数损失除以其总字节数计算 BPB，并按文档做 10,000 次配对自助重采样。[已封存的模型、输入和评测实现](evaluation.json) · [逐篇结果](per_document.csv)

| 留出 | 静态相对教师 | 条件相对教师 | 条件相对静态 |
| --- | ---: | ---: | ---: |
| WikiText-2 测试，60 篇 | +5.911% [5.274%, 6.573%] | +5.184% [4.597%, 5.820%] | −0.686% [−0.898%, −0.476%] |
| C4 新主机，512 篇 | +4.163% [3.994%, 4.334%] | +3.952% [3.789%, 4.116%] | −0.203% [−0.251%, −0.156%] |

| 留出 | 原 BPE 词元数 | 静态档词元数 | 条件档词元数 | 两档实际切分不同的文档 |
| --- | ---: | ---: | ---: | ---: |
| WikiText-2 测试 | 56,890 | 58,381 | 58,197 | 56 / 60 |
| C4 新主机 | 469,740 | 478,358 | 477,911 | 347 / 512 |

条件档恢复的 445 个编号在两套留出的原始切分中分别出现 211 和 686 次。其新隐藏的 445 个编号出现 27 和 242 次。相应地，两套语料分别少产生 184 和 447 个词元。这些计数都在候选封存后计算。汇总 CSV 的 `changed_tokenization` 始终记录各档相对原图的变化，两个学生之间的直接切分差异见下列复核。[切分复核](tokenization_diagnostic.json)

两个删除掩码在权重矩下的概率总量代理约为 $1.54\times10^{-97}$ 和 $1.66\times10^{-97}$，在实际 2,048 个训练位置上的教师预测概率总量分别是 **2.856%** 和 **1.849%**。解析概率的量级在此模型上严重失准。加入真实上下文降低了删去高暴露编号的风险，并在两个同参英文对照上复现了收益。该结果覆盖一种不同的原生图、共享词表及 Llama 主干，仍缺少这一预算下的保质证据，也未测多语言与部署时延。[预测概率审核](physical_audit.json)

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
report=reports/query_compact/smollm2_context_vocab_transfer
.venv/bin/python scripts/smollm2_context_vocab_transfer.py export --plan "$report/plan.json" --device cuda:2
.venv/bin/python scripts/smollm2_context_vocab_transfer.py seal --plan "$report/plan.json"
for arm in teacher static context; do
  .venv/bin/python scripts/smollm2_context_vocab_transfer.py score --plan "$report/evaluation.json" --arm "$arm" --device cuda:2
done
.venv/bin/python scripts/smollm2_context_vocab_transfer.py summarize --plan "$report/evaluation.json"
```
