# OLMo 3 7B 保留原分词器的单侧词表压缩

在已通过通用和长短文本复评的 **5.098%** 零校准学生上，固定主干与原 **100,278** 个逻辑词元。将原有研究登记的 **21,248** 个词表行按原编号取出。同一个编号集合、同样的 512 秩、同样的两矩阵分解，分别只写入输入嵌入或只写入输出头。这检验固定预算时误差是否随改动位置变化。与 Qwen 的临时因果恢复不同，两臂都实际少存 **74,055,680** 个参数，整模为 **6,851,915,776** 参数，相对完整教师减少 **6.113%**。[原零校准主干](../layered_ffn_holdout.md) · [行集合的原实验](../olmo3_bpe_context_envelope/README.md) · [Qwen 输出侧诊断](../qwen15b_rank512_causal_vocab/README.md)

每臂在被选的原 BF16 词表块上独立求解截断 SVD。将块转为 FP32 后算列 Gram，取能量最大的 512 个方向，以 $EV$ 和 $V^\top$ 为因子，再把两矩阵各自写回 BF16。其余词表行从原模型逐位复制。另一侧权重完整保留，输出恢复全部原逻辑 ID。直接映射阶段不读取校准输入、不运行教师、不做反向，继承原行集合用过的 **4,096** 个训练位置。每份产物另做一次含精确和近似词元的原生加载探针。[冻结设计和来源（公开摘要）](plan.public.json) · [构造与评测入口](../../../scripts/eval_olmo_vocab_tail_sides.py) · [严格物理加载器](../../../src/drydistill/olmo_vocab_tail.py)

两份实体分别经 `load_vocab_tail` 加载后，可以直接调用原生 `generate`。混合精确与低秩词元的探针中，两臂各生成的 8 个 ID 均与同模型逐步调用一致。[原生生成逐词核验](native_generate_audit.json)

使用固定 PG-19、另分片 C4 和 **96** 篇本轮 OLMo 未评分的新 C4 文档，三组按原生 BF16、原分词器与文档配对困惑度评测。新 C4 针对已登记的 1,760 个历史主机和原文散列排除重复，包含 **133,522** 个目标词元。冻结后核对发现两篇也用于同轮独立的 Qwen Fisher 评测，保留预设 OLMo 题组。相对完整教师的三组区间上界都至多 +2% 的实体进入原通用全量。按命中分组只作说明，恢复输出头仍会经全词表概率归一影响没有低秩目标的文档。[数据冻结与晋级规则（公开摘要）](plan.public.json)

首轮导出后，加载探针误将批量维增了一次。修正该形状后重建两臂。原锁保留，新旧锁只变构造脚本指纹。老师与锚点的原有逐篇成绩在确认同一评分路径和相同输入后逐条核对、复用。教师的官方配置、Tokenizer、索引和三个权重分片另做摘要核验。[预检影响记录](preflight_compatibility.json) · [教师实际文件](teacher_source_audit.json)

## 等参语言建模与权重谱

| 文本 | 只压输入相对完整教师 | 只压输出相对完整教师 | 只压输入相对只压输出 |
| --- | ---: | ---: | ---: |
| PG-19，100 篇 | +2.011%［+1.846%, +2.177%］ | +5.423%［+5.002%, +5.846%］ | **−3.236%［−3.583%, −2.892%］** |
| 固定 C4，128 篇 | +1.631%［+1.227%, +2.151%］ | +3.594%［+3.086%, +4.174%］ | **−1.894%［−2.200%, −1.612%］** |
| 新 C4，96 篇 | +1.281%［+1.070%, +1.527%］ | +3.317%［+2.807%, +3.905%］ | **−1.971%［−2.475%, −1.545%］** |

固定秩保留了输入块原平方权重能量的 **37.17%**，输出块保留 **49.23%**。输出块谱更集中，实际语言误差仍更大。只压输入相对 **5.098%** 锚点在新 C4 的 88 篇命中样本上 PPL 增加 **0.235%［0.148%, 0.330%］**，另八篇无命中样本的逐篇 NLL 与锚点逐值相同。只压输出对这两个分组的变化分别为 **+2.442%［1.934%, 3.025%］** 与 **−0.069%［−0.131%, −0.028%］**。零命中分组很小，输出的全词表归一与 BF16 GEMM 形状均可影响这些位置。两臂均未通过三组全部 +2% 的严格门槛。[逐篇与配对结果](language_summary.csv) · [输入权重](input.json) · [输出权重](head.json) · [精确配置和坐标审计](layout_audit.json) · [冻结判定](decision.json)

## 原项目通用验收

在严格文本结果封存后，两份固定实体单独按原项目协议补测。使用同一教师原始逐题记录，以及原有 FP32 fused 交叉熵、BF16、滑窗标准 RoPE、全局 YaRN 和字符归一选项分数。两份均达到原项目 WikiText-2 上界 +5%、三项多选等权下界 −1 个百分点、各项下界 −3 个百分点的门槛。[完整原协议](original_utility/protocol.json) · [验收判定](original_utility/quality_gate_decisions.json)

| 指标 | 只压输入相对完整教师 | 只压输出相对完整教师 |
| --- | ---: | ---: |
| WikiText-2 PPL | **+1.297%［+0.945%, +1.831%］** | +3.683%［+2.998%, +4.395%］ |
| PIQA，1,838 题 | +0.000［−0.544, +0.491］个百分点 | −0.054［−0.653, +0.544］个百分点 |
| ARC-Easy，2,376 题 | +0.800［+0.168, +1.473］个百分点 | +0.000［−0.800, +0.758］个百分点 |
| HellaSwag，10,042 题 | −0.309［−0.578, −0.040］个百分点 | −0.697［−1.006, −0.388］个百分点 |
| 14,256 道三项等权宏准确率 | **+0.164［−0.129, +0.459］个百分点** | −0.250［−0.586, +0.084］个百分点 |

输入压缩档的相对结果在三个文本域一致更好。在原通用三项上，两档都有 HellaSwag 的可辨下降，幅度在预设的单项容差以内。[逐项原分与门槛](original_utility/quality_gate.csv) · [全部逐题预测与 WikiText-2 NLL](original_utility/quality_gate_per_item.csv)

## 输入压缩实体的原生部署

沿用既有单词元共享词表的张量查找，将原实现逐步取得低秩位置的主机同步改为设备端选择。原 BF16 GEMM 和动态缓存均保留。固定 C4 128 词元和 PG-19 384 词元前缀，每个请求计入首词和尾部共 32 个输出。两组共有 **128** 个全词表 BF16 logit 向量与所有输出 ID、最终 KV 逐位相同，覆盖固定续写和排除 EOS 的等长贪心续写。相对完整教师，设备参数少存 **850.86 MiB**。与同权学生原入口相比，10 轮配对的完整请求分别缩短 **1.63%［0.18%, 2.62%］** 与 **1.71%［0.58%, 3.11%］**。相比原生完整教师仍慢 **75.07%** 和 **73.89%**，该比较包含主干的紧凑投影开销。[冻结运行协议（公开摘要）](runtime_input_protocol.public.json) · [逐项数值和时延（公开摘要）](runtime_input.public.json)

另一轮同卡三臂实测在相同输入学生、词表入口及两个固定请求上叠加紧凑 Q/K 运行时。完整请求相对仅优化词表缩短 **38.80%** 和 **39.79%**，相对同轮完整教师仍慢 **6.74%［1.61%, 12.05%］** 和 **5.06%［2.90%, 10.40%］**。两臂的 128 个全词表向量、所有输出 ID 和有效 KV 再次逐位一致。[同权 Q/K 对照及运行命令](../olmo3_vocab_tail_qk_transfer/README.md)

## 复现

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.eval_olmo_vocab_tail_sides freeze
for role in input head; do
  .venv/bin/python -m scripts.eval_olmo_vocab_tail_sides build --role "$role" --device cuda:4
done
for role in teacher anchor input head; do
  .venv/bin/python -m scripts.eval_olmo_vocab_tail_sides run --role "$role" --device cuda:4
done
.venv/bin/python -m scripts.eval_olmo_vocab_tail_sides report
.venv/bin/python -m scripts.score_olmo_vocab_tail_original freeze
for role in input head; do
  .venv/bin/python -m scripts.score_olmo_vocab_tail_original run --role "$role" --device cuda:4
done
.venv/bin/python -m scripts.score_olmo_vocab_tail_original report
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/bench_olmo_vocab_tail_sides.py --role input --device cuda:2
```
