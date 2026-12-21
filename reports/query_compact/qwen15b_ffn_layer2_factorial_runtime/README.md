# Qwen2.5-1.5B 保留 BF16 取整的词表与解码图

使用已验收的 37 对 FFN 换槽实体。它从完整教师的 1,543,714,304 参数减到 **1,519,797,248（−1.549319%）**。本实验维持同一权重、同一逻辑词表和原生 Qwen2 SDPA，不对模型做新训练或压缩。另建立同一 FFN 主干的精确共享词表控制，仅把输入输出恢复成原模型逐位相同的词表原型。[冻结质量实体](../qwen15b_ffn_layer2_factorial/README.md) · [运行时协议](protocol.json)

五臂在同卡比较完整教师、同主干精确词表、原双因子词表、捕获词表头和整段解码图。单 ID 输入在设备端同时计算两路候选后选值，避开原路径用于决定动态输出形状的 `nonzero`。输出保持原先三个 BF16 矩阵乘法和秩向量的 BF16 取整，Triton 只合并两份物理输出到 151,936 个逻辑 ID 的索引。捕获的缓冲结果会复制为独立输出。多 ID 的预填输入回落已有词表实现，预填仍通过最后一个位置的同一词表头读取 logits。

整段解码图在原 Qwen DynamicCache 上捕获 31 次增量前向，每步看到的历史长度和存储步长仍与原实现一致。每次请求先做原生预填，把真实 KV 写进图所用的前缀缓存，设备端继续写入剩余词元。实验不处理不定长批处理或在线流式逐词回传。首词时延含单独的主机回收，余下词元一起回收。图建立耗时和常驻内存另计。[运行时实现](../../../src/drydistill/qwen_vocab_subspace_runtime.py)

从英语与俄语的真实 OPUS 文档取 64 及 320 词元前缀，统一 batch 1，固定相同正文后续词元检查全部 BF16 logits，并独立核对自由贪心预测和最终每层 KV。另用原分词器词表登记的压缩 ID 检查低秩输入分支。每格 12 次同卡交错计时，报告配对文档内重复的自助区间。

## 首次整段图没有达到逐位要求

固定英语 64 词元的强制续写及自由贪心复核中，词表图的 64 个全词表向量和两条最终 28 层 KV 都逐位一致。整段 DynamicCache 图只有首词逐位相同，之后的 31 步 BF16 logits 有差异。固定原文续写和自由贪心的最大 logit 差分别为 0.30078 和 0.34375，首组贪心 ID 相同。依原冻结门槛结束该路径，没有据此报告整段图的时延收益。[原始 BF16 精度与图空间记录（公开摘要）](results.public.json)

单步图在英语 64 和俄语 320 的真实前缀上复现差异。输入嵌入、RoPE 的余弦和正弦、第一层归一化和应用 RoPE 前的 Q/K/V 投影均逐位相同，第一层最终 K/V 也一致。首个观测到的差异位于第一层注意力输出投影的输入，最大绝对差分别为 0.00390625 和 0.00048828，传播至最终 logits 后分别为 0.14844 和 0.18750。探针将差异定位在注意力分支的前半部，未进一步区分 RoPE 查询运算和 SDPA 的具体归约。[单步分层诊断](decode_stage_audit/results.json)

独立词表诊断覆盖普通原型和八个低秩 ID，单词元输入全部逐位。首次逐段测量显示，原普通输入路径的 16 次串行执行平均 CUDA 事件跨度为 2.63 ms/次，固定形状后约 0.12 ms/次。低秩输入从 2.80 ms/次变为 0.04 ms/次。事件跨度包含两次发射之间的等待。原双因子输出头完整约 0.49 ms/次，其中单独的秩矩阵与系数矩阵合计约 0.03 ms/次，Cat 和逻辑索引约 0.014 ms/次。各阶段来自独立微基准，耗时不能逐项相加。根据同一个真实模型的这些结果，另行冻结 eager 词表融合和词表图的同卡对照。[后续精确词表协议](exact_vocabulary/protocol.json)

## 四格精确词表对照

eager 融合和 last-head CUDA Graph 在英语与俄语的各两种长度上均通过精度检查。每条路径的固定原文输入 **128/128** 个和自由贪心 **128/128** 个全词表 BF16 logits 逐位一致。两种输入模式的最终缓存各覆盖 112 个层实例，K/V 全部逐位相同。英语两种长度的原文请求各含一个命中低秩输入行的 ID。

| 文本与前缀 | eager 融合相对原生子空间整请求 | eager 融合相对同主干精确词表 | 词表图相对同主干精确词表 |
| --- | ---: | ---: | ---: |
| 英语 64 | −5.47% [−5.91%, −4.00%] | +1.27% [+0.94%, +1.73%] | +0.59% [−0.19%, +1.31%] |
| 英语 320 | −4.85% [−5.28%, −4.54%] | +1.13% [+0.33%, +1.79%] | +0.53% [+0.07%, +1.32%] |
| 俄语 64 | −5.34% [−5.93%, −4.55%] | +1.27% [+1.19%, +1.41%] | +0.48% [+0.34%, +0.94%] |
| 俄语 320 | −4.82% [−5.47%, −4.58%] | +0.76% [+0.37%, +1.18%] | +0.48% [−0.18%, +0.87%] |

eager 融合和词表图相对完整教师的整请求点估计分别慢 **1.30%–1.77%** 和 **0.59%–1.02%**。四格的最大区间上界分别为 +2.31% 和 +1.96%，都在预先设定的 +5% 可比范围内。eager 融合的首词点估计仍比完整教师慢 2.47%–9.76%，词表图慢 3.78%–7.58%。此处整请求是回收首词后再批量回收 31 个 ID，计时与逐步流式回收分开理解。[精确配对、设备状态和原始记录（公开摘要）](exact_vocabulary/results.public.json)

eager 路径新增的模型权重和持久设备张量为 **0 B**。按实际设备参数与缓冲区指针去重，它比同主干精确词表少 **23.625 MiB**，比完整教师少 **44.46 MiB**。last-head 图需额外持有 **32.29 MiB** 已分配显存，额外预留池 **36.00 MiB**，一次创建约 **945 ms**。对比 eager 融合，词表图只再快约 0.29%–0.64%，其中一个区间跨零。在这次存储优先的结果中，eager 融合保留了同主干的实存节约。

## 复跑

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
trial=/tmp/dry_disutil_20261218/qwen15b_ffn37_runtime
mkdir -p "$trial/cuda_cache" "$trial/triton_cache"
export CUDA_CACHE_PATH="$trial/cuda_cache" TRITON_CACHE_DIR="$trial/triton_cache"
.venv/bin/python scripts/bench_qwen15b_compiled_subspace.py freeze
.venv/bin/python -u scripts/bench_qwen15b_compiled_subspace.py run
.venv/bin/python scripts/bench_qwen15b_exact_vocabulary_runtime.py freeze
.venv/bin/python -u scripts/bench_qwen15b_exact_vocabulary_runtime.py run
.venv/bin/python -c 'import runpy, torch; torch.cuda.set_device("cuda:7"); runpy.run_path("scripts/audit_qwen15b_decode_graph_stage.py", run_name="__main__")'
```
