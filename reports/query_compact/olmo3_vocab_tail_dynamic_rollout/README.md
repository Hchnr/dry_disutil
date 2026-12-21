# OLMo 3 原生 DynamicCache 整段图与首个分歧

直接捕获原生 31 个增量步的 CUDA 图，两份权重都能生成到预定的有效 KV 长度，但严格逐位门槛未过。**首词全部逐位，从首个增量起每个全词表向量均有差异。** 在原始教师的第一层，旋转后的 Q 与追加后的 K/V 逐位相同。整模型捕获时，Transformers 为实际全部可见的历史写入显式布尔掩码，原生 eager 自动省略该掩码。第一层 SDPA 返回值在 C4 相异 **222/4,096** 项，PG-19 相异 **650/4,096** 项。用 eager 相同的 Q/K/V 指针和无掩码参数单独捕获 Flash SDPA，两组各 **4,096/4,096** 项一致。 [原生图结果（公开摘要）](result.public.json) · [首个增量的分层证据](first_step_result.json)

## 真实前缀与最终逐位结果

保留 **6,851,915,776** 参数的词表输入学生和 **7,298,011,136** 参数的原教师，同 SDPA、层别 RoPE、DynamicCache 和完整词表。实际请求与 CUDA 图捕获种子使用同长度、不同真实文本的前缀。每次用真实预填的 K/V 覆盖图种子缓存。两组各冻结 31 个后续原文词元，同时独立比较自由贪心。 [冻结协议（公开摘要）](protocol.public.json)

| 组别 | 实际前缀 / 捕获前缀 | 长度 | 最后有效位置数 |
| --- | --- | ---: | ---: |
| C4 | olmo-tail-c4-validation07-020088 / olmo-tail-c4-validation07-010899 | 128 | 159 |
| PG-19 | pg19-test-38929 / pg19-test-46915 | 384 | 415 |

| 前缀 | 权重 | 强制 / 自由全词表逐位 | 强制 / 自由最终 KV 层逐位 | 强制 / 自由最大绝对 logit 差 | 强制 / 自由 ID 全同 |
| --- | --- | ---: | ---: | ---: | --- |
| C4 | 教师 | 1/32 · 1/32 | 1/32 · 1/32 | 0.1875 · 0.25 | 否 · 是 |
| C4 | 学生 | 1/32 · 1/32 | 1/32 · 0/32 | 0.25 · 28.625 | 是 · 否 |
| PG-19 | 教师 | 1/32 · 1/32 | 1/32 · 1/32 | 0.25 · 0.25 | 是 · 是 |
| PG-19 | 学生 | 1/32 · 1/32 | 1/32 · 1/32 | 0.25 · 0.1875 | 是 · 是 |

C4 学生自由生成分歧后的最大值包含不同词元输入的后续传播。按事前门槛，两组均在开始性能计时前终止。

## 首个增量的直接隔离

在教师第一层，将原生与捕获路径实际交给 SDPA 的张量逐位校验。两组 Q、K、V 的值和步长一致，缓存输入分别为 129 与 385 个已占用位置。原生 eager 的实参为 `attn_mask=None, enable_gqa=True, is_causal=False`。捕获内却收到全历史可见范围上的 `bool[1, 1, 1, 129]` 或 `bool[1, 1, 1, 385]`，同一 SDPA 接口也随之省略 `enable_gqa`。只有一个查询、所有历史位置可见，在这里几何语义等效，GPU 数值路径已经不同。 [单步冻结协议（公开摘要）](first_step_protocol.public.json)

| 前缀 | 第一层 Q/K/V 相异元素数 | 真实增量图 SDPA 相异 | SDPA 最大绝对差 | eager 实参的独立 SDPA 图相异 |
| --- | ---: | ---: | ---: | ---: |
| C4 | 0 / 0 / 0 | 222/4,096 | 0.0009765625 | 0/4,096 |
| PG-19 | 0 / 0 / 0 | 650/4,096 | 0.001953125 | 0/4,096 |

独立 SDPA 复放确认两个长度的 eager 与同实参图都选择 PyTorch Flash Attention 的分拆和合并内核。采用相同无掩码实参的后续两组完整对照均通过逐位验收。 [完整图修复与四臂时延](../olmo3_vocab_tail_mask_exact_rollout/README.md)

## 复跑与指纹

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/bench_olmo_vocab_tail_dynamic_rollout.py freeze
flock /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
import torch
from scripts import bench_olmo_vocab_tail_dynamic_rollout as bench

bench.OUT = Path(mkdtemp(prefix="drydistill-olmo-rollout-")) / "result.json"
bench.run(torch.device("cuda:2"))
print(bench.OUT)
PY
flock /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
import torch
from scripts import profile_olmo_dynamic_rollout_first_step as probe

probe.OUT = Path(mkdtemp(prefix="drydistill-olmo-rollout-first-")) / "result.json"
probe.run(torch.device("cuda:2"))
print(probe.OUT)
PY
```

| 文件 | SHA-256 |
| --- | --- |
| 整段图协议 | `28b0c5f1ca0d2da8c854cecda86ef5641584b2b9708fedc51914ce90fb2cbad6` |
| 整段图结果 | `7ae938dc7570148309a77d75416791aa01354922a722fc49f3aa9d7a2ee9fc57` |
| 单步协议 | `ee5174bb8a9b0efc94036f4a72404a233aa5938e2f88ba535dc790914d9b18af` |
| 单步结果 | `f251434dccbeeefc5468dc83bf5c07f6edd0b29aaec3d5a2c908c259df636829` |
