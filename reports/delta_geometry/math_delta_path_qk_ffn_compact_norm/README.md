# OLMo 3 FFN128 的原生 Q/K 归一化融合

在已封存的 FFN128 权重上，复用 OLMo 2 通过逐位检查的 Q/K 恢复与归一化核。两种学生入口共享同一份 **6,932,262,912** 参数的物理权重，稠密参照为 **7,298,011,136** 参数。模型加载、分层 RoPE、Flash KV、FFN 算术和原生预填保持原路径。运行入口显式传入恢复实例，作用发生在整步增量图的捕获期间。 [原生三臂计时](../math_delta_path_qk_ffn_native_runtime/README.md) · [权重与任务质量](../math_delta_path_qk_ffn_budget/README.md) · [可选实现](../../../src/drydistill/compact_olmo3_decode_norm.py)

每层 Q、K 恢复宽度均为 4,096，实际保留宽度分别跨 970–3,528 和 1,091–3,485，低秩能量由 8 个投影方向与 1 个对角项修复。两路仍各做原 BF16 投影，FP32 计算修复槽并按原位置落到 BF16。第一个 Triton 核直接写回原坐标的平方，PyTorch 沿原归约轴分别计算 RMS 的 FP32 均值和倒平方根，第二个 Triton 核合并两路恢复、缩放、增益写回。每层输出仍采用原 BF16 转换。 [上游逐位验证](../../query_compact/olmo2_decode_norm/README.md) · [冻结协议](protocol.json)

精度验收复用此前固定的 C4 384 词元和 PG-19 768 词元前缀。每个前缀先核验首个增量位置全部 64 个 Q/K 归一化张量，再核验预填及原文 64 个续写位置的全词表 BF16 logits，以及 64 个自由贪心 ID。验收只比较同权重的学生前后两个入口。通过后用相同整步图粒度比较稠密、原生学生、新学生。每条前缀同一段 64 词元原文续写，B1，缓存容量 896，三臂同卡按九轮轮转。原生预填到首个 ID、逐词增量及全请求都计墙钟和 CUDA 事件。 [执行脚本](../../../scripts/bench_fused_qk_ffn_compact_norm.py)

## 精度与时延

两条前缀共 **128/128** 个首步 Q/K 归一化张量逐位一致，**130/130** 个固定位置的全词表 logits 逐位一致，最大绝对差为 **0**，**128/128** 个自由生成词元 ID 相同。每条轨迹的 BF16 logits 全字节哈希也匹配。

新路径相对原生学生，C4 和 PG-19 的完整请求耗时分别变化 **-24.43% [-29.00%, -20.70%]**、**-21.14% [-25.91%, -17.59%]**。相对稠密模型的差从 **+49.72% [+40.05%, +54.72%]**、**+40.93% [+32.37%, +43.89%]** 缩为 **+13.15% [-1.17%, +19.77%]**、**+11.14% [-1.92%, +18.57%]**。

每格为九轮墙钟时间的中位数。方括号为按轮配对重采样 10,000 次的 95% 区间。所有图保留全词表输出供核验。两个模型及三个各自持有 KV 缓存的步进图同时驻留于共享 H100 80GB。两条前缀的墙钟受本次共享负载影响。

| 前缀 | 模型或路径 | 首词 ms | 增量 ms/词 | 完整请求 ms |
|---|---|---:|---:|---:|
| C4 384 | 稠密 | 58.16 | 26.97 | 1788.84 |
| C4 384 | 原生学生 | 121.22 | 40.19 | 2678.34 |
| C4 384 | 新路径 | 116.41 | 29.76 | 2024.04 |
| PG-19 768 | 稠密 | 87.06 | 28.84 | 1947.81 |
| PG-19 768 | 原生学生 | 171.15 | 40.20 | 2745.15 |
| PG-19 768 | 新路径 | 206.79 | 30.94 | 2164.79 |

| 前缀 | 对照 | 增量耗时变化 | 完整请求耗时变化 |
|---|---|---:|---:|
| C4 384 | 新路径相对原生学生 | -25.95% [-30.54%, -22.07%] | -24.43% [-29.00%, -20.70%] |
| C4 384 | 新路径相对稠密 | +10.37% [-5.22%, +19.44%] | +13.15% [-1.17%, +19.77%] |
| PG-19 768 | 新路径相对原生学生 | -23.05% [-28.65%, -19.07%] | -21.14% [-25.91%, -17.59%] |
| PG-19 768 | 新路径相对稠密 | +7.28% [-8.26%, +14.78%] | +11.14% [-1.92%, +18.57%] |

请求配对区间的上界仍高于预先记录的相对稠密 +5% 口径。新路径额外常驻查表和平方权重共 3,145,728 字节（3.00 MiB）。完整计时记录保留 CUDA 事件、分配器数据和原始九轮。三图并存是实验安排，常驻总显存包含两个模型、三个图和三份 KV 缓存。

[逐位审计和原始计时](result.json) · 协议 SHA-256 0d13ef8ea40d7cf137bdbd143f470042a7d29e337f25e21693ed4f7ca85a9aeb · 结果 SHA-256 a8a197ed5bf7c5bd2904050cdebbca67b896cddb726d77071d56f587232d1ae6

## 复跑

沿用已核验模型与前缀，将新结果写入临时目录。

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/bench_fused_qk_ffn_compact_norm.py freeze
.venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
import torch
from scripts import bench_fused_qk_ffn_compact_norm as benchmark
torch.set_num_threads(4)
benchmark.OUT = Path(mkdtemp(prefix='drydistill-olmo3-norm-')) / 'result.json'
benchmark.run(torch.device('cuda:3'))
print(benchmark.OUT)
PY
```
