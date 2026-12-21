# FFN128 在同参数量下的物理 K 对齐

FFN128 的 64 张紧凑 Q/K 主矩阵总宽 **185,074**，模 16 余 2。固定全部 FFN 和 RMS 修复秩时，所有 Q/K 同时物理对齐到 16 无法保持原预算。本轮只约束上轮实测更慢的 K，把每层 K 主矩阵取到最近的 16 倍数，等距时向上，并在同层 Q 做反向等量交换。总参数仍目标 **6,932,262,912**，相对稠密融合减参 **5.0116%**。上轮零补行换快核同时改变了 BF16 输出，本轮按新实体直接评估。 [上轮派发与精度](../math_delta_path_qk_ffn_k_alignment/README.md) · [冻结协议](protocol.json)

对齐时先移动 RoPE 的两轴对。奇数差额只完成已有半平面，选择依赖稠密权重的行平方范数、RMS 增益、另一侧保留的平面能量，以及原逐头 V/O 度量。保留原有八个低秩修复方向，根据实际移动的稠密行平方调整对角残差，重新写回 BF16。构造使用零输入词元、零模型前向、零反向。所有 FFN 张量沿用原实体，整套物理权重重新读回检查。 [构造与评估脚本](../../../scripts/align_fused_ffn128_k_physical.py)

质量用固定 64 数学和 24 可执行程序作配对诊断，沿用原 BF16、分层 RoPE、缓存、提示、生成预算与评分。速度在共享 H100 上比较两份等参物理权重，同用已验收的预填 RMS 写回及短秩解码，批量 1、缓存 896，以 C4 704 与 PG-19 816 真实词元分别接原文 64 词元。计时前检查新实体的优化与原生入口是否逐位一致。跨掩码的改变以任务和时延计量。

## 实体核验

32 层 K 的实际 GEMM 主宽都为 16 的倍数。Q、K 的全网主宽分别从 **92,867、92,207** 变为 **92,818、92,256**，两侧和与每层和完全一致。共恢复、删除各 **141** 个坐标，单轴保留的 RoPE 对从 **5,334** 变为 **5,304**。全网逐头代理量变化 **−0.000767%**。更新时 79 个对角坐标截零，截去负余量的绝对和为 0.04797，换入对角的平方能量和为 8,739.84。

**355** 张 BF16 权重读回逐位一致，其中 **235** 张直接沿用原 FFN128。权重单文件位于 `/tmp/dry_disutil_20261218/math_delta_path/math_delta_path_qk_ffn_budget/ffn128-k-physical16`，SHA-256 为 `d3d74286666d1ae2204a6e5111262842adf2027d2ca631ea29b967e5fc2ebc48`。上下文和词元元数据沿用已核验原文件。 [实体回执](deployment.json)

## 同题生成质量

| 模型 | 数学数字正确 / 64 | 数学完成正确 / 64 | 程序实际执行通过 / 24 |
|---|---:|---:|---:|
| 原 FFN128 | 56 | 52 | 5 |
| K 物理对齐 | 51 | 47 | 5 |

数学数字与完成正确都少 **5** 道，配对差同为 **−7.81 个百分点**，95% 区间分别为 **［−17.19, +1.56］** 和 **［−15.63, 0.00］**。程序共有 4 道相同通过题，新增 `mbpp-test-319`，丢失 `mbpp-test-127`。以原数字与程序执行等权，总分配对差 **−3.91 个百分点［−11.46, +3.39］**。权重代理几乎持平，但本组生成诊断未保持原数学成绩。该实验同时改变真实保留坐标、对角补偿与 GEMM 逻辑形状，无法区分三者对生成差异的作用。 [逐题生成、预检和区间（公开摘要）](quality.public.json)

## 同卡部署时延

新物理检查点的优化入口与它自己的原生入口在两条请求的 130 个全词表 BF16 输出和 128 个自由生成词元上逐位一致。

相对原 FFN128，首词在 C4 和 PG-19 上分别变化 **-2.63% [-13.23%, +33.62%]**、**-8.06% [-31.35%, +4.39%]**。完整请求分别变化 **-2.06% [-7.33%, +2.57%]**、**+1.11% [-9.42%, +12.40%]**。两个条件的完整请求区间都跨零，实测未确认稳定提速。

以下取固定 12 轮墙钟或 CUDA 事件的中位数，按轮配对重采样 10,000 次。两份模型同卡常驻，使用同类整步解码图。CUDA 事件仍可能包含主机逐词提交的间隔。设备是共享 H100，结论覆盖两条真实前缀、B1 和本次负载。

| 前缀 | 模型 | 首词墙钟 ms | 增量墙钟 ms/词 | 整请求墙钟 ms | CUDA 整请求 ms |
|---|---|---:|---:|---:|---:|
| C4 704 | 原 FFN128 | 98.22 | 28.10 | 1880.00 | 1879.96 |
| C4 704 | 物理 K 对齐 | 95.64 | 27.53 | 1841.22 | 1841.18 |
| PG-19 816 | 原 FFN128 | 116.57 | 27.22 | 1835.13 | 1835.10 |
| PG-19 816 | 物理 K 对齐 | 107.17 | 27.34 | 1855.42 | 1855.37 |

| 前缀 | 首词变化 | 增量变化 | 请求变化 | CUDA 请求变化 |
|---|---:|---:|---:|---:|
| C4 704 | -2.63% [-13.23%, +33.62%] | -2.02% [-7.02%, +2.66%] | -2.06% [-7.33%, +2.57%] | -2.06% [-7.33%, +2.57%] |
| PG-19 816 | -8.06% [-31.35%, +4.39%] | +0.43% [-7.80%, +13.40%] | +1.11% [-9.42%, +12.40%] | +1.10% [-9.42%, +12.40%] |

[全部原始轮次和数值门槛](speed.json) · 协议 SHA-256 1de845e48d3610afa7e619cfb89f52feb22b0c73cf9cf63df78bd19a2cdfa4e3 · 时延 SHA-256 a14fa57c83941bf55079e75fc165193e6a20d6e59456fd98e684d0a9cceb09c1

## 复跑

复用冻结的源权重和标注。复跑质量与时延写入一个新的临时目录。

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/align_fused_ffn128_k_physical.py freeze
.venv/bin/python scripts/align_fused_ffn128_k_physical.py export --device cuda:3
.venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
import gc
import torch
from scripts import align_fused_ffn128_k_physical as benchmark

folder = Path(mkdtemp(prefix='drydistill-k-align16-'))
benchmark.QUALITY = folder / 'quality.json'
benchmark.SPEED = folder / 'speed.json'
torch.set_num_threads(4)
device = torch.device('cuda:3')
benchmark.quality(device)
gc.collect()
torch.cuda.empty_cache()
benchmark.speed(device)
print(folder)
PY
```
