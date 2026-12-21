# OLMo 3 整段解码图的 Q/K 瓶颈定位

此前已逐位通过的学生和教师整图，在真实首个增量位置的主要差距发生在 **Q/K 投影、能量修复、坐标恢复与 RMS**。同一轮内学生减教师的首层到末层时间差，C4 为 **+10.69 ms**，PG-19 为 **+11.20 ms**。两组对应的 Q/K 差为 **+10.73 ms** 与 **+8.68 ms**。真实第 16 层的独立 Q/K 图，两份输入均看到学生 **112 个** GPU 操作、教师 **24 个**。学生的确定性坐标写回包含 CUB 基数排序。 [原始分槽、轨迹和内核清单（公开摘要）](result.public.json)

| 原计时样本 | 阶段 | 教师中位数 ms | 学生中位数 ms | 学生减教师配对均差 ms |
| --- | --- | ---: | ---: | ---: |
| C4 128 | Q/K 与 RMS | 2.21 | 13.32 | +10.73 |
| C4 128 | V、RoPE、KV、注意力、O | 2.96 | 2.99 | −2.22 |
| C4 128 | FFN、归一化与残差 | 4.08 | 6.97 | +2.17 |
| C4 128 | 整个分槽层体 | 9.26 | 23.43 | +10.69 |
| PG-19 384 | Q/K 与 RMS | 2.24 | 10.68 | +8.68 |
| PG-19 384 | V、RoPE、KV、注意力、O | 5.04 | 5.10 | −0.51 |
| PG-19 384 | FFN、归一化与残差 | 6.57 | 9.83 | +3.02 |
| PG-19 384 | 整个分槽层体 | 15.71 | 26.39 | +11.20 |

Q/K 贡献加标记层体差距的 **100.4%** 与 **77.5%**。C4 的其它阶段配对差净值略为负，因此比值略高于 100%。这里的分槽含有 CUDA 标记和共享 H100 调度间隙。C4 加标记的整请求相对对应无标记图，中位配对变化为教师 **−9.64%**、学生 **+10.68%**。这限制了将分槽绝对数解释为常规部署耗时。加标记图仍通过 **256/256** 个完整 BF16 词表、输出 ID 与有效层 KV 检查。

下表是在真实首个增量的第 1、16、32 层输入上，捕获两路投影与各自原生 RMS 的局部图。各投影输出与 eager 原生逐位相同。

| 样本 | 层 | 教师 μs | 学生 μs |
| --- | ---: | ---: | ---: |
| C4 128 | 1 | 66.36 | 380.58 |
| C4 128 | 16 | 67.07 | 442.39 |
| C4 128 | 32 | 67.65 | 243.02 |
| PG-19 384 | 1 | 68.13 | 159.01 |
| PG-19 384 | 16 | 67.82 | 216.54 |
| PG-19 384 | 32 | 67.97 | 185.44 |

分槽将首个增量的 Q、V、FFN 和最后归一化定位为 CUDA 外部事件，整个原生 31 步的 DynamicCache 与无掩码 SDPA 路径均保留。每组 8 轮平衡轮转同一权重有标记和无标记四臂。局部分别回放同样的原生 Q/K 矩阵、恢复和归一化，使用实际输入而非合成形状。 [冻结协议（公开摘要）](protocol.public.json) · [复跑脚本](../../../scripts/profile_olmo_vocab_tail_graph_decode.py)

协议 SHA-256 `6ee9ef75f3561c83318c9aa5966c99faf5d98c69338b064a4721af3c0d8d4f90`。结果 SHA-256 `14357877f63341b4696990d8cb6232086d4fad3d2900b861ece7b2b2919963d6`。

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
flock /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
import torch
from scripts import profile_olmo_vocab_tail_graph_decode as profile

profile.OUT = Path(mkdtemp(prefix="drydistill-olmo-graph-profile-")) / "result.json"
profile.run(torch.device("cuda:2"))
print(profile.OUT)
PY
```

在两个新前缀的实际独立三臂部署对照中，用逆索引、共享短秩准备及保留原 BF16 落点的成对实现将第 16 层从 112 个 GPU 操作降至 27 个，并去掉全部 8 个基数排序操作。 [独立同权与稠密整图结果](../olmo3_vocab_tail_fused_decode/README.md)
