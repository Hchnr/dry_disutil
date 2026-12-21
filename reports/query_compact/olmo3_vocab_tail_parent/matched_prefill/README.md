# 精确基准行学生的预填和增量双图复评

在另一张共享 H100 上，对相同的 **6.1126%** 减参基准行学生和完整教师各使用同粒度整图。所有模式用逐请求查表，增量采用已验收的原生动态缓存整图。四个计时臂只切换教师或学生的原生预填和预填主干图。新 C4 与 PG-19 的强制续写分别命中两个及一个真实压缩词元。先用另一篇等长文本种子捕获，后按实际正文强制、种子强制、回到正文自由三种顺序检查。 [四臂协议（公开摘要）](protocol.public.json) · [同权增量图复评](../matched_graph/README.md)

两组的 **384** 个全词表 BF16 向量全部逐位一致，所有输出 ID 相同，前缀和续写后各 **384** 份有效层 KV 哈希逐一相同。每组 16 对均衡轮转。独立首词轮次的相对变化与完整请求轮次各自估计。

| 真实前缀 | 学生首词原生预填 / 图预填 | 双图学生相对双图教师的完整请求及 95% 区间 | 学生双图相对自身仅增量图 |
| --- | ---: | ---: | ---: |
| C4 128 词元 | 62.81 / 32.97 ms | **−1.11%［−12.74, +4.74］** | **−6.41%［−17.50, −1.08］** |
| PG-19 384 词元 | 64.95 / 34.75 ms | **−0.99%［−2.20, +5.26］** | −0.22%［−5.52, +5.00］ |

相对同权重原生预填，首词配对降幅分别为 **52.16%** 和 **47.50%**。与双图教师比较，C4 的区间上界低于 +5%，PG-19 超过 **0.26 个百分点**。先前在不同共享卡和两篇不同正文上测到的约 24% 完整请求优势，未在这组预填也优化的对照中复现。两张学生预填图额外占 **97.26 MiB** 与 **227.39 MiB** 实际分配，构建分别约 **256 ms** 和 **191 ms**。 [逐轮墙钟、构建成本和缓存哈希（公开摘要）](result.public.json)

## 复核

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/bench_olmo_vocab_tail_parent_prefill.py freeze
flock /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp

import torch
from scripts import bench_olmo_vocab_tail_parent_prefill as bench

bench.RESULT = Path(mkdtemp(prefix="drydistill-olmo-parent-prefill-")) / "result.json"
bench.run(torch.device("cuda:2"))
print(bench.RESULT)
PY
```

协议 SHA-256 为 `88c876aafba8c4a8958bae5ee7a3c233c9d51b76b54c7066161832c5f13ff6d4`，结果为 `ecd413ec37572829dfa366a4f0072ca49d1f22d1ce8130d58cf4ece91735a83e`。
