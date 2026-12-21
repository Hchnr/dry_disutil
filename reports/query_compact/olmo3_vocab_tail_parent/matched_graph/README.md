# OLMo 精确基准行实体的同粒度增量图

对完整教师、欧氏 512 秩学生和精确基准行学生，用同一 H100、原生 SDPA、BF16、动态增长的原 KV 形状，分别捕获 31 步增量。两份学生都使用同一版短秩 Q/K 实现。精确基准行学生实际少 **6.1126%** 参数，本实验只改计算入口。 [实体与原质量验收](../README.md) · [三个冻结模型和输入（公开摘要）](protocol.public.json)

原基准行实现用 `nonzero` 取出一批输入中的近似词元，单位置调用也需要确定索引输出长度。新入口在单请求单词元使用一次固定形状的系数查表，保留原 BF16 GEMV，再合并精确行读取、FP32 混合与 BF16 写回。混合的乘法和加法保留各自舍入。多词元仍走既有实现。两个真实续写各含一个预测词元，捕获种子来自另一篇等长原文。每个权重各对照自己未替换查表的原生入口，两篇正文、两种生成方式共 **384/384** 个全词表向量、生成 ID 和最终有效层 KV 逐位一致。 [可选查表](../../../../src/drydistill/olmo_vocab_parent_runtime.py) · [逐位结果和逐轮配对（公开摘要）](result.public.json)

另用同一张可重复输入的查表图核验实体中 **32 个精确行与 68 个基准行词元**，覆盖所有 **17 种**真实混合系数。**409,600** 个 BF16 元素逐位相同，混合的两行三词元输入也与原退化路径相同。 [各逻辑词元和运行时指纹](input_audit.json)

| 真实前缀 | 教师完整请求 | 欧氏 512 秩 | 精确基准行 | 精确基准行相对教师及 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| C4 128 词元 | 853.18 ms | 752.58 ms | 650.89 ms | **−24.44%［−30.62, −5.86］** |
| PG-19 384 词元 | 861.29 ms | 775.93 ms | 658.14 ms | **−24.46%［−30.39, −1.60］** |

绝对耗时是 12 轮中位数，相对变化是依同轮请求比值估计。精确基准行相对欧氏学生的耗时区间分别为 **［−26.13%, +20.43%］** 和 **［−29.67%, +9.23%］**。本实验确认了同卡同图教师对照上的优势，未分辨两种权重的速度差。首词点差相对教师为 **+10.28%** 和 **+8.21%**。预填走原生 BF16，增量图各自需要额外 **182.05 MiB** 和 **442.94 MiB**，捕获时间分别约 **4.12 秒**和 **3.46 秒**。该组共享卡统计限于两个 B1 请求。 [完整设备与时序数据（公开摘要）](result.public.json)

## 复核

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/bench_olmo_vocab_tail_parent_graph.py freeze
flock /tmp/dry_disutil_20261218/cuda0.lease .venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp

import torch
from scripts import bench_olmo_vocab_tail_parent_graph as bench

bench.RESULT = Path(mkdtemp(prefix="drydistill-olmo-parent-decode-")) / "result.json"
bench.run(torch.device("cuda:0"))
print(bench.RESULT)
PY
```

复跑使用单独的输出目录。协议 SHA-256 为 `60ee0b10698ffcde05f64b1df1507a2284ede40743861d40d8f6f8169f652c9f`，结果为 `779eee935acfca4105daf89dfdcb70bac1e653ab24cdd0c032bd9bf34efbbe75`。
