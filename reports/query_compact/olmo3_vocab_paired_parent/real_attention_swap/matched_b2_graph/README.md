# OLMo 3 7B 双请求原生 SDPA 整图对照

固定真实注意力 rank 384、原 rank 384 与完整 BF16 教师，复用原 B1/eager B2 对照已锁的 C4 192 和 PG19 640 两批尾部命中请求。新运行时仍用原生逐层 RoPE、SDPA 和动态 KV，教师及两个学生采用同粒度的预填图与全续写图。两个学生启用相同的双参照精确词表。在原生 eager 基准的同权重逐位检验中，首先尝试已有的两路 Q/K 短秩融合，再按预锁顺序尝试分别归约，最后采用原生紧凑 Q/K 计算进入相同粒度图。只有在一对权重两方均保留足量的全词表 BF16 logits、实际 ID 和全部有效读写 KV 后，才测该策略时延。量化和模型权重没有变化。[本轮独立协议（公开摘要）](protocol.public.json) · [先前的同粒度 eager 对照](../matched_runtime/README.md)

所有请求在主机首批两个 ID 可见后继续 GPU 内计算，余下 31 步的两个请求输出在请求结束时统一回传。按新权重对教师和新权重对旧权重分别做 12 对同轮轮转。两轮之间不跨条件拼接时延。授权占用变更后启用 GPU5，原 GPU2 验证在其独立结果下继续。输入和数值门槛维持冻结状态。[原生 B2 SDPA 图实现](../../../../../src/drydistill/olmo3_b2_dynamic_native.py) · [配对执行入口](../../../../../scripts/bench_olmo_paired_parent_real_attention_b2_graph.py)

## 双请求结果

| 对照 | 输入 | 参照与候选首批 ID（ms） | 参照与候选整请求（ms） | 整请求相对变化 |
| --- | --- | ---: | ---: | ---: |
| 新模型相对完整教师 | C4 192 | 42.95 / 48.66 | 638.97 / 621.97 | −2.42% [−26.42%, +24.49%] |
| 新模型相对完整教师 | PG19 640 | 105.84 / 121.65 | 663.71 / 710.56 | +7.14% [−19.44%, +38.65%] |
| 新模型相对原同参学生 | C4 192 | 48.43 / 48.85 | 640.43 / 619.39 | −3.25% [−23.90%, +24.85%] |
| 新模型相对原同参学生 | PG19 640 | 121.93 / 121.60 | 715.47 / 712.28 | −0.18% [−24.10%, +34.41%] |

两种长度、两对权重均使用预锁的第一种短秩策略通过。共 **1,536** 个完整 BF16 向量逐位一致，所有实际固定和自由 ID 及全部有效前缀和终态 K/V 也一致。两组完整请求相对同图教师的 95% 区间上界仍高于预先固定的 +5%。GPU5 有共享负载，前一轮设备与本轮不同，因此分别保留配对结果。[逐轮计时、前后有效 KV 和实际 ID（公开摘要）](result.public.json)

协议 SHA256 78bb5f216c5808de86997eef578e139b4c7504642da27e91b532ccb19387ee25。原始结果 SHA256 cb1b0ab7c81767b481c544815ee9192fb3a03f84e5fd215302df9b26e3c6bb69。

两学生在图常驻后的请求额外分配相同，C4 为 **3.05 MiB**，PG19 为 **10.04 MiB**。新学生 640 词元的两阶段图创建新增活跃分配约 **1.99 GiB**，独立于请求的增量显存。GPU5 本轮外部进程占用约 **22.4 GiB**，提交前后利用率快照最高为 **100%**。对教师的实际逐对请求变化在 C4 从 **−29.86% 至 +47.84%**，在 PG19 从 **−35.18% 至 +44.17%**。当前共享环境下的波动不足以给出紧上界。[图创建与逐轮显存（公开摘要）](result.public.json)

## 复跑

用临时目录保存新的配对计时，并保留现有数值。

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
flock /tmp/dry_disutil_20261218/cuda5.lease .venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
import torch
from scripts import bench_olmo_paired_parent_real_attention_b2_graph as bench

bench.OUT = Path(mkdtemp(prefix="drydistill-rank384-b2-graphs-")) / "result.json"
bench.run(torch.device("cuda:5"))
print(bench.OUT)
PY
~~~
