# FFN128 预填 K 投影的物理对齐与 CUDA 派发

用原 FFN128 的真实 C4 640 和 PG-19 832 词元前缀，从第 1、16、32 层取相同隐藏态。比较原 BF16 K 投影、连续输出的 `mm.out` 接口对照、将权重输出行补至 16 的倍数后裁去补行、以及保留原逻辑形状只把输出行步幅对齐到 16。后两种都直接返回有相应步幅的逻辑视图。只改步幅时核对写回地址和步幅。每个形状用同卡整算子图做 8 轮平衡轮转，每轮重放 64 次。原输出用 BF16 位模式作比较。所有六组必须逐位相等、耗时点均下降，且两前缀的三层配对区间上界均低于零，才能进入整图。 [上一轮预填分段](../math_delta_path_qk_ffn_prefill_rms/README.md) · [冻结协议](protocol.json) · [执行脚本](../../../scripts/profile_fused_qk_ffn_k_alignment.py)

## 时间与位级结果

补输出行的两个前缀三层合计耗时分别缩短 **86.11%［86.08%, 86.16%］** 和 **93.38%［92.50%, 94.09%］**，但六组全部改变了原 BF16 投影，最大元素差 **0.125**。仅对齐输出步幅在六组均逐位相同。相比接口相同的连续 `mm.out`，三层合计变化为 C4 **+0.07%［−0.00%, +0.08%］**、PG-19 **+4.88%［−9.20%, +20.96%］**，两个区间都跨零。两种方式均未达到预锁的晋级条件。

下表的时间为隔离投影图的 CUDA 事件中位微秒。补行臂记录的是裁回到原始逻辑宽度的 BF16 输出差异。两个 `mm.out` 入口均与原生逐位相同。

| 前缀 | 层 | K 逻辑→补齐行数 | 原生 µs | 连续 mm.out µs | 补行 µs | 步幅对齐 µs | 补行变化元素 | 最大绝对差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C4 | 1 | 1099 → 1104 | 80.52 | 80.17 | 13.72 | 80.55 | 1,538/703,360 | 0.0078125 |
| C4 | 16 | 2931 → 2944 | 182.87 | 183.02 | 24.15 | 182.76 | 2,531/1,875,840 | 0.0078125 |
| C4 | 32 | 2685 → 2688 | 167.42 | 166.97 | 21.84 | 167.18 | 666,359/1,718,400 | 0.125 |
| PG19 | 1 | 1099 → 1104 | 228.38 | 242.00 | 19.13 | 226.48 | 342,142/914,368 | 0.015625 |
| PG19 | 16 | 2931 → 2944 | 532.81 | 527.97 | 30.79 | 530.06 | 775,781/2,438,592 | 0.0625 |
| PG19 | 32 | 2685 → 2688 | 456.00 | 425.35 | 27.60 | 346.76 | 979,836/2,233,920 | 0.125 |

## 真实 CUDA 核派发

第 16 层原生 K 的逻辑输出宽度为 **2,931**。Kineto 独立记录热身后的直接调用，时延则在另一组 CUDA 图中测量。两条前缀的原生 K 均派发 `CUTLASS SM75 align1` GEMM。C4 还记录到独立的 `cublasLt::splitKreduce_kernel`，PG-19 则记录到设备清零和另一版 SM75 BF16 GEMM。连续和步幅对齐的 `mm.out` 都保持了各自相同的 CUDA 核序列，未观察到 `aten::copy_`。同输入 Q 的逻辑宽度为 **2,942**，派发 `CUTLASS SM80 align2`。K 的逻辑宽度补至 **2,944** 后，两条前缀各选取了一个不同形状配置的 Hopper `nvjet_sm90` 单核。

本轮加速伴随逻辑输出宽度引起的后端换核。只改变物理输出行步幅保留了原派发与原数值。两条候选均停在隔离验收。结果覆盖共享 H100 上测得的六个真实输入形状与当前 FFN128 权重。 [逐轮计时、元素差异和完整核名](result.json)

协议 SHA-256 和结果 SHA-256 分别为 `e1c0f6602df7b9bd3abccf47ee407c4a5659d02b58dda0a3a86be24437930025` 与 `4fce0e1391713701aaa3674a42c3685ab9e79a477f5003ba7296082e8dbb4cb7`。

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/profile_fused_qk_ffn_k_alignment.py freeze
.venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
import torch
from scripts import profile_fused_qk_ffn_k_alignment as benchmark
torch.set_num_threads(4)
benchmark.OUT = Path(mkdtemp(prefix='drydistill-k-alignment-')) / 'result.json'
benchmark.run(torch.device('cuda:3'))
print(benchmark.OUT)
PY
```
