# OLMo 3 奇宽 K 的 BF16 分段及向量载入对照

固定原分词器、实际减参 **6.14565%** 的学生，以及 **B2×1280×4096** 预填形状。已有 64 行补齐能启用 Hopper 快核，但改变原默认奇宽投影的 BF16 结果。保持逻辑列数奇数而只改变输出行距时，原数值保留，仍调用同一个慢核。此轮从原 CUDA 启动和中间舍入识别实际 K 分段，再尝试让输入向量加载与串行 BF16 残差回写同时保留。[低精度归约的原反事实](../matched_b2_approximate_padded_k/shared_fresh_paired/k_reduction_policy/README.md) · [只改变输出行距的反事实](../matched_b2_approximate_padded_k/shared_fresh_paired/exact_k_output_pitch/README.md)

## 原生分段

用全一权重和 BF16 点积探针逐个跨越相邻的 K 坐标。每行第一个元素为 1，另一处的相邻两项各为 $2^{-8}$。若两项在同一中间累加阶段相遇，输出为 **1.0078125**。某位置跨越原 BF16 中间舍入时，两个半 ULP 各自被舍掉，输出为 **1.0**。同一投影中的四个远隔输出列给出完全相同的断点，CUDA 节点的 grid.z 与分段数相符。每路原内核前都有一个设备信号量清零。[受控探针协议](boundary_protocol.json) · [完整边界和 CUDA 启动](boundary_probe.json)

| 真实 K 执行列数 | CUDA 网格 | 实测 K 分界 | 原 BF16 分段数 |
| ---: | --- | --- | ---: |
| 927 | 80×1×3 | 1,408、2,816 | 3 |
| 2,835 | 160×3×4 | 1,024、2,048、3,072 | 4 |
| 2,279 | 160×2×2 | 2,048 | 2 |

## 串行分段候选

用公开 CUTLASS 模板保留已测分段、原 CUDA 核标示的两个 CTA 输出几何和 16×8×8 矩阵操作。新内核在同一次串行 split-K 启动中按原 BF16 输出类型交换中间结果。隐藏状态和权重仍为原连续 BF16 行，利用其 K 方向已有对齐做 8 元素载入。逻辑与物理权重不补齐，输出仍按奇宽写出。先验证实际保留行、八个修复行和归一化后的 K，再决定是否进行配对计时和完整请求证明。[冻结候选（公开摘要）](serial_cutlass_protocol.public.json) · [CUTLASS 实现](../../../../../scripts/olmo_b2_odd_k_segment_replay.cu) · [真实六状态和完整请求入口](../../../../../scripts/bench_olmo_b2_odd_k_segment_replay.py)

## 三个代表层的真实结果

在 C4 和 PG-19 两组的三层实际隐藏输入上，原奇宽路径与候选的 **30,929,920** 个原生 K 投影坐标、**62,914,560** 个归一化 K 坐标全部逐位一致。原始投影比较包含各层的八个补偿行。三个固定随机状态的 **15,464,960** 个 K 坐标也全部逐位一致。通过后，在同一 CUDA 流以 16 个 ABBA/BAAB 块分别轮转原生和候选投影，每个观测八次图重放。[逐位结果和配对原件（公开摘要）](serial_cutlass_gpu5/result.public.json)

| 语料与层 | 原生投影 | 新投影 | 配对时延变化和 95% 区间 |
| --- | ---: | ---: | ---: |
| C4 第 1 层 | 228.81 μs | 109.34 μs | −52.23% [−52.28%, −52.14%] |
| C4 第 16 层 | 767.37 μs | 239.36 μs | −68.81% [−75.72%, −65.53%] |
| C4 第 32 层 | 827.65 μs | 219.39 μs | −73.50% [−73.52%, −73.49%] |
| PG-19 第 1 层 | 229.15 μs | 109.85 μs | −52.07% [−52.15%, −51.97%] |
| PG-19 第 16 层 | 854.70 μs | 239.31 μs | −72.03% [−81.67%, −65.51%] |
| PG-19 第 32 层 | 827.87 μs | 219.77 μs | −73.45% [−73.47%, −73.43%] |

仅替换上述三层的 K 投影，PG-19 的完整教师、旧学生和新学生通过三种完整请求。固定续写、交换两行后固定、复位后自由续写合计 **576 个完整词表 BF16 向量**、相应交付 ID、起始和结束的 32 层有效 K/V 均与各自的原生 BF16 eager 逐位一致。预填和最终有效长度分别为 **1,280** 与 **1,311**。新旧学生各自图创建的额外活跃分配均为 **1,475,622,400 字节**。

GPU5 就绪采样利用率的中位数和 P90 都是 **100%**。上述区间是相同形状、真实状态的局部交错回放，不外推为整体吞吐。完整请求只验收精度，未按共享负载放宽教师相对时延 **+5%** 上界。[精度、已捕获图和逐轮局部对照（公开摘要）](serial_cutlass_gpu5/result.public.json) · [持租条件](serial_cutlass_gpu5/readiness.json) · [局部并发过程](serial_cutlass_gpu5/local_processes.jsonl)

## 复跑

二进制只放在临时目录。使用当前 H100 环境中的 CUDA 13.2 和随 MathDx 安装的 CUTLASS 头文件。

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
trial_dir=/tmp/dry_disutil_20261218/olmo_odd_k_segments
mkdir -p "$trial_dir"
nvcc -shared -Xcompiler=-fPIC -O3 --expt-relaxed-constexpr -arch=sm_90 \
  -I/usr/local/lib/python3.12/dist-packages/nvidia/mathdx/external/cutlass/include \
  scripts/olmo_b2_odd_k_segment_replay.cu -o "$trial_dir/segment_replay.so"
.venv/bin/python -m scripts.probe_olmo_b2_odd_k_segments run
.venv/bin/python -m scripts.bench_olmo_b2_odd_k_segment_replay run
.venv/bin/python -m scripts.bench_olmo_b2_odd_k_dispatch_family discover
.venv/bin/python -m scripts.bench_olmo_b2_odd_k_dispatch_family run
~~~

入口会核对已封存源文件与二进制哈希，并拒绝覆盖原结果目录。重测使用独立输出路径和相应锁。

## 扩展至同一内核的全部 15 层

按冻结的模型逐层查询实际 CUDA 派发。32 层中，15 层是奇宽 K，且全部命中同一公开模板可复现的原 `sm75 … s1688 … align1` 内核族。通过 CUDA 记录取得每层的原 CTA 几何和分段数，覆盖 **1、2、3、4** 段。替换这 15 层，其余 17 层仍走原路径，没有依据测得的速度挑选层。第二轮保持同一个编译二进制，只扩大注册表。[32 层实际派发](matched_dispatch_family/dispatch.json) · [15 层冻结规约（公开摘要）](matched_dispatch_family/protocol.public.json)

两组各 15 层，共 **199,623,680** 个实际 BF16 原始投影坐标、**314,572,800** 个归一化后 BF16 坐标，位差均为零。30 个局部图的配对中位提速为 **52.00%–84.17%**，最保守的 95% 区间上界折算为提速 **51.92%**。同一批冻结 PG-19 完整请求的 **576 个词表向量**、交付 ID、首尾全部 32 层有效 K/V 也逐位核验通过。新旧学生图创建额外活跃分配同为 **1,475,622,400 字节**。

GPU5 本次持租就绪采样中位数为 **96.5%**、P90 为 **100%**，因此仍未进行正式整请求时延验收。该结果直接覆盖当前 H100、这份权重和固定 **B2×1280** 入口。其他批量、上下文长度和 GPU 所选择的分段和内核可能不同，需分别识别和复核。[全链路、逐层时延与显存（公开摘要）](matched_dispatch_family/serial_cutlass_gpu5/result.public.json) · [实际负载](matched_dispatch_family/serial_cutlass_gpu5/readiness.json)
