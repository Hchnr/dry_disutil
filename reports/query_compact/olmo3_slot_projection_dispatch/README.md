# OLMo 3 7B 紧凑 Q/K 的逐位并行投影

固定零校准、同分词器 **5.098%** 学生，沿用上轮 8 槽 PG-19 和 C4 短预算队列、紧凑 RMS/RoPE 预填和跳过空分块的解码图。更换通过逐投影核验的原生 Q/K GEMM。完整教师继续使用上轮逐位验收的稠密 RMS/RoPE 和 FlashAttention 整步解码图。[上轮瓶颈与等优化教师](../olmo3_slot_prefill_fusion/README.md)

在每请求 20–76 个输出词元的既定队列中，相对同运行时学生，PG-19 和 C4 的总耗时分别缩短 **4.97% 和 1.68%**。相对同样优化的完整教师分别缩短 **7.12% 和 3.74%**。两组全部交付、完整 BF16 logits 及预填、完成时的有效 K/V 保持逐位一致。

## 原生归约和筛选

原生 CUDA 追踪区分 BF16 串行 split-K 与单独执行归约的内核。新内核保留观测到的 16×8×8 或 16×8×16 BF16 Tensor Core 指令，使用实际分片数，K 轴按 64 对齐的原生边界切分。各分片并行写入 FP32 工作区。原生串行路径按切片顺序在每次累加后舍入到 BF16。单独 FP32 归约路径保持 FP32 累加直至最终写回。工作区的行步长做向量对齐，原权重地址、逻辑输出宽度和原始参数量均保留。[CUDA 分片内核](../../../scripts/olmo3_slot_parallel_projection.cu) · [归约与派发](../../../src/drydistill/olmo3_slot_projection_dispatch.py)

每个语料覆盖 8 个提示长度和每长度 64 个 Q/K 投影。先以该长度第一条真实文档的实际逐层激活和固定种子的多指数 BF16 输入比较所有输出位，包含参与分母的补偿列。只有本地 eager 配对计时至少节省 5% 才进入验证。再以同长度第二条真实文档的原生激活独立复核，随后冻结每长度的可调用清单。注册和整请求测量使用独立 CUDA 进程。

| 语料 | 注册 | 串行 BF16 / 独立 FP32 归约 | 已注册投影的局部原生与候选耗时之和 |
|---|---:|---:|---:|
| PG-19 | 420 / 512 | 405 / 15 | 218.10 → 108.14 ms |
| C4 | 300 / 512 | 238 / 62 | 68.71 → 35.81 ms |

注册结果覆盖原生 16×8×8 和 16×8×16 指令，前者以外新增的 16×8×16 模板在 PG-19 和 C4 各验收 **217、129** 个。短提示达到局部 5% 门槛的投影较少，PG-19 的 768 词元注册 39 个；C4 的 256、384、512 词元分别注册 19、9、17 个。[PG-19 逐投影资格](pg19_qualification/registration.json) · [C4 逐投影资格](c4_qualification/registration.json)

## 八轮完整请求

每组完成 16 条不同长度的请求，均交付 712 个实际生成 ID，106 次解码中 70 次满 8 行。相对同权重、同预填融合和同整步解码图的学生，只有注册的线性投影改变。各轮实际走入 **840 次（PG-19）和 600 次（C4）**注册投影，其他位置沿用原生线性投影。

| 变化及 95% 配对区间 | PG-19 | C4 |
|---|---:|---:|
| 相对同运行时原投影，预填时间 | **−8.25% [−8.29%, −8.21%]** | **−4.27% [−4.70%, −3.96%]** |
| 相对同运行时原投影，整队列时间 | **−4.97% [−5.01%, −4.91%]** | **−1.68% [−1.85%, −1.41%]** |
| 相对原融合稠密教师，整队列时间 | **−7.12% [−7.19%, −7.07%]** | **−3.74% [−4.03%, −3.62%]** |
| 相对原融合稠密教师，整队列交付吞吐 | **+7.67% [7.59%, 7.75%]** | **+3.89% [3.75%, 4.20%]** |

PG-19 两臂学生整队列墙钟中位数为 **3,851.2 → 3,659.8 ms**，C4 为 **2,061.9 → 2,028.5 ms**。同一新方案的解码段相对原学生分别变化 **+0.14%** 和 **+0.06%**。收益来自预填。完整教师 A/A 的整队列时间差区间分别为 **[−0.11%, +0.10%]**、**[−0.27%, +0.30%]**。[PG-19 原始八轮与配对](pg19/result.json) · [C4 原始八轮与配对](c4/result.json)

局部资格阶段和整请求端到端阶段均保持原模型权重。候选增加一份可复用的 FP32 工作区，PG-19 为 **285.47 MB**，C4 为 **83.76 MB**。原 BF16 权重的附加副本为 **0 字节**。相对完整教师，学生固定 KV 仍少 16.40% 和 16.12%，分别为 16.269 GB 对 19.462 GB、6.755 GB 对 8.053 GB。加上工作区后，缓存与投影工作区合计仍分别少 **2.91 GB、1.21 GB**，尚未计入学生少使用的权重显存。[PG-19 实际派发资源](pg19/dispatch.json) · [C4 实际派发资源](c4/dispatch.json)

## 完整路径逐位检查

同一学生的两条运行路径，在每个语料均核对 **71,397,936 个 BF16 logits** 及 **712 个生成 ID**。每个请求预填完成后与结束时分别对所有层的有效紧凑 K 和全宽 V 检查，逐位一致。

| 语料 | 预填 K / V 元素 | 完成 K / V 元素 |
|---|---:|---:|
| PG-19 | 3,830,855,680 / 5,670,699,008 | 3,873,442,144 / 5,734,203,392 |
| C4 | 1,341,295,616 / 1,979,711,488 | 1,403,103,200 / 2,070,937,600 |

原文续写评分使用实体检查点的原生前向，沿用同一组自然后续词元。PG-19 和 C4 的局部 PPL 变化分别保持为 **+2.20% [1.57%, 2.93%]**、**+1.82% [−0.13%, 4.29%]**，与上轮相同，两组置信上界均超过 +2%。[PG-19 逐位 logits](pg19/parity.json) · [PG-19 两阶段缓存](pg19/cache_parity.json) · [C4 逐位 logits](c4/parity.json) · [C4 两阶段缓存](c4/cache_parity.json)

早期在同一个进程内为每个局部投影反复捕获 CUDA 图，随后在原学生解码图的回放阶段触发 CUDA 非法地址。正式记录来自单独的资格进程和测量进程，资格计时采用与预填一致的 eager 调用。完整测量加载已经冻结的注册清单，两组各完成八轮。

## 复现

从仓库根目录构建 H100 模块，先冻结投影资格，再启动独立进程执行完整请求。

```sh
build=/tmp/olmo3_slot_projection
cutlass=/usr/local/lib/python3.12/dist-packages/nvidia/mathdx/external/cutlass/include
mkdir -p "$build"
nvcc -shared -Xcompiler=-fPIC -O3 --expt-relaxed-constexpr -arch=sm_90 \
  -I"$cutlass" scripts/olmo3_slot_parallel_projection.cu -o "$build/slot_projection.so"
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/bench_olmo3_slot_projection_dispatch.py --qualify --gpu 6 --domain pg19 \
  --binary "$build/slot_projection.so" --output "$build/pg19_qualification"
.venv/bin/python scripts/bench_olmo3_slot_projection_dispatch.py --gpu 6 --domain pg19 \
  --binary "$build/slot_projection.so" --registry "$build/pg19_qualification" --output "$build/pg19"
```

C4 使用 `--domain c4` 和各自的输出及资格目录。[PG-19 冻结协议（公开摘要）](pg19/protocol.public.json) · [C4 冻结协议（公开摘要）](c4/protocol.public.json)
