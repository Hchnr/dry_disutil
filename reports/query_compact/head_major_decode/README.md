# OLMo 3 7B 的紧凑 Key 解码优化

复用通过项目通用质量门槛的 5.098% 减参检查点，保留全部权重和逐层掩码。优化后的静态布局让紧凑 Key 的时间轴连续，并将 Value 改为相同时间顺序。持久缓存含 `B × T × Σd_k` 个 Key 元素和 `B × T × H_kv × D_v` 个 Value 元素，元素数与原紧凑缓存相同。 [学生评测](../quality_gate.md) · [旧解码对照](../static_packed_decode.md) · [实现](../../../src/drydistill/head_major_decode.py)

## 7B 端到端解码

8K 上下文、批量 2 时，常驻 KV 从 **5.013 GiB 降至 4.181 GiB**，单步中位数从完整教师 FlashAttention 的 **28.754 ms 降至 25.331 ms**。同卡相对旧紧凑路径快 15.41%，相对同一学生的全宽 FlashAttention 快 7.33%。批量 1 保留相同的 **16.60%** KV 节省，两个 H100 共租时段的结果都不足以确定它是否消除了相对教师的延迟差。 [GPU0 逐步耗时及分配记录](model_fused_gpu0.json) · [GPU1 批量 1 复测](model_fused_gpu1.json)

| H100 | 批量 | 教师 Flash | 学生 Flash | 学生原紧凑 | 学生新内核 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU0 | 1 | 22.482 ms | 23.620 ms | 23.583 ms | 22.646 ms |
| GPU0 | 2 | 28.754 ms | 27.335 ms | 29.946 ms | 25.331 ms |
| GPU1 | 1 | 14.166 ms | 14.317 ms | 15.787 ms | 14.775 ms |

GPU0 批量 2 同步比较的中位时延变化对教师 Flash 为 **−11.90%** [−17.99%, −1.66%]，对同学生 Flash 为 **−7.33%** [−15.37%, −0.07%]，对旧紧凑路径为 **−15.41%** [−24.50%, −8.09%]。批量 1 相对教师 Flash 的差为 +0.73% [−8.76%, +9.01%] 和 +4.30% [−20.76%, +10.71%]。区间按连续四个 token 的配对块计算中位数之比，使用固定种子 22、自助重抽 20,000 次。区间描述单次同卡测量的波动，跨卡及跨时段负载差异更大。

四路都用同一 PG‑19 固定续写序列、BF16、正确的按层 RoPE、512 token 分块预填，以及相同的 6 步预热与 48 步轮换计时。单步含 GPU token 复制与 CUDA Graph replay。批量 2 的新旧紧凑路径首选 token 一致 96/96，与学生 Flash 一致 95/96。批量 1 的两张卡上均与学生 Flash 一致 47/48。保持 RoPE 单独执行的对照在 8K 批量 1 上从原紧凑的 13.137 ms 降至 12.598 ms，同一轮教师 Flash 为 12.615 ms。 [解码复现脚本](../../../scripts/head_major_model_benchmark.py) · [单独执行 RoPE 的结果](model_separate_gpu1.json)

### 预填与显存

批量 1 的全宽与紧凑常驻 KV 分别为 **2.507 GiB** 和 **2.090 GiB**。表中的 seed 增量是每种常驻缓存已经分配后，装填前缀期间 PyTorch `max_memory_allocated` 相对装填前的变化。每路 seed 都在计时开始前执行一次。

| 批量 | 全宽常驻 KV | 紧凑常驻 KV | 旧紧凑 seed 显存峰值增量 | 新紧凑 seed 显存峰值增量 | 暂存的主机 K/V |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.507 GiB | 2.090 GiB | 0.231 GiB | 0.125 GiB | 2.500 GiB |
| 2 | 5.013 GiB | 4.181 GiB | 0.463 GiB | 0.250 GiB | 4.999 GiB |

为同一进程保留四套 CUDA Graph，先将原始预填 K/V 放到主机 DRAM，再逐层搬回显存并写入各自常驻布局。每个模型的主机暂存在相应 Graph 装填后释放。新内核的 seed 直接把搬回的单层 K/V 转写到目标布局，新增显存峰值来自这对单层源张量。批量 2 四路已就绪时，最后一次新布局 seed 的进程峰值为 **45.366 GiB allocated**、**45.809 GiB reserved**。分块预填期间 PyTorch 一度保留 48.664 GiB，但实际 allocated 峰值为 37.152 GiB。磁盘只用于启动时读取检查点和输入、结束后保存结果，主机暂存以及计时解码均由内存承载。 [各阶段显存原始记录](model_fused_gpu0.json)

## 注意力微基准

三路都在同一 H100 上用 BF16、CUDA Graph 和相同的单 token KV 写入。前缀 K/V 采用固定随机种子，Key 掩码来自该学生实际的第 1、4、32 层。每路以 32 次 Graph replay 为一轮，轮换顺序测 11 轮。下表是每步中位耗时，单位为微秒。 [逐轮耗时、各头宽度及数值校验](attention_h100.json)

| 层 | 缓存槽数 | 批量 | 全宽 FlashAttention | 原紧凑 | 新布局 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,096 | 1 | 36.79 | 49.23 | 31.23 |
| 1 | 4,096 | 2 | 56.54 | 163.46 | 53.74 |
| 4 | 8,246 | 1 | 58.27 | 161.90 | 55.09 |
| 4 | 8,246 | 2 | 154.05 | 285.33 | 149.25 |
| 32 | 8,246 | 1 | 58.35 | 101.08 | 54.20 |
| 32 | 8,246 | 2 | 170.47 | 269.63 | 176.55 |

新布局六组均快于原紧凑内核，对 FlashAttention 五组更快，最深的批量 2 形状慢 3.6%。该卡同时承载另一进程，绝对延迟及跨轮比率会受其负载影响。新旧紧凑路径的注意力输出最大绝对差为 0.000122，覆盖短前缀、不同批内长度、容量边界和绕环。微基准单独验证布局与注意力计算，上一节的模型评测同时使用融合 RoPE。 [微基准代码](../../../scripts/head_major_decode_benchmark.py)

## 布局、精度与适用范围

运行时先按该头的实际宽度从 Query 取对应坐标，再直接读取紧凑 Key。第 1 层每个 Key 头剩 6–124 维，第 4 层剩 2–128 维。第 4 层若将每个头统一补到最宽头，需要恢复到每头 128 维。新布局允许个别头完全删空和不等宽、不整除 tile 的头维或时间长度。每个 tile 用 FP32 累加，之后在各分片间合并 softmax 的最大值、指数和与加权 Value。 [Triton 在线 softmax 参考](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)

预填走原模型的稠密缓存，完成后每层直接向新布局写入 Key 和 Value。已完成的解码历史始终常驻紧凑 Key 和转置 Value。当前步的 Q/K 标准化仍使用单个 token 的原头维度。融合内核执行本步 RoPE，把旋转后的保留 Key 坐标与 Value 直接写入环形槽。已用带缩放的 BF16 RoPE 验证原 PyTorch 两次乘积和最终加法的舍入逐值相同，并验证批量 2、零宽 Key 头以及窗口绕环的端到端 CUDA Graph。 [CUDA 回归测试](../../../tests/test_head_major_decode.py)

当前覆盖单卡 OLMo 3、单 token 解码、普通全宽 Value、同批推进与固定上下文容量。生产式分页池、连续批处理、自由生成长度差和预填吞吐没有纳入实验。

## 复现

```sh
export DRY_DISTILL_STUDENT=/tmp/dry_disutil_20261218/query_layered_frontier/tail_transport5098
PYTHONPATH=src .venv/bin/python scripts/head_major_decode_benchmark.py \
  --checkpoint "$DRY_DISTILL_STUDENT" --device cuda:1 \
  --cases 0:4096 3:8246 31:8246 --batches 1 2 --check-boundary \
  --output /tmp/head_major_attention.json
PYTHONPATH=src .venv/bin/python scripts/head_major_model_benchmark.py \
  --student "$DRY_DISTILL_STUDENT" --device cuda:0 --lengths 8192 --batches 1 2 \
  --host-prefill --output /tmp/head_major_model.json
```
