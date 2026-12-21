# 把预填充直接写入紧凑 KV 缓存

固定同一份学生权重和解码环形缓存，将原生分块 SDPA 预填直接接入紧凑 Key 和转置 Value。预填一块时，仅为当前层恢复原生 SDPA 需要的历史张量，滑窗层只恢复仍可访问的历史。该层新 KV 直接写入解码环形槽，预填完成后从同一地址开始解码。两路都执行 OLMo 3 原有分层 RoPE、BF16 和 512-token 分块。基线在 CUDA 上保留原生稠密预填缓存，再把各层写入同一紧凑环形缓存。[实现](../../../src/drydistill/head_major_decode.py) · [分块与绕环数值测试](../../../tests/test_head_major_decode.py)

## 同权重 H100 测量

每个条件先分别预热，再轮换执行顺序，普通测量 4 对，6% 档的保留分配器缓存测量 6 对。预填时延包含首个词的 logits 和紧凑缓存装填。临时显存指在模型、CUDA 图和解码缓存已分配的基础上，PyTorch 的峰值已分配字节增量。每行是在同一共享 H100 上对照，不跨行比较绝对速度。

| 学生与分配器设置 | 输入 | 稠密后装填 | 直接写入 | 临时显存 |
| --- | --- | ---: | ---: | ---: |
| 减参 6%，计时前清理空闲分配 | 2K，批量 1 | 254.1 ms | 237.6 ms | 1.045 → 0.054 GiB |
| 同上 | 2K，批量 2 | 338.1 ms | 279.7 ms | 2.091 → 0.105 GiB |
| 同上 | 8K，批量 1 | 1,104.6 ms | 866.8 ms | 2.777 → 0.156 GiB |
| 同上 | 8K，批量 2 | 1,596.7 ms | 1,380.6 ms | 5.546 → 0.304 GiB |
| 减参 6%，保留分配器缓存 | 8K，批量 2 | 2,616.4 ms | 2,334.0 ms | 5.546 → 0.304 GiB |
| 零校准减参 5.098%，保留分配器缓存 | 8K，批量 2 | 2,048.3 ms | 1,807.8 ms | 5.546 → 0.304 GiB |

在 6% 档的 8K、批量 2，对照的实际进程峰值已分配显存为 **22.53 → 17.28 GiB**。预填和装填临时峰值降低 **94.5%**。两种分配器设置下，时延中位数分别降低 **13.5% 和 10.8%**。通过严格留出复评的零校准 5.098% 学生，在保留分配器缓存时的时延下降 **11.7%**，峰值已分配显存由 **22.73 降至 17.49 GiB**。以上六个条件的预填 logits 和同一强制续写的后续 8 步 logits 均逐值一致。[四组主测](h100.json) · [6% 分配器复测](h100_warm.json) · [5.098% 复测](h100_zero_calibration.json)

当前预填接口使用同一批内相同的提示长度，环形槽的大小按每层滑动窗口或模型全局上下文分配。这里测的是同一压缩模型的两种装填路径。教师全宽模型与紧凑学生的单步解码比较另见[紧凑解码报告](../head_major_decode/README.md)。

## 20 GiB 分配器上限的运行验证

分别启动新进程，在同一张 H100 上将 CUDA 分配器上限设为 **20 GiB**。用原样的零校准 5.098% 学生，批量 2、每条 8K，稠密预填再装填的路径在预填阶段发生 CUDA 内存分配失败。直接写入的路径完成了预填和随后 8 步解码，峰值已分配显存为 **17.49 GiB**。这里限制的是该进程的 PyTorch CUDA 分配器。[原路径](cap20_dense_then_seed.json) · [直接写入路径](cap20_direct_to_ring.json)

## 复现

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
root=/tmp/dry_disutil_20261218
.venv/bin/python scripts/head_major_prefill_benchmark.py \
  --student "$root/query_history_cross_ffn/historycorrffn2048" --device cuda:3 \
  --lengths 2048 8192 --batches 1 2 --repeats 4 \
  --output reports/query_compact/direct_prefill/h100.json
```

保留分配器缓存的对照指定 `--warm-allocator --lengths 8192 --batches 2`。零校准版将学生路径换为 `$root/query_layered_frontier/tail_transport5098`。[6% 学生的两组质量判定](../history_cross_confirmation/README.md) · [5.098% 学生的独立复评](../layered_ffn_holdout.md)

复现 20 GiB 对照时，使用零校准版路径与 `--lengths 8192 --batches 2 --allocator-cap 20`，为 `--only-method dense_then_seed` 和 `--only-method direct_to_ring` 分别启动进程及指定输出文件。
