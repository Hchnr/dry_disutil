# 固定 KV 缓存的 H100 解码对照

同一个 5.0116% 减参检查点在 8,192 token 上下文中，压紧 Key 后的常驻 KV 缓存由 **2.503 GiB 降至 2.088 GiB**，减少 **16.60%**（批量 1）。对同样使用 CUDA Graph 的定长 FlashAttention 缓存，解码单步中位耗时由 **10.33 ms 增至 10.89 ms**。四组输入都节省了缓存空间，当前打包内核的单步中位耗时增加 2.0%–11.8%。[逐步计时和原始数值](static_packed_h100.json)

同一前缀先用分层 RoPE 预填充。两条路线从同一份前缀状态初始化，使用相同的融合投影、RMS 分母补偿、静态缓冲、滑动注意力环、CUDA Graph 及强制续写 token。全宽基线使用 `flash_attn_with_kvcache`，打包版直接读取变长 Key，Value 保持全宽。每组前 4 步预热，之后交替计时 24 步，报告 GPU 事件中位数。以下显存仅计常驻缓存张量。[FlashAttention KV 缓存接口](https://github.com/Dao-AILab/flash-attention/blob/main/README.md#inference)

| 批量 | 上下文 | 全宽 KV GiB | 打包 KV GiB | 全宽 ms/步 | 打包 ms/步 | 首选 token 一致 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,048 | 1.014 | 0.850 | 9.84 | 10.04 | 24/24 |
| 1 | 8,192 | 2.503 | 2.088 | 10.33 | 10.89 | 24/24 |
| 2 | 2,048 | 2.027 | 1.700 | 10.66 | 11.16 | 47/48 |
| 2 | 8,192 | 5.007 | 4.176 | 10.95 | 12.24 | 48/48 |

全宽缓存与打包版的平均单 token KL 在 0.00016–0.00027 之间。小模型回归覆盖不同批行的有效前缀长度，以及滑动窗口多次绕回后与原生模型的对照。前一份动态缓存基准使用 2.69% 减参检查点，且对照路径显式展开历史 Key。[定长解码实现](../../src/drydistill/static_packed_decode.py) · [滑动窗口回归](../../tests/test_static_packed_decode.py) · [动态缓存基准](packed_decode.md)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python scripts/static_packed_benchmark.py \
  --model artifacts/query_compact_frontier/plane_moment_qk_only_5_r9 \
  --data data/pg19_long --device cuda:2 \
  --output results/query_compact/static_packed_h100.json
```

数据目录和冻结检查点的准备见[分层 RoPE 8K 复跑](long_rope_runtime/README.md)。

## 5.098% 减参档与原教师的直接比较

在同一张 H100 上加载完整教师和通过通用质量门槛的 5.098% 减参学生。三条路线使用同一输入、同一 BF16 格式和分层 RoPE，依次比较完整教师用静态 FlashAttention、学生用静态 FlashAttention、学生用压紧 Key。前缀以 512 个 token 为块提前填充，预填充耗时未纳入表格。每组先预热 6 步，再轮换测量顺序，用 CUDA 事件记录 48 步。 [逐次 CUDA 事件计时](static_510_teacher_h100.json) · [学生质量验收](quality_gate.md)

| 批量 | 上下文 | 教师 Flash ms/步 | 学生 Flash ms/步 | 学生打包 ms/步 | 教师／学生全宽 KV GiB | 学生打包 KV GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,048 | 10.04 | 9.82 | 10.05 | 1.026 | 0.861 |
| 1 | 8,192 | 10.54 | 10.34 | 10.92 | 2.507 | 2.090 |
| 2 | 2,048 | 9.84 | 9.95 | 10.48 | 2.053 | 1.722 |
| 2 | 8,192 | 11.61 | 11.66 | 12.98 | 5.013 | 4.181 |

学生使用全宽 FlashAttention 时，批量 1 的单步中位数减少约 2%，批量 2 的两组中位数增加不足 1.1%。打包版在 8K 节省 16.6% 的常驻 KV，同时单步中位数比完整教师增加 3.6%（批量 1）或 11.8%（批量 2）。两种学生缓存实现的首选 token 在四组共 288 个位置中一致 286 个。计时使用固定的续写序列，不包含自由生成长度差异、磁盘读取或多轮批量调度。 [计时代码](../../scripts/static_decode_compression_benchmark.py)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python scripts/static_decode_compression_benchmark.py --device cuda:2 --prefill-chunk 512 \
  --student /tmp/dry_disutil_20261218/query_layered_frontier/tail_transport5098 \
  --output results/query_quality_gate/static_510_teacher_repeat_h100.json
```
