# 独立变长请求的定额紧凑投影

固定同分词器、零校准 **5.098%** OLMo 3 7B 学生。在新 PG-19 验证文档和独立 C4 主机留出上验证 8 槽连续补位。完整教师使用逐位核验的稠密 RMS/RoPE 预填和 FlashAttention 解码图。两条学生路径使用相同权重、相同紧凑预填融合与相同跳空分块解码图。[原检查点的质量验收](../layered_ffn_holdout.md) · [旧请求的逐位投影](../olmo3_slot_projection_dispatch/README.md)

在独立的 PG-19 验证和新 C4 主机队列上，定额路径相对等优化完整教师的整队列耗时分别缩短 **6.10% 和 2.15%**。PG-19 的投影工作区由按相同方案整段计算所需的 277.90 MB 限制到 67.08 MB。两组完整 logits 与有效 K/V 均逐位复现。

## 冻结的独立形状和工作区

两组各选 32 篇文档。单个形状以一篇用于投影筛选，一篇用于独立的逐投影核验，其余两篇才进入服务队列。候选输入及后续 64 个自然词元都检查 64 词元片段，彼此和先前服务队列均无完全重合。每个语料的 8 个长度都和上一轮不同。PG-19 输入长 713–5,981 词元，C4 为 263–1,723。每条请求交付上限为 19–71 个词元。[PG-19 冻结协议（公开摘要）](pg19_qualification/protocol.public.json) · [C4 冻结协议（公开摘要）](c4_qualification/protocol.public.json)

沿用原生 Tensor Core MMA、K 轴分片和 BF16 舍入顺序。新路径只把独立输出行分成与原投影块对齐的批次。每批独立完成全部 K 分片，依序归约后直接写入同一个逻辑 BF16 输出。各批复用 **最多 64 MiB** 的 FP32 工作区，直接读取原 BF16 权重。[工作区实现](../../../src/drydistill/olmo3_bounded_slot_projection.py) · [原逐位归约实现](../../../src/drydistill/olmo3_slot_projection_dispatch.py)

| 语料 | 注册形状 | 16×8×8 串行 / 独立 FP32 | 16×8×16 串行 |
|---|---:|---:|---:|
| PG-19 验证 | 422 / 512 | 188 / 16 | 218 |
| 独立 C4 主机 | 313 / 512 | 124 / 44 | 145 |

每个注册投影在筛选文档、固定随机 BF16 输入和第二篇同长度文档的有效 BF16 输出上保持逐位一致。筛选要求局部同卡配对耗时至少降低 5%。资格进程与服务测量进程分开。[PG-19 投影记录](pg19_qualification/registration.json) · [C4 投影记录](c4_qualification/registration.json)

## 独立队列的八轮计时

C4 的全部 32 个新文档来自 32 个不同的规范主机，和前一轮服务队列的 16 个主机没有重合。两个语料的新、旧队列之间也无相同的 64 词元片段。[独立性核验](workload_independence.json)

各臂完成同样的 16 条请求及 **672** 个实际交付 token，均按各自上限完成。112 次解码中 62 次满 8 行，平均活跃行数 5.857。PG-19 每个队列实际调用 844 个注册投影，C4 为 626 个。

| 变化及 95% 配对区间 | PG-19 验证 | 独立 C4 主机 |
|---|---:|---:|
| 相对同运行时原投影，预填耗时 | **−8.49% [−8.62%, −8.17%]** | **−4.64% [−4.86%, −4.28%]** |
| 相对同运行时原投影，整队列耗时 | **−5.15% [−5.23%, −5.01%]** | **−1.73% [−1.99%, −1.34%]** |
| 相对同样优化的完整教师，整队列耗时 | **−6.10% [−6.23%, −5.92%]** | **−2.15% [−2.56%, −1.89%]** |
| 相对同样优化的完整教师，整队列交付吞吐 | **+6.49% [6.30%, 6.64%]** | **+2.20% [1.92%, 2.63%]** |

同一学生两臂的解码段耗时仅分别变化 +0.09%、+0.06%。这两组的主要变化在预填。教师 A/A 的整队列时间差区间分别是 [−0.11%, +0.34%] 和 [−0.20%, +0.18%]。[PG-19 配对](pg19/result.json) · [C4 配对](c4/result.json) · [PG-19 逐轮](pg19/rounds.json) · [C4 逐轮](c4/rounds.json)

| 语料 | 注册形状需切批 | 同一注册方案一次全写的工作区 | 定额工作区 | 完整教师 / 学生固定 KV |
|---|---:|---:|---:|---:|
| PG-19 验证 | 181 / 422，最多 5 批 | 277.90 MB | **67.08 MB** | 19.260 / 16.105 GB |
| 独立 C4 主机 | 20 / 313，最多 2 批 | 80.06 MB | **66.65 MB** | 7.785 / 6.529 GB |

一次全写的工作区按同一组已注册方案的维度计算。定额方案实际使用的工作区分别减少 **75.86%**、**16.75%**，两组权重副本均为 **0 字节**。学生的固定 KV 与工作区合计分别比完整教师的固定 KV 少 **3.09 GB、1.19 GB**，另有原学生权重大小的差异。[PG-19 工作区与切批](pg19/dispatch.json) · [C4 工作区与切批](c4/dispatch.json)

## 实际交付和自然续写

每个语料中，原生与融合稠密教师、原投影与定额投影学生都分别逐位复现各自的 **67,386,816 个 BF16 logits** 和 **672 个 ID**。定额学生逐层核对各请求预填完成时和请求结束、槽位复用前的全部有效紧凑 K 与完整 V。

| 语料 | 预填时 K / V 元素 | 完成时 K / V 元素 |
|---|---:|---:|
| PG-19 验证 | 3,774,126,592 / 5,583,994,880 | 3,814,387,776 / 5,644,025,856 |
| 独立 C4 主机 | 1,319,982,656 / 1,948,254,208 | 1,378,238,080 / 2,034,237,440 |

[PG-19 学生 logits](pg19/parity.json) · [PG-19 学生缓存](pg19/cache_parity.json) · [PG-19 教师核验](pg19/dense_parity.json) · [C4 学生 logits](c4/parity.json) · [C4 学生缓存](c4/cache_parity.json) · [C4 教师核验](c4/dense_parity.json)

每组以首次冻结的 16 篇服务文档各取 64 个实际后续 token，用原生 BF16 教师强制前向评分。PG-19 验证的 PPL 从 **11.8546 到 12.1643**，增加 **2.61%［1.01%, 4.21%］**，超过 +2% 上界。C4 从 **9.7072 到 9.7424**，增加 **0.36%［−0.79%, 1.50%］**，通过该样本的 +2% 上界。[PG-19 原文续写](pg19/continuation_ppl.json) · [C4 原文续写](c4/continuation_ppl.json)

## 复现

沿用[原 H100 模块构建命令](../olmo3_slot_projection_dispatch/README.md#复现)。从项目根目录运行两个独立进程，第一步注册，第二步用冻结的文件测量服务。下例变量 `build` 指向已构建的 `slot_projection.so` 所在目录。

```sh
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/bench_olmo3_bounded_slot_projection.py --qualify --gpu 6 --domain pg19   --binary "$build/slot_projection.so" --output /tmp/bounded-pg19-qualification
.venv/bin/python scripts/bench_olmo3_bounded_slot_projection.py --gpu 6 --domain pg19   --binary "$build/slot_projection.so" --registry /tmp/bounded-pg19-qualification --output /tmp/bounded-pg19-run
```

C4 使用 `--domain c4` 及自己的注册和输出目录。检查实际 CUDA 多批与单批逐位结果时，通过 `OLMO3_SLOT_PROJECTION_BINARY` 指定编译模块路径，再运行 `tests/test_olmo3_bounded_slot_projection.py`。
