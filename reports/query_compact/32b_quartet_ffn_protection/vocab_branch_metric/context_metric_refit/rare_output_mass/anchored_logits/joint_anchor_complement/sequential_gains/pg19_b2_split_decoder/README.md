# Rank 1515 实体的 PG‑19 双批次分段解码复验

在已通过文本和通用效用门槛的 OLMo 3 32B `sequential_gains` 实体上复验分段 CUDA Graph。这个共享输出基秩为 1,515，实物有 30,809,070,848 个参数，相对完整官方教师的 32,233,522,176 个参数减少 4.41916%。投影和 FFN 主干形状与曾在 C4 上验收的谱分组实体相同，输出基和输入请求换成独立的对照。 [rank 1515 效用门](../original_utility/quality_gate_decisions.json) · [前次 C4 结果](../../../balanced_local_basis/spectral_partition/split_decoder_graph/README.md)

两条原书分别来自 PG‑19 官方测试集的 10321 和 10356。原始文件散列与项目两份固定清单匹配。使用字符区间 [8,217, 20,866) 和 [8,195, 21,366) 的前缀，各取 3,072 个模型 token，均与仓库的短、长测试摘录互不重叠，也排除了已有运行时请求使用的 10146。这里的独立性是新文本区间和新运行请求。 [PG‑19 官方语料](https://github.com/google-deepmind/pg19) · [冻结前缀、来源和区间校验（公开摘要）](protocol.public.json)

完整教师和 rank 1515 学生同时常驻两张 H100，使用相同的第 32 层切分和 BF16 确定性 SDPA、分层 RoPE、动态 KV 与实际主机交付。五个计时臂包含教师 A/A、同权原静态 gather 学生 A/A、新分段图学生，每条序列交付 24 个贪心 token。学生比较自身的完整 logits、KV 与交付，教师 A/A 比较自身的精度与计时。 [独立运行器](../../../../../../../../../../scripts/bench_olmo32b_rank1515_pg19_split_graph.py)

## 逐位准入

四组比较全部逐位一致。每组检验 4,813,344 个完整 BF16 logits、64 层共 811,335,680 个有效 KV 元素和 48 个真实交付 ID。新路径每次实际运行 1,472 个前段图、1,472 个后段图和 64 层精确预填。两体校验并加载共耗时 220.99 秒，加载后 CUDA5/6 分别分配 65.20 和 61.00 GB。分段图构建约 0.479 秒，两张卡各增加 37,912,576 字节 CUDA 分配。 [逐位证据](parity.json) · [加载与显存](residency.json) · [构建计时](setup.json)

## 同批完整请求

十轮共 50 个完整请求。教师与学生使用各自的贪心轨迹，同一模型的对照轨迹完全一致。本表的百分比为同轮配对变化，置信区间以轮为单位重采样。教师和同权学生的 A/A 均通过首词、输出间隔中位数和整请求的 ±5% 门。输出间隔 P95 的 A/A 两个区间分别达到 +7.45% 与 +8.50%，表中只列通过门槛的指标。 [逐轮记录](rounds.json) · [配对统计](result.json)

| 指标 | 完整教师 A/B | 同权静态 gather A/B | 分段图学生 | 相对同权原路径（95% 区间） | 相对完整教师（95% 区间） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 输出间隔中位数 | 80.807 ms | 75.330 ms | 41.818 ms | −44.49% [−44.60%, −44.36%] | −48.21% [−48.35%, −48.15%] |
| 整请求 | 2,613.325 ms | 2,563.510 ms | 1,788.128 ms | −30.23% [−30.55%, −30.14%] | −31.57% [−32.02%, −31.41%] |
| 首词 | 752.580 ms | 825.853 ms | 825.601 ms | −0.15% [−0.21%, +0.17%] | +9.75% [+9.55%, +9.95%] |

从谱分组学生与 C4 B2×1,280 换到 rank 1515 学生与 PG‑19 B2×3,072 后，分段图再次使同权学生的输出间隔降低约 45%。在这组较长前缀上，分段图学生完成整个请求比原生完整教师快 31.57%，首词仍慢 9.75%。该结果限定在双 H100 的两篇 PG‑19 复验请求及固定 24 个输出步。

## 复现

从仓库根目录执行，使用冻结模型和可独占的两张 H100。脚本锁定 CUDA 设备 5 和 6。

```bash
books=/tmp/dry_disutil_20261218/pg19_split_decoder_replication
mkdir -p "$books"
curl -fsSL https://storage.googleapis.com/deepmind-gutenberg/test/10321.txt -o "$books/10321.txt"
curl -fsSL https://storage.googleapis.com/deepmind-gutenberg/test/10356.txt -o "$books/10356.txt"
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  PYTHONPATH=src .venv/bin/python scripts/bench_olmo32b_rank1515_pg19_split_graph.py \
  --books "$books" --output /tmp/olmo32b-rank1515-pg19-confirmation
```
