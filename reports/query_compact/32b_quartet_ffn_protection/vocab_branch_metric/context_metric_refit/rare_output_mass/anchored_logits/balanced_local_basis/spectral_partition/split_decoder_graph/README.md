# 谱分组 32B 解码的分段 CUDA Graph

上一轮移除静态 Q/K 散射排序后，每个解码步仍有 4,274 次普通 `cudaLaunchKernel`，注意力模块在带 profiler 的单步踪迹内占约 79 ms CPU 调用范围。追踪中的原生注意力仍在逐层提交 Q/K RMSNorm、旋转位置编码和 V 投影，层尾也逐个提交 O 投影、归一化和 FFN。 [上轮原始计数](../static_gather_decode/gather/trace_summary.json)

在原模型入口内给固定的 B2×1 解码层设置两段 CUDA Graph。第一段捕获既有 Q/K 逆索引写回、原生 RMSNorm、按本次输入位置旋转 Q/K 及 V 投影。中间运行原 `DynamicCache` 追加和原生 SDPA 派发。第二段捕获 O 投影、两条残差、对应 RMSNorm 和完整 FFN。两段保留各自原本的 BF16 舍入操作。分层 RoPE 的位置表由真实请求送入图缓冲区，KV 序列长度继续动态增长。预填、其他张量形状和有显式注意力掩码的解码沿用模型原路径。 [运行作用域](../../../../../../../../../../scripts/olmo32b_split_decoder_graph.py) · [冻结协议](protocol.json)

对照使用上一轮通过逐位门的谱分组 32B 学生与静态 Q/K gather。两张 H100 分别放前后 32 层，使用相同 C4 B2×1,280 前缀，真实交付每条序列 24 个贪心 token。性能统计以同批原路径 A/A 为控制，以相同权重的完整 logits、KV 和 ID 为准入门槛。 [正式计时入口](../../../../../../../../../../scripts/bench_olmo32b_split_decoder_graph.py)

## 逐位准入

64 层随机 BF16 输入独立比较了 917,504 个前段 Q/K/V 元素和 655,360 个层尾元素，差异均为 0。完整请求在原生与成对 gather 基线、基线 A/A、基线与分段图之间分别比较 4,813,344 个 BF16 logits、64 层 341,573,632 个有效 KV 元素和 48 个实际交付 ID，全部逐位一致。每个分段图计时请求覆盖前段和后段各 1,472 次调用，预填覆盖 64 层。两张卡各新增 37,912,576 字节 CUDA 分配，构建图约 0.535 秒，单独计时。 [中间张量比对](local_bitwise.json) · [完整模型比对](parity.json) · [图构建开销](setup.json) · [物理装载](residency.json)

## 同批完整请求

九轮共 27 个完整请求。每轮轮换执行两个完全相同的旧路径及新路径。输出间隔的 A/A 配对变化为 +0.03% [−0.25%, +0.35%]，整请求为 +0.05% [−0.22%, +0.53%]。表中比较使用本轮未开启 profiler 的实请求，配对变化基于同轮 A/B 平均值。 [完整统计](result.json) · [逐轮交付与记录](rounds.json)

| 指标 | 静态 gather A/B | 分段图 | 配对变化（95% 区间） |
| --- | ---: | ---: | ---: |
| 输出间隔中位数 | 76.032 ms | 41.015 ms | −46.02% [−46.24%, −45.96%] |
| 整请求 | 2,105.118 ms | 1,296.997 ms | −38.44% [−38.54%, −38.27%] |
| 首词 | 353.132 ms | 353.594 ms | +0.12% [−0.17%, +0.31%] |
| 输出间隔 P95 | 77.764 ms | 41.156 ms | −47.07% [−47.38%, −46.43%] |

两条路径在同批追踪中各实测三个解码步。每步 GPU 核总数均为 6,674，图内核从 2,009 增至 5,849。普通 `cudaLaunchKernel` 由 4,274 降至 818，`cuLaunchKernelEx` 由 322 降至 2，CUDA Graph 回放由 64 增至 128。P2P 传输均为每步 98 次。显式复制 API 从 164 增至 420，包含额外图输入的复制。直接证据指向 CPU 提交次数的缩减，而 FFN 运算、动态 KV、SDPA 和跨卡放置沿用同一实现。加速率只由这组双卡 C4 B2×1,280 请求确定。 [基线追踪与原始文件校验](baseline_a/trace_summary.json) · [分段图追踪与原始文件校验](split_decoder/trace_summary.json)

## 复现

从仓库根目录运行，使用冻结模型与两张可用 H100。脚本锁定 CUDA 设备 5 与 6。

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  PYTHONPATH=src .venv/bin/python scripts/bench_olmo32b_split_decoder_graph.py \
  --output /tmp/olmo32b-split-decoder-graph
```
