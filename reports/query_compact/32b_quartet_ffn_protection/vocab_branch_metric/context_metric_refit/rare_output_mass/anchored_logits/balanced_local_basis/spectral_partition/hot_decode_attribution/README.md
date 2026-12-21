# 谱分组 32B 的逐 token 解码归因

沿用已通过正式效用门槛、实际减参 4.41016% 的 OLMo 3 32B 谱分组实体。把同一批 C4 的两条 1,280 token 前缀放在两张 H100 上，层分割点为 32。沿用 BF16 确定性模式、分层 RoPE、SDPA、动态 KV 和成对 Q/K 重放，每条序列真实交付 24 个贪心 token。首词仍走相同的精确预填路径。端到端报告中的并行奇宽替代只作用在多 token 预填，这份解码实验保持首词路径相同，主指标固定为输出间隔中位数。 [原实体结果](../deterministic_runtime/README.md) · [上一轮 C4 对照](../parallel_split_reduction/README.md) · [本轮冻结协议](protocol.json)

先用同权原生执行验证精确路径，再在固定请求的真实解码步记录各层 FFN 和词表头的 BF16 输出。两个反事实分别在相同位置复用已计算的 FFN 输出或最终词表 logits。对应子图因此无需重新执行，后续注意力、KV 更新、贪心决策与每步交付保持实际执行。四臂包含两个同路径 A/A 对照，以轮换顺序成对计时。记录步骤的计算与内存分配在独立审计请求中完成。反事实只估计删除或大幅加速被移除子图可能影响多少请求时间，因为它预先知道这个固定输入的真实中间输出。CUDA 追踪记录三个真实解码 token，用于分开核执行、P2P 复制和两卡无可见工作时段。 [实验实现](../../../../../../../../../../scripts/audit_olmo32b_spectral_decode.py) · [追踪分析器](../../../../../../../../../../scripts/summarize_olmo32b_decode_trace.py)

## 同批无 profiler 计时

八轮共 32 个完整请求。记录路径与同权原生、A/A 以及两个反事实各自通过逐位比较。每组覆盖 4,813,344 个完整 BF16 logits、64 层共 341,573,632 个有效 KV 元素和 48 个真实交付 ID。两类输出共占 39,372,136 字节，常驻于所有计时臂。 [逐位审计](parity.json) · [显存常驻](residency.json)

| 指标 | 同权 A/B | 跳过 FFN 的反事实 | FFN 配对变化（95% 区间） | 跳过词表头的反事实 | 词表头配对变化（95% 区间） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 输出间隔中位数 | 76.107 ms | 60.788 ms | −20.13% [−20.59%, −17.53%] | 75.581 ms | −0.65% [−1.76%, −0.52%] |
| 整请求 | 2,104.61 ms | 1,750.21 ms | −16.74% [−17.30%, −14.96%] | 2,094.49 ms | −0.70% [−1.43%, −0.40%] |
| 首词 | 351.341 ms | 350.942 ms | −0.07% [−0.18%, +0.03%] | 351.073 ms | −0.03% [−0.20%, +0.09%] |

A/A 输出间隔差为 −0.07% [−0.50%, +0.91%]，整请求差为 −0.24% [−1.22%, +0.58%]。实体 FFN 的 26.52B 权重占 86.07%，移除其真实计算约省 15 ms/token，只解释该位置、该批量下约五分之一的热解码时间。即使跳过整个词表头，配对收益也小于 1%。 [实际权重清单](weight_inventory.json) · [逐轮计时](rounds.json) · [完整统计](result.json)

## CUDA 追踪

每步记录到 9,548 次 GPU kernel 执行。按发起的模块范围归因，注意力和 Q/K 路径合计 7,947 个 GPU 活动、约 18.74 ms，FFN 合计 320 个、约 18.31 ms。64 个 Q/K CUDA Graph 内共有 4,883 个核，合计约 10.55 ms。其中 314 个 radix sort 核来自确定性索引路径，合计 1.38 ms。单步 98 次 P2P 传输共 57.6 KB，其中 96 次为 8 或 256 字节的小传输，另两次各 20,480 字节。P2P 在 GPU 时间线上共占约 0.50 ms，所有方向的复制共约 0.58 ms。 [逐步追踪统计](trace_summary.json) · [原始追踪及校验值](trace_archive.json)

带 profiler 的单步中位时间为 149.71 ms，两卡有可见活动的时间并集为 41.12 ms。CPU 侧 `cudaLaunchKernel` 和 `cudaGraphLaunch` 的观测时间分别约为 21.88 和 9.63 ms。追踪本身增加了耗时，GPU 空档也无法直接分摊给 Python、CUDA 提交和等待。实际请求计时支持优先关注注意力路径的细碎工作，而跨卡搬运的数据量解释不了主要时延。以上归因限于固定 C4 B2×1,280 与此双卡放置。

## 复现

使用冻结工件、两张可用 H100 和仓库的现有 Python 环境。下面的目录用于单独复跑。

```bash
target=/tmp/olmo32b-decoder-attribution
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  PYTHONPATH=src .venv/bin/python scripts/audit_olmo32b_spectral_decode.py --output "$target"
.venv/bin/python scripts/summarize_olmo32b_decode_trace.py \
  "$target/decode_trace.json.gz" "$target/trace_summary.json"
```
