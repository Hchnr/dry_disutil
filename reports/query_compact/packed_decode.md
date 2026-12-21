# 7B 紧凑 Key 缓存的直接解码

5.0116% 减参检查点与同样使用 CUDA Graph 的固定全宽 FlashAttention 比较，在 8K 批量 1 下节省 16.60% 常驻 KV，单步由 10.33 ms 增至 10.89 ms。[固定缓存对照](static_packed_decode.md)

固定 OLMo 3 7B 的同一份 Q/K 裁剪检查点。长前缀使用 PG-19 验证书籍的固定文本，解码使用相同的后续文本 token，以便在各路径间逐步配对。每条路径交替执行，使用 CUDA 事件测单步耗时。权重构造、模型参数和 Value 缓存保持同一配置。[裁剪和检查点来源](README.md)

## 从缓存到注意力

每个 Key 头只存有至少一个有效坐标的完整 RoPE 平面，头间的有效宽度可以不同。每层用偏移表在压紧的缓存里找到当前头的范围，Query 只取相同的局部坐标。GQA 中共享一个 Key 头的多个 Query 头复用同一个范围。CUDA 逐区间计算分数、分母和加权 Value，再在第二阶段按稳定的 softmax 权重合并。单 token 解码时无需建立覆盖全序列的稠密 Key 张量。预填充和不符合当前 CUDA 形状条件的请求仍走原注意力接口。

可选的融合算子把缩小后的投影、原维度 RMS 分母、增益和坐标恢复合在一次归一化调用。低秩补偿仍用原有舍入顺序，先将辅助能量的平方根转换为模型精度，再用于 RMS。区间合并用的是已有 Flash-Decoding 思路。已有 RAP、RACE 等方法也使用整平面或可执行的紧凑注意力。本项目的裁剪信号来自训练完成后的 Q/K 增益和权重分母统计。[Flash-Decoding](https://pytorch.org/blog/flash-decoding/) · [RAP](https://arxiv.org/abs/2602.02599) · [RACE](https://arxiv.org/abs/2610.28385)

## 真实权重上的执行结果

| 前缀 | 批量 | 展开 Key，ms/步 | 直接计算，ms/步 | 直接计算及融合 RMS，ms/步 |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1 | 32.16 | 33.49 | **25.74** |
| 4,096 | 1 | 33.91 | 33.95 | **26.37** |
| 8,192 | 1 | 34.46 | 34.05 | **25.82** |
| 4,096 | 2 | 89.22 | — | **29.52** |
| 8,192 | 2 | 86.90 | — | **31.75** |

在同一 7B 检查点、批量 1 的三组设置中，融合 RMS 后相对展开 Key 的时延下降 **20.0%–25.1%**。单独替换注意力计算在本次设备与输入上的时延接近展开路径。批量 2 的展开路径耗时波动较大，两项数字仅代表该批次。稠密缓存原模型的单独批次数据随报告保存。[批量 1 及逐步结果](packed_decode_batch1.json) · [批量 2 的同行对照](packed_decode_batch2.json) · [原模型独立批次](packed_decode_teacher_batch2.json)

按原训练策略仅在全局层保留 YaRN 后，在同一份裁剪权重和 8,192 token 前缀上重复了批量 1 测量。展开 Key 为 **33.18 ms/步**，直接计算为 34.13 ms/步，融合 RMS 后为 **26.45 ms/步**。20 个计时位置的首选 token 与同口径稠密缓存全部相同。[分层 RoPE 下的复测](packed_decode_layer_rope_8192.json)

批量 1 的 8,192 token 设置中，稠密 KV 常驻存储为 2,563.50 MiB，紧凑缓存为 2,331.82 MiB。融合路径相对同一权重的稠密缓存，24 步首选 token 有 23 步一致，平均 KL 为 0.000602。批量 2 的同长度设置中，相对展开路径的 32 步首选都一致。每个 8,192 token 批量 1 运行中，预填充的 32 层执行了稠密临时重建，随后 28 个解码位置共 896 次直接计算。算子测试覆盖了 GQA、各头不同宽度、空 Key 头以及布尔和加性掩码。[CUDA 算子](../../src/drydistill/packed_attention_kernels.py) · [模型入口](../../src/drydistill/packed_decode.py) · [CUDA 回归测试](../../tests/test_packed_decode.py)

## 复跑

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python scripts/prepare_pg19.py --split validation --output data/pg19_long --characters 45056
python scripts/packed_decode_benchmark.py --model artifacts/query_compact_qk/qk_gain_r16 \
  --data data/pg19_long --lengths 1024 4096 8192 --device cuda:2 --fuse-norm \
  --output results/packed_decode/long_fused.json
```

批量 2 可运行 `--batch 2 --pair-only --steps 16`，避免在同一设备同时保留四份长缓存。使用 `--dense-only` 可评分未裁剪原模型。解码时延和模型的长上下文行为分别测量。[8K 反事实检索](long_retrieval/README.md)
