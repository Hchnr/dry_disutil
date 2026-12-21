# 相邻长度复用紧凑投影计划

沿用同分词器、零校准、参数减少 **5.098%** 的 OLMo 3 7B 学生和逐条短优先发布。用相同的提示顺序、入槽规则和预填图划分测两组混合队列。PG-19 学生首批首词中位从 **288.43 ms 降到 268.44 ms**，整队列耗时缩短 **1.15%**。C4 的同模型首批首词中位反而增加 **1.11%**。 [前序首词基线](../olmo3_slot_prefill_wave/README.md)

## 52 毫秒从哪里来

PG-19 前序补验中，学生首批首词中位为 288.41 ms，完整教师为 236.54 ms，两边都按同一提示长度排序并逐条发布。用独立的 Nsight Systems 记录首四条 eager 请求和第五条图回放。用 CUDA 启动 API 的归属时间将每个 GPU 内核或拷贝计入最内层 NVTX 阶段。下表只计首四条 eager 的 GPU 时间，各列为学生减完整教师。第五条图回放的全体 GPU 内核与拷贝耗时差另记。[PG-19 分项](pg19_first_wave_breakdown.json) · [C4 分项](c4_first_wave_breakdown.json) · [探针](../../../scripts/profile_olmo3_neighbor_projection_phases.py)

| 首四条 eager 的 GPU 时间差，ms | PG-19 | C4 |
|---|---:|---:|
| Q/K 线性投影 | +40.004 | +18.520 |
| Q/K 其余恢复、归一化和旋转 | +1.795 | +1.872 |
| K/V 连续化 | +0.011 | -0.007 |
| 其余环写入 | +1.570 | +0.780 |
| SDPA | +0.082 | +0.039 |
| FFN | +0.180 | +0.213 |

在被跟踪的 PG-19 首四条 eager 请求中，教师 Q/K 线性投影合计 14.65 ms，学生 54.66 ms。布局连续化在两边各约 5.28 ms，差约 0.01 ms。即使只给学生免费去掉实际连续化和写环工作，这四条也最多省约 8.73 ms。第五条请求是 2,969 词元的图回放，所有 GPU 内核与拷贝合计差 7.21 ms。插桩数用于归因，首词和端到端数字取自独立的正式计时。

## 复用之前已验收的归约

对原图集未覆盖的四个长度，仅考虑它们相邻长度已经登记的计划。先检查新长度的实际原生 CUDA 启动与计划兼容，再核对一篇独立正文、宽指数随机 BF16 输入和另一篇独立正文的投影输出。要求所有 BF16 位一致，且第一篇上的同卡局部耗时降至少 5%。原始方案缺失、原生启动变化、出错或速度无收益的投影继续走原生路径。注册用的两篇正文与服务文档均分开。[PG-19 资格协议（公开摘要）](pg19_qualification/protocol.public.json) · [C4 资格协议（公开摘要）](c4_qualification/protocol.public.json)

| 语料 | 新长度与登记 Q/K 投影数 | 每队列调用 | FP32 工作区 |
|---|---|---:|---:|
| PG-19 | 712 词元 / 39、1162 词元 / 54、1596 词元 / 54、1836 词元 / 55 | 404 | 63.98 MiB |
| C4 | 262 词元 / 13、396 词元 / 16、562 词元 / 20、828 词元 / 48 | 194 | 63.56 MiB |

每个服务队列都保持八条已知长度图回放和八条 eager 回退。所有路径继续逐条短优先，沿用同一实际解码图与槽位调度。学生只添加获得资格的 eager 投影。原有图仍使用原计划，已登记和新登记共享不超过 64 MiB 的工作区，并读取同一份 BF16 权重。[代码](../../../scripts/bench_olmo3_neighbor_projection.py) · [PG-19 投影](pg19/dispatch.json) · [C4 投影](c4/dispatch.json)

## 真实交付

两组各 16 条自然文本请求，输出上限 19–71 个词元。两组各跑九轮，轮换原学生、计划扩充学生和同样优化的完整教师。首批首词中位以最初入槽的八条请求计算，计时包含实际取词。

| 变化及 95% 配对区间 | PG-19 | C4 |
|---|---:|---:|
| 新学生相对原学生，最早首词 | **+2.00%** [−1.05%, +4.43%]（44.66 / 43.74 ms） | **−0.24%** [−1.30%, +1.60%]（44.28 / 44.26 ms） |
| 新学生相对原学生，首批首词中位 | **−6.97%** [−7.59%, −6.35%]（268.44 / 288.43 ms） | **+1.11%** [+0.66%, +1.36%]（193.35 / 191.42 ms） |
| 新学生相对原学生，首批完成时间 | **−1.84%** [−2.03%, −1.57%] | **+0.53%** [+0.29%, +0.66%] |
| 新学生相对原学生，整队列预填时间 | **−1.99%** [−2.13%, −1.79%] | **+0.67%** [+0.39%, +0.74%] |
| 新学生相对原学生，整队列耗时 | **−1.15%** [−1.24%, −1.00%]（3.63 / 3.67 s） | **+0.29%** [+0.15%, +0.34%]（2.03 / 2.03 s） |
| 新学生相对完整教师，首批首词中位 | **+12.98%** [+12.25%, +14.22%]（268.44 / 236.56 ms） | **+30.68%** [+29.40%, +31.88%]（193.35 / 147.66 ms） |
| 新学生相对完整教师，整队列耗时 | **−5.97%** [−6.05%, −5.92%]（3.63 / 3.86 s） | **−3.80%** [−3.90%, −3.64%]（2.03 / 2.12 s） |
| 新学生相对完整教师，实际交付吞吐 | **+6.35%** [+6.29%, +6.44%] | **+3.95%** [+3.77%, +4.06%] |

PG-19 的收益集中在 1,162、1,596 和 1,836 词元三条首批请求，它们的逐条墙钟约从 51.4、66.3、76.0 ms 降到 45.6、59.0、67.5 ms。712 词元请求的最早首词在统计区间内持平。四种 C4 回退请求为 262–828 词元，单独投影达到速度门槛，实际队列却没有加速。在这两个冻结队列中，逐投影资格和整队列表现需要分开判断。

[PG-19 配对](pg19/result.json) · [C4 配对](c4/result.json) · [PG-19 逐轮](pg19/rounds.json) · [C4 逐轮](c4/rounds.json)

## 精度与质量

每组的两条学生路径逐位复现 **67,386,816 个生成 BF16 logits、672 个实际交付 ID** 和全部 16 条请求在预填结束与生成完成两时点的有效 K/V。完整教师仍采用先前逐位核验的稠密融合、原生 SDPA 与 FlashAttention 解码路径，所有定时结果均与同检查点已验证的交付相同。[PG-19 逐位记录](pg19/parity.json) · [C4 逐位记录](c4/parity.json)

相同混合文档的原生自然续写 PPL 仍是 PG-19 **+2.46%［0.78%, 4.08%］** 和 C4 **+0.49%［−0.69%, 1.62%］**。PG-19 超出 +2% 守门，C4 通过本场景的门槛。[PG-19 原生评分](../olmo3_slot_prefill_pool/pg19/mixed_continuation_ppl.json) · [C4 原生评分](../olmo3_slot_prefill_pool/c4/mixed_continuation_ppl.json)

## 复现

先生成相应语料的定额投影注册目录，传给 `--registry`。下例是 PG-19，C4 使用自己的 GPU、注册、采集和输出目录。[原定额模块与注册](../olmo3_bounded_slot_projection/README.md#复现)

```sh
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/bench_olmo3_neighbor_projection.py --qualify --gpu 6 --domain pg19 \
    --registry /tmp/bounded-pg19-qualification --binary "$build/slot_projection.so" --output /tmp/neighbor-pg19-qualified
.venv/bin/python scripts/bench_olmo3_neighbor_projection.py --gpu 6 --domain pg19 \
    --registry /tmp/bounded-pg19-qualification --binary "$build/slot_projection.so" \
    --neighbors /tmp/neighbor-pg19-qualified --output /tmp/neighbor-pg19-delivery
```

分项跟踪使用 `nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node --export=sqlite`，目标程序为 `scripts/profile_olmo3_neighbor_projection_phases.py`，参数为相应 `--gpu`、`--domain`、`--registry`、`--binary` 和新的 `--output`。按 `CUPTI_ACTIVITY_KIND_RUNTIME.correlationId` 将 GPU kernel 和 memcpy 对应至 CPU Launch 时刻，并使用嵌套的 `phase.*` 范围归属。同一段 GPU 工作归入最内层适用范围。[PG-19 收据](pg19/outcome.json) · [C4 收据](c4/outcome.json)
