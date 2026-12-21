# 谱分组 32B 的并行 split‑K 归约

上一轮 C4 B2 精确路径保留了 10 个带独立 `splitKreduce` 的奇宽 K 投影。真实 CUDA 派发显示，其中 8 个使用 FP32 分片工作区（256×128 CTA，2 或 3 段），2 个使用 BF16 分片工作区（128×128 CTA，5 段）。本轮固定 16×8×8 Tensor Core 指令，把每段写入对应精度的工作区，再按段编号升序用 FP32 加和并最终舍入到 BF16。原逻辑投影和补偿列保持在相同顺序。[上一轮真实派发](../vector_split_projection/c4_b2_1280_independent/projection_admission.json) · [CUDA 分段实现](../../../../../../../../../../scripts/olmo32b_parallel_split_projection.cu) · [归约实现](../../../../../../../../../../scripts/olmo32b_parallel_split_projection.py)

以冻结的两条真实 C4 输入嵌入作为共同状态，发现 2 段原生边界是 2,560，3 段是 1,728 加 1,728 加 1,664，5 段是每段 1,024。对两个 3 段投影，缩短或延长每段会改变成百上千个 BF16 结果，使用正确边界但逆序加和也分别改变 41 和 58 个结果。两个 BF16 工作区在正确分片下升序 FP32 加和逐位一致，每次累加都舍回 BF16 的反事实分别改变 650,609 和 600,050 个结果。正确方案的图内投影加归约耗时在这 10 个实际权重上均减少约 50%–61%。 [共同输入的边界、精度与耗时探针](shared_input_probe.json)

正式比较的两条 C4 前缀沿用上一轮固定的 B2×1,280 工作负载，每条序列实际交付 24 个贪心 token。实际逐层隐藏和独立随机 BF16 输入上的所有有效输出及补偿列都要求逐位一致，且局部 CUDA 图时延降低至少 5%，才注册到完整请求。五臂是同卡完整教师 A/B、同权原生学生、沿用 64 个串行替代的学生、再启用通过门槛的并行 K 归约。 [冻结协议](protocol.json)

10 个投影全部通过门槛。对实际逐层隐藏和独立随机输入，各比较 16,030,720 个 BF16 元素，差异均为 0。两种物理输出布局都逐位一致，最终 10 个都采用 8 对齐的输出步长。10 个投影的局部图内时延中位数之和从 1.995 ms 降至 0.893 ms，减少 55.2%。最大单投影临时工作区为 15,974,400 字节，74 个投影的权重对齐共增加 1,034,240 字节常驻内存。学生保留 4.41016% 的实际减参比例。 [逐投影注册结果](c4_b2_1280_independent/projection_admission.json)

教师 A/A、原生学生与 64 个串行替代、原生学生与 74 个替代这三组逐位审计，每组比较 4,813,344 个完整 BF16 logits、64 层共 341,573,632 个有效 KV 元素和 48 个实际交付 ID，全部一致。完整教师和实体学生同时常驻两张 H100，以第 32 层分割。采用相同确定性配置、分层 RoPE 和原生 SDPA 条件，执行五轮循环平衡计时，共 25 个完整请求。教师 A/A 通过 ±5% 门槛。 [逐位审计](c4_b2_1280_independent/parity.json) · [逐轮计时](c4_b2_1280_independent/rounds.json) · [显存常驻](residency.json)

| 指标 | 完整教师 A/B | 同权原生学生 | 64 个替代 | 74 个替代 | 74 相对 64 的配对变化（95% 区间） | 74 相对教师的配对变化（95% 区间） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 首词中位数 | 322.77 ms | 487.10 ms | 326.83 ms | 325.70 ms | −0.34% [−0.66%, +0.12%] | +0.94% [+0.73%, +1.14%] |
| 整请求中位数 | 2,735.56 ms | 4,477.70 ms | 2,739.92 ms | 2,735.13 ms | +0.10% [−0.68%, +0.47%] | +0.01% [−0.02%, +0.20%] |
| 输出间隔中位数 | 104.77 ms | 173.15 ms | 104.73 ms | 104.51 ms | −0.08% [−0.21%, +0.53%] | −0.28% [−0.50%, +0.25%] |

教师 A/A 的首词配对变化为 −0.10% [−0.14%, +0.43%]，整请求为 +0.07% [−0.17%, +0.24%]。新增内核把真实分段投影的局部时延减半，并让首词中位数下降约 1.13 ms，但相对原 64 投影路径的首词和整请求区间均跨 0。完整学生的整请求与教师接近，首词仍慢约 0.94%。配对变化基于每轮的相对值。 [完整统计](result.json) · [原生派发追踪归档与校验](trace_archive.json)

## 复现

在仓库根目录为 H100（SM90）编译。先按上一轮说明构建串行内核，保留同一教师、谱分组学生及冻结 C4 样本。新 CUDA 模块约 1.48 MB，本次编译约 13 秒，单独计时。正式运行从协议写出到教师与学生共 126.09 GB 的文件校验及加载完成约 233 秒，热请求计时从常驻后开始。并行替代只注册本轮验证的投影、形状和派发族，其他调用沿用既有路径。 [串行内核构建](../vector_split_projection/README.md) · [完整运行器](../../../../../../../../../../scripts/bench_olmo32b_spectral_parallel_split.py)

```bash
base=/tmp/dry_disutil_20261218/olmo32b
cutlass=/usr/local/lib/python3.12/dist-packages/nvidia/mathdx/external/cutlass/include
mkdir -p "$base/spectral_parallel_split"
nvcc -shared -Xcompiler=-fPIC -O3 --expt-relaxed-constexpr -arch=sm_90 \
  -I"$cutlass" scripts/olmo32b_parallel_split_projection.cu \
  -o "$base/spectral_parallel_split/parallel_split.so"
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  PYTHONPATH=src .venv/bin/python scripts/bench_olmo32b_spectral_parallel_split.py \
  --parallel-binary "$base/spectral_parallel_split/parallel_split.so" \
  --serial-binary "$base/spectral_vector_split/vector_split.so" \
  --output /tmp/olmo32b-parallel-split-report
```
