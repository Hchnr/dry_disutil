# 正式秩 1,280 实体的精确预填投影

沿用已通过独立正文与原通用效用门槛的实际 30,805,942,528 个 BF16 参数权重，较完整官方教师减参 4.428866446%。复用前次验收的真实 PG‑19 第 10762 号原书单行请求，3,584 个输入 token，实际逐步交付 24 个 greedy token。教师与学生以同一分层 RoPE、原生 SDPA、动态 KV、确定性算术和相同第 32 层切分驻留 GPU 5、6 两张 H100。 [冻结协议（公开摘要）](protocol.public.json) · [此前精确单行运行](../runtime_paired_b1/README.md) · [原通用验收](../original_utility/quality_gate_decisions.json)

预填复用已验证的固定 Tensor Core 指令及原生 split‑K 段数。在每个真实层捕获 Q/K 投影的实际派发，只有进入支持族的奇数宽投影才有候选。对每项并列比较三种实现，分别为原逻辑宽度的标量输出、先以 8 对齐写入再转成连续逻辑输出的向量实现，以及直接保留对齐步长的向量实现。最后一种只向后续恢复及归一化核传递物理宽度，逆索引和低秩载体仍读取原来的有效列，额外填充列无需复制或读取。

预先固定注册条件为实际前缀的逐层输入及另一组固定随机 BF16 输入全部有效输出和补偿列逐位一致，且局部 CUDA 图计时至少快 5%。满足条件的模板选择局部中位数较低者。测试使用两个教师原生对照、两个同权旧分段图对照及一个保留相同解码图的新预填。先通过完整模型的输出、有效 KV 与真实交付逐位门，再对每臂执行一次完整热身和 20 轮平衡交替。报告给同轮对照 A/B 均值及按轮重采样的 95% 区间，以首词时间为主指标。

## 局部投影与逐位验证

128 个投影中有 73 个符合奇宽派发族，包括 39 个 Q 和 34 个 K。73 个都通过局部校验并选择直接保留物理步长的向量版。在实际逐层状态和独立随机输入上各核对 **568,777,216** 个有效 BF16 输出值，含 RMS 补偿列，逐位差均为 0。原生投影和零拷贝版的局部耗时中位数逐投影加总分别为 **64.507 ms 和 21.314 ms**。限制用同一向量内核、显式截取后复制的版本耗时为 **23.318 ms**；取消复制的逐投影相对时延中位数为 **−8.41%**。 [逐投影的派发、误差与局部计时](projection_registration.json) · 真实预填追踪（本地文件 `reports/query_compact/32b_quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/nested_rank1280_guard/guarded_refit_1280/runtime_exact_prefill_b1/native_trace.json.gz`）

原生学生对旧图、旧图 A/A、新预填对旧图和教师 A/A 四组均通过。每组比较全部 **2,406,672 个 BF16 词表 logits、472,776,704 个有效 KV 元素和 24 个真实输出 ID**。每次新预填请求走 73 个注册投影、64 层融合预填及前后各 1,472 次单行解码图回放。额外对齐权重共使用 2,519,040 字节。严格装载用时 227.58 秒，真实轨迹、局部逐位和注册耗时 18.40 秒，配套图初始化耗时 2.38 秒，三者单独记录。 [完整逐位证据](parity.json) · [注册与图初始化](setup.json) · [两模型显存与实物参数](residency.json)

## 双卡同批完整请求

20 轮共 100 个完整请求全部按冻结顺序交付 24 个 token，所有指标的教师和同权学生 A/A 均通过 ±5% 门槛。教师首词 A/A 为 +0.003%［−0.100%，+0.127%］，同权旧图首词 A/A 为 −0.068%［−0.133%，−0.008%］。 [逐轮真实交付与时间](rounds.json) · [完整配对统计](result.json)

| 指标 | 完整教师 A/B | 同权旧分段图 A/B | 新精确预填 + 分段图 | 新路径相对同权旧图（95% 区间） | 新路径相对完整教师（95% 区间） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首词 | 459.780 ms | 501.181 ms | **459.905 ms** | **−8.211%［−8.289%，−8.146%］** | +0.096%［−0.097%，+0.198%］ |
| 整请求 | 2,883.387 ms | 1,444.501 ms | **1,403.727 ms** | −2.830%［−2.855%，−2.812%］ | −51.354%［−51.690%，−51.212%］ |
| 输出间隔中位数 | 105.121 ms | 40.995 ms | 41.005 ms | +0.027%［+0.001%，+0.041%］ | −60.999%［−61.060%，−60.901%］ |
| 输出间隔 P95 | 106.530 ms | 41.107 ms | 41.134 ms | +0.046%［−0.030%，+0.116%］ | −61.405%［−63.387%，−61.033%］ |

同权学生首词少约 41.28 ms，整请求少约 40.77 ms，输出间隔仅差约 0.010 ms。原来约 41.40 ms 的教师首词差，在这条负载上收敛到约 0.13 ms；同轮的教师相对区间跨零。完整教师的热解码绝对间隔随运行批次变化，本表的教师对比均用本轮同卡 A/B。两条同权路径的逐卡峰值请求额外分配中位数均为 1,124.34 / 1,071.05 MiB。注册只覆盖本次真实 `(1, 3584, 5120)` 张量及所验证的 H100 内核派发族。 [逐轮计时、调用覆盖与分配](rounds.json)

## 复现

使用既有 H100 SM90 固定 split‑K 编译产物。构建源和相关二进制哈希均记录在冻结协议中。新输出目录可以保留多次测量。

```bash
build=/tmp/dry_disutil_20261218/olmo32b/spectral_vector_split
cutlass=/usr/local/lib/python3.12/dist-packages/nvidia/mathdx/external/cutlass/include
mkdir -p "$build"
nvcc -shared -Xcompiler=-fPIC -O3 --expt-relaxed-constexpr -arch=sm_90 \
  -I"$cutlass" scripts/olmo32b_vector_split_projection.cu -o "$build/vector_split.so"
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  PYTHONPATH=src .venv/bin/python scripts/bench_olmo32b_rank1280_exact_prefill.py \
  --binary "$build/vector_split.so" --output /tmp/olmo32b-rank1280-exact-prefill
```

[独立运行器](../../../../../../../../../../scripts/bench_olmo32b_rank1280_exact_prefill.py)
