# OLMo 3 32B 秩 256 与秩 128 输出层的独立计时

在同一张 NVIDIA H100 80GB HBM3 上，使用现有的 `stored_head` 加载已封存的秩 256 风险加权输出层和 C4 训练秩 128 输出层。加载器校验实际输出分片和逻辑编号布局的 SHA-256。两者同时驻留 GPU，稠密保留行、词表排列、锚点编号与增益完全相同。秩 128 少存 1,703,936 个 BF16 参数，输出分片由 949,858,744 降到 946,450,872 字节，节省 3.25 MiB。 [原始记录](isolated_head_benchmark_gpu0.json)

| 输入形状（批大小 × 位置） | 秩 256 中位数，μs | 秩 128 中位数，μs | 配对时延变化，95% 区间 |
| --- | ---: | ---: | ---: |
| 1 × 1 | 429.576 | 428.578 | −0.254% [−0.301%, −0.201%] |
| 4 × 1 | 465.464 | 463.892 | −0.349% [−0.398%, −0.266%] |
| 1 × 128 | 700.171 | 698.709 | −0.219% [−0.249%, −0.183%] |
| 4 × 128 | 2,421.720 | 2,419.008 | −0.148% [−0.161%, −0.119%] |

每种形状共 20 轮交错预热和 64 对计时。两臂复用同一份固定种子的合成 BF16 隐藏态，交替执行顺序。CUDA 事件覆盖每个计时段内重复调用的原生输出层。两臂均输出全量 100,278 个逻辑词元的有限 BF16 logits。区间对每对时延的相对变化取中位数，并在同次运行的计时对内重采样。原生输出层在这组固定形状下节省约 1.0 到 2.7 μs。测量范围为输出层，整模首词时延和吞吐未评测。

## 复跑

从仓库根目录使用已有 CUDA PyTorch、NumPy 和 safetensors 的项目 Python 环境。脚本复用 GPU 0 的标准设备锁，以及以下两个已封存的本地实体。

```text
/tmp/dry_disutil_20261218/olmo32b/quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/rank256_context_risk/rank256_risk
/tmp/dry_disutil_20261218/olmo32b/quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits/rank128_c4_train_tail/rank128_stratified_c4_tail
```

```bash
PYTHONPATH=src:scripts:. CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  .venv/bin/python -u scripts/bench_olmo32b_rank128_c4_head.py
```

复跑将结果写至 `/tmp/dry_disutil_20261218/rank128_c4_isolated_head_benchmark_gpu0.json`。 [计时代码](../../../../../../../../scripts/bench_olmo32b_rank128_c4_head.py)
