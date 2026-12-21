# 已验收秩 1,280 实体的分段解码兼容性

严格加载已通过开发、独立正文和原通用的 `guarded_refit_1280`，实物为 30,805,942,528 个 BF16 参数，相对完整教师减参 4.428866446%。使用原两张 H100 的第 32 层切分，复用分层 RoPE、确定性 BF16、原生 SDPA 和动态 KV。它的 Q/K 和 FFN 物理形状及词元映射与先前已通过单行快路径验收的秩 1,515 一致。 [秩 1,280 原通用门](../original_utility/quality_gate_decisions.json) · [原秩 1,515 单行验收](../../../joint_anchor_complement/sequential_gains/pg19_b1_and_shrink_split_decoder/README.md)

单行快检沿用已固定的 PG‑19 10762 的 3,584 个词元提示，实际贪心交付 24 个词元。比较同一实体的原生 eager、静态 gather 和分段图。动态缩批另沿用原两条 3,072-token 提示，让第二行在共交付 8 步后退出，真实索引裁切动态 KV，再用单行图把第一行继续至 24 个输出。全部比较使用同权，协议只采集路径覆盖以及 logits、KV、交付 ID 的逐位验证。 [冻结范围（公开摘要）](protocol.public.json) · [兼容性运行器](../../../../../../../../../../scripts/audit_olmo32b_rank1280_runtime.py)

## 逐位结果

同权静态 gather 和单行分段图相对原生 eager 的两个对照各比较 2,406,672 个 BF16 logits、64 层共 472,776,704 个有效 KV 元素，以及 24 个实际交付 ID，全部逐位相同。单行分段图的实际隐藏缓冲为 1×1×5,120，前段和后段分别回放 1,472 次，双行图调用为零。 [单行逐位结果](b1_parity.json) · [真实图缓冲](buffers.json) · [严格装载](residency.json)

B2→B1 的静态 gather 与分段图对照也逐位一致。结果覆盖裁切前双行缓存的 807,141,376 个元素、续写结束时单行缓存的 405,667,840 个元素、3,208,896 个完整 BF16 logits，以及两行合计 32 个实际交付 ID。前、后图各在双行阶段回放 448 次，在单行阶段回放 1,024 次。两个测试给出了现行实体复用既有解码路径的兼容性证据，范围限于本次固定请求。 [动态缩批逐位结果](mixed_parity.json)

## 复现

在仓库根目录运行，使用已通过原效用门的秩 1,280 实体。脚本锁定 CUDA 设备 5 与 6。

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  PYTHONPATH=src .venv/bin/python scripts/audit_olmo32b_rank1280_runtime.py \
  --output /tmp/drydistill-rank1280-compatibility
```
