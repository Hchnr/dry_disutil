# 组合读出在冻结的 36 道程序上的同卡复验

旧 16 道程序的组合修复及完整物理逐位检查结束后，冻结两份已经写盘的实物。对照为已修复第一道旧题的 `causal_readout`，候选为叠加五词元修复的 `joint_suffix_readout`。两份实物都在 GPU5 重新生成；本轮只读取原题册的 36 道代码题，沿用原顺序、静态左填充 B8、Transformers BF16 SDPA、分层 RoPE、原生缓存、贪心、1,536 词元上限及同一实际隔离执行评分。 [冻结补充协议](protocol.json) · [旧16组合与字节审计](../README.md) · [原 36 题评分协议](../../physical_compression_transfer_kl_budget_fresh_holdout/protocol.json)

严格正确须通过原程序断言并实际自然 EOS。完整序列比较含全部生成 ID、实际终止 ID 和停止原因。配对区间按同题重采样 20,000 次。登记发生在旧 16 结果观察后，题目、物理权重和提示已锁定。

## 实际生成结果

两份实物各自全新生成 36 道题，全部自然 EOS。父实物通过 **11/36**，组合读出也通过 **11/36**，通过题号逐道相同。严格正确率的配对差为 **0 个百分点［0，0］**，来自这 36 道题的差值逐题为零。两份模型有 **30/36** 条输出在全部生成 ID、真实终止 ID 和停止原因上完全相同。其余六条生成有所变化，各自的断言通过状态都相同。 [配对结果与更改题号](paired.json) · [父物理完成收据](causal_readout_completion.json) · [组合实体完成收据](joint_suffix_readout_completion.json)

## 复现

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 \
  OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:. \
  .venv/bin/python -m scripts.eval_olmo3_composed_suffix_fixed_code
```
