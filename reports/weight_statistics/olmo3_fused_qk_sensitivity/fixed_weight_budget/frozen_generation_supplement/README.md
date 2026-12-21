# 纯权重压缩实体的 64 道数学与 36 道程序补充评测

固定纯权重实体 `gain_weighted_20480`，实际 6,933,386,752 个 BF16 参数，减参 4.99622%。构造包含零词元、零模型前向和零梯度更新。原 64 数学、36 程序题的冻结题号、输入词元、次序和原生评分入口直接复用。完整融合母体和同参真实状态 KL 实体沿用原题册经校验的轨迹，两条对照无需重新生成。补充登记时，原两条对照的汇总结果已发布。固定新候选和冻结题册，补充结果用于描述性配对比较。 [独立补充协议](protocol.json) · [原 64+36 题册与生成](../../../../delta_geometry/olmo3_think_complementarity/physical_compression_transfer_kl_budget_fresh_holdout/README.md) · [候选实物与正文](../README.md)

运行使用同 tokenizer、BF16 原生 Flash KV、分层 RoPE、batch 8 贪心，数学和程序分别最多生成 2,048 与 1,536 个 token。严格通过要求实际精确值判对或同一隔离环境运行断言通过，且出现真实 EOS。区间沿用原每域逐题配对与两个域等权的 20,000 次重采样方式，百分比差为百分点。 [原评分协议](../../../../delta_geometry/olmo3_think_complementarity/physical_compression_transfer_kl_budget_fresh_holdout/protocol.json)

## 原 Flash KV 路径的前置检查

纯权重实体在 CUDA 5 和 6 的相同第一道代码提示上重复触发原门槛，未开始生成题册。首步预填最大比较使用的相对向量范数差为 2.7021%，下一步 Flash 缓存对完整 SDPA 为 6.7401%，超过 6% 阈值。另做同模型、同提示的缓存诊断，Flash KV 相对 SDPA 同缓存为 2.7350%，且同缓存前 3 名词元和对应 BF16 logits 一致。SDPA 自身的有缓存与完整前向差为 4.5619%，低于原检查启用同缓存例外所需的 6%。原门槛仍未通过。 CUDA 5 失败记录（本地文件 `reports/weight_statistics/olmo3_fused_qk_sensitivity/fixed_weight_budget/frozen_generation_supplement/flash_gpu5_failure.log`） · CUDA 6 失败记录（本地文件 `reports/weight_statistics/olmo3_fused_qk_sensitivity/fixed_weight_budget/frozen_generation_supplement/flash_gpu6_failure.log`） · [精确前置诊断](flash_preflight_diagnostic.json)

另起完整母体、真实状态 KL 和纯权重三实体的统一 Transformers SDPA 评测。对照也使用这次 SDPA 的新轨迹。 [SDPA 补充协议](canonical_sdpa/protocol.json)

## 复现

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 \
  OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:. \
  .venv/bin/python -m scripts.eval_olmo3_gain_weighted_panel run --gpu 5
```
