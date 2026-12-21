# 保留完整 Q/K 的融合压缩权重包

从实减 6.14565% 的实体出发，把 64 个 Q/K 投影和 64 份 Q/K 归一化增益逐值换回完整融合母体。输入双参照词表、17 层裁剪后的 FFN、完整融合输出头和其余权重均保持。写盘后逐张量回读。最终是一个 **7,215,248,896** 参数的 BF16 包，物理少 **82,762,240** 个参数，约 **1.134%**。输出包含原分词器、结构和原生输入加载凭据，推理不依赖教师模型前向。[物理包回执](restore_qk_physical.json) · [项目原生加载器](../../../../src/drydistill/olmo_vocab_paired_parent.py)

恢复范围来自已曝光开发题的四格组件对照。初始写盘只读权重和原有结构，没有新增构造文本或梯度更新。复核使用同一组 16 道数学和 16 道闭合程序及相同贪心解码，属于构造复现，独立留出没有进入本轮。[选择依据和四格逐题](../physical_compression_transfer_component_audit/README.md) · [固定源锁](protocol.json)

独立重载新权重包后，全部 **32 条**实际生成词元和停因均逐条复现内存反事实。严格数学 **10/16**、程序 **12/16**。完整融合母体同题为 **10/16、11/16**。数学总通过数相同，逐题有一赢一输。程序保住母体的 11 道成功并新增一道，全部 16 条真实自然结束。[独立重载验证](verification.json) · [实际评分收据](restore_qk_physical_scores.json)

## 导出和评测

在仓库根目录，从已登记的压缩实体和完整融合母体进行首次写盘。后续重载可直接使用第二条命令。

```bash
export PYTHONPATH=.:scripts:src HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/olmo3_export_fused_without_qk_pruning.py build
.venv/bin/python scripts/olmo3_export_fused_without_qk_pruning.py evaluate --gpu 0
```

[导出入口](../../../../scripts/olmo3_export_fused_without_qk_pruning.py)
