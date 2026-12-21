# K 补齐与原参数共享一份存储

同一 6.14565% OLMo3 实体独立加载后，在任何 Q/K 运行时和图建立之前挪动各层 K Parameter 的 backing。Parameter 仍是原长度的连续视图，近似预填在同一 backing 上取较长的连续视图。原 Parameter 最后一行是 RMS 对角修复，位置留在第一个被丢弃的 GEMM 输出行，恢复只读取原 K 坐标与原八个线性修复行。这个安排让 RMS 所需的原矩阵无须复制，其余额外行仍全零。 [实现](../../../../../../src/drydistill/olmo3_b2_padded_k_alias.py) · [冻结协议（公开摘要）](protocol.public.json) · [先前 680 MiB 近似路径](../README.md) · [核对入口](../../../../../../scripts/bench_olmo_b2_aliased_k_padding.py)

原生 eager 在重绑前后按相同强制和自由条件对照。两个近似实现另外在同一 C4 的第 1、16、32 层检查真实状态下的 Q/K，再做固定、交换两行固定、复位自由输出的完整词表 BF16 logits、ID 和有效 K/V 对照。同一归档的旧补零运行时还提供 ID 及 K/V 指纹作为独立来源。旧材料化补齐与共享补齐使用同样的 Hopper GEMM 形状，原生逐位验收与之前的近似质量门继续用各自原口径。
