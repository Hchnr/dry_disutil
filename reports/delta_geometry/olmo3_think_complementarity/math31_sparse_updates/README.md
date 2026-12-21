# Math3.1 同预算选择专长权重增量

在完全相同的 OLMo 3 7B 基座与 Math3.1 坐标间，计算原生 BF16 权重差。32 层的 224 个 Q/K/V/O 与 FFN 线性矩阵中，每张保留其已变化坐标的五分之一，向下取整。在所有候选里，保留的位置都写入完全相同的 Math3.1 数值，其余位置回到基座。输入嵌入、输出头和归一化统一用完整 Math3.1 权重。三臂各保留 **604,142,015** 个实际主干更新坐标，全部保持原来的 **7,298,011,136** 个物理参数。构造只读权重，未使用文本、模型前向或梯度。[冻结实验设计](protocol.json) · [逐矩阵选位成本和能量](support.json) · [实现](../../../../scripts/eval_olmo3_math31_sparse_updates.py)

| 选择依据 | 主干增量平方能量保留率 |
| --- | ---: |
| 在已变化位置中保留基座绝对权重最大的坐标 | **44.83%** |
| 在已变化位置中保留绝对变化最大的坐标 | **57.36%** |
| 在已变化位置中固定种子均匀选择 | **20.00%** |

此处三臂都先排除了零增量，再做等数量的选择。早期以全部坐标为候选的基座权重尾部统计使用了不同分母。物理检查点的当前权重内容以各臂散列为准，附带的 `source.json` 记录原始教师的下载来源。[基座全坐标分布](../full_weight_geometry/README.md) · [基座绝对值实体](base_magnitude.json) · [增量绝对值实体](update_magnitude.json) · [均匀选择实体](uniform.json)

集中程度因投影而异。同样保留五分之一的实际更新，绝对增量法在 Q/K 分别保留 **68.73% 和 69.30%** 的增量能量，在三个 FFN 投影各保留约 **55.5%–55.7%**。三个 FFN 投影合占全部主干增量平方和的 **68.18%**，仍是总改动最大的部件。

## 固定题原生生成

原先已经使用的 16 道数学题维持原提示及批处理，统一从整模型 BF16 权重严格重载，使用原生贪心和 2,048 个生成词元上限。成功要求最终值正确且真实 EOS。完整 Math3.1 为原协议已有收据。[逐题配对、三臂完整原始收据摘要](paired.json)

| 权重映射 | 最终值正确 | 自然结束 | 严格通过 |
| --- | ---: | ---: | ---: |
| 完整 Math3.1 | 12/16 | 12/16 | **12/16** |
| 基座绝对权重 | 12/16 | 12/16 | **12/16** |
| 绝对权重增量 | 13/16 | 13/16 | **13/16** |
| 均匀选择 | 9/16 | 11/16 | **9/16** |

相对均匀选择，绝对增量臂多答对四道且没有交换掉通过题，配对差 **+25.00 个百分点［+6.25，+50.00］**。四道不一致题的双侧精确配对检验为 **p=0.125**。相对基座绝对权重和完整教师，各多答对一道，两个配对区间均为 **［0，+18.75］个百分点**。在这组旧题上按增量选择的点分高于同预算随机子集，样本仍不足以确认超过完整教师，也未覆盖代码或正文。

固定 64 道公开测试题上，四个已生成实物分别取得绝对增量 **36/64**、基座绝对权重 **38/64**、均匀选择 **33/64**、完整 Math3.1 **32/64**。绝对增量的数学点分在这组题低于按基座权重选择，六对严格比较的区间均跨零。增量平方能量的顺序在两次真实生成中没有稳定对应任务名次。[冻结协议与全配对](frozen_public_math64/README.md)

## 复跑

从库根目录执行。已存在的实物目录可直接用于评测。三臂可在不同空闲 GPU 上同时评测。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1 PYTHONPATH=.:src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/eval_olmo3_math31_sparse_updates.py build --gpu 0
.venv/bin/python scripts/eval_olmo3_math31_sparse_updates.py evaluate --role base_magnitude --gpu 0
.venv/bin/python scripts/eval_olmo3_math31_sparse_updates.py evaluate --role update_magnitude --gpu 1
.venv/bin/python scripts/eval_olmo3_math31_sparse_updates.py evaluate --role uniform --gpu 2
.venv/bin/python scripts/eval_olmo3_math31_sparse_updates.py compare
```
