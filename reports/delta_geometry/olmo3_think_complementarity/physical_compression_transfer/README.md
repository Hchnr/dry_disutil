# 把单教师的物理压缩结构迁到 7B 融合权重

先固定已在独立 80 题评测的 `interpolate_75`，以已通过正文、六语和通用门的单教师 7B 实物提供结构。两个新的学生都保持 32 层、4096 残差宽度、原逻辑词表及完整融合输出头，实物均为 **6,849,500,672** 个 BF16 参数。相对 7,298,011,136 参数的融合模型少 **448,510,464**，即 **6.14565%**。本轮只读取权重、配置和构造凭据，读取构造文本、学生及教师前向、梯度更新均为零。现有词表与主干结构在源项目有各自的历史筛选成本。[原单教师实物](../../../query_compact/olmo3_vocab_paired_parent/real_attention_swap/README.md) · [融合权重封存评测](../reserved_closed_panel/README.md) · [新构造锁](protocol.json)

输入端保留 **79,030** 个融合精确词元行，包括 11 个保留别名行。对其余 21,248 行，从原结构继承两个精确参照的 ID，再从融合嵌入解参照系数与 384 维共享残差。实际 BF16 重建的尾部相对 L2 为 **0.7769**。FFN 只裁掉原单教师实体已经物理裁掉的对应通道，17 个层的索引从单教师原始 gate、up、down 实物验证。V、O、主干归一化和融合输出头逐值复制。两个实物写盘后所有张量逐项回读。[继承 Q/K 支持实物](transferred_support.json) · [重选 Q/K 支持实物](rewritten_qk.json)

Q/K 的一臂继承原单教师的保留坐标，另一臂按融合权重重选。代理假设行响应相关性可以忽略，用各行权重平方范数及 Q/K 归一化增益平方的乘积近似贡献，再对实际局部和全局 RoPE 的 2,048 个相对偏移取均值。保持每层每头 Q 和 K 各自的保留行数，交替择优。两臂都用融合权重重拟合被删方向的 8 个低秩 RMS 行及 1 个对角尾行。重选实际换了 **3,625 个 Q 行、3,683 个 K 行**，各层代理保留能量的中位数由 **98.84% 到 99.29%**。这是权重代理，同一项目早期真实激活实验已发现代理改善和原生指标可能分离。[计算与复跑入口](../../../../scripts/olmo3_compress_fused_teacher.py) · [原始真实激活对照](../../../query_compact/olmo3_vocab_paired_parent/real_attention_swap/README.md)

## 同题原生自由生成

三份权重均独立重载后，用旧开发题、相同词元、原生 Flash KV、分层 RoPE 与相同贪心路径比较。为使用动态双参照输入查询，三臂均使用无 CUDA Graph 的执行。完整母体的 32 条实际词元和停因与此前已归档的图执行完全一致。严格数学要求正确且自然 EOS，严格程序要求断言执行通过且自然 EOS。[三臂回执与逐题配对](paired_exposed.json)

| 实物 | 参数 | 数学严格 / 16 | 数学正确值 / 16 | 程序严格 / 16 | 两域严格等权 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整融合母体 | 7,298,011,136 | 10 | 10 | 11 | 65.625% |
| 继承原 Q/K 支持 | 6,849,500,672 | 7 | 8 | 12 | 59.375% |
| 按融合权重重选 Q/K | 6,849,500,672 | 8 | 11 | 11 | 59.375% |

继承支持臂新增一道严格程序，原来通过的 11 道全部保住。重选臂通过的程序集合与完整母体相同。所有程序均自然结束。重选臂有 11 道数学写出正确值，其中 3 道触及 2,048 词元上限。两份学生相对母体的严格等权点差均为 **−6.25 个百分点**，配对区间分别为 **［−18.75，+9.38］**、**［−18.75，+6.25］**。重选的局部代理变好，数学严格净增一道、程序少一道，两者等权点分相同。构造未使用新留出做选型。[原生逐题得失与停因](paired_exposed.json)

按原分词器逐词比对首个生成分岔前的共同输入。数学的 16 条轨迹均分岔，继承和重选两臂分别有 **15/16 和 14/16** 在首个分岔前尚未使用任何低秩输入行。两臂丢失的严格数学题分别为 4 道和 3 道，首个分岔前全部使用精确输入行。这些首分岔可以从主干变化和对应数值路径查起。相比之下，程序中发生分岔的 10 条和 11 条轨迹在首个分岔前均曾使用低秩输入行，词元命中本身无法区分各模块的贡献。[共同前缀和词元行审计](vocabulary_prefix_audit.json)

## 复跑

从仓库根目录运行，使用原登记的单教师实物与融合母体。设备参数可改为未被其他任务占用的 GPU。

```bash
export PYTHONPATH=.:scripts:src HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/olmo3_compress_fused_teacher.py build --gpu 0
.venv/bin/python scripts/olmo3_compress_fused_teacher.py evaluate --gpu 0 --role transferred_support
.venv/bin/python scripts/olmo3_compress_fused_teacher.py evaluate --gpu 0 --role rewritten_qk
.venv/bin/python scripts/olmo3_compress_fused_teacher.py evaluate --gpu 0 --role dense_parent
```
