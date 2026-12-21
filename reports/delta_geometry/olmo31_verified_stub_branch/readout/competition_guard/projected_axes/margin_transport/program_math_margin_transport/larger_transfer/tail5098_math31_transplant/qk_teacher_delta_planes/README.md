# 原 5.098% Math3.1 分差件的同预算 Q/K 权重对照

在原生 5.098% 分差模型的 **6,925,971,456** 个参数预算下，使用 OLMo Base 与目标 Math3.1 稠密教师的同坐标 Q/K 权重和 RMS 增益。保持两次评测可使用同一分词器、完整 BF16 输出头、FFN 和其余权重。构造只读权重与已锁定的结构配置，零样本、零模型前向、零反向。

## 固定换位规则

一个旋转平面包含同一注意力头的相隔 64 的两个坐标。每个候选交换在同层同头同时移动 Q 和 K，恢复一个四行原本全删的平面，换出一个四行原本全留的平面。保留每个头和每层的 Q/K 行数、各层 FFN 宽度及原 8+1 RMS 补偿秩。原来只有一半活跃的平面继续各自保持原支持。

把平面的 Q/K 两行分别乘原生归一化增益。对相对 RoPE 相位的余弦项和正弦项取均方，计算 Math3.1 和 Base 的双线性注意力算子差值能量。按目标层 Q/K 原始平方能量乘积归一化。每个可用头贪心取一个交换，要求恢复项的差值能量大于换出项，直接 Math3.1 双线性能量也至少相同。以差值能量净增从大到小冻结 **256** 项。

1,024 个层×头中有 **505** 个通过预设条件，实际选择覆盖 **28** 层。Q 与 K 各恢复 **512** 行、换出 **512** 行；其余支持不动。所恢复坐标的差值能量总和为 **1.5750×10⁻¹⁰**，是换出坐标的 **2.3341 倍**；直接 Math3.1 能量为换出坐标的 **2.3870 倍**。数值是纯权重的算子代理，采用实际隐状态的生成效果由独立复评决定。

[选择协议](protocol.json) · [冻结交换位置、逐项分数和完整映射](selection.json) · [原 5.098% 分差物理基线](../checkpoints.json)

## 复现

```
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m scripts.select_olmo31_tail5098_delta_planes select
.venv/bin/python -m scripts.export_olmo31_tail5098_delta_planes export
```

选图依靠 CPU。GPU 7 只用来按原公式重建支持发生变化的 Q/K 投影、弃位增益和相同秩的分母补偿。

## 物理实物与逐位核对

`margin_math31_tail5098_teacher_delta_planes` 已冷载并重计 **6,925,971,456** 个 BF16 参数，独立目录共 **13,864,033,307** 字节。验证全部 **355** 张张量，只有 112 张所选的 Q/K 投影及增益发生变化，**243** 张与原 5.098% Math3.1 分差件逐位一致，包括完整输出头。两侧 28 个受影响投影中，删除的增益加权行能量份额均下降，Q/K 的逐层中位变化为 **−0.08974 / −0.07968 个百分点**。这次结构交换同时改变了 teacher-delta 与直接投影能量两种代理。 [构造协议](construction.json) · [实物与逐层审计](checkpoints.json)
