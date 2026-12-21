# OLMo 3 7B 原词表容量不变的跨平面交换

在原项目通用验收通过的双参照 rank 384 实体内，交换 **198** 个完整 RoPE 平面。每次用本层本头的两个 Q、两个 K 活跃行换回同头四个缺失行。原位移除与恢复各 **792** 行。两份参照、rank 384 词表、输出头、FFN 逐位保持原样，每头每个投影的行数相同。新实体按原容量重算新掩码的八条线性 RMS 尾与一条非负对角尾，仍为 **6,849,500,672** 个 BF16 参数，相对原教师减参 **6.14565%**。原生保存逐值回读，构造没有新增校准词元或模型前后向。[固定源实体与通用评测](../README.md) · [物理回执](construction.json)

## 无数据选择

本轮直接累计同一头内全部保留、缺失和部分保留平面对真实教师 Q/K 行的相关项。设 $m$ 是稠密与当前掩码之间的缺失双线性项标记，$C$ 由增益加权的实际教师行 Gram、原生逐层 RoPE 的相位交叉矩及各向同性输入的 RMS 近似给出，预测误差为 $m^\top C m$。交换恢复 $a$、移除 $r$，误差变化为 $2\Delta m^\top C m+\Delta m^\top C\Delta m$。要求 512 和 2,048 词元的两种因果距离先验都改善。每头只留一个最优交换，再按两种长度的较小改善取前 198 个。独立显式旋转及稠密点积 Frobenius 核对也复现了二次式的边际变化。[冻结算法、数据与预算（公开摘要）](protocol.public.json) · [交换名单与逐头误差](selection.json)

原模型支持 **383,955** 个同头完整平面配对。两种长度同时改善的有 **10,730** 对，分布于 **557** 个头。最终锁定 198 组，在代理下的平方误差分别减少 **6.9285% 和 6.9963%**。独立逐平面排序选出相同的 **180/198** 组和 **191/198** 个头。选定组的跨平面项只占预测改善的 **2.49% 和 2.19%**。这些数值限制了把结果归因给少数跨平面排序变化的解释。[独立排序对照](diagonal_counterfactual.json)

## 原生 C4 结果

新 C4 从本地验证第 2 分片固定哈希选择 **96 篇、133,829 个目标词元**。排除 **4,037** 个既有主机，与上一轮 C4 的主机和正文 SHA 交集均为零。本轮三个原生权重同文测量。旧困难 C4 和上一轮已冻结的 C4 独立复测新实体，教师和原 rank 384 复用已核验的同文记录。表中是 10,000 次同文配对 bootstrap 的 95% 区间。

| 正文 | 同参交换相对原 rank 384 | 同参交换相对原教师 |
| --- | ---: | ---: |
| 本轮新 C4，96 篇 | **+0.07760% [+0.04823%, +0.10682%]** | +1.07468% [+0.91136%, +1.23461%] |
| 上轮独立 C4，96 篇 | **+0.07204% [+0.04030%, +0.10365%]** | +1.09655% [+0.91820%, +1.27493%] |
| 困难 C4，128 篇 | **+0.09490% [+0.06357%, +0.13146%]** | +1.60151% [+1.18074%, +2.13056%] |

**三组都测得可区分的退化。** 新 C4 的 +2% 教师相对门槛通过，但同等参数下原模型更好，困难 C4 的教师相对上界也仍超出 +2%。上轮额外恢复 Q/K 平面时测得恢复本身有收益。本轮保留全词表容量，交换同时移除旧平面并恢复新平面。独立输入下的整头 Q/K 近似误差即使降低，也不足以判定这些活跃行在真实语言分布上的保留价值。[逐篇损失](per_document.csv) · [同文变化表](summary.csv) · [上一轮新增 RoPE 平面](../rope_plane_exchange/README.md)

## 复核

原生检查点保存在构造回执所列独立目录。以下命令读取冻结检查点与各组数据。

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
flock /tmp/dry_disutil_20261218/cuda2.lease bash -c '
  for role in rank384_crossplane rank384 teacher; do
    .venv/bin/python scripts/eval_olmo_paired_parent_crossplane.py score --device cuda:2 --role "$role" || exit
  done
'
.venv/bin/python scripts/eval_olmo_paired_parent_crossplane.py report
CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/audit_olmo_crossplane_diagonal_control.py
~~~

[候选构造和任务评分](../../../../scripts/eval_olmo_paired_parent_crossplane.py) · [CPU 独立排序对照](../../../../scripts/audit_olmo_crossplane_diagonal_control.py) · [配对回执](quality.json)
