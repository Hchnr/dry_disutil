# 新版 Math 数学增量与 Code 逐轴保护的等参数融合

固定 32+32 开发题上，原 Code 和新版 Math 的数学数字提取并集为 23/32，真实代码执行并集为 15/32。本轮构造两个 **7,298,011,136** 参数的静态 BF16 检查点，检验新版 Math 的数学增量能否转移，以及去掉它与 Code 更新平行的分量是否有利于保住已有能力。[完整教师逐题互补证据](math_code_revision_diagnostic.md)

## 预锁构造

三个源检查点共用同一公共底座。以原 Code 权重 $W_C$ 为锚，对每个选中投影定义 $d_C=W_C-W_0$ 和 $d_M=W_M-W_0$，其中 $W_M$ 为新版 Math。仅修改每层注意力的 Q、K、V、O 与 FFN 的 gate、up、down，共 224 张投影。词表输入、归一化和输出头沿用原 Code，131 张其余张量都按原值写回并与原张量核验位级一致。[源码和冻结配置](../../scripts/math_code_axis_merge.py) · [锁定的剂量、轴与源指纹](math_code_axis_merge_lock.json)

- **任务算术对照 A** 使用 $W_C + 0.5d_M$。这是固定系数的任务增量相加，用作同一投影范围的对照。[Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089)
- **逐轴保护 B** 以 Q、K、V、gate、up 的各行和 O、down 的各列为向量，在 Code 增量可信的轴上计算 $d_M^\perp=d_M-\frac{\langle d_M,d_C\rangle}{\|d_C\|_2^2}d_C$，再写入 $W_C+0.5d_M^\perp$。可信要求原 Code 相对底座的 BF16 实变坐标至少 8 个，增量范数超过底座轴范数乘 FP32 机器精度。其余轴沿用未投影数学增量。

两臂的剂量系数相同。投影会移除部分数学增量能量，因此记录 FP32 计划位移、落盘 BF16 位移和舍入误差，也分别量化计划与实际位移沿可信 Code 轴的平方能量。两个检查点均使用零校准词元，在原 32 道 GSM8K 和 32 道 MBPP 上沿用 BF16 分层 RoPE、贪心生成、24 批、512/384 预算和原执行验证。两位完整教师沿用已校验的同协议归档。[诊断和逐题输入锁（公开摘要）](math_code_revision_diagnostic_lock.public.json)

## BF16 落盘改变了实际投影

两臂各核查 355 张同形 BF16 张量，其中 131 张固定权重均与原 Code 位级一致。每个候选的 224 个投影共包含 1,581,056 个行或列方向，其中 1,579,274 个满足可信条件。两检查点均完整写盘后验了分片哈希并真实加载。[位级核对](math_code_axis_merge_tensor_audit.json)

| 位移平方能量，汇总 224 投影 | 任务算术 A | 逐轴保护 B |
| --- | ---: | ---: |
| FP32 计划位移 | 4.100328 | 4.087956 |
| 计划位移沿可信 Code 轴 | 0.012371 | 约 0 |
| 实际 BF16 位移 | 6.309893 | 6.151148 |
| 实际位移沿可信 Code 轴 | 0.012994 | 0.158922 |

Math 半步的原始 FP32 位移仅约 **0.30%** 沿可信 Code 轴。B 几乎完全移除这部分计划位移，写成 BF16 后该轴上的平方能量却达到 A 的 **12.23 倍**，分别占各自实际位移的 **2.58%** 和 **0.21%**。[成对位移结果](math_code_axis_merge_scores.json)

抽查第一层 Q、第 16 层 gate 和最后一层 down。在两臂写成不同 BF16 值的坐标中，分别有 **60.19%**、**94.35%** 和 **92.60%** 的 A 目标恰好位于两个相邻可存值的中点，三个矩阵合计 **81.06%**。构造时的小幅正交修正足以改变这些中点附近的舍入方向。用 FP32 正交性筛选方法时，实际 BF16 位移仍需要重算。[三张矩阵的中点逐计数](math_code_axis_merge_midpoint_audit.json)

## 实体模型效果

| 每项 32 道 | 原 Code | 新版 Math | A | B |
| --- | ---: | ---: | ---: | ---: |
| 数学原数字提取 | 18 | 17 | 12 | 12 |
| 数学非截断数字正确 | 12 | 16 | 9 | 10 |
| 数学带标准标记正确 | 9 | 0 | 1 | 0 |
| 数学触及长度上限 | 20 | 16 | 23 | 22 |
| MBPP 执行通过 | 13 | 12 | 13 | 13 |

两候选的 13 道代码通过逐题等于原 Code，Math 独有的两道程序都未转移。两候选的数学原数字提取均比原 Code 少 **6 道**，相对 Code 同为新增 2 道和丢失 8 道，净差 **−18.75 个百分点**，配对 95% 区间 [−37.50, 0.00]。Math 原数字提取独有的五道中，两臂均取回同一道。B 比 A 多正常完成 `gsm_diag-941`，同时少在截断时命中 `gsm_diag-171`，原数字提取总数不变。数学原数字与代码执行等权，两候选均为 **39.06%**，原 Code 为 **48.44%**。两臂都低于预锁开发门槛 17/32 数学和 14/32 代码，本轮未进入正式验证。[逐题结果、两种结束统计和输出摘要](math_code_axis_merge_scores.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.math_code_axis_merge freeze
.venv/bin/python -m scripts.math_code_axis_merge export math31-code-task-half --device cuda:5
.venv/bin/python -m scripts.math_code_axis_merge export math31-code-axis-half --device cuda:6
.venv/bin/python -m scripts.math_code_axis_merge run math31-code-task-half --device cuda:5
.venv/bin/python -m scripts.math_code_axis_merge run math31-code-axis-half --device cuda:6
.venv/bin/python -m scripts.math_code_axis_merge report
.venv/bin/python -m scripts.math_code_axis_merge_audit
~~~

完整响应与检查点摘要位于 `results/ifeval_fusion/math_code_axis_merge/`。检查点保存在 `/tmp/dry_disutil_20261218/math_code_axis_merge/`，可用预锁配置和三个已验证源复建。
