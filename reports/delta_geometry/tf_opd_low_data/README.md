# TF-OPD 的少样本闭式融合对照

从同一 OLMo 3 基座的 Math 3.1 和 Code 教师构造一个 **7,298,011,136 参数的 BF16 学生**。按 TF-OPD 的输入二阶矩做闭式融合，冻结构造后沿用项目已经锁定的 88 道题测试原生贪心续写。所有模型用相同的题目、生成预算和评分器。[TF-OPD 原文](https://arxiv.org/html/2610.22236v2) · [本轮构造锁（公开摘要）](plan.public.json) · [88 题评测锁（公开摘要）](../math_delta_path_lock.public.json)

## 真实续写成绩

| 同题指标 | Code | Math 3.1 | 少样本 TF-OPD | 已有定向分组 |
| --- | ---: | ---: | ---: | ---: |
| 数学数字正确 / 64 | 50 | 48 | 51 | 51 |
| 数学非截断正确 / 64 | 42 | 44 | 43 | 47 |
| MBPP 真实执行通过 / 24 | 7 | 4 | 6 | 7 |
| 原数字与代码等权均分 | 53.65% | 45.83% | 52.34% | 54.43% |
| 非截断数学与代码等权均分 | 47.40% | 42.71% | 46.09% | 51.30% |

少样本 TF-OPD 相对每次重采样中宏平均较强的教师，原数字口径变化 **−1.30 个百分点［−7.81, +4.17］**，非截断口径变化 **−1.30［−7.81, +3.91］**。区间为按任务分层、逐题配对的 10,000 次重采样 95% 区间。相对 Code，TF-OPD 的数学新增五道、丢四道，代码保住原七道中的六道，没有新增。相对 Math 3.1，TF-OPD 多完成两道代码，非截断数学少一道。本次可见单项互补，尚未同时保住较强教师的代码能力并提升数学。[教师配对统计](holdout_scores.json) · 88 道原始生成与预检（本地文件 `results/ifeval_fusion/tf_opd_low_data/holdout_tf_opd.json`）

已有定向分组与本次 TF-OPD 的事后逐题比较中，非截断等权均分差为 **+5.21 个百分点［−0.78, +12.24］**，原数字口径为 **+2.08［−4.69, +9.38］**。两个区间均跨零。两种方法的构造路径、数据量和计算量各自固定，无法从这个对照拆出单项改变的作用。两者数字正确皆为 51 道，定向分组在 47 道题上自然收束并答对，TF-OPD 为 43 道。在这套试题上，是否能在预算内结束比只看到正确结果更有区分度。[已有定向分组](../math_delta_path.md) · 已有定向分组原始生成（本地文件 `results/ifeval_fusion/math_delta_path/holdout_directional.json`）

## 用量与方法

| 教师输入 | 笔数 | 提示词元 | 正确续写词元 | 前向输入词元 |
| --- | ---: | ---: | ---: | ---: |
| Math 3.1 正确且自然结束的 ASDiv | 6 | 573 | 1,777 | 2,350 |
| Code 原生执行通过的参考程序 | 6 | 248 | 250 | 498 |
| 总计 | 12 | 821 | 2,027 | 2,848 |

代码构造含三道 MBPP、三道 HumanEval。沿用已验证的程序词元前缀和已冻结的数学完整续写。数学记录的终点是原生 EOS，回放只含已正常记录的续写词元。代码复用原测试器选出的执行通过前缀。构造共 **12 次无填充前向、零反向、零新增生成**，原先筛选这些教师轨迹的生成成本属于上游实验。构造样本与保留集的题目 ID 不重合，1,056 个跨组样本对中，规范化问题全文匹配、全文包含和共享连续八词均为零。[数学筛选](../math_counterfactual.md) · [已验证代码构造样本（公开摘要）](../math_qk_verified_transfer_selection.public.json) · [本轮输入和隔离审计（公开摘要）](plan.public.json)

每层收集共享的 Q/K/V 输入、注意力输出投影输入、共享的 gate/up 输入及 down 投影输入，另采集输出头输入。以 BF16 分层 RoPE 做真实前向，得到 **129 组输入、覆盖 225 张线性权重**。每个领域按自己的词元数归一化，令 $S_d = X_d^\top X_d / n_d$，且 $G_d = 0.9 S_d + 0.1 \operatorname{diag}(S_d)$。两位教师权重均为 1，解 $W_*(G_{M}+G_{C}) = W_{M}G_{M}+W_{C}G_{C}$。两域均无输入能量的坐标使用 Code 原值，这次 129 组中均未触发。输入嵌入及各 RMS 增益按 `Math3.1 + Code − Base` 合并。用双精度 Woodbury 和 Cholesky 求解，最后一次性舍入 BF16。首个分块在 225 张权重上的相对方程残差最大为 **7.27 × 10⁻¹³**。两片并行构造含本地读写分别用时 97.7、109.0 秒，PyTorch 设备侧峰值均约 1.76 GiB，激活捕获和评测单独执行。[输入采集](../../../scripts/tf_opd_capture.py) · [双形式求解](../../../src/drydistill/regmean_dual.py) · [导出及原生评分](../../../scripts/tf_opd_export.py) · [同参实体收据](student.json)

学生继承本地 Code 的分词器、模型配置及生成设置。本地 Math 3.1、Code 与基座的 100,278 个词表行对齐，11 个有别名的保留 ID 均未在构造序列和冻结评测提示中出现。采用论文的四组输入和输出头、按域归一化、等权和 0.9 矩相关保留系数。本地 Code 权重来自 `Olmo-3-7B-RL-Zero-Code`，论文使用 `Olmo-3.1-7B-RL-Zero-Code`。论文合并使用筛选保留的 175 条数学和 92 条代码轨迹，执行 FP16 评测。本方向用 12 条已有轨迹和 BF16，给出当前数据预算和本地教师下的参考结果。[TF-OPD 原文](https://arxiv.org/html/2610.22236v2) · [本地 Code 模型](https://huggingface.co/allenai/Olmo-3-7B-RL-Zero-Code) · [论文 Code 模型](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Code)

对 225 张回归权重，舍入前后相对基座的融合增量方向余弦为 **0.91944**，BF16 舍入误差平方范数相当于 FP64 增量能量的 **16.80%**。同一比率在 gate、up 分别为 **24.97%、24.89%**，在注意力输出投影为 **7.29%**。这些比率说明权重落盘精度相对融合增量的尺度，实验只有一个存储精度的实体。两片构造的 `part_0.json` 和 `part_1.json` 中，`rounding_sums` 逐张量记录了舍入前增量平方和、舍入后增量平方和与内积。[同参实体收据](student.json) · [舍入审计计算](../../../scripts/tf_opd_export.py)

## 复跑

在仓库根目录执行。固定目录保存激活、双精度构造的 BF16 实体与收据，两组统计可在有租约的两张卡上并行，两个权重分片也可并行。原生评测结果写在 `results/ifeval_fusion/tf_opd_low_data/holdout_tf_opd.json`，存档的 Code 和 Math 3.1 教师来自同一评测锁。

```bash
export PYTHONPATH=src:.
export HF_HUB_OFFLINE=1
.venv/bin/python scripts/tf_opd_capture.py freeze
flock -n /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python scripts/tf_opd_capture.py capture --role math31 --device cuda:2
flock -n /tmp/dry_disutil_20261218/cuda3.lease .venv/bin/python scripts/tf_opd_capture.py capture --role code --device cuda:3
flock -n /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python scripts/tf_opd_export.py part --part 0 --device cuda:2
flock -n /tmp/dry_disutil_20261218/cuda3.lease .venv/bin/python scripts/tf_opd_export.py part --part 1 --device cuda:3
.venv/bin/python scripts/tf_opd_export.py join
flock -n /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python scripts/tf_opd_export.py holdout --device cuda:2
.venv/bin/python scripts/tf_opd_export.py score
```
