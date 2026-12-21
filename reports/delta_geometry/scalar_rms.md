# 按教师增量 RMS 定标的零样本融合

本页的行为诊断用历史统一 YaRN 表，权重位移由检查点直接计算。分层 RoPE 复查另行列出。[分层 RoPE 正式复查](layer_rope_formal.md)

对同一个 OLMo 底座，代码教师和 IF 教师的全参数增量余弦为 **0.00614**。代码、IF 增量的平方范数分别为 **22.3284** 和 **18.5964**。两个权重取均值，在 FP32 中相对公共底座的平方位移是 **10.2937**，约为两个教师平方位移均值 **20.4624** 的一半。因而这轮保持两位教师的任务增量之和的方向，只改变一个全局缩放系数。

设 $A=W_\text{Code}-W_0$，$B=W_\text{IF}-W_0$，采用 $W_0+\lambda(A+B)$。等权均值对应 $\lambda=0.5$，任务增量直接相加对应 $\lambda=1$。令融合后的平方位移等于两个教师平方位移的均值，得到

$$
\lambda=\sqrt{\frac{\|A\|^2+\|B\|^2}{2\|A+B\|^2}}=0.704956.
$$

这是 Task Arithmetic 在给定 RMS 半径约束下的系数。在两端增量等范数且方向和非零时，它也对应以公共底座为原点的球面插值中点。Model Stock 用两个微调模型的夹角估计同一任务权重的中心，关注的是中心距离。本轮关注低余弦的不同任务教师发生的平均位移缩减。[Task Arithmetic](https://arxiv.org/abs/2212.04089) · [Model Stock](https://arxiv.org/abs/2403.19522) · [球面插值原论文](https://doi.org/10.1145/325334.325242)

按既有 GSM8K 32 道、MBPP 32 道和直接应答 IFEval 128 道做诊断。等权均值复用已封存结果，RMS 系数和直接相加独立生成。配置在权重导出前已固定，原 F 和 413 道指令留出成绩继续采用已锁定模型。[诊断规则](../../configs/ifeval_scalar_diag.json)

| 方法 | GSM8K / 32 | MBPP / 32 | IFEval 严格 / 128 | 三项等权 | 相对均值，百分点和 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 等权均值 | 23 | 11 | 97 | 60.68% | — |
| RMS 系数 | 21 | 12 | 103 | 61.20% | +0.52 [−6.77, +7.81] |
| 直接相加 | 17 | 12 | 107 | 58.07% | −2.60 [−10.42, +5.21] |

增大系数时，数学诊断的正确数下降，IFEval 严格通过数上升。两种新增系数相对均值的三项综合区间都跨零。RMS 系数对应的 GSM8K 截断是 6 道，直接相加是 4 道，均值是 8 道。更少截断在这一轮也伴随了较少的数学正确数。[诊断分任务](ifeval_scalar_tasks.csv) · [三项配对](ifeval_scalar_macro.csv) · [数学和代码逐题](ifeval_scalar_coding_per_item.csv) · [IFEval 逐题](ifeval_scalar_diag_per_item.csv)

在 FP32 中定义的系数经 BF16 存储后会改变实际位移。均值的实测平方位移是 **14.7925**，比 FP32 值多 43.7%。RMS 方案的实测平方位移是 **26.9195**，比指定值多 31.6%。直接相加的实际值为 **41.1472**，与 FP32 的 41.1749 接近。诊断检验的是实际落盘模型，因此 RMS 系数的行为还包含这个舍入效应。[RMS 导出清单](code-if-rms.json) · [直接相加导出清单](code-if-add.json)

| 全局系数 | FP32 平方位移 | BF16 平方位移 |
| ---: | ---: | ---: |
| 0.4999 | 10.2896 | 5.1422 |
| 0.5000 | 10.2937 | 14.7925 |
| 0.5001 | 10.2979 | 24.4346 |
| 0.5500 | 12.4554 | 24.5928 |
| 0.7050 | 20.4624 | 26.9195 |
| 1.0000 | 41.1749 | 41.1472 |

系数从 0.5000 增到 0.5001，FP32 平方位移增加约 0.04%，保存为 BF16 后增加约 **65.2%**。0.5 时共有 **27.16 亿**个权重恰在 BF16 中点。只在其中选择会增大底座位移的另一侧值，可增加 9.642134 的平方位移，和上述 9.642136 的跃迁几乎相等。一个教师相对底座改了一格、另一位教师未动且最近舍入抹掉这次改动的坐标，贡献其中 8.541053。这解释了连续系数发生极小变化时，整批 BF16 坐标为什么会同时改变。[全参数 BF16 位移曲线](ifeval_scalar_bf16_curve.csv) · [严格中点容量](ifeval_midpoint_capacity.csv)

## 复现

在仓库根目录执行下列命令。权重导出、生成和汇总各自封存，输出的检查点各含 7,298,011,136 个参数。

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_scalar_diag export --device cuda:6
.venv/bin/python -m scripts.ifeval_scalar_diag run code-if-rms --device cuda:6
.venv/bin/python -m scripts.ifeval_scalar_diag run code-if-add --device cuda:6
.venv/bin/python -m scripts.ifeval_scalar_diag report
.venv/bin/python -m scripts.ifeval_scalar_diag curve --device cuda:5
~~~
