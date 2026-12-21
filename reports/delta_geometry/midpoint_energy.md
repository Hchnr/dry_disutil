# 精确 BF16 中点中的教师增量保留

本页的行为诊断用历史统一 YaRN 表，舍入能量和误差直接从检查点权重计算。[分层 RoPE 正式复查](layer_rope_formal.md)

代码与 IF 教师的等权 FP32 均值在 BF16 存储时产生 **27.16 亿**个精确中点。在其中 **13.56 亿**个坐标选择另一侧，会增大融合模型相对公共底座的平方位移，同时保持该坐标对 FP32 均值的平方误差。这些坐标的可用增量能量为 **9.642134**。其中有 **8.58 亿**个坐标只有一个输入教师改动，且 BF16 最近舍入抹掉了该改动。这一组贡献 **8.541053**，占可用能量的 88.58%。[逐张量容量与计数](ifeval_midpoint_capacity.csv) · [全参数标量位移曲线](ifeval_scalar_bf16_curve.csv)

在相同的 FP32 均值上，以两个教师平方位移的平均值 **20.462425** 为 BF16 存储目标。最近舍入的平方位移为 **14.792466**，还需补 5.669959。恢复方案优先翻转已经回到底座、且恰好只有一个教师变化的精确中点。在这一组内按固定随机数选取所需能量。对照使用同一随机数，在所有可行中点内选取相同的预期能量。导出校验包括实测整体位移、相同参数量和精确相同的权重平方误差。该构造不读取评估文本，不运行模型前向或梯度。[预冻结诊断与存储约束](../../configs/ifeval_midpoint_diag.json)

这个比较检验，在 BF16 位移和对均值的逐坐标重建误差都接近或相同的情况下，优先保留被抹掉的单教师更新是否优于任取可行中点。已有子空间舍入实验按下游方向的线性误差来选取中点，这里按单教师更新是否消失选择。两者都沿用相邻表示值，不引入新的可训练参数。[数学与代码教师的子空间舍入实验](README.md#等权均值会受到-bf16-舍入影响)

| BF16 落盘方法 | 相对底座平方位移 | 对 FP32 均值平方误差 | 恢复落回底座的单教师更新 |
| --- | ---: | ---: | ---: |
| 最近舍入 | 14.792466 | 4.497385643 | 0 |
| 恢复优先 | 20.462247 | 4.497385643 | 569,886,953 |
| 同能量随机 | 20.462436 | 4.497385643 | 504,828,213 |

恢复优先和随机对照与目标的相对误差分别为 −0.00087% 和 +0.00005%。两者分别翻转 569,886,953 和 797,232,542 个精确中点，规模均为 7,298,011,136 参数。这个约束把标量曲线越过的能量目标落到了具体的 BF16 权重上。[恢复优先检查点清单](code-if-midpoint-restore.json) · [同能量随机检查点清单](code-if-midpoint-random.json)

| BF16 落盘方法 | GSM8K / 32 | MBPP / 32 | IFEval 严格 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: |
| 最近舍入 | 23 | 11 | 97 | 60.68% |
| 恢复优先 | 21 | 11 | 96 | 58.33% |
| 同能量随机 | 19 | 9 | 99 | 54.95% |

恢复优先相对同能量随机为 **+3.39 个百分点**，配对 95% 区间 [−1.56, +8.85]，相对最近舍入为 **−2.34 个百分点** [−8.33, +3.65]。诊断尚未确认优先恢复单教师更新有稳定收益，也未确认匹配教师 RMS 能提高模型准确率。对两个候选使用的 IFEval 运行程序重放最近舍入基线，128 道题的续写、提取文本、结束状态和两种得分均逐条一致。[三任务诊断计数](ifeval_midpoint_tasks.csv) · [配对综合分](ifeval_midpoint_macro.csv) · [数学和代码逐题](ifeval_midpoint_coding_per_item.csv) · [IFEval 逐题](ifeval_midpoint_diag_per_item.csv) · [基线重放审计](ifeval_midpoint_baseline_replay.json)

## 复现

在仓库根目录执行如下命令。完整实验使用现有 32 道 GSM8K、32 道 MBPP 和 128 道 IFEval 直接应答诊断。新候选进入独立的诊断目录。

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_midpoint_diag capacity --device cpu
.venv/bin/python -m scripts.ifeval_midpoint_diag export --device cpu
.venv/bin/python -m scripts.ifeval_midpoint_diag run code-if-midpoint-restore --device cuda:6
.venv/bin/python -m scripts.ifeval_midpoint_diag run code-if-midpoint-random --device cuda:6
.venv/bin/python -m scripts.ifeval_midpoint_diag report
~~~
