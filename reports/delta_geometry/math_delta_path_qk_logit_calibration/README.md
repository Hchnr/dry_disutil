# 让分母补偿拟合裁剪后的注意力分数

同参能量校准降低了固定状态的 RMS 误差，但未修回原联合学生丢失的两道程序。进一步提供真实被删能量时，新题综合分反而比原联合学生低 **7.50 个百分点**。该干预保留 Q/K 掩码，因此分子依然受裁剪影响。本轮保持原掩码、保留权重和 9 行补偿结构，将目标改为稠密 Q/K 与实际紧凑 Q/K 的注意力分数差。 [能量校准及真实分母对照](../math_delta_path_qk_energy_calibration/README.md) · [方法与新保留题锁（公开摘要）](protocol.public.json)

对每个 Q/K 投影，已有 8 项低秩平方能量和 1 项对角能量。在固定输入位置 (t)，以 (f_{t,j}) 记第 (j) 项，(D_t) 记原紧凑投影的完整平方和与 RMS epsilon 贡献，(s_{t,u}) 记同一个头、同一可见位置对实际计算出的紧凑注意力分数。对 Q 侧能量系数的一阶导数为 (-s_{t,u}f_{t,j}/(2D_t))，K 侧用位置 (u) 的量。对目标分差及导数都按稠密注意力概率减去行均值。逐层对两侧 18 个变量联合做有界岭回归，缩放平方根写回原 BF16 补偿行。实际稀疏结构、参数预算和推理入口保持原来格式。 [构造实现](../../../scripts/repair_fused_qk_logits.py) · [各层系数和固定回放](fit.json)

拟合仍用前次 10 条真实成功续写的 **1,815 个输入词元**，共做 10 次稠密前向和 30 次只测局部误差的前向，无反向和新增轨迹生成。下表使用另外 10 条固定回放续写，衡量按稠密概率加权、逐行中心化后的分数误差平方均值。

| 独立固定回放 | 原联合 | 分母能量校准 | 分数校准 |
|---|---:|---:|---:|
| 算术 | 0.0127263 | 0.0127595 | 0.0121597 |
| 程序 | 0.0104552 | 0.0105050 | 0.0098884 |

改用分数目标后，相对原联合学生分别减少 **4.45% 和 5.42%**，两组中均为 32/32 层下降。用真实能量做目标时，这个分数误差则小幅上升。局部结果来自固定的稠密隐藏状态，整模自由生成使用另一个已锁定的 96 道算术、64 道程序题组。

## 160 道题的保留组

以从未用于本轮两种补偿的保留题做四臂真实生成。每条路径沿用原贪心、分层 RoPE、数学 512 及代码 384 词元预算，并执行原程序断言。

| 模型 | 原数字正确 / 96 | 未截断正确 / 96 | 执行通过 / 64 |
|---|---:|---:|---:|
| 稠密定向融合 | 61 | 46 | 30 |
| 原联合学生 | 53 | 44 | 26 |
| 分母能量校准 | 56 | 43 | 26 |
| 分数校准 | 56 | 44 | 26 |

分数校准比原联合多答对 3 道原数字题，配对差 **+3.13 个百分点［−4.17, +10.42］**。两者未截断正确数相同，**26 道程序通过逐题完全相同**。相对稠密融合，分数校准新增 3 道执行成功、丢失 7 道，原数学与代码等权综合差 **−5.73 个百分点［−11.99, +0.78］**。与分母能量校准相比，原综合持平，配对区间 **［−4.43, +4.43］**。当前证据支持对固定前缀的注意力分数误差有所改善。保留组的原数字、停止和执行结果均未给出可靠的联合质量提升。 [原生逐题统计与区间](reserve_scores.json) · [同参数预算落盘回执](deployment.json)

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.repair_fused_qk_logits freeze
.venv/bin/python -m scripts.repair_fused_qk_logits fit --device cuda:1
.venv/bin/python -m scripts.repair_fused_qk_logits dense --device cuda:0
.venv/bin/python -m scripts.repair_fused_qk_logits original --device cuda:2
.venv/bin/python -m scripts.repair_fused_qk_logits calibrated --device cuda:0
.venv/bin/python -m scripts.repair_fused_qk_logits logit --device cuda:1
.venv/bin/python -m scripts.repair_fused_qk_logits report
```
