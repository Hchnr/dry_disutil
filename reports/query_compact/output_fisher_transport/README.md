# 固定 6% 学生的输出概率补偿

在同一份 OLMo 3 7B 6% 学生上保留所有 Q/K、FFN 和词嵌入，尝试只在最终归一化后补偿状态误差。修复限制在秩 24，计算出的映射折叠到原有的 untied LM head。两次实验都使用已有的三篇 WikiText-2 和三个不同主机的 C4 训练文拟合，另用每个域各一篇文章做一次独立探针。每次共有 **16,384 个唯一输入词元、8 次教师前向、8 次学生前向、0 次语言模型反向**。每篇只分析最后 1,024 个预测位置。[第一轮冻结方案](plan.json) · [第二轮方案](../output_trust_transport/plan.json) · [训练文来源](../folded_kl_repair/training_provenance.json)

记学生最终状态的行向量为 $h$，修改写成 $h'=h+(hQ)AP^\top$。$P$ 取训练中师生残差主要方向，$Q$ 取由学生状态可以预测这些残差的岭回归子空间。对每个位置，将教师概率最高的 32 个词元和其余词元合并成 33 个事件。其余词元的总概率用完整词表计算，导数用学生在剩余词元上的条件概率加权。这样能直接对输出事件的 KL 做局部二次拟合。单独用隐藏态平方损失拟合相同子空间，作为对照。[输出概率二次型与折叠代码](../../../scripts/query_output_fisher_transport.py)

首轮在求解后夹幅。未夹幅的算子谱范数为 2.483，限制到 0.08 后保留了原始更新的 **3.22%**。第二轮在求解中使用椭球约束，同时限制真实算子范数和相对 LM head 的 Frobenius 改动。优化两个训练域所能获得的较小二次目标收益。与等权约束解相比，最小训练域的预测改善从 **1.138%** 提高到 **1.240%**。该解的谱范数为 0.0540，折回时保留完整更新。[求解内约束和双域对照](../output_trust_transport/replay.json) · [椭球和双域优化实现](../../../scripts/query_output_trust_transport.py)

| 折回 BF16 后的探针 | WikiText-2 KL 相对变化 | C4 KL 相对变化 | WikiText-2 NLL 变化 | C4 NLL 变化 |
| --- | ---: | ---: | ---: | ---: |
| 隐藏态岭回归，求解后夹幅 | −0.120% | +0.404% | −0.000161 | +0.000263 |
| 输出概率二次型，求解后夹幅 | −0.050% | +0.359% | −0.000149 | −0.000091 |
| 求解内约束，等权目标 | −0.240% | +0.039% | +0.000263 | +0.000182 |
| 求解内约束，较差域目标 | −0.345% | −0.009% | +0.000204 | +0.000236 |

两轮各按原设计要求两篇探针的 KL 都至少下降 3%，NLL 上升各不超过 0.0005 nats/词元。两轮都未晋级，未导出新的整模候选。将约束交给求解器消除了事后缩小更新的影响，探针中的改善仍很小。这一结论限于固定秩、两个训练域和原 6% 检查点的最终读出。训练域的一阶目标对齐度为 0.257，未显示出足以跨域明显补偿误差的共同读出方向。[首轮实际探针](replay.json) · [第二轮实际探针](../output_trust_transport/replay.json)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
.venv/bin/python scripts/query_output_fisher_transport.py \
  --plan reports/query_compact/output_fisher_transport/plan.json --device cuda:0
.venv/bin/python scripts/query_output_trust_transport.py \
  --plan reports/query_compact/output_trust_transport/plan.json --device cuda:0
```
