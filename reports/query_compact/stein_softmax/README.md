# 有限窗口下的注意力均值能解释 Cross6 的误差吗

在合成高斯分布中，有限窗口 Stein 公式能准确计算注意力输出均值。在 OLMo 3 7B 的 Cross6 实体学生上，使用权重先验的同一公式在 2,048 token 窗口预测出了扰动量级，输出方向却与真实扰动近乎正交。实际误差主要来自正文 token 之间的注意力重分配。长窗上的这个结果不支持直接把平稳高斯均值修复折入输出投影。 [Cross6 等预算开发对照](../layered6.md) · [逐层诊断](branch_observations.csv)

## 有限窗口公式

固定查询和自身 token。令上下文 token 独立满足 $X_j\sim\mathcal N(\mu,C)$，分数 $z_j=a_j^\top X_j$，值向量为 $VX_j$。以 $p_j$ 为 softmax 权重、$p_{\mathrm{self}}$ 为自身位置的权重。在固定正滞后 $\ell=t-j$ 下，RoPE 得到 $a_j=K^\top R_\ell q/\sqrt d$，与代码的 query 左乘 $R_\ell$ 方向一致。滑动层使用普通旋转。全局层单独把 YaRN 的旋转缩放乘两次计入 $a_j$。高斯分部积分给出

$$
\mathbb E[o]=V\mu
+(v_{\mathrm{self}}-V\mu)\mathbb E[p_{\mathrm{self}}]
+\sum_j VC a_j\,\mathbb E[p_j(1-p_j)].
$$

这个等式保留了窗口有限时 softmax 权重集中到少数位置造成的衰减。右边只需模拟一维高斯 logits 来估计概率权重。无限窗近似用归一化的 $\exp(\mathbb E[z_j]+\operatorname{Var}(z_j)/2)$ 加权 $VCa_j$。相位均值对照保留有限窗的总梯度质量，并将它均匀分给可见的历史位置。 [Stein 1981，Lemma 1–2](https://doi.org/10.1214/aos/1176345632)

## 合成检查

每组模拟 65,536 次，历史位置的高斯 logit 方差固定、相位随位置变动，并加入一个固定的自身 token。表中是相对直接模拟的均值向量误差。

| 历史窗口 | Logit 标准差 | 有限窗 Stein | 无限窗指数倾斜 | 历史 $\mathbb E\sum p_j^2$ |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.3 | 0.287% | 5.430% | 0.0541 |
| 16 | 3.0 | 0.257% | 91.617% | 0.4681 |
| 2,048 | 0.3 | 0.026% | 0.043% | 0.0005 |
| 2,048 | 3.0 | 0.075% | 11.684% | 0.1040 |

强 logit 下，2,048 个位置仍会让平方概率总量达到 0.10，无限窗近似因而高估均值偏移约 12%。短窗强 logit 的高估接近一倍。 [合成明细](synthetic.csv)

## 权重推导的算子尺度

固定 Cross6 的教师与学生权重，复用构造该模型的逐层权重输入矩。以 64 个高斯方向测量相位均值下的分支线性项，固定自身质量为 0.25，分母由投影二阶矩近似。实体学生的计算包含真实的投影补偿行。输出范数取方向上的均方根，post-RMS 一列把相同扰动通过教师枝的 RMSNorm 线性化。下表采用 2,048 token 窗口。

| 层 | 预测删减扰动 / 教师分支，pre-RMS | post-RMS | 相位均值后的扰动 RMS / 零相位 |
| ---: | ---: | ---: | ---: |
| 1 | 0.284% | 0.314% | 39.9% |
| 8 | 0.757% | 0.767% | 33.0% |
| 16 | 0.299% | 1.167% | 23.2% |
| 29 | 1.019% | 3.177% | 42.6% |
| 32 | 0.302% | 0.576% | 26.3% |

相位平均消去了很多删减产生的有向均值，教师上下文项用同样计算仍保留 91.7%–101.1% 的 RMS。第 29 层的模型估计 post-RMS 扰动约 3.2%，真实诊断的中位数约 17%。这两个数分别来自高斯方向和实测 token。短窗与 8K 的算子统计也已记录，8K 的两个滑动层以原生掩码的 4,095 个历史位置在 CPU 复核。 [按层与窗口的权重算子数据](weight_operator_scale.csv)

## 真实分支诊断

从 PG-19 开发集按固定哈希取三篇，使用同一次教师前向中捕获的第 1、8、16、29、32 层输入。固定输入比较教师与实体 Cross6 的 Q/K 删减，测 32、128、512、2,048 token 窗口的末位置。另做仅掩掉 Q/K 增益、保留完整投影及原分母的干预。逐位置复演采用教师捕获的 bfloat16 RoPE 和同一 SDPA，复演的教师分支相对真实前向 RMS 差异中位数为 0.159%，最大 0.273%。统计 post-RMS 时，在相同 Cross6 分支输出加预测改变量，再运行原 RMSNorm。

预测用冻结权重推出的上下文均值和协方差。为诊断条件均值，查询使用真实当前 token。两个额外对照分别使用实测注意力概率，或把已观测的第一 token 作为固定向量。三篇文本只用于诊断。没有用它们重算权重传播矩、选择裁剪通道或构造新的模型。 [诊断协议](protocol.json) · [教师分支复演](branch_runtime_replay.csv)

下表将一组分支改变量拼接后求余弦。$R^2$ 定义为 $1-\|\Delta-\widehat\Delta\|^2/\|\Delta\|^2$，预测量原样施加；负值表示该预测会增加分支误差。

| Cross6 诊断 | pre-RMS 余弦 | post-RMS 余弦 | pre-RMS $R^2$ | post-RMS $R^2$ |
| --- | ---: | ---: | ---: | ---: |
| 有限窗 Stein，全部 60 点 | 0.538 | 0.452 | 0.273 | 0.186 |
| 有限窗 Stein，128 token | 0.695 | 0.603 | 0.471 | 0.344 |
| 有限窗 Stein，2,048 token | −0.002 | −0.022 | −0.498 | −0.598 |
| 无限窗指数倾斜，2,048 token | 0.000 | −0.020 | −0.508 | −0.636 |
| 相位均匀平均，2,048 token | −0.010 | −0.022 | −0.492 | −0.595 |
| 有限窗 Stein、原 RMS 分母，2,048 token | 0.028 | −0.010 | −0.377 | −0.645 |
| 使用真实注意力概率，2,048 token | 0.092 | 0.078 | −0.227 | −0.226 |
| 额外固定真实首 token，2,048 token | −0.003 | −0.024 | −0.512 | −0.609 |

2,048 token 下，有限窗预测的范数约为真实扰动的 70%（pre-RMS）和 75%（post-RMS），方向近乎正交。按真实注意力概率差将 pre-RMS 改变量分解为首位置、自身位置和正文三部分，再投影到总误差方向。2,048 token 的正文贡献约 **95.9%**，自身约 **4.0%**，首位置约 **0.15%**。正文分量与总差的余弦为 **0.988**。在 128 token 窗口，自身贡献约 61.6%。固定真实首位置也没有改善长窗结果。局部真实扰动主要落在具体上下文值，换用更精确的有限窗 softmax 均值或原始 RMS 分母仍无法恢复。 [各窗口统计](branch_observations_summary.csv) · [首位置、自身与正文](branch_components_summary.csv) · [逐点分解](branch_components.csv)

## 复跑

~~~bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python scripts/query_stein_softmax.py --device cuda:3 \
  --output results/query_stein_softmax_native --save-moments
python scripts/query_stein_operator.py --device cuda:3 \
  --moments results/query_stein_softmax_native/moments \
  --output results/query_stein_softmax_native
OMP_NUM_THREADS=8 python scripts/query_stein_operator.py --device cpu --layers 1 29 \
  --moments results/query_stein_softmax_native/moments \
  --output results/query_stein_operator_corrected
~~~

[代码与输入 SHA256](sources.sha256)
