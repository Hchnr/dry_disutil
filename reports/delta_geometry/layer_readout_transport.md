# 自然入口模型的低秩代码读出映射

自然入口融合把原诊断的 GSM8K 提到 25/32，保留了 78/128 的严格 IFEval，执行代码仍是 12/32。此前恢复第 9–16 层 Code 门控只让一道程序转正，严格 IFEval 同时从 78 降到 60。再把门控的改变量施加指令输入保护，或通过上投影间接补偿，均未在独立合成代码上复现完整门控的残差作用。本轮检验一个更靠后的假设。即使融合的层内状态无法直接替代 Code，最后一次归一化后的表示可能仍保留可用的代码方向，能够用固定低秩映射读出。[自然入口模型](layer_natural_entry.md) · [原门控对照](layer_gate_restore.md) · [上投影拟合](layer_up_signed.md)

## 冻结设计

使用独立手写的 6 段可执行 Python 续写、4 条格式指令及 4 道数字文字题。4 段代码拟合，另 2 段完整程序留作验证。指令和数学各在 2 条序列上构造保护空间，各留 2 条独立验证。Code 教师与自然入口融合模型逐字使用同一序列并读出相同的位置。代码按给定的完整程序逐词元对齐，指令和数学只使用最多 8 个续写位置，不提供数学答案。首次模型调用之前缩短了合成提示和续写，最终双模型预算固定为 **2,036 词元**。独立校验对原 GSM8K、HumanEval、MBPP 诊断和全部 IFEval 提示的归一化全文匹配、整段嵌入和连续 8 词匹配均为零。[冻结样本与门槛](../../configs/ifeval_layer_readout_transport.json) · [词元与去重锁（公开摘要）](ifeval_layer_readout_transport_lock.public.json)

对齐的最终状态记为 $H_C$ 和 $H_S$。用代码拟合差 $H_C-H_S$ 的前 16 个右奇异向量作为 $V$，把自然入口状态向 $V$ 中的教师差值拟合。先沿 Code 与自然入口两模型在拟合指令和数学序列上的共同张成空间做正交投影，再在剩余空间中解带岭的有符号映射 $B$。固定映射折回原词表矩阵，$W' = W+(WV)B$，以 BF16 存储，并保留自然入口的 `Okay` 和 `Answer` 两行原字节。该构造保持权重形状，推理沿用原模型调用。保护状态空间的约束在实数算术下成立。BF16 舍入及探针所处的空间之外，效果由独立探针重新测量。

只在独立代码上的 $D_\mathrm{KL}(P_C\Vert P_{S'})$ 相对自然入口下降至少 10%，独立指令和数学各自的 $D_\mathrm{KL}(P_S\Vert P_{S'})$ 均不超过 0.02 nats/token，且独立数学首词元一致时才进入原诊断。读出统计使用实际 BF16 权重、状态和矩阵乘法，概率从完整词表计算。诊断的 GSM8K 17/32、MBPP 14/32、IFEval 36/128 和指令同题配对 95% 区间下端大于零的门槛仍适用。

## BF16 读出验证

两模型各前向 1,018 个输入词元。保护空间覆盖 48 个独立方向，拟合时这些方向的最终状态改变量 RMS 为 $2.38\times 10^{-15}$。秩 16 描述舍入前的映射。折叠后词表矩阵的实际 BF16 平方位移为 181.69，L2 范数是原读出权重的 **3.09%**，涉及 **94.51%** 的读出坐标。落盘模型保持 **7,298,011,136** 参数。两个数学入口词元对应的行和读出之外全部 354 张权重均与自然入口检查点逐字节一致。[前向收据](ifeval_layer_readout_transport_capture.json) · [读出结果与逐序列记录](ifeval_layer_readout_transport_feasibility.json) · [落盘审计](ifeval_layer_readout_transport_tensor_audit.json)

| 给定前缀 | 续写位置 | Code 到自然入口的 KL | Code 到映射候选的 KL | 自然入口到映射候选的 KL |
| --- | ---: | ---: | ---: | ---: |
| 拟合代码，4 段 | 105 | 0.00166816 | 0.00058979 | 0.00086804 |
| 独立代码，2 段 | 71 | 0.00190230 | 0.00168085 | 0.00023587 |
| 独立指令，2 条 | 13 | 1.17838674 | 1.18542477 | 0.00014012 |
| 独立数学，2 题 | 16 | 0.03106533 | 0.03097682 | 0.00006283 |

独立代码两段各自的 KL 均降低，合计降幅 **11.64%**，小于拟合序列的 **64.64%**。独立数学两道的首词元均保持自然入口。四项预设筛查通过，单个候选进入固定诊断。KL 描述给定正确续写历史时的读出，实际生成仍需自行选择每个后续词元。

## 原协议真实生成

| 模型 | GSM8K / 32 | MBPP 执行通过 / 32 | IFEval 严格 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 13 | 28 | 39.58% |
| IF 教师 | 9 | 15 | 106 | 52.60% |
| Code 与 IF 等权 | 11 | 14 | 96 | 51.04% |
| 自然入口锚点 | 25 | 12 | 78 | 58.85% |
| 自然入口加 Code 门控 | 23 | 13 | 60 | 53.13% |
| 自然入口加低秩读出映射 | 25 | 13 | 79 | 60.16% |

相对自然入口，数学 32 道的判分逐题一致，首词元仍全部为原自然入口，17 道生成文本完全相同，达到长度上限的题由 8 道减至 7 道。指令有 2 道转正、1 道转错，变化为 **+0.78 个百分点** [−1.56, +3.91]。两模型达到指令长度上限的各 12 道，净增加的 1 道来自锚点达上限、候选正常结束的样本。三项等权相对自然入口增加 1.30 个百分点，95% 配对区间 [−0.26, +3.91]。[逐题数学与代码](ifeval_layer_readout_transport_coding_per_item.csv) · [指令逐题](ifeval_layer_readout_transport_ifeval_per_item.csv) · [结束方式配对](ifeval_layer_readout_transport_ifeval_decode_pairs.csv) · [同题配对](ifeval_layer_readout_transport_paired.csv)

MBPP 唯一转正的是子列表长度题。锚点复述第二个示例标记后于 32 词元正常停止，程序尚无函数定义。映射候选正常停止于 80 词元，完整函数通过原测试。自然入口的 12 道通过题全部保留，结果是 **+3.13 个百分点** [0.00, +9.38]，还有 11 道答案错误及 8 道执行异常。独立构造的 Code 门控恢复也只修复同一道 mbpp-val-562，两种干预给出的正确函数文本不同。读出和上游门控都能改变这道题从示例到函数的转移，但现有结果没有提供两种干预能修复不同失败的证据。代码仍差 1 道未达到原晋级门槛。独立留出未使用。[代码执行变化](ifeval_layer_readout_transport_mechanisms.json) · [门控恢复逐题变化](ifeval_layer_gate_restore_mechanisms.json) · [封存晋级判定](ifeval_layer_readout_transport_decision.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.ifeval_layer_readout_transport freeze
.venv/bin/python -m scripts.ifeval_layer_readout_transport capture --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_readout_transport export --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_readout_transport run --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_readout_transport report
~~~
