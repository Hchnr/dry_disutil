# 按分支实测效应移植完整 SwiGLU 通道

原数学与代码教师的同宽融合在更长数学输出下仍比最佳教师低 12.02 个百分点。指令教师与代码教师的注意力移植则在原诊断通过了数学和执行代码门槛，严格 IFEval 35/128，差一道晋级。沿同一锚添加四分之一全 FFN 位移能把 IFEval 提到 46/128，但代码从 14/32 退到 13/32。此前对 FFN 仅改输出或加入代码输入保护，也未保住这道代码。本轮测量同一个中间通道在指令、代码与数学上的作用，从该注意力锚一次性移植部分完整通道。[原数学与代码正式分析](../../docs/design/v0.0.1_kickoff/conclusion.md) · [注意力锚](layer_branch_graft.md) · [线性剂量对照](layer_intermediate.md) · [代码输入保护](layer_code_guard.md)

## 冻结构造

第 9–16 层各保留原有 **11,008** 个 SwiGLU 通道。对其中 **1,376** 个通道同时复制 IF 的门控行、上投影行和下投影列，其他通道以及 FFN 输出 RMSNorm 保持锚点权重。沿用原分层 RoPE、提示和评分。固定同一个稠密模型用于所有请求，参数形状不变。

在注意力锚只前向 **1,219** 个输入词元，采集第 9–16 层 FFN 的真实输入。在同一输入 $x$ 上分别计算锚和 IF 的中间激活 $a_{S,j}(x)$、$a_{I,j}(x)$。第 $j$ 个通道移植时对归一化前残差分支的贡献为

$$
d_j(x)=W_{\mathrm{down},I}[:,j]a_{I,j}(x)-W_{\mathrm{down},S}[:,j]a_{S,j}(x).
$$

在拟合指令上，将 $d_j$ 与完整 IF 分支改变量 $\sum_k d_k$ 取有符号内积，并除以完整改变量的平方能量。取正部分作为分子。代码和数学的逐通道扰动能量分别归一到总能量为 1，求平均后加 $1/11008$，作为分母。各层按这个商静态排序，只取固定的前八分之一。独立探针记录完整 BF16 门控、上投影、下投影与 RMSNorm 后对残差的作用，对照是单个固定种子的同宽随机通道，每层均匀抽取。随机对照只用于离线重放。[预注册配置](../../configs/ifeval_layer_channel_graft.json) · [样本、实现和输入锁（公开摘要）](ifeval_layer_channel_graft_lock.public.json)

样本由手写的 6 条指令、5 段可执行 Python 和 4 道算术文字题组成。代码使用完整函数续写，数学只续写不含答案的推理开头。每类各留出 2 条合成探针，在选择通道时不读其状态。所有样本与原数学、代码诊断和正式集合及全量 IFEval 的归一化全文、整段嵌入及连续 8 词匹配均为零。[模型前向收据](ifeval_layer_channel_graft_capture.json)

## 合成探针的 BF16 重放

把八层在同一锚点输入上得到的 FFN 残差逐层统计，再用完整 IF 分支实际产生的平方位移加权。设锚点到完整 IF 的归一化后改变量为 $D$，锚点到所测通道组合的改变量为 $d$。表中的有符号投影为 $\sum \langle d,D\rangle /\sum\|D\|^2$，完整 IF 距离为 $\sum \|d-D\|^2/\sum\|D\|^2$。本轮实际复制位置占完整 FFN 权重平方位移的 **13.34%**，合计 **0.941968**。[逐层冻结通道与重放数据](ifeval_layer_channel_graft_energy.json)

| 未参与选择的合成探针 | 预测位置数 | 有符号投影 · 选择 | 有符号投影 · 随机 | 完整 IF 距离 · 选择 | 完整 IF 距离 · 随机 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 指令 | 20 | 50.78% | 13.28% | 32.39% | 78.39% |
| 可执行 Python | 58 | 18.48% | 12.89% | 74.24% | 82.26% |
| 数学入口 | 20 | 24.21% | 12.43% | 64.75% | 81.16% |

拟合指令和独立指令的投影分别为 **53.30%** 和 **50.78%**，独立指令的八层结果均超过随机，所选通道投影在 45.02% 到 54.00% 之间。选择偏向指令方向，同时在代码和数学上产生额外改变量。与同宽随机通道相比，探针上的锚点残差平方扰动分别从 4.95% 到 33.95%、8.04% 到 11.21%、6.01% 到 13.18%，分母均为对应场景的完整 IF 改变量。重放固定语境和各层输入，端到端生成还包含逐层传播和自回归反馈。

落盘后审计了 24 张改动权重的所有复制位置和保留位置，其余 331 张张量与注意力锚逐字节一致，总计 **7,298,011,136** 个参数。[物理 BF16 权重审计](ifeval_layer_channel_graft_tensor_audit.json)

## 原协议真实生成

| 模型 | GSM8K / 32 | MBPP 执行通过 / 32 | IFEval 严格 / 128 | IFEval 达上限 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 13 | 28 | 64 | 39.58% |
| IF 教师 | 9 | 15 | 106 | 1 | 52.60% |
| 仅 IF 注意力锚 | 23 | 14 | 35 | 43 | 47.66% |
| 注意力锚加四分之一全 FFN 位移 | 20 | 13 | 46 | 22 | 46.35% |
| 注意力锚加定向完整通道 | 22 | 13 | 40 | 25 | 46.88% |

相对注意力锚，IFEval 严格结果有 8 道转正、3 道转错，提升 **3.91 个百分点**，同题配对 95% 区间 [−0.78, +9.38]。两模型都正常结束的 75 道从 27 道通过增至 29 道，这个子集贡献净增中的 2 道。相对 Code，IFEval 提升 **9.38 个百分点** [+3.91, +14.84]。数学有 2 道转正、3 道转错，变化为 **−3.13 个百分点** [−15.63, +9.38]，中位生成长度从 455.5 减至 431.5 词元。三项等权相对注意力锚为 **−0.78 个百分点** [−5.99, +4.43]。[逐题数学与执行代码](ifeval_layer_channel_graft_coding_per_item.csv) · [指令逐题](ifeval_layer_channel_graft_ifeval_per_item.csv) · [结束方式分组](ifeval_layer_channel_graft_ifeval_decode_pairs.csv) · [配对区间](ifeval_layer_channel_graft_paired.csv)

原门槛为 GSM8K 至少 17/32、MBPP 至少 14/32、严格 IFEval 至少 36/128，且 IFEval 对 Code 的配对 95% 区间下端大于零。候选达到数学和指令门槛，执行代码差一道，独立留出未使用。[封存判定](ifeval_layer_channel_graft_decision.json)

## 反复出现的代码执行退化

注意力锚通过的 14 道代码题中，本轮只丢掉 Jacobsthal–Lucas 递推题，其他题的判分逐题一致。原锚给第 $n-2$ 项乘以 2，候选给第 $n-1$ 项乘以 2，两者都生成完整函数并在 96 词元正常停止。全 FFN 四分之一位移、输出限定、带代码输入保护和仅改输出归一化增益，再加上本轮完整通道方案，五个干预的错误文本具有同一 SHA-256。重分词显示，和正确的锚点相比，最早在第 9 个词元的公式注释开始分岔，尚未生成函数。这说明在此题上，对后续已给定代码词元作保护无法自动保证模型会进入同一条程序推导轨迹。[同题输出摘要与原档案哈希](ifeval_layer_channel_graft_code_overlap.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.ifeval_layer_channel_graft freeze
.venv/bin/python -m scripts.ifeval_layer_channel_graft capture --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_channel_graft export --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_channel_graft audit
.venv/bin/python -m scripts.ifeval_layer_channel_graft run --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_channel_graft report
~~~
