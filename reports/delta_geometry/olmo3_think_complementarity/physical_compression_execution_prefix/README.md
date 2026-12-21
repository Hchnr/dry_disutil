# 用通过执行验证的单词元分岔修复学生读出

使用同源 OLMo 3 7B 的 **4.99622%** 实减参数纯权重学生，固定已曝光的 16 道闭合程序题。原组通过 13 道，剩下三道进入反事实。对每题在同一张 H100 采样 16 条短续写，共 **48** 条、**4,758** 个生成词元，只取原断言判定通过且真实 EOS 的候选。另允许一条既有旧运行的正确程序。按最靠后的共享分岔排序，逐个试固定的 1、4、12、24 或 48 词元强制前缀。从释放点开始的续写完全自由贪心。固定的另一套 36 道程序题保持在构造之外。[反事实协议（公开摘要）](oracle_protocol.public.json) · [实际生成收据](oracle_receipt.json)

## 一词元的可达性与物理写回

三道失败中，只有“最后一个有效窗口的结束位置”有正确的同模型候选，16 条采样续写中有五条通过。原生单行贪心输出 92 个词元、自然结束、断言失败。在第 69 个已生成词元之后，强制选一次原本落后 **0.375 logit** 的缩进词元，随后自由续写 87 个词元并自然结束，通过全部原断言。这个动作把滑动窗口减法留在已有分支内，全段续写自己给出了正确循环。

在原设备上重放同一真实缓存，捕获决策前的末端隐藏状态和竞争词。对旧数学与代码正确轨迹做保护子空间投影，在原输出头里以最小平方位移增加目标词元相对四个竞争词的余量。反方向对照逐行匹配真实 BF16 位移。整模仍有 **6,933,386,752** 个物理参数。两个实体各只有 **3 行**输出权重发生实际 BF16 变化，定向修改 **7,258** 个坐标，反向 **7,262** 个坐标，其余 **356** 个权重张量逐位相同。[端到端约束（公开摘要）](readout_protocol.public.json) · [同一状态的分差与反向剂量](fit_margin.json) · [独立物理回读](physical_audit.json)

| 实体 | 拟合状态目标对最强竞争词余量 | 未用于拟合的旧保护词元首选 | 自由贪心主动选中目标词元 | 该拟合程序实际执行 |
| --- | ---: | ---: | --- | --- |
| 原纯权重 | −0.375 | 48/48 | 否 | 失败 |
| 定向读出 | **+0.250** | 48/48 | **是** | **通过** |
| 反向等剂量 | −1.000 | 48/48 | 否 | 失败 |

自由贪心验证重载三份实体，全程无词元干预。旧轨迹局部余量和自由生成属于两个独立读数。[自由重放及原始散列](free_branch_diagnosis.json)

## 同卡闭合程序

| 实体 | 旧程序严格通过 | 构造外固定程序严格通过 |
| --- | ---: | ---: |
| 原纯权重 | 13/16 | 11/36 |
| 定向读出 | **14/16** | 11/36 |
| 反向等剂量 | 13/16 | 11/36 |

原生 BF16 SDPA 左填充 batch 8 的每组都在 GPU 3 重新生成。定向在旧 16 题只新通过了拟合用的程序，其余 **15 道完整词元和停因逐位相同**。另 36 道三臂通过集合逐题相同，定向和反向分别有 **30/36、29/36** 条完整轨迹与原实物一致。全部程序均真实 EOS。[冻结测试协议（公开摘要）](execution_protocol.public.json) · [程序配对](paired_dev_code_fixed_code_36.json)

## 同卡数学

原纯权重与定向实体在 GPU 0 重跑 16 道旧数学，各严格通过 **9/16**，一增一失，配对差 **0.00 个百分点［−18.75，+18.75］**。定向另多一道最终值正确但达到长度上限。16 条完整词元及停因没有一条相同。随后原纯权重在同张 GPU、相同配置独立重跑为 **10/16**，同权两轮完整轨迹一致也为 **0/16**。长程数学的这些差别需结合原权重自身的运行波动解读。[同卡三组配对](paired_execution.json) · [原权重同卡 A/A](math_same_device_aa/README.md)

## 固定正文

同一张 H100 重跑两组开发正文。定向输出头相对相同物理预算的原学生，PG‑19 PPL 点差为 **+0.000570%［−0.000126%，+0.001571%］**，困难 C4 的点差为 **−0.000003%**。两个效果在原正文尺度上都接近零。[逐文同卡配对](prose_same_device/paired.json)

## 复现

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.olmo3_execution_prefix_oracle --gpu 0
.venv/bin/python -m scripts.olmo3_execution_prefix_readout --gpu 0
.venv/bin/python -m scripts.eval_olmo3_execution_prefix_readout diagnose
.venv/bin/python -m scripts.eval_olmo3_execution_prefix_readout code
.venv/bin/python -m scripts.eval_olmo3_execution_prefix_readout math
.venv/bin/python -m scripts.report_olmo3_execution_prefix_readout
```
