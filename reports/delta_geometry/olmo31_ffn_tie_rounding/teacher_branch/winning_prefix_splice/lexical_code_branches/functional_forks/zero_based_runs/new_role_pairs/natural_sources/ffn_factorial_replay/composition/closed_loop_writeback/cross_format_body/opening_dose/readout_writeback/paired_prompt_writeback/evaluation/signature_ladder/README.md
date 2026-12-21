# 完整代码的提示偏差与程序体写回

在较难的完整程序提示下，固定围栏或再给出正确函数声明，融合模型仍只通过 **1/12** 道题。只改请求的首句就提高到 **7/12**。把四条经过执行验证的代码续写写回正常 Math3.1 输出头，冷加载后能在原始输入上独立通过 **4/4** 道拟合题。换到封存的 12 道新函数，同一提示仍为 **2/12**，与 Math3.1 相同。局部静态写回可以解除已定位的失败，独立检验尚未显示跨函数收益。

## 固定声明后仍受请求措辞影响

沿用上一轮已评测的 12 道函数。强制的三个前缀都只含围栏或题面已经给出的声明、文档字符串，任何前缀单独评分都未通过。三位模型在各臂均输出了预期函数名。表中数值为实际执行断言通过数，每格 12 道。

| 接收检查点 | A 围栏 | A 加声明 | A 加文档 | B 围栏 | B 加声明 | B 加文档 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code3.1 | 7 | 7 | 9 | 1 | 1 | 3 |
| Math3.1 | 6 | 6 | 5 | 3 | 3 | 2 |
| 融合底座 | 6 | 6 | 8 | 1 | 1 | 4 |

只替换 B 首句。原句说明评分者会运行代码，替换句直接要求实现函数。两句都是 13 个原生词元，其余提示 ID 与位置保持相同。两臂强制相同的围栏和声明，不提供实现。融合底座从 **1 到 7**，Math3.1 从 **3 到 6**。[声明协议](protocol.json) · [首句协议](stub_clause/protocol.json) · [融合结果](stub_clause/fusion_parent.json) · [Math3.1 结果](stub_clause/math31.json)

固定原始 B 请求，用改写请求产生的同模型残差替换最后声明词元处的一层残差，融合底座在第 16 层从 **1/12 到 4/12**，第 24 与第 31 层各保持 **1/12**。各层反向干预均为 **1/12**，BF16 残差能量相对误差最大 **0.0591%**。这一干预只改变某层某个位置，未替换此前词元的缓存状态。[第 16 层](stub_clause/signature_state/layer16.json) · [第 24 层](stub_clause/signature_state/layer24.json) · [第 31 层](stub_clause/signature_state/layer31.json)

## 用短程序体续写做因果对照

只纳入满足来源条件的既有样例。Code3.1 在 A 下给出能执行通过的程序体。在 B 下以相同声明为起点，给接收模型同长度的两种近期续写。任一前缀本身都无法通过断言。表中为最终执行通过数。

| 接收检查点 | 4 词元教师／自身 | 8 词元教师／自身 | 16 词元教师／自身 |
| --- | ---: | ---: | ---: |
| Math3.1 | 3/4 ／ 0/4 | 4/4 ／ 0/4 | 4/4 ／ 0/4 |
| 融合底座 | 5/6 ／ 0/6 | 6/6 ／ 0/6 | 6/6 ／ 0/6 |

这些是同一程序的前缀干预，来源题号包含在后续写回的开发流程中。[长度、等剂量自身对照与原始回执](body_dose/protocol.json)

## 静态权重与独立执行

首轮末层 FFN 写回仅登记了两处分岔，七个候选都未使这两条轨迹完整到达目标前缀，实物未导出。登记遗漏了两条原输出提前发出 EOS 的轨迹，原评分档案的已发出词元列表不包括 EOS。本轮将这两条停止动作放回原生竞争位置，并在原始 Math3.1 的真实隐藏态上求解输出词元分差。137 个历史保护位置的首选均维持，保护文本的相对输出投影扰动约 **1.69×10⁻⁶**。[FFN 构造](body_dose/math_body_writeback/construction.json) · [含 EOS 的登记（公开摘要）](body_dose/math_body_writeback_eos/protocol.public.json) · [BF16 权重构造与摘要](body_dose/math_body_writeback_eos/construction.json)

实物保持 **7,298,011,136** 个参数，只有输出头中 **6 行、22,110 个 BF16 坐标**发生变化。实际检查点中，正反向更新的平方 L2 相差 **0.00452%**，方向余弦 **−0.999965**。只看发生改动的六行，每行原权重绝对值最大的约一成占原权重平方能量 **45.86%**，只承载写回平方能量 **9.90%**。六行中，围栏词元和带前导空格的 `Convert` 两行合计承载 **86.0%** 的写回平方能量。四条来源的第一次自然分岔均在第一个生成词元，其中两条原本直接 EOS。实物复现了经过验证的后续程序体前缀，独立结果显示收益依赖来源轨迹。[BF16 回读统计](body_dose/math_body_writeback_eos/weight_geometry.json)

三份检查点都从完整原始 B 请求自由生成，全部以真实断言评分。两个组的划分只依据是否进入拟合。之前的 8 道非拟合题已用于诊断，另外 12 道由独立编写者提前封存。

| 实物 | B 拟合源题 / 4 | B 已见非拟合 / 8 | 独立签名补全 / 12 | 独立 A / 12 | 独立 B / 12 | 独立 A 与 B 均过 / 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Math3.1 | 0 | 0 | 7 | 1 | 2 | 0 |
| 正向写回 | 4 | 1 | 7 | 2 | 2 | 1 |
| 等剂量反向 | 0 | 0 | 7 | 3 | 2 | 2 |
| Code3.1 | — | — | 7 | 0 | 0 | 0 |

五道正向开发题都自然 EOS。正向在独立 B 上相对 Math3.1 新增一道、失去一道。独立 A 正向新增一道，反向通过更多；正向收益未超过等剂量对照。该轮机械保护覆盖历史状态，独立组仅验证程序，数学的整体效果需在两域留出确认。[原请求执行](body_dose/math_body_writeback_eos/autonomous_writeback.json) · [原权重](body_dose/math_body_writeback_eos/autonomous_math31.json) · [等剂量反向](body_dose/math_body_writeback_eos/autonomous_reverse.json) · [独立逐题配对](../../independent_blind_functions/comparison.json)

### 复跑

使用本地冻结检查点和一张空闲 GPU。构造、原请求评分和独立评分各有自己的回执。独立评分按先前封存的三种格式运行，模型均为原生 BF16。

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/olmo31_signature_body_eos_writeback.py construct --gpu 1
.venv/bin/python scripts/eval_olmo31_signature_body_writeback.py writeback --gpu 1
.venv/bin/python scripts/eval_olmo31_paired_body_blind.py report candidate math31 reverse code31
```

独立评分运行入口及 `run` 参数见 [独立题协议](../../independent_blind_functions/README.md)，模型路径取各角色已锁定的登记文件。
