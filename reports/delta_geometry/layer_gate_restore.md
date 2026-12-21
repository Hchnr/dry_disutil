# 在自然入口融合上恢复 Code 的 FFN 门控

只改两个读出词元行，原始数学诊断从 12/32 提升到 25/32，但整层移植的程序文本逐题未变，MBPP 仍为 12/32。独立合成审计没有复现完整移植特有的示例回声，且示例词元在合法的指令场景中也需要使用。本轮直接改变参与计算的中间特征，检验可执行代码能否改善。[自然数学入口映射](layer_natural_entry.md) · [合成示例回声审计](graft_code_echo_audit/README.md)

## 构造与冻结规则

只构造一个候选。以已封存的自然入口模型为锚，把第 9–16 层的 **8 个 `mlp.gate_proj.weight`** 逐字节恢复为 Code 原始 BF16 权重。在相同 FFN 输入下，SwiGLU 中间特征按 $\operatorname{SiLU}(Gx)\odot Ux$ 计算。本轮改 $G$，保留 IF 的上投影 $U$、下投影、分支输出归一化和完整注意力。自然入口的两行词元修复沿用锚点权重。和先前的输出空间投影相比，这里直接恢复门控算子，干预的是进入乘积的特征权重。

没有分层挑选、没有在诊断题上拟合。候选构造使用 **0 个校准输入词元**，沿用相同的原始提示、模型参数量与代码停止规则。固定诊断仍要求 GSM8K 至少 17/32、执行 MBPP 至少 14/32、IFEval 严格至少 36/128，且 IFEval 对 Code 的同题配对区间下端大于零。[单候选配置](../../configs/ifeval_layer_gate_restore.json) · [固定张量清单与基线](ifeval_layer_gate_restore_lock.json)

落盘后，8 张门控权重逐字节与 Code 一致，其他 347 张权重逐字节与自然入口模型一致，合计 **7,298,011,136** 参数。相对自然入口模型的实际 BF16 平方位移为 **2.335394**，第 9–16 层各层为 **0.28819–0.29599**。[逐层实际 BF16 改变量](ifeval_layer_gate_restore_energy.json) · [全部张量字节审计](ifeval_layer_gate_restore_tensor_audit.json)

## 原协议真实生成

| 模型 | GSM8K / 32 | GSM8K 输出中位词元 | MBPP 通过 / 32 | IFEval 严格 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code 教师 | 18 | 512 | 13 | 28 | 39.58% |
| 完整第 9–16 层移植 | 12 | 4 | 12 | 78 | 45.31% |
| 自然入口锚点 | 25 | 389.5 | 12 | 78 | 58.85% |
| 自然入口加 Code 门控 | 23 | 424.5 | 13 | 60 | 53.13% |

恢复门控后，MBPP 保住原先全部 12 道通过题，并使 1 道从异常转为通过，差值 **+3.13 个百分点**，同题配对 95% 区间为 [0.00, +9.38]。这道子列表长度题此前在出现第二个 `# Example` 后于第 32 个词元停止，输出尚无函数定义。恢复门控后，模型仍生成首个示例，随后成功定义并执行函数，在第 80 个词元停止。32 道中有 28 道的生成文本逐字与锚点相同。该结果确认权重变化修复了一个已经定位的代码执行失败，合成审计仍未复现完整移植特有的示例回声。[执行逐题结果](ifeval_layer_gate_restore_coding_per_item.csv) · [异常转为通过的原始现象](ifeval_layer_gate_restore_mechanisms.json) · [合成审计](graft_code_echo_audit/README.md)

数学的 32 道题仍全部以 `Okay` 开头。相对自然入口锚点净少答对 2 道，差值 **−6.25 个百分点** [−18.75, +6.25]。IFEval 减少 18 道，差值 **−14.06 个百分点** [−21.09, −7.03]。在两种模型都用结束词元停止的 109 道中，通过数从 67 降到 54，贡献总体减少的 13 道。三项等权下降 **5.73 个百分点** [−10.68, −0.78]。候选达到数学和指令门槛，执行代码仍差 1 道，独立留出未使用。[同题配对](ifeval_layer_gate_restore_paired.csv) · [结束方式分组](ifeval_layer_gate_restore_ifeval_decode_pairs.csv) · [封存的晋级判定](ifeval_layer_gate_restore_decision.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_layer_gate_restore freeze
.venv/bin/python -m scripts.ifeval_layer_gate_restore export
.venv/bin/python -m scripts.ifeval_layer_gate_restore audit
.venv/bin/python -m scripts.ifeval_layer_gate_restore run --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_gate_restore report
~~~
