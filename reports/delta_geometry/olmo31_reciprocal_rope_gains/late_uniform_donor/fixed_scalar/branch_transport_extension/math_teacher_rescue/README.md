# 等参融合的 Math3.1 代码分岔扩展核查

此前在 APPS 首批拟合题中，Math3.1 在 Code3.1 和等参融合模型均失败的 140 题中通过了 4 题。三题的原生 BF16 状态通过复核，分岔均发生在第 2 个生成词元。Math3.1 的分岔词元在等参融合模型中排名第 2、3、2，距原词元分别为 0.125、0.1875、0.0625 logit。此次独立核查验证后一批拟合题是否也存在可以用同一方式复现的分岔。[原三题 BF16 状态和验证记录](../../branch_transport/math_teacher_code_rescue/native/states.json)

[原拟合集扩展](../protocol.json)固定使用 APPS `fit[192:384]` 的 192 题。等参融合模型和 Code3.1 各通过 49 题，其中 47 题同时通过，141 题同时失败。本轮在读取 Math3.1 输出前锁定全部 141 道双败题，与原有 140 道 Math3.1 题完全隔离。保留原融合实体 `33a0a644ffb5…` 和 7,298,011,136 参数。实验采用官方 Math3.1 权重和项目的原生 BF16 缓存贪心解码，batch 12，上下文容量 896 词元，最多生成 384 词元。代码使用原有的隔离程序执行。Math3.1 使用自身 EOS。Math3.1 与原融合的提示经双端编码比对，所有进入分岔核查的词元均可无损映射。[本轮冻结协议](protocol.json)

Math3.1 在 141 题上通过 6 题，其中 5 题自然停止，1 题达到长度上限后仍通过隐藏断言。完整运行包含 15,407 个提示词元和 20,811 个发出词元。其余答卷为输出错误 89、语法错误 25、运行异常 19、超时 2。Math3.1 与原融合在六个通过案例的第一个差异分别位于零基位置 7、12、22、0、7、1，全部进入预锁的分岔核查。逐题生成存于 `/tmp/dry_disutil_20261218/olmo31_fusion_branch_transport_extension/math_teacher_rescue/math.json`，SHA-256 为 `010bb0d914e4b9eac31d0534bd767455492be6aa05a69f68d9d5b4da09b454a6`。

## 三个首分岔的严格复现

原融合在 CUDA0 重新跑完 192 题，逐题顺序、生成词元、结束原因和执行判定与存档完全相同。核查在原生缓存步骤捕获 `lm_head` 的输入和完整词表 logits，同批重算六处分岔均逐位一致。强制原词元继续解码时，以下三题完整复现原失败。只将共用前缀后的第一个不同词元替换成 Math3.1 的选择，原融合即可自然停止并通过隐藏断言。执行强制前缀本身时三题均失败。[逐题原生回放和受控续写](support.json)

| APPS 题目 | 零基生成位置 | 原词元 ID → Math3.1 词元 ID | Math3.1 词元在原融合中的排名 | 原词元减 Math3.1 词元的 logit 差 |
| --- | ---: | --- | ---: | ---: |
| `apps-train-04461` | 7 | 15039 → 326 | 2 | 0.0625 |
| `apps-train-03445` | 12 | 369 → 422 | 2 | 0.1875 |
| `apps-train-03750` | 1 | 12197 → 471 | 并列 2 | 0.3125 |

另三题各有一个排除原因。`apps-train-02798` 的强制前缀已能通过，无法把效果归因于后续续写。`apps-train-03226` 的 Math3.1 分支通过，强制原词元的对照却未复现原词元序列。`apps-train-03213` 替换后仍执行失败。

原融合完整回放消耗 19,988 个提示词元和 24,847 个生成词元。两种强制分支共重新输入 1,452 个提示及前缀词元，续写 1,259 个新词元。BF16 状态文件 `support.safetensors` 的 SHA-256 为 `a7aa2a963ae8b56e67e3fd0ff4ebd48df01ba9b9ad9f9c5aa032108e1866f33d`。CPU 独立核对了三题的提示后共同前缀、两种分支词元、每题 4,096 维隐藏向量与 100,278 维 logits 的逐字节摘要，以及从 logits 重算的排名和差值。[证据清单及张量路径](support.json)

这三道训练题表明 Math3.1 在写代码时也可提供对原融合有用的、原融合已经赋予高排名的备选动作。两批拟合题累计得到六个严格 Math3.1 分岔。结果仅衡量给定前缀和干预词元时的因果续写。此次核查零次反向、零次权重更新，仅使用拟合题。现有定位融合仍使用此前固定的四条 Code 和三条 Math 支持。本轮三条新证据单独归档。

## 复现

从仓库根目录运行同一套[核查脚本](../../../../../../../scripts/audit_olmo31_extension_math_branch_support.py)。冻结协议 SHA-256 为 `2c7d52c2328e7408cda07cb71b6719e9a930777bc8433ba3706fa6d097cc9e2d`。

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u -m scripts.audit_olmo31_extension_math_branch_support freeze
flock -n /tmp/dry_disutil_20261218/cuda0.lease bash -c '
  .venv/bin/python -u -m scripts.audit_olmo31_extension_math_branch_support generate &&
  .venv/bin/python -u -m scripts.audit_olmo31_extension_math_branch_support support
'
```
