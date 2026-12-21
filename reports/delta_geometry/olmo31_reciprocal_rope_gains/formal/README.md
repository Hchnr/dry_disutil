# 新版 OLMo 3.1 Code 和 Math 的等参正式验收

将低频倒数 Q/K 归一化增益写到原生 BF16 权重。实体实存 **7,298,011,136** 个参数，保持原结构、分词器和缓存接口。355 个张量全部完成落盘回读，独立加载实测 32 条原生提示。对已构造的供体模型，本次增益更新读取 **零个新增样本**，构造 **零次教师前向或反向**。该供体权重继承此前两次拟合中合计 **256,392 个回放输入位置**的选择过程。 [增益构造和数据口径](../README.md) · [原生权重回执](checkpoint.json) · [严格重载](native_reload.json)

## 全量同题比较

| 同一格式和原生 BF16 任务 | Code 3.1 | Math 3.1 | 未加倒数增益的供体 | 新等参学生 |
| --- | ---: | ---: | ---: | ---: |
| GSM8K 原数字正确 / 1,319 | 849 | 695 | 870 | **892** |
| GSM8K 原数字正确且自然 EOS / 1,319 | 726 | 529 | 727 | **750** |
| HumanEval 执行通过 / 164 | 77 | 67 | 76 | **79** |

按原验收规则分别对任务内题目配对重采样，每次取两位教师中专项等权分最高者。新学生的原专项等权分比最强教师高 **2.24 个百分点［+0.19, +4.37］**。GSM8K 原数字差 **+3.26［+0.83, +5.76］**，HumanEval 差 **+1.22［−1.83, +4.88］**。若数学端只计数字正确且自然 EOS，专项等权差变为 **+1.52［−0.43, +3.54］**。通用选择题同一权重覆盖 **14,256** 道，相对公共底座等权宏平均为 **+0.049 个百分点［−0.118, +0.216］**，原单项和总体门槛全部通过。因此该实体通过项目原等参验收，严格收束的独立优势仍未确认。 [原专项分数和区间](scores.json) · [完成原因与原数据指纹](comparison_receipt.json) · [同一实体的通用验收](../utility/README.md)

## 增益来自哪些题

正式生成完成后的同题审计使用实际导出的原供体作为对照。相对这个供体，新学生的原专项分变化 **+1.75 个百分点［+0.34, +3.30］**，用正确且自然 EOS 算数学时为 **+1.79［+0.50, +3.19］**。原供体通过的 **76** 道代码全部保留，另新增 **3** 道。数学有 **84** 道新增正确自然结束、**61** 道丢失。前者有 **53** 道原来数字错误且触顶，**30** 道原来数字正确但触顶，另一道原来输出错误后自然结束。平均数学续写 **426.32 / 426.46** 词元，新增正确结束的题没有转化成整套数学题生成长度的下降。 [逐题迁移与长度](donor_transitions.json) · [原供体同题结果](../../olmo31_sequence_weight_balance/donor_only/formal/README.md)

在正式原始输出写出前冻结的外部复评中，GSM-Symbolic P1 的正确且自然结束与 Code 3.1 同为 **13/64**，实际未加增益的供体 **15/64**。HumanEval+ 新增断言重判同提示程序，学生与 Code 3.1 同为 **66/158**。这两项外部评估均未建立对最强教师的专项优势。 [新数值变体、模板配对和独立断言](../external/README.md)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/prepare_olmo31_reciprocal_formal.py freeze
flock /tmp/dry_disutil_20261218/cuda5.lease .venv/bin/python \
  scripts/prepare_olmo31_reciprocal_formal.py run --device cuda:5
.venv/bin/python scripts/report_olmo31_reciprocal_formal.py report
.venv/bin/python scripts/audit_olmo31_reciprocal_donor_transitions.py report
```

单卡正式原生生成约 **966 秒**。以上协议锁定原 1,483 道提示次序、原有长度上限、两位教师记录和同一词元序列。 [完整生成协议（公开摘要）](protocol.public.json) · [专项评分协议](score_protocol.json) · [供体迁移比较协议](donor_transition_protocol.json)
