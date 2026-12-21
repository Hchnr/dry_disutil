# OLMo 3 7B 的 7.397% 同参选词扩展

从通过六语复评的 6.937% 实体出发，保留原先的 17,152 个删除 ID。相同主干再延伸 **4,096 个 ASCII 词元**，输入与输出矩阵各删 4,096 行，实际再少 **33,554,432** 个参数。新实体仍为 **6,758,199,296** 参数，较完整教师少 **7.396698%**。对照档直接沿用原 2,048 词元排序追加 4,096 行。两个新实体同预算、同主干，沿用完整 BPE 图。[构造预锁](plan.json) · [同参直接切片](../olmo3_bpe_head_transport/README.md) · [原 6.937% 实体](../olmo3_bpe_visibility/context_rebalanced/README.md)

## 跨训练上下文选新增行

保留原来的解析概率上限、ASCII 保护和首次合并排名下限。估计每个候选在已缩词表中的首片段 KL 和后续片段代价。分别在原 WikiText-2 的 2,048 个位置、另四篇 WikiText-2 的 1,024 个位置、四篇 C4 训练文档的 1,024 个位置计算平均代价。以三个代价中的最大值乘以同一解析代价，在剩余 6,542 个候选中取最小的 4,096 项。三批共用同一排名锚，零反向、零权重更新。[输入与实体指纹](construction.json) · [导出实现](../../../scripts/olmo_bpe_context_envelope.py)

两个同参词表的新增删除集合重合 **3,591 项**，各有 **505 项**不同。直接切片在原 WikiText-2 视图的逐行代价和为 **0.000531**，新 WikiText-2 与 C4 视图分别为 **0.03535、0.01135**。换过词元以后，三组对应 **0.000685、0.000683、0.000749**。这个局部代价的量级变化在后续真实原文损失上缩小到了十分之一个百分点以内。[按视图统计](construction.json) · [同文对照](development/summary.csv)

## 开发与固定英文留出

| 语料 | 新档相对完整教师的 BPB 增幅［配对 95% 区间］ | 相对同参直接扩展 |
| --- | ---: | ---: |
| 开发 PG-19，50 篇 | +1.757%［+1.522%, +1.985%］ | −0.07270%［−0.15412%, −0.00169%］ |
| 开发 C4，128 篇 | +1.460%［+1.272%, +1.664%］ | −0.02108%［−0.07979%, +0.03957%］ |
| 固定留出 PG-19，100 篇 | +1.803%［+1.614%, +1.999%］ |  |
| 固定留出 C4，128 篇 | +1.512%［+1.287%, +1.781%］ |  |
| C4 保留主机，512 篇 | +1.394%［+1.298%, +1.497%］ |  |
| PG-19 长窗，52 本 | +1.842%［+1.695%, +1.997%］ |  |

原同参直接扩展的 PG-19 开发上界为 **+2.060%**。新档的两个开发上界和四套固定英文留出均通过 +2% 门槛。英文留出未用于选词或确定新增词元数量。PG-19 短留出和长窗距离区间上界门槛分别不足 0.002 和 0.003 个百分点。[开发逐篇](development/per_document.csv) · [短英文留出](english_holdout/summary.csv) · [新 C4 主机及长窗](extended/summary.csv)

## 新 OPUS-100 验证划分

下载同一作者版本的五组官方 validation Parquet，剔除与所用语言的任意官方 test 句子重复的行，以及同一语言中重复出现的文本。英语和中文取同一组 en-zh 的两侧。逐句核验原有 WMT24++ 评测原文也无标准化精确重复。每八个源句组成一篇，固定字节范围，三份权重同原文评分。[原始数据](https://huggingface.co/datasets/Helsinki-NLP/opus-100) · 分组和原始文件 SHA（本地文件 `data/opus100_envelope_validation/manifest.json`）

| 语种 | 组数 | 相对完整教师 BPB［配对 95% 区间］ | 相对 6.937% 等流程锚点 |
| --- | ---: | ---: | ---: |
| 英语 | 249 | +2.142%［+1.907%, +2.388%］ | +0.626% |
| 阿拉伯语 | 245 | +1.699%［+1.487%, +1.916%］ | −0.003% |
| 印地语 | 216 | +0.826%［+0.708%, +0.952%］ | +0.003% |
| 日语 | 239 | +1.641%［+1.425%, +1.864%］ | −0.013% |
| 俄语 | 247 | +1.596%［+1.396%, +1.795%］ | +0.012% |
| 简体中文 | 249 | +1.046%［+0.931%, +1.167%］ | +0.021% |

新档的五个非英语留出上界均低于 +2%。英语的增幅上界 **+2.388%**，这一版未通过六语合取门槛。相对 6.937% 词表，新增 ASCII 裁剪的实测损失集中在该批英语文本。[完整配对及门槛判定](opus_validation/summary.csv) · [逐篇评分](opus_validation/per_document.csv)

在这 249 组英语原文中，**97 组**发生切分变化，合计多出 **127 个词元**，每字节损失相对 6.937% 锚点增加 **1.722%**。其余 **152 组**的实际词元序列逐条一致，每字节损失变化 **−0.047%**。这是模型冻结后的切分分层结果。[分组计数和逐段损失](opus_validation/tokenization_exposure.json) · [分层脚本](../../../scripts/audit_olmo_bpe_envelope_exposure.py)

## 英文通用题复评

同一份实体按原提示、选项、按 Unicode 码点归一的继续词元似然和分层 RoPE，评估全部 **14,256** 道 PIQA、ARC-Easy 与 HellaSwag。分词器预检逐条验证了原提示仍是所有完整选择的精确词元前缀。三项等权准确率为 **77.876%**，原教师为 **78.021%**，配对变化 **−0.145 个百分点［−0.474, +0.180］**，三项和均分均通过原门槛。HellaSwag 的下滑为 **−0.508 个百分点［−0.787, −0.229］**。[原任务逐项](general_quality/quality_gate.csv) · [配对逐题预测](general_quality/quality_gate_per_item.csv) · [冻结输入](general_quality/protocol.json)

四组英文文本、通用多选和 OPUS-100 验证均核对到同一份冻结模型。[模型指纹与评测判定](outcome.json)

## 复现

```bash
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
root=reports/query_compact/olmo3_bpe_context_envelope
.venv/bin/python scripts/olmo_bpe_context_envelope.py --plan "$root/plan.json" --device cuda:5
.venv/bin/python scripts/seal_olmo_bpe_context_envelope.py
.venv/bin/python scripts/score_olmo_ascii_bpe.py --plan "$root/development/plan.json" --arm ascii --device cuda:5
.venv/bin/python scripts/score_olmo_ascii_bpe.py --plan "$root/development/plan.json"
for stage in opus_validation english_holdout; do
  .venv/bin/python scripts/seal_olmo_bpe_envelope_holdout.py "$stage"
done
.venv/bin/python scripts/audit_olmo_bpe_context_envelope.py extended
.venv/bin/python scripts/score_olmo_visible_extended.py --plan "$root/extended/plan.json" --device cuda:0
.venv/bin/python scripts/audit_olmo_bpe_context_envelope.py choices --device cuda:2
```

新 OPUS 验证划分分别以 `--arm teacher`、`--arm anchor` 和 `--arm ascii` 调用 `scripts/score_olmo_ascii_bpe.py`。固定英文短留出只运行 `ascii`，教师与 6.937% 锚点读取冻结缓存。各阶段完成后，以同一计划再调用一次汇总入口。
