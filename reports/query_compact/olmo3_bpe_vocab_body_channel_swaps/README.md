# 7.397% 固定词表和宽度下的 FFN 通道交换

上一份词表与 FFN 交换模型恢复了 3,072 个 ASCII 词元，OPUS-100 英语的教师相对上界从 +2.388% 降到 +1.940%，阿拉伯语上界升到 +2.024%。此轮固定其全部 Q/K 权重、可见词表和每层 FFN 宽度，仍是 **6,758,199,296** 个物理参数。只在每层原剪除槽位中交换最多八分之一，且仅当训练探针支持这一整组交换时写回。使用上一轮完全相同的 5,632 个多域、多语输入位置。[上一轮同参交换](../olmo3_bpe_vocab_body_exchange/README.md) · [方案冻结](plan.json)

在训练位置，以每一语种或英文来源分别估计被删通道的联合输出误差。用下投影列内积乘以由实际中间激活算出的二阶矩，并按原输出的 RMS 尺度与增益加权。对候选的等量复原与删除，搜索同时压低最坏组和均值的交换。保留独立于拟合的训练片段，用真实 post-FFN RMS 层测量被删向量。平均误差须下降，每组的相对上升最多 2%，以此决定是否接纳整层。通过同样规则重新拟合此前的 BF16 残差折叠。[构造实现](../../../scripts/olmo_bpe_vocab_body_channel_swaps.py) · [训练输入与逐层配对（公开摘要）](construction.public.json)

实际在 23 层成对替换 **256 个删减槽位**，重新接纳 **21 张**下投影上的折叠。对有替换的层，英语与阿拉伯语探针在 RMS 归一化后的相对平方误差按层中位分别下降 **15.28% 和 15.38%**，这一步比较的是局部截断，还没有计入折叠。无新增参数、无训练反向、无部署侧筛选。[原生 BF16 输出探针（公开摘要）](construction.public.json)

## 开发结果

| 对照 | 相对上一同参交换补偿档的 BPB 变化［配对 95% 区间］ | 相对完整教师上界 |
| --- | ---: | ---: |
| PG-19 | −0.01349% ［−0.03801%, +0.01363%］ | +1.56773% |
| C4 | −0.00769% ［−0.02496%, +0.01248%］ | +1.35940% |
| OPUS 英语 | −0.01202% ［−0.02696%, +0.00321%］ | +1.92804% |
| OPUS 阿拉伯语 | −0.02001% ［−0.03831%, −0.00199%］ | **+2.00179%** |
| OPUS 印地语 | −0.02628% ［−0.04153%, −0.01155%］ | +0.98432% |
| OPUS 日语 | −0.00078% ［−0.02217%, +0.01993%］ | +1.96031% |
| OPUS 俄语 | +0.00796% ［−0.00951%, +0.02559%］ | +1.84303% |
| OPUS 简体中文 | −0.03521% ［−0.04774%, −0.02210%］ | +1.23079% |

按全量逐篇结果，三组语言相对上一补偿档的改善区间均低于零。阿语的完整教师相对上界只超出原开发门槛 **0.00179 个百分点**，这份换槽后重新折叠的实体未进入 Wiki-40B。相同词表和各层等宽的实际张量计数、旧新删槽差集和 259 个相同的非 FFN 张量已逐值核验。此前评分分项、文本 ID、字节和词元总量在新旧协议间一致。逐篇汇总首次写 CSV 时因缓存与新数据字段不同而失败，合并列名后重写，原数值汇总的 SHA-256 不变。[逐篇与区间](development/summary.csv) · [物理审计](physical_audit.json) · [冻结判定](development/decision.json) · [表格修复校验](development/report_serialization.json)

## 同一新掩码的未补偿对照

只换槽时，阿语相对上一份未补偿交换实体的 BPB 下降 **0.02582%［−0.04479%, −0.00686%］**。对新掩码追加补偿后，阿语相对直接换槽的变化为 **+0.00233%［−0.00743%, +0.01146%］**。同样的追加补偿在英语、印地语与中文的配对区间低于零，补偿对语言的净收益不一致。[只换槽与追加补偿的逐篇消融](ablation/summary.csv)

直接换槽实体在消融中的八组开发上界均在 +2% 内，其中最大的是阿语 **+1.998962%**。这是检查消融结果之后选出的现成检查点，选型是事后的，确认测试是前瞻的。原组合候选的开发失败判定保留。独立确认使用早先已锁定且未看过任何模型分数的 Wiki-40B test，每语种 128 篇。三份实体对相同原文评分，候选和原 7.397% 词表扩展物理等参。[消融后的选择记录](wiki40b_mask_only/selection.json) · [Wiki-40B 原始论文](https://aclanthology.org/2020.lrec-1.297/) · [前瞻比较锁](wiki40b_mask_only/plan.json)

## 独立 Wiki-40B 的文本表示核对

第一次评分中，直接换槽实体在英语、阿语和中文通过，相对完整教师在印地语、日语、俄语的上界分别为 **+4.253%、+2.832%、+5.315%**。实际分词暴露表显示，仅原词元编号 **47,496** 在印地语切片出现 **41,973** 次。这个词元解码为字面的反斜线、`x` 和 `a`。后续核对确认，镜像接口把印地语、日语、俄语的原始字段以 `b'...'` 字节串字面量写进了 JSON 文本。首轮把转义表示当成了文章语言。首轮分数与分词暴露仍完整保存。[初次原文评分](wiki40b_mask_only/summary.csv) · [被恢复词元的实际暴露](wiki40b_mask_only/tokenization_exposure.json)

纠正时逐个验证此前请求的原始响应 SHA-256，按相同的行索引、Wikidata ID 和文章版本找回完整源字段，先把字节串还原为 UTF-8，再去掉维基章节标记和截取固定的原文字节。没有更换任何文章，也没有调整三份模型和判据。英语、阿语与中文的评分原文逐字节一致，复用对应原始分数。印地语、日语、俄语重新评分。还原后的数据收据（本地文件 `data/wiki40b_body_exchange_native_utf8/manifest.json`） · [还原规则及配对实现](../../../scripts/restore_wiki40b_exchange_text.py)

| Wiki-40B test 语种，各 128 篇 | 相对完整教师 BPB 增幅［配对 95% 区间］ | 相对原 7.397% 词表扩展版本 |
| --- | ---: | ---: |
| 英语 | +1.541% ［+1.352%, +1.739%］ | −0.577% |
| 阿拉伯语 | +1.420% ［+1.276%, +1.574%］ | +0.106% |
| 印地语 | +1.537% ［+1.375%, +1.711%］ | +0.155% |
| 日语 | +1.677% ［+1.457%, +1.924%］ | +0.127% |
| 俄语 | +1.500% ［+1.291%, +1.718%］ | +0.091% |
| 简体中文 | +0.944% ［+0.839%, +1.054%］ | +0.069% |

还原为原生文字后，Wiki-40B 六语全部通过 +2% 门槛，最高区间上界是日语 **+1.924129%**。与此前等参词表扩展相比，三个已还原语种的 BPB 仍有小幅增加，交换的主要收益出现在英语。原始镜像文本与还原文本的评分输入不同，两组绝对损失和经过还原的字节数各自保留。[还原后的六语配对](wiki40b_mask_only/restored_utf8/summary.csv) · [逐篇结果](wiki40b_mask_only/restored_utf8/per_document.csv) · [联合判定](wiki40b_mask_only/restored_utf8/decision.json)

## 通用多选与原生运行

固定短文和长文的四套英文复评同样通过。PG-19 短留出、C4 短留出、512 个新 C4 主机和 52 本 4K–8K PG-19 长窗的每字节损失分别增加 **1.401%、1.299%、1.148%、1.324%**，配对区间的最高上界为 **+1.558%**。[短文配对](wiki40b_mask_only/english_holdout/summary.csv) · [新主机与长文](wiki40b_mask_only/extended/summary.csv)

同一份直接换槽实体在 **14,256 道** PIQA、ARC-Easy 与 HellaSwag 上的宏平均准确率为 **77.966%**，完整教师为 **78.021%**，相对变化 **−0.054 个百分点［−0.401, +0.289］**，三项和均分都过原门槛。[逐项质量表](wiki40b_mask_only/general_quality/quality_gate.csv) · [全部同题预测](wiki40b_mask_only/general_quality/quality_gate_per_item.csv)

同一 H100 的 BF16 原生推理实测中，该模型加载后少分配 **0.943 GiB**。四组输入采用单请求、原生 KV、同一原文字节和交替顺序，共计 16 对固定步数请求。相对完整教师的首词元和稳态单步墙钟中位配对变化分别为 **+10.1% 和 +30.0%**。这是共享 GPU 上原生实现的测量结果。[设备状态与逐请求计时](wiki40b_mask_only/native_device_pairs.json)

## 复现

六语、英文文本及通用多选的验收均绑定同一份权重。新学生保存 **6,758,199,296** 个参数，实际少 **539,811,840** 个。[权重指纹与全部完成记录](wiki40b_mask_only/outcome.json)

```bash
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
root=reports/query_compact/olmo3_bpe_vocab_body_channel_swaps
.venv/bin/python scripts/olmo_bpe_vocab_body_channel_swaps.py --plan "$root/plan.json" --device cuda:5
.venv/bin/python scripts/score_olmo_bpe_vocab_body_channel_swaps.py freeze
.venv/bin/python scripts/score_olmo_bpe_vocab_body_channel_swaps.py run --device cuda:5
.venv/bin/python scripts/report_olmo_bpe_vocab_body_channel_swaps.py development
```

`scripts/seal_olmo_bpe_vocab_body_mask_holdout.py` 冻结消融后选出的未补偿模型。使用 `scripts/score_olmo_ascii_bpe.py` 按 Wiki-40B 计划分别运行 `teacher`、`anchor` 和 `ascii`。`scripts/restore_wiki40b_exchange_text.py freeze` 从固定文章生成还原后的文本评测计划，再对三个模型运行同一评分脚本，并调用 `scripts/restore_wiki40b_exchange_text.py report` 复用逐字节一致的原始语言分数。多选与原生计时使用 `scripts/audit_olmo_bpe_vocab_body_mask_choices.py` 和 `scripts/bench_olmo_bpe_vocab_body_mask_native.py`。
