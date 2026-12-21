# Qwen2.5-1.5B 全词表的 BF16 逐位去重

官方 Qwen2.5-1.5B 的词嵌入和输出头共享一份矩阵。对整张矩阵逐行按 BF16 原始位模式分组，151,936 个逻辑 ID 只需 **149,805 个物理权重行**。固定取每组首个 ID 对应的行，输入按表查找权重，输出先乘较窄矩阵，再索引恢复每个逻辑 ID 的 logit。保留原分词器、151,936 个输出列和重复列在 softmax 分母里的全部权重。

独立参数从 1,543,714,304 降到 **1,540,441,088**，减少 **3,273,216（0.21203509%）**，为[仅去重保留尾部](../qwen15b_tied_tail/README.md)的 8.46 倍。BF16 权重文件少 6,546,432 字节，额外 JSON 索引 1,709,825 字节，两者合计净少 4,836,607 字节。构造使用 0 个校准 token、0 次教师前向和 0 次反向。保存后逐位恢复整张词表权重，其余 337 个权重张量保持相同。[冻结方案](plan.json) · [实体和索引指纹](construction.json)

## 权重与词元分布

- 分词器登记的 151,665 个 ID 里，有 **1,861 个重复权重行**，集中在 79 组。`0xC0` 和 `0xF7` 两个单字节原型分别覆盖 446 和 258 个额外 ID。271 个保留 ID 中有 241 个可复用词表内的原型，整段尾部只引入 1 个额外原型。[别名组和 ID 分布](vocabulary_audit.json)
- 1,861 个重复行包括 1,840 个基础 BPE ID 和 21 个追加 ID。基础 BPE 中有 1,821 个重复权重的拼写单独可严格解码为 UTF-8，其中 1,494 个含泰文字母、191 个含 Unicode 名称以 CJK 开头的字母、74 个含阿拉伯字母。同一拼写可计入多个类别。[词元拼写和字母分布](alias_spelling_audit.json)
- 1,840 个基础 BPE 重复权重行中，只有 11 个的单词元解码文本与原型相同，原始字节均不同。1,821 个有效 UTF-8 拼写中有 5 个单独送入原 tokenizer 可得到自身 ID，例如 `PostalCodesNL` 仍能产生自己的 ID，它的权重却与单字节 `0xC0` 完全相同。孤立重编码只覆盖这一输入条件。因此分组依据应是权重是否逐位相同，输出仍保留每个 ID；以权重碰撞直接合并分词器 ID 会改变模型接口。[分词器重编码审计](vocabulary_audit.json) · [可重编码实例](alias_spelling_audit.json)

## 原生单步精度和独立留出

原生 BF16 SDPA 下，六个固定自然提示分别使用英语、中文、日语、俄语、阿拉伯语、印地语，另有一个含 4 个实际编码别名 ID 的固定诊断。7 个提示的最后层所有位置隐状态逐值相同，最后一位置的 argmax 都相同；较窄 GEMM 后恢复全部 logits 的最大绝对差为 0.0625，相对 L2 为 6.31×10⁻⁵–1.02×10⁻⁴。把同一份实体的权重临时按原 151,936 行展开，再用原 GEMM 形状对相同隐状态求输出，六个自然提示的全部输出 logits 逐位一致。实际 PPL 评测使用较窄 GEMM。这里测量结构参数和精度，未测时延。[自然单步探针](natural_probe.json) · [原形状回放](dense_shape_replay.json)

保持原 2,048 token 窗口、原分词器和同文档 10,000 次 bootstrap。两个开发集、两个独立留出都通过预先固定的 +2% 上界。

| 阶段与语料 | 篇数 / 目标 token | 教师 PPL | 实体 PPL | 相对变化和配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 开发 PG-19 | 50 / 98,001 | 14.73109239 | 14.73105603 | −0.00024687% [−0.00106849%, +0.00057340%] |
| 开发 C4 | 128 / 225,961 | 14.04174922 | 14.04176771 | +0.00013169% [−0.00055937%, +0.00083289%] |
| 独立 PG-19 | 100 / 199,603 | 14.56907673 | 14.56903299 | −0.00030019% [−0.00089784%, +0.00029759%] |
| 独立 C4 | 128 / 228,083 | 14.22584751 | 14.22584833 | +0.00000572% [−0.00069677%, +0.00075713%] |

[开发数据](development/summary.csv) · [独立数据](independent/summary.csv) · [独立逐文档 NLL](independent/per_document.csv) · [独立判定](independent/decision.json)

这组实测支持跨架构先检查已有的精确权重共享，再评估近似压缩。词表 ID 和权重行分开计数能在 Qwen 降低少量存储参数。对应的 [V/O 压力测试](../qwen15b_gqa_value/README.md) 在只减 0.624124% 时已明显退化。词表结果因此只验证了可精确共享的部分。

后续使用同一实体跑满 PIQA、ARC-Easy、HellaSwag 的 14,256 题，宏平均 **+0.003319pp**，通过原质量门槛。共享 H100 的原生 BF16 生成实测常驻显存约少 4.44 MiB，未观测到稳定提速。[三项通用验收](general_quality/README.md) · [原生生成和算子对照](native_runtime/README.md)

## 复跑

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u scripts/score_qwen15b_full_vocab_dedup.py \
  --report reports/query_compact/qwen15b_full_vocab_dedup \
  --work /tmp/dry_disutil_20261218/qwen15b_full_vocab_dedup --device cuda:6
.venv/bin/python -u scripts/audit_qwen15b_vocab_aliases.py \
  --report reports/query_compact/qwen15b_full_vocab_dedup \
  --model /tmp/dry_disutil_20261218/qwen15b_full_vocab_dedup/model --device cuda:6
```
