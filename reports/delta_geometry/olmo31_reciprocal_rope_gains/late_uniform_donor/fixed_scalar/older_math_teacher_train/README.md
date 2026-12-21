# 原版 OLMo Math 对 Code3.1 的训练题互补性

用较早的 `Olmo-3-7B-RL-Zero-Math` 检查教师来源变化。两个发布卡都列出 `Olmo-3-1025-7B` 为底座。原版 Math 和 Code3.1 的 100,278 个词元 ID 逐项相同，80 条冻结提示输入相同，早先归档的 Code3.1 词元同样可从任一词表无损解码。原版 Math 使用发布版本 `dee26a4074b8…`，Code3.1 使用 `1ca3bb30f0e5…`。两个检查点各有 7,298,011,136 个参数。[原版 Math 发布](https://huggingface.co/allenai/Olmo-3-7B-RL-Zero-Math/tree/dee26a4074b88215cd1326472e1ab14d0259d892) · [Code3.1 发布](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Code/tree/1ca3bb30f0e51b7ef05f7d0fefcf0e6b14eefc90)

复用已有 Code3.1 算术修复研究的整批 72 道 GSM8K 作者训练题。逐题回查题目和金标到作者训练文件及固定行号。保留原顺序与批量 24、896 词元上下文、512 个生成词元上限、BF16 贪心缓存和原结束条件。调度还包括原有 8 道代码题，数学得分仅计 72 道数学题。Code3.1 使用原始逐词元归档，原版 Math 在 GPU0 按冻结协议生成。Math3.1 另有 34 道旧对照，仅覆盖原计划中 Code3.1 未正常正确收束的子集。这个训练池和其中的 Math3.1 子集均沿用旧研究的样本用途。[旧研究](../../../../code31_intermediate_repair.md) · [GSM8K 作者训练集](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl) · [冻结协议（公开摘要）](protocol.public.json)

原版 Math 输出出现之前，另按题号哈希在同一 72 道作者训练题中固定 24 道。分别真实生成两教师的 1,536 词元轨迹，保留提示、批大小和原结束规则。长短预算的配对各自计分。最后显式有理数、数值加真实 EOS 和原始末数字评分分别报告。两项实验使用可追溯的作者训练题，未更新权重。公开 MATH-500 中已观察到的极少量 Math3.1 数学互补仍只作外部诊断，不进入这里的校准证据。[24 道长预算协议（公开摘要）](long_cap/protocol.public.json) · [之前的 MATH-500 检查](../../../../math500_teacher_complementarity/README.md)

## 512 词元的完整训练题比较

| 评分 | Code3.1 | 原版 Math | 逐题并集 |
| --- | ---: | ---: | ---: |
| 最后显式有理数正确 | 40/72 | 0/72 | 40/72 |
| 最后显式有理数正确且真实 EOS | 38/72 | 0/72 | 38/72 |
| 原末数字回退评分 | 45/72 | 11/72 | 47/72 |

原版 Math 的 72 道生成都达到词元上限，Code3.1 有 41 道自然停止。原末数字评分多出的两道是 `author-train-2216` 和 `author-train-40`。逐题审读显示两臂已经分别推导出 50 瓶染料和 476 元票价，截断点的最后数字不同。以最后 64 个词元可以用不超过 16 个词元的精确周期覆盖为事后诊断，原版 Math 有 24/72 道，Code3.1 的 31 道截断中没有出现这一现象。原版 Math 有 30 道在尾段反复产生相同的自我否定短语。[72 题计分与原始轨迹摘要](scores.json)

## 延长到 1,536 词元

| 评分 | Code3.1 | 原版 Math | 逐题并集 |
| --- | ---: | ---: | ---: |
| 最后显式有理数正确 | 21/24 | 5/24 | 21/24 |
| 最后显式有理数正确且真实 EOS | 21/24 | 4/24 | 21/24 |
| 原末数字回退评分 | 23/24 | 6/24 | 23/24 |

长档两臂各输入 2,764 个提示词元。Code3.1 发出 12,625 词元，24 道均自然停止。原版 Math 发出 33,339 词元，仅 4 道自然停止。20 道截断输出中有 15 道的最后 64 个词元呈现不超过 16 词元的精确周期。`author-train-40` 的原版 Math 持续重复到 1,536 词元，Code3.1 在 564 词元给出 476 元并自然停止。`author-train-3649` 的旧 Math 从 512 档到长档持续循环同一数位拆分，始终没有加总到 1158。延长预算让原版 Math 能自然正确提交少数题，全部落在 Code3.1 已答对的集合内。[24 题配对分数与出词统计](long_cap/scores.json)

短档 Code3.1 原归档及原版 Math 新归档的 SHA-256 分别是 `7709e33a94bbbe010b77d34a80215cba1cb9f4a099d1ec7ba014f2a8036b339a` 与 `7bc5e51ebcd77be4c2099c73853b307c0d54b68a7c3c7e9611b74af716ed4e00`。长档两者为 `26d87a05cbefdbd142deffc23d404243576ed9d0b8361f65dee206d67fe88987` 与 `41e934aab1b580cdb772f46d766df77bfac2c6c4e863c54ff79a071db9089290`。

## 既有 Math3.1 轨迹仍有一个真实计算互补

旧对照只在 34 道 Code3.1 未完整正确的作者训练题运行 Math3.1。此子集有两道 Math3.1 的显式正确且自然停止。`author-train-4918` 的 Code3.1 正文已经算出 54 分，Math3.1 的独有之处是提交答案并停止。`author-train-3649` 的 Code3.1 在 5 个词元后以错误的 1230 停止，Math3.1 列出 ((440-39-15)\times3=1158) 并在 487 个词元后自然停止。原版 Math 在 512 词元内推到 386 只母鸡，并算出三项 (900,240,18)，随后反复核算、未完成加总。这个既有作者训练病例明确展示了 Math3.1 与 Code3.1 的算术互补，也展示了更换为原版 Math 后的收束困难。

`author-train-3649` 已纳入先前的可写入性研究。该研究对共同前缀 `440−39=401` 做了精确核查，两臂都把 401 排第一，最终支持的相反局部偏好为零，实际写回为零。这条真实轨迹可以解释教师行为，不能当作未见的新支持。[旧可行性试验](../../../../code31_intermediate_repair.md) · [前缀审计](../../../../code31_intermediate_repair_prefix_audit.json)

## 复现

从仓库根目录运行。旧版原始轨迹位于 `/tmp/dry_disutil_20261218/olmo31_older_math_teacher_train/`。短档协议 SHA-256 为 `ac69b9e53f9fe530e45f846d4cda269b2d9b2b8c91db0c082e601c366a5e0dcb`，长档 `001d5165e09beebb6fc85bb4a7a8bb2309dc4caff39facc46877b90c8d61d402`。[短档脚本](../../../../../../scripts/audit_olmo31_older_math_teacher_train.py) · [长档脚本](../../../../../../scripts/audit_olmo31_older_math_teacher_long.py)

```bash
math_work=/tmp/dry_disutil_20261218/olmo31_older_math_teacher_train
mkdir -p "$math_work"
curl -fsSL 'https://huggingface.co/allenai/Olmo-3-7B-RL-Zero-Math/raw/dee26a4074b88215cd1326472e1ab14d0259d892/README.md' -o "$math_work/old_math_card.md"
curl -fsSL 'https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Code/raw/1ca3bb30f0e51b7ef05f7d0fefcf0e6b14eefc90/README.md' -o "$math_work/code31_card.md"
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u -m scripts.audit_olmo31_older_math_teacher_train freeze
.venv/bin/python -u -m scripts.audit_olmo31_older_math_teacher_long freeze
flock -n /tmp/dry_disutil_20261218/cuda0.lease bash -c '
  .venv/bin/python -u -m scripts.audit_olmo31_older_math_teacher_train run &&
  .venv/bin/python -u -m scripts.audit_olmo31_older_math_teacher_train report &&
  .venv/bin/python -u -m scripts.audit_olmo31_older_math_teacher_long run --role code31 &&
  .venv/bin/python -u -m scripts.audit_olmo31_older_math_teacher_long run --role old_math &&
  .venv/bin/python -u -m scripts.audit_olmo31_older_math_teacher_long report
'
```
