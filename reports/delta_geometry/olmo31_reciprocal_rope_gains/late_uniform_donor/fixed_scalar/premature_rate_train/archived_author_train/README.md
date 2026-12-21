# 历史训练队列中三个过早错答的 EOS 对照

在已归档的 72 道 GSM8K 作者训练题中，固定复核 3 道在 32 个词元内写出显式错误数值并自然终止的 Code3.1 答卷。原队列另有 8 道代码保护题。三道数学题均来自历史训练诊断，与新发现的 `author-train-1767` 相互独立。此处用于机制复核，不作盲测，也没有写入权重。[原训练队列](../../../../../code31_intermediate_repair.md) · [新题 1767 的原生对照](../README.md) · [本轮冻结协议](protocol.json)

重新使用原队列、原模型、24 路批处理、896 词元缓存及原生成上限。两臂均只为这三道题禁用文本启发式停止，其他 77 道沿用原规则。第一臂允许真实 EOS，要求全部 80 道的词元序列和结束方式与旧归档一致。通过后，第二臂在三题各自发出 32 个词元前，把 EOS 换为实际排在最前的非终止词元。每题首次干预须命中原 EOS 位置，之前的原样词元及该步骤完整 BF16 logits 的 SHA-256 都与第一臂一致。三个对应关系缺一即只报告重放诊断。

| 题目 | Code3.1 原错答 | 作者金标 | EOS 的零基位置 |
| --- | ---: | ---: | ---: |
| `author-train-1115` | 96 | 48 | 6 |
| `author-train-3649` | 1,230 | 1,158 | 5 |
| `author-train-7421` | 120 | 160 | 4 |

## 完整匹配后的实测

关闭三题的文本停止规则后，原生对照 80/80 道逐词元及结束方式完全复现。延迟臂的三次首次干预均匹配对照前缀、原 EOS 位置和完整 BF16 logits。每题仅阻止了一次 ID `100257`，实际替换为排名最高的非终止词元 `271`，即两个换行。三条续写都推导出正确数值，随后继续复算，到原定 512 词元上限仍未提交正确终稿。因此原严格评分仍为 **0/3**。[完整矩阵与续写（公开摘要）](scores.public.json)

| 题目 | 原 EOS 相对双换行的 logit 差 | 续写中的正确计算 | 读到该算式所需的生成词元 | 提交正确答案且真实 EOS |
| --- | ---: | --- | ---: | --- |
| `author-train-1115` | 2.4297 | 16 只扇贝重 2 磅，按每磅 24 元得 48 元 | 299 | 否 |
| `author-train-3649` | 2.2461 | 386 只母鸡各下 3 枚蛋，分项相加得 1,158 枚 | 302 | 否 |
| `author-train-7421` | 1.3047 | 余下 1,600 分给 10 人，每人得 160 | 286 | 否 |

这三道历史题把早期错误结束与后续算术推导区分开。只延后 EOS 能让 Code3.1 展现三道题的正确推导能力。在固定的 512 词元上限内，正确推导未成为可提交的终稿。新病例 `author-train-1767` 在 1,024 词元预算下，到 660 个词元才提交正确终稿并自然结束，两个口径分开报告。控制队列生成 29,709 个词元，延迟队列生成 31,230 个。固定证据 SHA-256 为 `fd0d2c8f3d4e07e9ad1cbd7e2bac5eb53bda507c230cdcfc7338f299f6dc753e`。CPU 独立复核了三道题的前缀、首次干预、全文解析和正确算式位置。[前一独立病例](../README.md)

## 复现

在仓库根目录运行。冻结协议 SHA-256 为 `42efbeacc38c9956225efc4b29c51b94d6c7787b0000c9ba704f22493aed714f`。[独立脚本](../../../../../../../scripts/audit_olmo31_archived_train_terminal.py)

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u -m scripts.audit_olmo31_archived_train_terminal freeze
flock -n /tmp/dry_disutil_20261218/cuda0.lease .venv/bin/python -u -m scripts.audit_olmo31_archived_train_terminal run
```
