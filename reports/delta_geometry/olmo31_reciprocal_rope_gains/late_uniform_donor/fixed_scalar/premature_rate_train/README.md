# 同底座教师在净量乘法题上的过早作答核查

先前有一道 GSM8K 作者训练题 `author-train-3649`，Code3.1 在发出 5 个词元后以错误的 1,230 自然终止，Math3.1 计算出 1,158 并自然终止。本轮只借这道已知题确定筛查方向。该题、此前整批 72 道作者训练题和所有检出的已登记题均从新实验排除。[已有病例及对照](../older_math_teacher_train/README.md)

从作者训练文件解析并验证参考解的整数算式，用固定规则寻找“先扣除，再将净量乘以单位率得到金标”的题。优先选择两次相连扣减，再选择扣减依赖任一较早算式，最后允许其他可独立验证的较早步骤。36 道题中三类分别为 5、30、1 道。同类内按固定题号哈希排序，逐条与历史规范化题面、数字模板和连续八词片段去重。完整作者训练镜像与原文件逐行相同，只对已使用的训练题保留排查约束。筛选不读取模型输出。[作者 GSM8K 训练数据](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl) · [冻结协议（公开摘要）](protocol.public.json)

Code3.1 和 Math3.1 使用原 3649 对照的同一提示，36 道合计每臂 4,263 个输入词元，逐题提示 ID 完全相同。GPU0 顺序原生 BF16 贪心运行，batch 12，最多发出 1,024 个词元，只有预定终止 ID 或达到上限才结束。主指标为最后显式有理数正确，并单列真实 EOS 和 32 词元以前自然提交的错误答案。

对预锁条件触发的 Code3.1 行，仅在发出 32 个词元之前且自然 argmax 为终止 ID 时，改用最高的非终止词元。完整重播相同批调度，策略不读取金标。干预必须逐词复现旧答卷的所有输出，再在原生终止位置首次屏蔽 EOS，才接受该行归因。这项对照保留已经写出的错答，用来检验单靠继续生成、没有新的数学线索时能否自纠。没有更新权重。[冻结脚本](../../../../../../scripts/audit_olmo31_premature_rate_train.py)

## 原生对照

| 判定 | Code3.1 | Math3.1 | 两臂逐题并集 |
| --- | ---: | ---: | ---: |
| 最后显式数值正确 | 30/36 | 25/36 | 31/36 |
| 最后显式数值正确且真实 EOS | 29/36 | 25/36 | 30/36 |
| 不到 32 个词元即真实 EOS，显式数值错误 | 1/36 | 0/36 | 1/36 |

两臂各有 4,263 个输入词元。Code3.1 发出 20,036 个词元，自然结束 31 道、达到上限 5 道。Math3.1 发出 24,767 个词元，自然结束 26 道、达到上限 10 道。严格口径有 5 道 Code3.1 独对和 1 道 Math3.1 独对。Math3.1 减 Code3.1 的样本差值为 −11.11 个百分点，逐题配对 bootstrap 95% 区间为 −25.00 至 0.00 个百分点。[逐题计数和完整证据（公开摘要）](scores.public.json)

Math3.1 唯一独对的新训练题是 `author-train-1767`。题目有 20 行，每行 10 株，扣掉欧芹的 3 行和迷迭香的 2 行后，要计算韭菜的棵数。Code3.1 输出 `Answer: 140`，第 4 个词元后真实终止。Math3.1 从第一个词元就走了另一条轨迹，算出 \((20-3-2)\times10=150\)，再用 \(200-50=150\) 复核，于第 408 个词元后真实终止。这是新的自然轨迹分差，两位教师的解题能力仍需用终止对照区分。

## 只阻止一次 EOS，原 Code3.1 恢复正确

原生重跑逐词复现了 `Answer: 140`。在原本结束的零基位置 4，屏蔽 ID 100257 后，最高非终止 ID 是 271，对应两个换行，logit 比原终止低 1.595703125。只发生了这一次替换。原 Code3.1 随后自行计算两种正确解法，至第 422 个词元已写出可复算等式 `15*10=150`，总计 660 个词元后自然终止，把 150 写在最后一个方框里。原错值 140 始终保留在开头，冻结评分读取最后显式答案。实验证明这道题上的 Code3.1 能够自行完成所需算术，只改变终止时机便足以挽回错误。该效应只在预锁命中的 1 道题上观察到，仍未检验同类问题的覆盖率或权重写回效果。[原生 EOS 位置、替换和完整续写（公开摘要）](scores.public.json)

两臂原始轨迹的 SHA-256 分别为 `c352eb380c412ff377eee8917e00dfd48954ee615cad52d7c4db863333ca8e2a` 和 `728bf6fe277c5680f5386898ff4b0bb616e1987afc2c325fa30fa219d2a5859e`，证据文件为 `c70443d05322cce99a039fd5f393e37a8de4442c3b13942124332e0aae14621a`。

## 复现

从仓库根目录运行，冻结协议 SHA-256 为 `2d0f62af35ae37dd8a6b11cd32d75378af176aa8897cbe1cfd1ee01a84309e32`。实际原始答卷和日志存于 `/tmp/dry_disutil_20261218/olmo31_premature_rate_train/`。

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u -m scripts.audit_olmo31_premature_rate_train freeze
flock -n /tmp/dry_disutil_20261218/cuda0.lease bash -c '
  .venv/bin/python -u -m scripts.audit_olmo31_premature_rate_train run --role code31 &&
  .venv/bin/python -u -m scripts.audit_olmo31_premature_rate_train run --role math31 &&
  .venv/bin/python -u -m scripts.audit_olmo31_premature_rate_train report
'
```
