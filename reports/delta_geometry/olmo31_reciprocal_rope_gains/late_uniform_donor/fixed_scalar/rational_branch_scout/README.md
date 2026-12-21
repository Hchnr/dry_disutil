# Math3.1 与等参融合的训练题分岔核查

选取 MATH 作者训练集的 algebra 与 number theory 分片，题目等级 3、4、5，每个主题和等级各 8 道，共 48 道。每题要求作者参考答案和仓库评分器都能解析为同一个精确有理数。按预先固定的题目 ID 哈希录取，与 21,451 道既有题比较规范化题面、去数字模板和连续八词片段。排查范围包括 MATH 全部 5,000 道官方测试题、MATH-500 以及此前已冻结的校准题，并显式排除同一训练分片上已用于旧校准的 24 个 ID。本轮实验没有访问这些题的生成结果。[MATH 作者数据说明](https://github.com/hendrycks/math) · [冻结的 Parquet 版本](https://huggingface.co/datasets/EleutherAI/hendrycks_math/tree/21a5633873b6a120296cce3e2df9d5550074f4a3) · [本轮协议（公开摘要）](protocol.public.json)

两臂使用同一提示，对应 4,708 个输入词元。Math3.1 与固定等参融合 `33a0a644ffb5…` 的输入 ID 逐词相同，11 个特有的保留 ID 不进入提示。使用各自词表解码，在 GPU0 顺序原生 BF16 贪心生成，batch 12、上下文 1,728、最多 1,536 个新词元。保留先前正式实验的两个自然停止 ID `100257` 和 `100265`，避免通过文本标记提前停止。两个检查点各有 7,298,011,136 个参数。

主要内容分按仓库的最后显式有理数评分，并单列真实终止。另使用 MATH 作者的 `last_boxed_only_string` 和 `is_equiv` 分别提取及判定最后一个方框答案，同样单列真实终止。作者评分沿用其原始字符串比较，匹配条件和有理数精确相等不同。单词元干预仅考虑两种评分都通过的 Math3.1 独有案例，且原融合尚未给出正确显式数值。[作者评估入口](https://github.com/hendrycks/math/blob/985bdc1696e88e8643f081a0ff4719da39f2ae2a/modeling/eval_math_gpt.py) · [作者等价判断](https://github.com/hendrycks/math/blob/985bdc1696e88e8643f081a0ff4719da39f2ae2a/modeling/math_equivalence.py)

## 原生结果

固定融合在显式数值正确且自然停止的规则下通过 28/48，Math3.1 通过 18/48。融合多 20.83 个百分点，逐题配对 95% bootstrap 区间为 +6.25 至 +35.42 个百分点。逐题任选两臂较好输出的上界为 30/48，其中 Math3.1 独有的两题经逐条核查均给出了与融合相同的数学结果。[逐题差异与配对统计](scores.json)

| 预锁评分 | Math3.1 | 固定融合 | 两臂答案并集 | Math3.1 独有 / 固定融合独有 |
| --- | ---: | ---: | ---: | ---: |
| 显式精确数值且自然停止 | 18/48 | 28/48 | 30/48 | 2 / 12 |
| 显式精确数值 | 19/48 | 30/48 | 32/48 | 2 / 13 |
| 作者方框等价且自然停止 | 4/48 | 9/48 | 11/48 | 2 / 7 |

显式数值与自然停止口径下，两题 Math3.1 独赢的首个不同词元均在零基位置 2，是 ` so` 对 ` let`。`algebra-0275` 两臂都得出平均时速 3 且自然停止，融合输出附带题目要求的 `km/hr`，冻结的数值解析未接收。`number_theory-0358` 两臂都得出 `9/1100`，融合答卷在反复核算时达到上限。只看显式数值时额外出现 `number_theory-0806`，两臂列出同样的两组因子后均到上限，Math3.1 另写出了符合解析规则的计数。作者方框评分增加的两道 Math3.1 独有题，融合均给出同样正确的数值并自然停止，省略了方框。

两道预锁严格 Math 独赢都没有符合规则的晚期运算分岔。因此没有执行强制回放，当前样本没有新增可归因的 Math 运算写入支持。计分和诊断均未用于拟合或修改任何模型。以上人工审读用于解释冻结指标，原分数保留。教师预训练是否覆盖这些公开题目未知。

两臂均成功覆盖 48 题且提示均为 4,708 词元。Math3.1 发出 64,778 词元，18 题自然停止、30 题达到上限。固定融合发出 57,430 词元，29 题自然停止、19 题达到上限。实际输出均未使用两词表中的任何差异保留 ID。Math3.1 与固定融合的原始文件 SHA-256 分别为 `b54f7af8751c00f9e079f1ecd3e9f0af0408bf424f9ccfebddeb03a02ead7576` 与 `0a2d81ec1a6c88b0b5b9dba101b455753c6053567c4922b1b91f50ec169e2f76`。[生成文件摘要](scores.json)

## 复现

从仓库根目录运行。数据、权重、词表、作者评分器和原有解码实现均由协议逐文件校验。原始生成存于下方工作目录，协议 SHA-256 为 `ef0e5757425af37d430f6cc054c57e0199208e49b8bd7559788ad0a3a00cc41b`。[独立运行脚本](../../../../../../scripts/audit_olmo31_rational_branch_scout.py)

```bash
work=/tmp/dry_disutil_20261218/olmo31_rational_branch_scout
author=https://raw.githubusercontent.com/hendrycks/math/985bdc1696e88e8643f081a0ff4719da39f2ae2a/modeling
mkdir -p "$work"
curl -fsSL "$author/math_equivalence.py" -o "$work/math_equivalence.py"
curl -fsSL "$author/dataset/util.py" -o "$work/math_box_utils.py"
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u -m scripts.audit_olmo31_rational_branch_scout freeze
flock -n /tmp/dry_disutil_20261218/cuda0.lease bash -c '
  .venv/bin/python -u -m scripts.audit_olmo31_rational_branch_scout run --role math31 &&
  .venv/bin/python -u -m scripts.audit_olmo31_rational_branch_scout run --role fixed_masked &&
  .venv/bin/python -u -m scripts.audit_olmo31_rational_branch_scout report
'
```
