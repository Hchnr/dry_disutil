# GSM8K 作者训练集的 128 道独立评估题

固定从 GSM8K 作者训练分片选 128 道题，64 道的作者解答含恰好 3 个不同且可复算的算式，另外 64 道至少有 4 个。每题保留作者行号、原题、标准答案、已复算算式、原提示和精确输入 ID。只根据作者数据固定题目并按哈希排序。同类配额和筛选不读取模型答案。[作者训练数据](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl) · [题集与来源锁（公开摘要）](protocol.public.json)

排除 815 个已登记的作者训练行号。排查集合包含 12,483 道规范化历史题面，比较完整题面、数字模板、原样和数字模板下的连续八词片段。数字模板同时处理数字和常见英文数词。现有 `math.parquet` 的 7,473 道题经逐条验证是完整作者训练镜像，镜像固定摘要进入协议，实际使用过的题由登记 ID 和题面约束排除。候选题之间也实施相同查重。这批题只作为项目内的独立评估。公开数据是否已进入教师训练未知。作者训练拆分不能证明第三方模型未见这些题。

每臂使用原 GSM8K `Answer:` 提示，输入合计 14,696 词元。统一使用 batch 24、1,216 缓存长度、1,024 生成上限、分层 RoPE 和原生 BF16 贪心解码。以真实 EOS 或达到上限结束，主判定为最后显式有理数正确且真实 EOS。另记录不要求 EOS 的准确率、原评分器结果、提前正确或错误终止。运行注册须一次锁定现有 Code3.1、Math3.1、固定融合及全部待比较的原生物理候选。CPU 复核已经重新计算 128 道的数学参考及历史去重，并确认三位现有参考的提示 ID 全部一致。题面锁定时没有登记候选，也没有执行模型。[锁定、注册和独立运行脚本](../../../../../../../scripts/eval_olmo31_gsm_train_blind128.py)

## 复现

从仓库根目录运行。评估协议 SHA-256 为 `af00aa5951b86bfeef0d4187418aed04495e7c0028f3088a63ee68221ddadb92`。目标实体封存后才执行 `register`。自定义候选的既有 JSON 回执需包含 `path`、`parameters`，以及单片 `weights_sha256` 或 `shards` 的文件名与摘要映射。可用多个 `--candidate` 一次登记多个等参对照。登记后可在不同 GPU 上分别运行，输出存于 `/tmp/dry_disutil_20261218/olmo31_gsm_train_blind128/`。

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u -m scripts.eval_olmo31_gsm_train_blind128 freeze
.venv/bin/python -u -m scripts.eval_olmo31_gsm_train_blind128 register --candidate candidate=/path/to/checkpoint_receipt.json

# For each registered role, select an available GPU and hold its project lease.
flock -n /tmp/dry_disutil_20261218/cudaN.lease .venv/bin/python -u -m scripts.eval_olmo31_gsm_train_blind128 run --role candidate --device cuda:N

# After every registered role completes.
.venv/bin/python -u -m scripts.eval_olmo31_gsm_train_blind128 report
```
