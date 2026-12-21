# 分岔监督的 APPS 扩展题集

已冻结 **384 道拟合、64 道开发、96 道盲测**，全部来自 APPS 作者链接的官方训练快照 `21e74ddf8de1a21436da12e3e653065c5213e9d1`，均为入门级 Python 可调用函数题。首发 **192 拟合 + 64 开发**，与全量文件的拟合前缀及整个开发集完全一致。已有 144 道按官方 ID、规范化题目 URL、完整题面及去数值题面排除，同时核对历史注册题面中的近重复。两次分组在作者训练源内切分，公开题在模型预训练中的暴露未知。[首发题集（公开摘要）](cohorts_first.public.json) · [全量题集（公开摘要）](cohorts.public.json) · [来源、规则及历史记录快照](registration.json) · [APPS 作者仓库](https://github.com/hendrycks/apps) · [固定作者镜像](https://huggingface.co/datasets/codeparrot/apps/blob/21e74ddf8de1a21436da12e3e653065c5213e9d1/train.jsonl)

## 分组与词元预算

按冻结的 APPS ID 散列顺序筛选，合格记录先分配 64 道开发，再分配 384 道拟合，最后分配 96 道盲测。首发后不重排。汇总中的词元用原项目 OLMo 分词器计数。

| 题集 | 样本 | 提示词元 | 参考续写词元 | 官方隐藏断言 |
| --- | ---: | ---: | ---: | ---: |
| 首发拟合 | 192 | 19,459 | 8,104 | 911 |
| 全量拟合 | 384 | 39,447 | 16,102 | 1,857 |
| 开发 | 64 | 7,286 | 2,801 | 320 |
| 盲测 | 96 | 9,729 | 4,062 | 473 |

拟合顺序前 **163 道**合计 **16,327** 个提示词元，额外有 **6,889** 个参考续写词元；再加一道的提示成本为 91，超过 16,384 上限。这是固定顺序下不超预算的最长前缀。提示成本单独列出，实际生成的输出词元、同题多臂及干预回放不包含在内。其余题保留在固定的扩展拟合队列。[首发预算与题号](first_receipt.json) · [全量预算](dataset_receipt.json)

## 隐藏断言复核

模型提示只包含已移除示例的题意与公开函数签名。`reference_completion` 可以直接接在 `prompt` 后，`tests` 保持逐项隐藏。组装时按前一批同一检查口径执行真实参考。另从固定上游重查 **544** 份选用解的索引与字节指纹，以及 **2,650** 条官方测试的实参和预期结果，再独立执行全部参考，结果均通过。验证还核对了首发两组未改变、各组内部和旧 144 道之间没有同 ID、同 URL 或相同去数值题面。筛选没有使用模型生成或模型得分。[独立重放和原断言核验](reference_replay.json) · [APPS 官方评测实现](https://github.com/hendrycks/apps/blob/main/eval/testing_util.py)

```bash
export PYTHONPATH=src:scripts:. TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/prepare_olmo31_branch_supervision_expansion.py audit
```

全量题集 SHA-256 为 `85447199584411b2d1a2e38b76cbe26cfe929559f896071dd83cb2fcef03aca0`。首发题集 SHA-256 为 `3325c09779db0d9847a08744623aae93fb99109c96290cf8dfb6f77aa9267d09`。[构造与复核入口](../../../../../../../../scripts/prepare_olmo31_branch_supervision_expansion.py)
