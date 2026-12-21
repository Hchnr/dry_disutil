# 固定实体在新首动作覆盖上的验证

复用已逐张核验的定向查询、同剂量错配对照与 stock Code 3.1，完整保留原来的 72.98 亿参数和数学提示模板。前轮只有一道新数学自然以 `Answer` 起始，故另锁 100 道项目此前未用的官方数学题。按原题、数字掩码题面及连续 8 词重合去重后，选到 2 道 MATH-500 数值题，余额 98 道来自至少有四条作者计算式的 GSM8K 官方训练划分。题目覆盖只是这一固定样本的构成。[前轮实体和全量盲测](../README.md) · [100 题冻结（公开摘要）](plan.public.json)

在所有 100 道题上用 batch 1 BF16 原生 SDPA 预填，分别记录首选词元及 `Okay` 相对 `Answer` 的 logit 差。完整 Code 另用同一原文词元的 batch 1 Flash 预填核对。筛选门槛预锁为 stock Code 的 B1 SDPA 首选 `Answer` 至少出现 8 次。只有达到门槛才让原 Code、定向和错配在原提示上对这些题自由生成，使用相同的 1,024 词元预算和真实 EOS 严格分。筛选与过门后的生成均未改变权重，也不依据候选表现选题。[实现](../../../../scripts/olmo31_first_action_coverage.py)

## 100 道题的首词元

Code 的 B1 SDPA 首选 `Answer` 有 **9/100** 道，均来自 98 道 GSM8K 训练题。B1 Flash 全词表首选与 B1 SDPA 在 **97/100** 道一致，最大相对 logit 差 0.02456。Flash 的 `Answer` 首选有 8 道，与预锁 SDPA 入组的交集为 7 道。三个差异都发生在 `Answer`、`Okay` 竞争的近并列位置，SDPA 两侧分差绝对值为 0.03125 或 0.0625。仍按预锁的 B1 SDPA 9 道入组，不换题。 [逐题首词元与缓存对照](scan.csv) · [不可变的入组 ID](trigger.json)

| 整组首位置对照 | `Okay` 相对 `Answer` 的平均分差变化及配对 95% 区间 | 首词元变化 |
| --- | ---: | ---: |
| 定向查询相对 Code | +0.08344 ［+0.06938, +0.09719］ | 5/100 |
| 同剂量错配相对 Code | +0.06156 ［+0.04875, +0.07406］ | 5/100 |
| 定向查询相对同剂量错配 | +0.02188 ［+0.01469, +0.02938］ | 0/100 |

两份学生把同样的 5 道 `Answer` 起始题翻到 `Okay`。定向拟合多拉开了一小段真实 logit 间隔，两者的实际贪心首词元在全部 100 道上逐题相同。100 道只比较首词元和分差。[全组配对统计](scan.json)

## 预锁的 9 道 `Answer` 题实际自由生成

| 权重 | 实际 `Answer` 起始 / 9 | 原数字正确 / 9 | 显式正确且 EOS / 9 |
| --- | ---: | ---: | ---: |
| 完整 Code 3.1 | 9 | 1 | 1 |
| 定向查询 | 6 | 3 | 3 |
| 等实际位移错配 | 5 | 4 | 3 |

原 Code 的 9 道全部在 4–5 个词元内 EOS，严格正确仅一道。定向的严格正确比原 Code 多 2 道，差 **+22.22 个百分点［0.00, +55.56］**。同剂量对照也多 2 道，与定向的严格差为 **0.00［−33.33, +33.33］**。两实体救回的题有一道相同，各独有一道。定向独有严格正确题上，两实体实际都从 `Okay` 开始，错配档达到 1,024 token 上限时已有正确数字，定向档正常 EOS。错配独有严格正确题上，错配档走入 `Okay`，定向档保留 `Answer`。实际批量自由生成中两学生只有一道首动作不同。[配对结果与原续写 SHA](conditional.json) · [逐题起始和终止](conditional_per_item.csv)

先前未充分覆盖的错误模式在预锁定子集出现，且两份原生查询编辑都能在新题中救回个别真实失败。定向相对同剂量控制的优势尚未建立。任务得分仅来自这 9 道按原 Code 首词元筛选的题，其余 91 道只测了首位置；本次没有进入正式全量。[两阶段锁及筛选名单](trigger.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/olmo31_first_action_coverage.py freeze
flock -n /tmp/dry_disutil_20261218/cuda5.lease zsh -c '
 .venv/bin/python -u scripts/olmo31_first_action_coverage.py scan &&
 for role in code31 restore uniform; do
  .venv/bin/python -u scripts/olmo31_first_action_coverage.py generate --role "$role" || exit $?
 done &&
 .venv/bin/python -u scripts/olmo31_first_action_coverage.py conditional_score'
```
