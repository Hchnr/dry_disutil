# 倒数增益实体的原通用能力验收

在 **7,298,011,136 参数**的原生 BF16 倒数增益实体上运行原项目的 **14,256 道**通用多选。该整模权重与原 GSM8K 和 HumanEval 专项使用的检查点 SHA 一致。本轮不更新权重。PIQA 1,838 道、ARC-Easy 2,376 道、HellaSwag 10,042 道，使用原题目、顺序、选项标签、按 Unicode 字符长度归一的原分数及逐层 RoPE。验收以固定公共底座缓存为准，同时配对报告完整 Code 3.1。[通用冻结协议](protocol.json) · [整模回执](../formal/checkpoint.json) · [执行与汇总](../../../../scripts/score_olmo31_reciprocal_utility.py)

每项及三项等权宏平均均用同题 10,000 次配对重采样。原门槛要求单项 95% 区间下界不低于 **−3 个百分点**，宏平均下界不低于 **−1 个百分点**。候选与两项参照的原提示及提示拼接每个选项的分词序列按题逐一复核。[公共底座门槛及原缓存](protocol.json)

## 实测通用能力

| 数据集 | 倒数增益实体 | 公共底座 | Code 3.1 | 对公共底座准确率差，百分点（95% 区间） |
| --- | ---: | ---: | ---: | ---: |
| PIQA | 1,446 / 1,838 | 1,445 / 1,838 | 1,441 / 1,838 | +0.054［−0.272, +0.381］ |
| ARC-Easy | 1,921 / 2,376 | 1,920 / 2,376 | 1,920 / 2,376 | +0.042［−0.295, +0.379］ |
| HellaSwag | 7,500 / 10,042 | 7,495 / 10,042 | 7,495 / 10,042 | +0.050［−0.110, +0.209］ |
| 等权宏平均 | | | | +0.049［−0.118, +0.216］ |

**通过原通用门槛。** 各项区间下界均高于原非劣门槛。相对 Code 3.1，等权宏平均为 **+0.121 个百分点［−0.032, +0.280］**。两个宏平均区间都包含零。两组参照各与候选匹配了 **67,601 组**提示或提示加选项的编码。原专项的比较另由已冻结的报告器完成。[原门槛判定与原始输出 SHA](decision.json) · [双参照配对区间](scores.json) · [原专项评分口径](../formal/score_protocol.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/score_olmo31_reciprocal_utility.py freeze
flock -n /tmp/dry_disutil_20261218/cuda4.lease \
  .venv/bin/python -u scripts/score_olmo31_reciprocal_utility.py run --device cuda:4 --tasks hellaswag
flock -n /tmp/dry_disutil_20261218/cuda6.lease \
  .venv/bin/python -u scripts/score_olmo31_reciprocal_utility.py run --device cuda:6 --tasks piqa arc_easy
.venv/bin/python scripts/score_olmo31_reciprocal_utility.py report
```

两个评分命令写入不同任务目录，可独立并行。收集完毕后汇总会核验候选参数量、分词编码、预测顺序、公共底座与 Code 3.1 缓存及实际评分配置。
