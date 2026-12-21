# 定向数学融合的 GSM1k 独立复评

用已有 Code、Math 3.1、定向分组融合和等剂量均匀融合，共四个等参检查点，在 **1,134 道新题**上做同题原生生成。定向档选择权重分组，均匀档匹配实际 BF16 权重位移的平方和。四个检查点均为 **7,298,011,136 个参数**。本次模型、分词器和题目全部先冻结，无新构造数据或权重更新。[原构造、两种选择及匹配剂量](../math_delta_path.md) · [新评测锁（公开摘要）](plan.public.json)

## 实测结果

| 模型 | 原数字正确 | 在预算内完成且正确 | EOS 题数 / 正确 | 提前匹配答案标记题数 / 正确 | 达到 512 词元题数 / 正确 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 500（44.09%） | 301（26.54%） | 303 / 301 | 0 / 0 | 831 / 199 |
| Math 3.1 | 490（43.21%） | 330（29.10%） | 332 / 330 | 0 / 0 | 802 / 160 |
| 等剂量均匀 | 485（42.77%） | 340（29.98%） | 342 / 340 | 0 / 0 | 792 / 145 |
| 定向分组 | **549（48.41%）** | **402（35.45%）** | 404 / 402 | 0 / 0 | 730 / 147 |

| 定向分组对照 | 原数字正确率差，百分点［95% 区间］ | 完成正确率差，百分点［95% 区间］ | 原数字逐题胜 / 负 | 完成正确逐题胜 / 负 |
| --- | ---: | ---: | ---: | ---: |
| Code | +4.321［+1.146, +7.496］ | +8.907［+6.437, +11.376］ | 188 / 139 | 160 / 59 |
| Math 3.1 | +5.203［+2.114, +8.289］ | +6.349［+3.792, +8.907］ | 187 / 128 | 147 / 75 |
| 等剂量均匀 | +5.644［+2.734, +8.554］ | +5.467［+3.175, +7.760］ | 170 / 106 | 121 / 59 |

定向分组在两种口径上都超过两位教师。每次重采样重新取较强教师，原数字正确率仍增加 **4.321 个百分点［+1.058, +6.966］**，完成正确率增加 **6.349［+3.792, +8.907］**。[逐题配对区间、输出校验和](scores.json)

相对 Code，等剂量均匀的完成正确率先增加 **3.439 个百分点［+1.058, +5.820］**，定向选择在同剂量上再增加 **5.467［+3.175, +7.760］**。原数字正确率在均匀档变化 **−1.323［−4.233, +1.587］**，在定向相对均匀时增加 **5.644［+2.734, +8.554］**。定向相对均匀多了 62 道 EOS 正确、2 道触顶数字正确，说明原数字净增 64 道几乎全来自自然结束的正确回答。等剂量均匀相对 Code 多了 39 道 EOS 正确，触顶数字正确同时少 54 道。各项差异限于这套数学题与 512 词元预算。Code 原生生成（本地文件 `results/ifeval_fusion/math_delta_gsm1k/holdout_code.json`） · Math 3.1 原生生成（本地文件 `results/ifeval_fusion/math_delta_gsm1k/holdout_math31.json`） · 均匀原生生成（本地文件 `results/ifeval_fusion/math_delta_gsm1k/holdout_uniform.json`） · 定向原生生成（本地文件 `results/ifeval_fusion/math_delta_gsm1k/holdout_directional.json`）

## 数据与口径

锁定 Scale AI 官方 GSM1k 完整公开 `test`，原始版本 `bc09569d09a614b9b530edc7f076fb214ac10493`，共 1,205 道英文题。作者用人工新编题匹配 GSM8K 的小学算术题型。比对 GSM8K 官方训练与测试、整个 ASDiv、整个 SVAMP、GSM-Hard 和既往项目锁中的问题。共读入 40 份历史来源，得到 13,813 个不同的规范化问题。删除 71 道共享连续八词的题，其中 4 道与 GSM8K 官方训练题规范化全文相同，一道与原定向分组锁中一道题共享连续八词。保留所有剩余题目，按官方行顺序评分。独立性以项目已登记的构造与评测内容为范围，教师在预训练中是否接触过公开 GSM1k 未知。[GSM1k 论文](https://arxiv.org/html/2405.00332v4) · [官方数据](https://huggingface.co/datasets/ScaleAI/gsm1k) · [来源指纹和排除 ID（公开摘要）](plan.public.json)

沿用原 Code 评测的提示、分词器、数字提取和分层 RoPE。每题最多生成 512 词元，BF16 贪心，批量 24，按固定顺序以每 240 题为块保存输出。主要指标是正确且未触顶，辅助指标是原数字正确与正确并以 EOS 结束。原数字口径优先读取明确的答案标记，否则使用最后一个数字，包含触顶但数字正确的情况。区间以题为单位配对重采样 10,000 次。两种融合共用 H100 GPU2，Code 在同型 GPU3 上运行，Math 3.1 在同型 GPU7 上运行。[评测入口](../../../scripts/eval_math_delta_gsm1k.py) · [复用的评分器](../../../src/drydistill/generation.py)

## 复跑

从仓库根目录执行。同一模型的已完成块校验后复用。三个有租约的 GPU 队列可并行，最后合成所有四臂逐题配对统计。

```bash
export PYTHONPATH=src:.
export HF_HUB_OFFLINE=1
curl -fLsS 'https://huggingface.co/datasets/ScaleAI/gsm1k/resolve/bc09569d09a614b9b530edc7f076fb214ac10493/data/test/data-00000-of-00001.arrow' \
  -o data/diagnostics/gsm1k_scale_bc09569.arrow
.venv/bin/python scripts/eval_math_delta_gsm1k.py freeze
flock -n /tmp/dry_disutil_20261218/cuda2.lease zsh -c \
  '.venv/bin/python scripts/eval_math_delta_gsm1k.py evaluate --role directional --device cuda:2 && .venv/bin/python scripts/eval_math_delta_gsm1k.py evaluate --role uniform --device cuda:2'
flock -n /tmp/dry_disutil_20261218/cuda3.lease .venv/bin/python scripts/eval_math_delta_gsm1k.py evaluate --role code --device cuda:3
flock -n /tmp/dry_disutil_20261218/cuda7.lease .venv/bin/python -c \
  'from scripts.eval_math_delta_gsm1k import evaluate; evaluate("math31", "cuda:7")'
.venv/bin/python scripts/eval_math_delta_gsm1k.py score
```
