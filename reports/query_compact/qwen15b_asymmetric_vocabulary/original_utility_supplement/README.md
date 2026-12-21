# Qwen 不对称词表的原项目通用补评

复用已冻结的 448 共享秩、1,200 行精确输出实体，共 **1,505,051,648** 个 BF16 参数，相对完整教师减少 **2.504521%**。此前新盲 C4 同参改善的教师相对区间上界为 +2.18271%，超过严格 +2% 门槛。独立登记本轮补评，只检验同一实体在原 WikiText-2 和三项通用选择任务上的表现。原严格评测及其推进判定保留。[固定实体和严格结果](../README.md) · [补评登记](plan.json)

原教师沿用已验的同题原始分数。原项目门槛为 WikiText-2 PPL 变化区间上界不超过 +5%，PIQA、ARC-Easy、HellaSwag 三项准确率等权宏平均的区间下界至少 −1 个百分点，各单项至少 −3 个百分点。选择题共 14,256 道。全程不改动权重、分词器或题目。

## 原项目门槛实测

**60 篇 WikiText-2 与 14,256 道选择题全部计分，原项目通用门槛通过。** 所有变化均相对配对的完整教师，百分比和准确率百分点分别列示。

| 任务 | 样本数 | 变化及配对 95% 区间 | 原标准 |
| --- | ---: | ---: | --- |
| WikiText-2 PPL | 60 | **+1.75577% [+1.44337%, +2.14320%]** | 通过 |
| PIQA 准确率 | 1,838 | −0.16322 个百分点 [−0.87051, +0.54407] | 通过 |
| ARC-Easy 准确率 | 2,376 | 0.00000 个百分点 [−1.01010, +1.01010] | 通过 |
| HellaSwag 准确率 | 10,042 | **−0.72695 个百分点 [−1.03565, −0.41824]** | 通过 |
| 三项等权宏平均准确率 | 14,256 | **−0.29672 个百分点 [−0.70989, +0.11957]** | 通过 |

HellaSwag 的降幅在逐题配对中可分辨。原严格新 C4 的 +2% 上界仍未达到。两项结果分别依据各自此前冻结的协议。[正式各域汇总](general_quality/quality_gate.csv) · [逐篇逐题配对](general_quality/quality_gate_per_item.csv) · [正式通过判定](general_quality/quality_gate_decisions.json) · [独立补评凭据](receipt.json) · [原严格推进判定](../fresh_and_languages/decisions.json)

在这同一套正式题上，两份实体的教师逐项标签、预测、词元数和 NLL 已核对。与有正式记录的归档同参 **512 秩** 学生相比，WikiText-2 PPL 降 **0.209%［0.105%, 0.360%］**，14,256 道多选的等权准确率提高 **+0.206 个百分点［+0.046, +0.373］**。直接比较按篇或各任务内按题做 10,000 次配对重采样，再计算三项等权准确率。Fisher 档没有这套原通用全量成绩，新 C4 的同文对照继续使用 Fisher。[归档逐篇逐题直接比较](general_quality/paired_archived_rank512.json) · [原 512 秩正式成绩](../../qwen15b_rank512_subspace/general_quality/quality_gate.csv)

## 复跑

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
trial=/tmp/dry_disutil_20261218/qwen15b_asymmetric_utility_supplement
mkdir -p "$trial/cuda_cache" "$trial/triton_cache"
export CUDA_CACHE_PATH="$trial/cuda_cache" TRITON_CACHE_DIR="$trial/triton_cache"
.venv/bin/python scripts/score_qwen15b_asymmetric_utility_supplement.py freeze
flock -n /tmp/dry_disutil_20261218/cuda7.lease .venv/bin/python -u scripts/score_qwen15b_asymmetric_utility_supplement.py run
```
