# 3.00187% Qwen 修复实体的原项目通用补评

固定此前实体 **1,497,373,952** 个 BF16 参数和原分词器。原严格联合验收未通过，旧困难 C4、新俄语、新中文的相对教师区间上界分别为 **+2.00444%、+2.26091%、+2.04034%**。本轮独立登记相同实体的原 WikiText-2 与选择题通用门槛，回答原项目目标下的实际效果。没有改变严格验收的历史判定，也没有重新选模型或改动任何权重。[原严格结果](../README.md) · [单独冻结协议和原始数据](plan.json)

按原项目门槛，WikiText-2 的 PPL 变化上界至多 +5%。PIQA、ARC-Easy、HellaSwag 的三项等权准确率变化下界至少 −1 个百分点，单项下界至少 −3 个百分点。使用已核验的完整教师逐篇及逐题原始值。

## 实际结果

**完整 60 篇 WikiText-2 与 14,256 道原通用选择题评分通过。** 变化均相对同文完整教师。

| 任务 | 样本数 | 变化及配对 95% 区间 | 判定 |
| --- | ---: | ---: | --- |
| WikiText-2 PPL | 60 | **+1.30949% [+0.87046%, +1.85333%]** | 通过 |
| PIQA 准确率 | 1,838 | +0.21763 个百分点 [−0.43526, +0.87051] | 通过 |
| ARC-Easy 准确率 | 2,376 | −0.16835 个百分点 [−1.17845, +0.79966] | 通过 |
| HellaSwag 准确率 | 10,042 | −0.64728 个百分点 [−0.92611, −0.38837] | 通过 |
| 三项等权宏准确率 | 14,256 | **−0.19933 个百分点 [−0.59648, +0.19097]** | 通过 |

HellaSwag 准确率有可分辨的下降，仍符合 −3 个百分点单项门槛。**3.00187% 实体符合原项目通用门槛，严格跨语域门槛仍未通过。** 两次评测的原始判定各自保留。[原门槛实测表](general_quality/quality_gate.csv) · [全部逐篇逐题记录](general_quality/quality_gate_per_item.csv) · [逐项资格判定](general_quality/quality_gate_decisions.json) · [单独补评凭据](receipt.json)

## 复跑

本轮复用此前相同的候选权重、原数据与教师缓存。

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
trial=/tmp/dry_disutil_20261218/qwen15b_rank128_repair_utility_supplement
mkdir -p "$trial/cuda_cache" "$trial/triton_cache"
export CUDA_CACHE_PATH="$trial/cuda_cache" TRITON_CACHE_DIR="$trial/triton_cache"
.venv/bin/python scripts/score_qwen15b_rank128_repair_utility_supplement.py freeze
flock -n /tmp/dry_disutil_20261218/cuda7.lease .venv/bin/python -u scripts/score_qwen15b_rank128_repair_utility_supplement.py run
```
