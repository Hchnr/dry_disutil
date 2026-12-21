# 等参数融合后的零样本裁剪

从上一轮已经锁定的 Code-RL 与 IF-RL 等权融合模型出发，对 Q/K 应用使用同一底座时验证过的增益阈值 10⁻⁶ 和每层最多 16 个分母补偿投影。模型从 7,298,011,136 个参数变为 **7,101,652,992** 个，实际移除 **196,358,144** 个参数，约 2.69%。进一步构造使用 0 个校准 token、0 次教师前向和 0 次反向。[源文件哈希](inputs.sha256) · [评分前冻结](candidate.sha256) · [物理映射](mapping.json)

## 数学与代码

| 检查点 | GSM8K，1,319 题 | HumanEval，164 题 | 数学与代码等权 |
| --- | ---: | ---: | ---: |
| 公共底座 | 778 | 68 | 50.22% |
| 最佳专长教师 Code-RL | 576 | 72 | 43.79% |
| 原等权融合 | 742 | 66 | 48.25% |
| 等权融合后裁剪 Q/K | **738** | **68** | **48.71%** |

短预算与原正式评测相同，GSM8K 为 512 个新 token，HumanEval 为 384 个。使用同一停止条件、答案提取和代码测试，对两任务独立做 10,000 次配对重采样。相对未经压缩的融合模型，综合分变化 **+0.46 个百分点**（95% 区间 −0.99 至 +2.02）。相对结果最佳的专长教师变化 **+4.92 个百分点**（+1.88 至 +7.93），相对公共底座变化 **−1.52 个百分点**（−3.95 至 +0.92）。压缩版相对未经压缩版的数学和代码单项差分别为 −0.30、+1.22 个百分点，两个区间均跨零。[逐项](paired_tasks.csv) · [综合配对](formal_composite.csv) · [逐题](formal_per_item.csv) · [原融合报告](../../delta_geometry/README.md)

PIQA、ARC-Easy 和 HellaSwag 三项通用平均为 **77.26%**，比公共底座低 0.13 个百分点（−0.36 至 +0.09），通过下降不超过 1 个百分点的防退约束。本页的任务对照沿用原正式评测的运行时，包括当时使用的共享 YaRN。[通用分数](general.csv) · [配对区间](general_paired.csv)

原等权融合在 2,048 token 的完整数学复跑中继续领先代码教师，但两项综合差的配对区间跨零。裁剪后检查点目前的数学和代码结果按原 512 token 预算报告。[完整长度对照](../../delta_geometry/length_attribution.md)

## 复跑

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
student=artifacts/query_compact/joint_code_if
python -m drydistill.query_compact --source artifacts/ifeval_fusion/code-if/mean \
  --output "$student" --method gain --projections q k --rank 16 --device cuda:2
python scripts/joint_compression_eval.py --model "$student" \
  --reference results/ifeval_fusion/coding_diagnostic/results/generation/code-if-mean/formal.jsonl \
  --output results/joint_code_if_qk/formal --mode formal --device cuda:2
```

[评分元数据](scoring.json)记录了相同输入、生成策略和 CUDA 解码器的版本。
