# 修正检查点的 C4 与 BoolQ 外部验证

首次评分前固定 Qwen2.5-0.5B 与 SmolLM2-360M 的完整教师、均匀裁剪和逐层输出 KL 分配模型。候选沿用已修正的首轮层宽配方，每个教师仅用四段 WikiText-2 训练文本选择和导出。Qwen 学生均为 444,487,552 个参数，减参 10.03%。SmolLM2 学生均为 326,431,680 个参数，减参 9.78%。C4 和 BoolQ 的输出另存，报告记录从未参与配方选择的这两组数据。[评分前冻结协议](protocol.json)

后续发现变宽加载器同时把 RoPE 频率缓冲转成 BF16。下列数据使用修复后的加载器在完全相同权重上重新评分。原始首次分数另存。[首次分数](holdout.csv) · [修复后重新评分](rope_replay/holdout.csv)

C4 使用 AllenAI 英文验证集首个分片。验证整个分片的官方 LFS SHA256 后，按固定散列从不同 hostname 中抽取 128 篇，到每篇文章内固定抽取一段 8,192 字符。BoolQ 使用 Google 源数据仓库固定修订下的官方验证分片，共 3,270 题。固定提示为原段落、问题和 `Answer:`，续写选项为 ` no`、` yes`。每个模型沿用同一分词器，与本模型教师配对比较。输入与校准未发现完全相同的连续 32-token 片段。[AllenAI C4](https://huggingface.co/datasets/allenai/c4/blob/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-validation.00000-of-00008.json.gz) · [Google BoolQ](https://huggingface.co/datasets/google/boolq/tree/35b264d03638db9f4ce671b711558bf7ff0f80d5/data) · [输入核对](input_checks.json)

## 外域 PPL 改善，BoolQ 下降

| 教师 | 指标 | 完整教师 | 均匀 | 输出 KL | KL 相对均匀，95% 配对区间 | KL 相对教师，95% 配对区间 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Qwen | C4 PPL | 18.6692 | 26.7573 | 24.7885 | −7.36% [−8.25%, −6.50%] | +32.78% [+30.87%, +34.73%] |
| SmolLM2 | C4 PPL | 15.7588 | 22.0773 | 19.1939 | −13.06% [−13.94%, −12.21%] | +21.80% [+20.79%, +22.83%] |
| Qwen | BoolQ 准确率 | 65.93% | 62.14% | 57.83% | −4.31 个百分点 [−6.54, −2.08] | −8.10 个百分点 [−10.12, −6.12] |
| SmolLM2 | BoolQ 准确率 | 62.39% | 63.43% | 62.23% | −1.19 个百分点 [−2.14, −0.28] | −0.15 个百分点 [−0.58, +0.28] |

C4 按同一篇文档，BoolQ 按同一道题配对重采样 10,000 次。BoolQ 主评分沿用项目的字符长度归一化。区间针对这次冻结的检查点和样本，C4 数字对应上述 128 篇固定样本。[汇总及逐项区间](rope_replay/holdout.csv)

## BoolQ 的类别倾向和排序都在变

取消长度归一化后，Qwen 从均匀裁剪的 62.32% 降至 KL 的 40.06%，差 −22.26 个百分点 [−25.50, −18.99]。SmolLM2 从 59.72% 升至 62.51%，差 +2.78 个百分点 [+0.67, +4.89]。后者的准确率提升伴随 `yes` 预测更集中。该数据集真实 `yes` 比例为 62.17%。

| 模型 | 方案 | 未归一化 `yes` 预测率 | 用 `yes` 对 `no` 的 log-odds 排序所得 ROC AUC |
| --- | --- | ---: | ---: |
| Qwen | 完整教师 | 45.75% | 0.679 |
| Qwen | 均匀 | 98.26% | 0.625 |
| Qwen | KL | 2.78% | 0.602 |
| SmolLM2 | 完整教师 | 66.82% | 0.629 |
| SmolLM2 | 均匀 | 53.03% | 0.633 |
| SmolLM2 | KL | 88.04% | 0.576 |

这一外部验证同时发现了类别阈值偏移和排序能力下降。保留语言建模似然与保留二选一决策边际需要分别验收。表中的未归一化诊断用于解释模型输出，未对任何检查点重新调参。[诊断汇总](rope_replay/boolq_diagnostics.csv) · [Qwen 逐题 log-odds](rope_replay/qwen_boolq_log_odds.csv) · [SmolLM2 逐题 log-odds](rope_replay/smollm2_boolq_log_odds.csv)

## 复跑

```bash
export PYTHONPATH=src
python scripts/prepare_compression_cross_domain.py
run=results/rope_replay_cross_domain
config=reports/compression_reference/cross_domain/protocol.json
for model in qwen smollm2; do
  python scripts/run_compression_holdout.py --config "$config" --model "$model" --device cuda:0 --output "$run"
done
python scripts/report_compression_holdout.py --config "$config" --root "$run" \
  --output reports/compression_reference/cross_domain/rope_replay
python scripts/report_compression_boolq.py --root "$run" \
  --output reports/compression_reference/cross_domain/rope_replay
```
