# 8K 前缀中的反事实记录检索

在 PG-19 测试书籍上选定 32 篇不同文本，构造恰好 8,192 token 的输入。每篇插入相同的记录键和一个由散列决定的三位数值。为同一输入制作两个版本，只交换该数值。最后把记录键重复一次，比较两个数值 token 的对数似然差。插入位置在正文约 10%、35%、65% 和 90%，每档八篇。权重候选与输入在评分前锁定。[冻结哈希](frozen.sha256) · [输入协议](protocol.json)

设两个编号对应的首 token 为 A、B，分别计算两份上下文中 `logit(A) − logit(B)`，再用插入 A 的差值减去插入 B 的差值。对同一篇取差消除了模型对某个数值的固定偏好。正差表明上下文在该方向上提供了可利用的检索信息。分数使用教师强制的末位置 logits。

| 检查点 | 正向记录 | 平均反事实差 | 相对原教师的配对差，95% 区间 |
| --- | ---: | ---: | ---: |
| 原教师 | 32/32 | 9.334 | — |
| Q/K 减参 2.69% | 32/32 | 9.328 | −0.005 [−0.059, +0.045] |
| Q/K 加 FFN 减参 3.98% | 32/32 | 10.350 | +1.017 [+0.730, +1.334] |

表中区间按书籍配对重采样 10,000 次。2.69% 档几乎复现教师的分数和四档位置趋势。3.98% 档的分数在本任务上更高，所有检查点的方向正确率均已达到 32/32。该探针的测量对象是随插入记录变化的 token 偏好。在另一组验证书籍上的首次开放生成试验中，原教师和两个学生均未生成准确的五位数编号，因此两种度量分别保留。[汇总](summary.csv) · [逐篇数据](paired.csv) · [开放生成试验](../long_retrieval_greedy_pilot.json)

以原训练的分层 RoPE 策略重新评分后，教师、2.69%、3.98% 和 5.01% 减参版仍分别有 32/32 正向记录，均值分别为 **14.740、14.752、14.548、15.389**。相对教师的均值差分别为 +0.011、−0.193、+0.649。3.98% 档的均值差方向随运行时改变，32 个样本的方向正确率仍相同。[分层复跑](layer_rope/summary.csv) · [位置策略审计](../long_rope_runtime/README.md)

## 复跑

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python scripts/prepare_pg19.py --split test --output data/pg19_long --characters 45056
run=results/long_rope_contrast
python scripts/long_rope_retrieval.py prepare-contrast --tokenizer data/models/olmo-base/tokenizer.json \
  --data data/pg19_long --output "$run"
python scripts/long_rope_retrieval.py contrast --inputs "$run" --output "$run" --device cuda:4 \
  --models teacher=data/models/olmo-base qk=artifacts/query_compact_qk/qk_gain_r16 \
  wide=/tmp/dry_disutil_20261218/query_compact/ffn_qk_wide
```

检查点的构造方式见[裁剪报告](../README.md)。每份原始模型输出记录固定协议、检查点摘要和两个候选的逐篇边际。[教师](teacher.json) · [2.69% 档](qk.json) · [3.98% 档](wide.json)
